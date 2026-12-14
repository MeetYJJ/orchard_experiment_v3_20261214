"""Read-only collision provenance on one frozen D435i scene."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tarfile
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from collision_checker import CollisionChecker
from grasp_candidate_view import GraspCandidateView
from grasp_cloud_collision import (
    CollisionConfig, EPS, Occupancy, inner_face_mask, observed_clouds, swept_apple_intersections,
)
from live_cloud_scene import LiveCloudScene, load_model
from simulation_model import MODEL

REPORTS = Path(__file__).resolve().parent / 'reports'
OUTPUT = REPORTS / 'collision_provenance'
ARCHIVE = REPORTS / 'cloud_occupancy_diagnosis/bridge_snapshots.tar.gz'
ARM = tuple(f'joint{i}' for i in range(1, 7))
FINGERS = ('finger_left_joint', 'finger_right_joint')
SUPPORT_RADII_M = (.005, .008, .010)
SUPPORT_M = SUPPORT_RADII_M[0]
UNKNOWN = 'UNKNOWN_OR_UNTRACEABLE'


def json_string(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(json_string(value).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collision_sources():
    from cloud_quality import obstacle_filter_backend
    from pcl_obstacle_filter import LIBRARY

    paths = ('grasp_cloud_collision.py', 'grasp_candidate_view.py', 'grasp_pose_generator.py',
             'live_cloud_scene.py', 'cloud_quality.py', 'apple_reconstruction.py',
             'geometry_completion.py', 'collision_checker.py', 'pcl_obstacle_filter.py')
    hashes = {name: file_hash(Path(__file__).with_name(name)) for name in paths}
    if obstacle_filter_backend() == 'pcl':
        hashes['native/libcloud_benchmark.so'] = file_hash(LIBRARY)
    return hashes


def write_json(path, data):
    with path.open('w') as out:
        json.dump(data, out, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        out.write('\n')


def voxel_key(point, voxel_m):
    return tuple(np.floor(np.asarray(point) / voxel_m).astype(int).tolist())


def archive_bundle(path, index):
    with tarfile.open(path, 'r:gz') as archive:
        manifest = json.load(archive.extractfile('frames.json'))
        if not 0 <= index < len(manifest):
            raise ValueError(f'frame index {index} does not exist')
        row = manifest[index]
        scene = json.load(archive.extractfile(Path(row['file']).name))
    if scene['source_stamps'] != row['source_stamps']:
        raise ValueError('archive manifest and scene timestamps disagree')
    history = {}
    # The previous diagnosis's frame table identifies the exact 100-frame archive.
    metrics = path.with_name('cloud_temporal_metrics.json')
    detail = path.with_name('voxel_temporal_detail.npz')
    if path.resolve() == ARCHIVE.resolve() and metrics.is_file() and detail.is_file():
        table = json.loads(metrics.read_text())['frame_table']
        if [x['stamp'] for x in table] == [x['source_stamps'][0] for x in manifest]:
            with np.load(detail) as packed:
                for key, frames in zip(packed['grid_ijk'], packed['environment_frame_count']):
                    if frames:
                        history[','.join(map(str,key))] = int(frames)
    bundle = dict(schema=1, scene=scene, joints=row['joint_sample'], scene_sha256=digest(scene),
                  model_sha256=file_hash(MODEL), collision_sources_sha256=collision_sources(),
                  configuration=asdict(CollisionConfig()), archive_file=path.name, frame_index=index,
                  temporal_environment_frames=history, temporal_sequence_length=len(manifest) if history else None)
    bundle['joints_sha256'] = digest(bundle['joints'])
    bundle['temporal_sha256'] = digest(history)
    return bundle


def external_bundle(scene_path, joints_path):
    scene = json.loads(scene_path.read_text())
    joints = json.loads(joints_path.read_text())
    return dict(schema=1, scene=scene, joints=joints, scene_sha256=digest(scene), joints_sha256=digest(joints),
                model_sha256=file_hash(MODEL), collision_sources_sha256=collision_sources(),
                configuration=asdict(CollisionConfig()), temporal_environment_frames={}, temporal_sha256=digest({}),
                temporal_sequence_length=None)


def point_box_distances(points, center, rotation, half):
    outside = np.maximum(np.abs((points - center) @ rotation) - half, 0.)
    return np.linalg.norm(outside, axis=1)


def separating_axes(rotation):
    world=np.eye(3)
    cross=np.cross(world[:,None,:],rotation.T[None,:,:]).reshape(-1,3)
    lengths=np.linalg.norm(cross,axis=1)
    return np.vstack((world,rotation.T,cross[lengths>EPS]/lengths[lengths>EPS,None]))


class RawCloud:
    def __init__(self, raw, accepted, sphere, tolerance, config):
        self.points = raw
        self.indices = defaultdict(list)
        for i, point in enumerate(raw):
            self.indices[tuple(point)].append(i)
        self.accepted = np.asarray(self.rows(accepted))
        self.order = self.accepted[np.argsort(raw[self.accepted, 0])]
        self.xyz = raw[self.order]
        self.x = self.xyz[:, 0].copy()
        self.voxel_rows = defaultdict(list)
        for i in self.accepted:
            self.voxel_rows[voxel_key(raw[i], config.voxel_m)].append(int(i))
        center, radius = sphere
        self.unknown = np.linalg.norm(raw - center, axis=1) <= radius + tolerance

    def rows(self, observed):
        ids = set()
        for point in observed:
            ids.update(self.indices.get(tuple(point), ()))
        return sorted(ids)

    def nearest_box(self, center, rotation, half):
        extent = np.abs(rotation) @ half
        padding = .015
        while True:
            points = Occupancy.nearby(self.xyz,self.x,center-extent-padding,center+extent+padding)
            if len(points):
                gap = float(point_box_distances(points,center,rotation,half).min())
                if gap <= padding:
                    return gap
            padding *= 2

    def nearest_point(self, center):
        return self.nearest_box(center, np.eye(3), np.zeros(3))

    def coordinates(self, indices):
        return self.points[indices].tolist()


def geom_attributes(name, center, half, contype, affinity, margin, gap, quaternion=None):
    result = dict(name=name, type='box', pos=' '.join(map(str,center)), size=' '.join(map(str,half)),
                  contype=str(contype), conaffinity=str(affinity), margin=str(margin), gap=str(gap))
    if quaternion is not None:
        result['quat'] = ' '.join(map(str,quaternion))
    return result


class ProxyProbe:
    """Use native contacts on the exact proxy and gripper geoms in a separate MjData."""

    def __init__(self, scene, boxes):
        self.boxes = {part.name: part for part in boxes}
        self.proxies = {}
        xml = ET.Element('mujoco')
        ET.SubElement(xml,'compiler',fusestatic='false')
        world = ET.SubElement(xml,'worldbody')
        bodies = {}
        for part in boxes:
            geom = scene.model.geom(part.name)
            name = scene.model.body(geom.bodyid[0]).name
            if name not in bodies:
                bodies[name] = ET.SubElement(world,'body',name=name)
                ET.SubElement(bodies[name],'freejoint',name=f'{name}_probe')
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, part.rotation_tcp.ravel())
            # Separate collision masks remove gripper–gripper pairs from this probe.
            ET.SubElement(bodies[name],'geom',**geom_attributes(part.name,part.center_tcp,part.half_size_m,
                         2,1,geom.margin[0],geom.gap[0],quaternion))
        for index,(center,half) in enumerate(scene.completion_boxes):
            name = f'scene_voxel_geom_{index}'
            geom = scene.model.geom(name)
            body = ET.SubElement(world,'body',name=f'scene_voxel_{index}')
            ET.SubElement(body,'geom',**geom_attributes(name,center,half,1,2,geom.margin[0],geom.gap[0]))
            self.proxies[name] = (index,np.asarray(center),np.asarray(half))
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        self.checker = CollisionChecker(self.model)

    def contacts(self, pose, retreat):
        position = pose.tcp_world_m - retreat * pose.feed_direction_world
        self.data.qpos.reshape(-1,7)[:,:3] = position
        self.data.qpos.reshape(-1,7)[:,3:] = pose.quaternion_wxyz
        mujoco.mj_fwdPosition(self.model,self.data)
        return self.checker.read(self.data)

    def geom_distance(self, part, proxy):
        return float(mujoco.mj_geomDistance(self.model,self.data,
                     self.model.geom(part).id,self.model.geom(proxy).id,.10,None))


class Provenance:
    def __init__(self, bundle):
        if bundle.get('schema') != 1 or digest(bundle['scene']) != bundle['scene_sha256']:
            raise ValueError('frozen scene is missing or its checksum differs')
        if digest(bundle['joints']) != bundle['joints_sha256']:
            raise ValueError('recorded joint checksum differs')
        if digest(bundle.get('temporal_environment_frames',{})) != bundle['temporal_sha256']:
            raise ValueError('recorded temporal evidence checksum differs')
        if (bundle['model_sha256'] != file_hash(MODEL) or bundle['configuration'] != asdict(CollisionConfig())
                or bundle['collision_sources_sha256'] != collision_sources()):
            raise ValueError('model, collision source version or thresholds differ from frozen scene')
        snapshot = bundle['scene']
        joints = bundle['joints']
        q = np.asarray(joints['positions_rad'],float)
        if (tuple(joints['joint_names']) != ARM or q.shape != (6,) or not np.isfinite(q).all()
                or abs(joints['stamp_ns'] * 1e-9 - snapshot['source_stamps'][0]) > 1.):
            raise ValueError('no synchronized measured six-axis start within one second')
        self.bundle = bundle
        self.model = load_model(MODEL)
        self.data = mujoco.MjData(self.model)
        for name,value in zip(ARM,q):
            joint = self.model.joint(name)
            if not joint.range[0] <= value <= joint.range[1]:
                raise ValueError('recorded joint start outside model range')
            self.data.joint(name).qpos[0] = value
        self.hand_qpos = {name:float(self.data.joint(name).qpos[0]) for name in FINGERS}
        if 'finger_start_m' in bundle and self.hand_qpos != bundle['finger_start_m']:
            raise ValueError('recorded finger start differs from capture')
        self.scene = LiveCloudScene(self.model,self.data,trace_sources=True)
        # Preserve ROS stamps, TF, point arrays and original receipt in the file.
        # Only rebase the in-memory freshness comparison for frozen replay.
        current = dict(snapshot,received_monotonic=time.monotonic())
        mujoco.mj_forward(self.model,self.data)
        self.apple,raw = observed_clouds(current,self.data)
        self.scene.apply(current)
        current['received_monotonic'] = time.monotonic()
        self.view = GraspCandidateView(trace=True)
        self.view.update(self.model,self.data,self.scene)
        self.detector = self.view.detector
        if self.detector is None:
            raise ValueError('candidate detector unavailable for the frozen observation')
        self.boxes = {part.name:part for part in self.view.boxes}
        self.config = self.detector.config
        self.raw = RawCloud(raw,self.scene.candidate_obstacles,(self.scene.sphere_center,self.scene.sphere_radius),
                            self.scene.environment_correction['surface_tolerance_m'],self.config)
        self.probe = ProxyProbe(self.scene,self.view.boxes)
        self.proxy_indices = {}
        self.proxy_gap = {}
        for name,(i,center,half) in self.probe.proxies.items():
            group = self.scene.proxy_source_groups[i]
            self.proxy_indices[name] = (self.raw.rows(group) if group is not None
                                        and all(tuple(point) in self.raw.indices for point in group) else None)
            self.proxy_gap[name] = self.raw.nearest_box(center,np.eye(3),half)

    def context(self):
        snapshot = self.bundle['scene']
        return dict(source_frame_stamp=snapshot['source_stamps'][1],source_frame_id=snapshot['source_frames'][1],
                    tf_valid=True,world_frame='base_link',scene_sha256=self.bundle['scene_sha256'])

    def point_evidence(self, indices):
        return dict(original_point_indices=indices,original_points_world_m=self.raw.coordinates(indices),
                    point_count=len(indices),unknown_apple_nearby_indices=[i for i in indices if self.raw.unknown[i]],
                    **self.context())

    def occupancy(self, pose, part, stage, offsets, step):
        center,rotation = part.world(pose)
        groups = {}
        axes=separating_axes(rotation)
        bound=np.abs(axes@rotation)@part.half_size_m+np.abs(axes).sum(axis=1)*self.config.voxel_m/2
        for voxels,retreat in self.detector.map.intersections(
                center,rotation,part.half_size_m,pose.feed_direction_world,offsets,step):
            current = center - retreat*pose.feed_direction_world
            nominal=np.all(np.abs((voxels-current)@axes.T)<=bound+EPS,axis=1)
            cloud_gap=self.raw.nearest_box(current,rotation,part.half_size_m)
            for voxel,unexpanded_overlap in zip(voxels,nominal):
                key = voxel_key(voxel,self.config.voxel_m)
                entry = groups.get(key)
                if entry is None:
                    ids = self.raw.voxel_rows.get(key,[])
                    frequency = self.bundle.get('temporal_environment_frames',{}).get(','.join(map(str,key)))
                    entry = dict(kind='occupancy',collision_stage=stage,collision_body=part.name,
                                 contact_position=voxel.tolist(),position_kind='voxel center',
                                 voxel_index=list(key),voxel_half_sizes_m=(np.zeros(3)+self.detector.map.half
                                     + np.abs(pose.feed_direction_world)*step/2).tolist(),
                                 penetration_depth=None,proxy_id=None,retreat_m=retreat,samples=[],
                                 representative_to_nearest_member_m=None if not ids else float(
                                     np.linalg.norm(self.raw.points[ids]-voxel,axis=1).min()),
                                 observed_in_sequence_frames=frequency,
                                 sequence_length=self.bundle.get('temporal_sequence_length'),
                                 **self.point_evidence(ids))
                    groups[key] = entry
                ids = entry['original_point_indices']
                distances = point_box_distances(self.raw.points[ids],current,rotation,part.half_size_m)
                near = float(distances.min()) if len(distances) else None
                reason = UNKNOWN if near is None else ('POINT_CLOUD_SUPPORTED' if near <= SUPPORT_M
                                                       else 'OCCUPANCY_DISCRETIZATION_ONLY')
                if not entry['samples']:
                    entry.update(reason=reason, nearest_original_point_distance=near,
                                 support_indices=[i for i,d in zip(ids,distances) if d<=SUPPORT_M])
                sensitivity = {str(int(r*1000)):int(np.sum(distances<=r)) for r in SUPPORT_RADII_M}
                entry['samples'].append(dict(retreat_m=retreat,nearest_original_point_distance=near,
                                             gripper_to_raw_min_m=cloud_gap,
                                             unexpanded_voxel_intersects=bool(unexpanded_overlap),
                                             direct_intersection_count=int(np.sum(distances<=EPS)),
                                             support_counts_by_mm=sensitivity,reason=reason))
        return list(groups.values())

    def apple_events(self, pose, part, stage):
        center,rotation = part.world(pose)
        hit = self.detector._apple_hit(part,center,rotation,pose.feed_direction_world,stage=='APPROACH')
        half=part.half_size_m
        local=(self.detector.apple-center)@rotation
        if stage=='APPROACH':
            rows,retreats=swept_apple_intersections(
                local,pose.feed_direction_world@rotation,half,self.config.approach_m)
            allowed=np.empty(0,int)
        else:
            touching=np.flatnonzero(np.all(np.abs(local)<=half+EPS,axis=1))
            inner=inner_face_mask(part,local[touching])
            allowed,rows=touching[inner],touching[~inner]
            retreats=np.zeros(len(rows))
        def records(indices,offsets):
            return [dict(source='target_depth_cloud' if i<len(self.apple) else 'reassigned_environment',
                         original_point_indices=[int(i)] if i<len(self.apple) else
                             self.raw.indices[tuple(self.detector.apple[i])],
                         position_world_m=self.detector.apple[i].tolist(),retreat_m=float(offset))
                    for i,offset in zip(indices,offsets)]
        if hit is not None:
            yield dict(kind='apple',reason='APPLE_UNEXPECTED_COLLISION',blocking=True,
                       collision_stage=stage,collision_body=part.name,contact_position=hit.position_world_m,
                       retreat_m=hit.retreat_m,detail=hit.reason,observed_hits=records(rows,retreats),
                       **self.context())
        if stage!='ENDPOINT':
            return
        sphere=(self.detector.center-center)@rotation
        closest=np.clip(sphere,-half,half)
        distance=np.linalg.norm(sphere-closest)
        tangent=(self.detector.radius-EPS<=distance<=self.detector.radius+EPS
                 and inner_face_mask(part,closest[None,:])[0])
        if len(allowed) or tangent:
            accepted=records(allowed,np.zeros(len(allowed)))
            if tangent:
                accepted.append(dict(source='inferred_sphere',original_point_indices=[],
                                     position_world_m=(center+rotation@closest).tolist(),retreat_m=0.))
            yield dict(kind='apple',reason='APPLE_ALLOWED_CONTACT',blocking=False,
                       collision_stage=stage,collision_body=part.name,contact_position=accepted[0]['position_world_m'],
                       observed_hits=accepted,retreat_m=0.,**self.context())

    def native(self, pose, stage, offsets):
        groups = {}
        proxy_centers=np.stack([x[1] for x in self.probe.proxies.values()])
        proxy_halves=np.stack([x[2] for x in self.probe.proxies.values()])
        for retreat in offsets:
            distances = {}
            for hit in self.probe.contacts(pose,retreat):
                name,part_name = hit.geom1,hit.geom2
                if name not in self.probe.proxies:
                    name,part_name = part_name,name
                if name not in self.probe.proxies or part_name not in self.boxes:
                    continue
                key = (part_name,name)
                index,center,half = self.probe.proxies[name]
                part = self.boxes[part_name]
                grasp_center,rotation = part.world(pose)
                grasp_center -= retreat*pose.feed_direction_world
                ids = self.proxy_indices[name]
                pos = np.asarray(hit.position)
                if key not in distances:
                    all_gap = self.raw.nearest_box(grasp_center,rotation,part.half_size_m)
                    geom_gap = self.probe.geom_distance(part_name,name)
                    support_distances = point_box_distances(self.raw.points[ids or []],grasp_center,
                                                           rotation,part.half_size_m)
                    distances[key] = (all_gap,geom_gap,support_distances)
                all_gap,geom_gap,support_distances = distances[key]
                to_contact = np.linalg.norm(self.raw.points[ids or []]-pos,axis=1)
                support_max = np.maximum(support_distances,to_contact)
                support = [i for i,d in zip(ids or [],support_max) if d<=SUPPORT_M]
                reason = UNKNOWN if not ids else ('MUJOCO_PROXY_SUPPORTED' if support else 'MUJOCO_PROXY_ONLY')
                # A contact position can fall inside several overlapping boxes.
                sharing=np.flatnonzero(np.all(np.abs(proxy_centers-pos)<=proxy_halves+EPS,axis=1))
                contact = dict(reason=reason,retreat_m=float(retreat),contact_position=pos.tolist(),
                               penetration_depth=max(0.,-hit.distance),native_contact_distance_m=hit.distance,
                               gripper_to_proxy_signed_distance_m=geom_gap,gripper_to_raw_min_m=all_gap,
                               raw_to_proxy_min_m=self.proxy_gap[name],
                               contact_to_raw_nearest_m=self.raw.nearest_point(pos),
                               proxy_member_to_gripper_min_m=float(support_distances.min()) if ids else None,
                               proxy_member_to_contact_min_m=float(to_contact.min()) if ids else None,
                               direct_intersection_count=int(np.sum(support_distances<=EPS)),
                               distance_to_nearest_proxy_face_m=float(np.min(np.abs(half-np.abs(pos-center)))),
                               other_proxies_containing_contact=sharing[sharing!=index].tolist(),
                               support_indices=support,forbidden=hit.forbidden,
                               support_counts_by_mm={str(int(r*1000)):int(np.sum(support_max<=r)) for r in SUPPORT_RADII_M})
                entry = groups.get(key)
                if entry is None:
                    entry = dict(kind='proxy',collision_stage=stage,collision_body=part_name,
                                 proxy_id=index,proxy_name=name,proxy_center_world_m=center.tolist(),
                                 proxy_half_sizes_m=half.tolist(),proxy_bounds_world_m=[(center-half).tolist(),(center+half).tolist()],
                                 proxy_source='inferred support ring' if self.scene.support_box is not None
                                    and index==len(self.scene.completion_boxes)-1 else 'box construction group',
                                 **self.point_evidence(ids or []),samples=[])
                    groups[key] = entry
                entry['samples'].append(contact)
        for event in groups.values():
            contacts=event['samples']
            first=next((point for point in contacts if point['forbidden']),contacts[0])
            event.update(reason=first['reason'],retreat_m=first['retreat_m'],contact_position=first['contact_position'],
                         position_kind='MuJoCo contact',penetration_depth=first['penetration_depth'],
                         nearest_original_point_distance=first['gripper_to_raw_min_m'],
                         blocking=any(point['forbidden'] for point in contacts))
        return list(groups.values())

    def candidate(self, index):
        pose = self.view.generation.candidates[index]
        verdict = self.view.verdicts[index]
        result = dict(candidate_id=pose.id,status='VALID' if verdict.status=='VALID' else
                      'UNKNOWN' if verdict.status=='UNKNOWN' else 'REJECTED',
                      production_status=verdict.status,production_first_hit=None if verdict.hit is None else asdict(verdict.hit),
                      production_stages=dict(ENDPOINT={'environment':verdict.final_environment,'apple':verdict.final_apple},
                                             APPROACH={'environment':verdict.approach_environment,'apple':verdict.approach_apple}),
                      other_checks=dict(SELF_COLLISION='NOT_RUN',IK_FAILURE='NOT_RUN',PATH_PLANNING='NOT_RUN'),
                      **self.context())
        if verdict.status=='UNKNOWN':
            return dict(result,primary_reason=UNKNOWN,all_reasons=[UNKNOWN],events=[],diagnostic_stages={})
        events=[]
        stages={}
        for stage,offsets,step in (('ENDPOINT',np.zeros(1),0.),
                                    ('APPROACH',self.detector.offsets,self.detector.step)):
            occupancy=[]; apple=[]
            for part in self.boxes.values():
                occupancy.extend(self.occupancy(pose,part,stage,offsets,step))
                apple.extend(self.apple_events(pose,part,stage))
            for event in occupancy:
                event['blocking']=True
            # Also inspect the approach start. Native contacts are sampled reports.
            probe_offsets=offsets if stage=='ENDPOINT' else np.r_[self.config.approach_m,offsets]
            native=self.native(pose,stage,probe_offsets)
            events.extend(occupancy+apple+native)
            stages[stage]=dict(occupancy_hit=bool(occupancy),proxy_hit=any(e['blocking'] for e in native),
                               apple_hit=any(e['blocking'] for e in apple))
        for i,event in enumerate(events):
            event['event_id']=i
        reasons=set()
        first_by_part={}
        first_blocking_by_part={}
        for event in events:
            key=f"{event['collision_stage']}/{event['collision_body']}/{event['kind']}"
            for mapping in ((first_by_part,first_blocking_by_part) if event['blocking'] else (first_by_part,)):
                previous=mapping.get(key)
                if previous is None or event['retreat_m'] > events[previous]['retreat_m']:
                    mapping[key]=event['event_id']
            if event['blocking']:
                reasons.add(event['collision_stage']+'_COLLISION')
            if event['kind']=='occupancy':
                reasons.update(s['reason'] for s in event['samples'])
            elif event['kind']=='proxy':
                reasons.update(s['reason'] for s in event['samples'] if s['forbidden'])
            else:
                reasons.add(event['reason'])
        overlap = correlate(events)
        if overlap is not None:
            reasons.add('OCCUPANCY_AND_PROXY_BOTH')
        first_id = None
        if verdict.hit is not None:
            hit=verdict.hit
            stage='ENDPOINT' if 'FAIL' in (verdict.final_environment,verdict.final_apple) else 'APPROACH'
            kind='occupancy' if hit.reason.startswith('occupied') else 'apple'
            first_id=next((e['event_id'] for e in events if e['kind']==kind and e['collision_stage']==stage
                           and e['collision_body']==hit.geom and e['blocking']
                           and np.allclose(e['contact_position'],hit.position_world_m,atol=1e-12,rtol=0)),None)
        if verdict.status!='VALID' and first_id is None:
            reasons.add(UNKNOWN)
        first_native=next((e['event_id'] for e in events if e['kind']=='proxy' and e['blocking']),None)
        return dict(result,primary_reason=None if verdict.status=='VALID' else
                    UNKNOWN if first_id is None else events[first_id]['reason'],
                    first_event_id=first_id,first_proxy_blocking_event_id=first_native,
                    first_event_by_part_stage_chain=first_by_part,all_reasons=sorted(reasons),
                    first_blocking_by_part_stage_chain=first_blocking_by_part,
                    diagnostic_stages=stages,association=overlap,events=events)


def correlate(events):
    occupied=defaultdict(list)
    proxies=[]
    population=0
    for event in events:
        if event['kind']=='occupancy':
            occupied[event['collision_stage'],event['collision_body']].append(event)
            population+=1
        elif event['kind']=='proxy' and event['blocking']:
            proxies.append(event)
    if not proxies or not population:
        return None
    matches=[]
    for proxy in proxies:
        neighbours=occupied[proxy['collision_stage'],proxy['collision_body']]
        centers=np.asarray([e['contact_position'] for e in neighbours])
        for native in proxy['samples']:
            if not native['forbidden'] or not len(neighbours):
                continue
            distances=np.linalg.norm(centers-np.asarray(native['contact_position']),axis=1)
            for i in np.flatnonzero(distances<=SUPPORT_M):
                voxel=neighbours[int(i)]
                if not any(abs(native['retreat_m']-sample['retreat_m'])<=.00125+EPS for sample in voxel['samples']):
                    continue
                shared=sorted(set(voxel['original_point_indices'])&set(native['support_indices']))
                matches.append(dict(proxy_event_id=proxy['event_id'],occupancy_event_id=voxel['event_id'],
                                    native_retreat_m=native['retreat_m'],position_distance_m=float(distances[i]),
                                    shared_support_indices=shared))
    return dict(coincident=bool(matches),same_observed_points=any(x['shared_support_indices'] for x in matches),
                interpretation='COINCIDENT_WITH_SHARED_POINTS' if any(x['shared_support_indices'] for x in matches) else
                               'COINCIDENT_NO_SHARED_POINT_CONFIRMED' if matches else 'SEPARATE_REPORTED_LOCATIONS',
                coincident_contact_matches=matches)


def count_reasons(records):
    counts=Counter(reason for result in records for reason in result['all_reasons'])
    seen=Counter(result['primary_reason'] for result in records if result['primary_reason'])
    all_labels=('POINT_CLOUD_SUPPORTED','OCCUPANCY_DISCRETIZATION_ONLY','MUJOCO_PROXY_SUPPORTED',
                'MUJOCO_PROXY_ONLY','OCCUPANCY_AND_PROXY_BOTH',UNKNOWN,'SELF_COLLISION',
                'APPLE_UNEXPECTED_COLLISION','APPLE_ALLOWED_CONTACT','IK_FAILURE',
                'APPROACH_COLLISION','ENDPOINT_COLLISION')
    chains=Counter()
    alignment=Counter()
    direct=set()
    stable=set()
    stable_direct=set()
    for result in records:
        occ=any(x['occupancy_hit'] for x in result['diagnostic_stages'].values())
        native=any(x['proxy_hit'] for x in result['diagnostic_stages'].values())
        chains['both' if occ and native else 'occupancy_only' if occ else 'proxy_only' if native else 'neither']+=1
        if result['association']:
            alignment[result['association']['interpretation']]+=1
        for event in result['events']:
            kind=event['kind']
            if kind not in ('proxy','occupancy'):
                continue
            if any(s['direct_intersection_count'] and (kind=='occupancy' or s['forbidden']) for s in event['samples']):
                direct.add(result['candidate_id'])
            frequency=event.get('observed_in_sequence_frames')
            total=event.get('sequence_length')
            if (frequency is not None and total and frequency>=.8*total
                    and any(s['reason']=='POINT_CLOUD_SUPPORTED' for s in event['samples'])):
                stable.add(result['candidate_id'])
                if any(s['direct_intersection_count'] for s in event['samples']):
                    stable_direct.add(result['candidate_id'])
    total=len(records)
    return dict(candidates=total,production_counts=dict(Counter(x['status'] for x in records)),
                primary_reason_counts={name:seen[name] for name in all_labels},
                all_reason_counts={name:counts[name] for name in all_labels},
                all_reason_fraction={name:counts[name]/total for name in all_labels},
                chains={label:chains[label] for label in ('occupancy_only','proxy_only','both','neither')},
                association_counts=dict(alignment),direct_measured_point_candidate_ids=sorted(direct),
                stable_voxel_geometric_support_candidate_ids=sorted(stable),
                stable_voxel_direct_intersection_candidate_ids=sorted(stable_direct),
                categories_overlap=True,unknown_kinematics_candidates=total)


def distance_summary(records):
    samples=[s for x in records for e in x['events'] if e['kind']=='proxy' for s in e['samples']]
    blocking=[s for s in samples if s['forbidden']]
    tags=('gripper_to_raw_min_m','gripper_to_proxy_signed_distance_m','raw_to_proxy_min_m',
          'contact_to_raw_nearest_m','proxy_member_to_gripper_min_m','penetration_depth')
    result={}
    for tag in tags:
        data=np.asarray([sample[tag] for sample in blocking if sample[tag] is not None])
        result[tag]=dict(count=len(data),min=float(data.min()),median=float(np.median(data)),
                         p95=float(np.percentile(data,95)),max=float(data.max())) if len(data) else {'count':0}
    return dict(support_radius_m=SUPPORT_M,sensitivity_counts_by_mm={
        str(int(r*1000)):sum(s['support_counts_by_mm'][str(int(r*1000))]>0 for s in blocking) for r in SUPPORT_RADII_M},
        all_native_contact_points=len(samples),blocking_native_contact_points=len(blocking),
        blocking_proxy_samples_without_direct_observation=sum(s['direct_intersection_count']==0 for s in blocking),
        metrics_over_blocking_contacts=result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    inputs=parser.add_mutually_exclusive_group()
    inputs.add_argument('--archive',type=Path)
    inputs.add_argument('--replay',type=Path,help='Existing frozen_capture.json bundle')
    inputs.add_argument('--scene',type=Path,help='Existing stamped scene and --joints pair')
    parser.add_argument('--joints',type=Path)
    parser.add_argument('--frame',type=int,default=99)
    parser.add_argument('--candidate',type=int,help='Limit replay to one candidate; otherwise all candidates')
    parser.add_argument('--viewer',action='store_true',help='Inspect archived scene with read-only overlay')
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    if args.scene and not args.joints:
        parser.error('--scene requires the matching --joints sample')
    if args.output==OUTPUT and args.candidate is not None and not args.viewer:
        args.output=OUTPUT/f'replay_candidate_{args.candidate}'
    try:
        bundle=(json.loads(args.replay.read_text()) if args.replay else
                external_bundle(args.scene,args.joints) if args.scene else
                archive_bundle(args.archive or ARCHIVE,args.frame))
        state=Provenance(bundle)
        count=len(state.view.verdicts)
        if args.candidate is not None and not 0<=args.candidate<count:
            raise ValueError('unknown candidate ID')
    except (OSError,ValueError,KeyError,IndexError,TypeError,RuntimeError,tarfile.TarError) as exc:
        args.output.mkdir(parents=True,exist_ok=True)
        failure=dict(status='UNREPRODUCIBLE',reason=UNKNOWN,detail=str(exc),live_fallback=False)
        filename=('collision_viewer_status.json' if args.viewer else
                  'collision_replay_results.json' if not (args.output/'collision_replay_results.json').exists() else
                  'collision_replay_failure.json')
        write_json(args.output/filename,failure)
        parser.exit(1,f'{UNKNOWN}: {exc}\n')
    if args.viewer:
        from collision_provenance_view import show
        from viewer_display import ViewerStartupError
        try:
            show(state,args.candidate or 0)
        except (OSError,ViewerStartupError) as exc:
            parser.exit(1,f'VIEWER_UNAVAILABLE: {exc}\n')
        return
    args.output.mkdir(parents=True,exist_ok=True)
    bundle['finger_start_m']=state.hand_qpos
    write_json(args.output/'frozen_capture.json',bundle)
    indices=list(range(count)) if args.candidate is None else [args.candidate]
    started=time.perf_counter()
    records=[state.candidate(index) for index in indices]
    elapsed=time.perf_counter()-started
    context=dict(state.context(), start_joint_deg=np.degrees(bundle['joints']['positions_rad']).tolist(),
                 finger_start_m=state.hand_qpos, model_sha256=bundle['model_sha256'],
                 archive_frame_index=bundle.get('frame_index'),config=bundle['configuration'])
    write_json(args.output/'candidate_collision_trace.json',dict(context=context,candidates=records))
    write_json(args.output/'collision_reason_summary.json',dict(context=context,**count_reasons(records)))
    write_json(args.output/'proxy_point_distance_metrics.json',dict(context=context,**distance_summary(records)))
    second=Provenance(json.loads((args.output/'frozen_capture.json').read_text()))
    repeats=[]
    for index,row in zip(indices,records):
        a,b=digest(row),digest(second.candidate(index))
        repeats.append(dict(candidate_id=index,first_hash=a,second_hash=b,identical=a==b))
    success=all(r['identical'] for r in repeats)
    write_json(args.output/'collision_replay_results.json',
               dict(context=context,status='REPRODUCED' if success else 'DIFFERENT',
                    live_fallback=False,repeat_count=len(repeats),per_candidate=repeats))
    print(f'Analyzed {len(records)} candidates in {elapsed:.2f}s; repeat identical={success}',flush=True)
    if not success:
        raise SystemExit(1)


if __name__=='__main__':
    main()
