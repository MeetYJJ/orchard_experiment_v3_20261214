"""MuJoCo native mocap voxel collisions and observed-cloud rendering."""
import json
import logging
import time
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import scene_timing
from cloud_quality import filter_cloud,local_obstacle_cloud
from geometry_completion import uniform_sample, sphere_from_cloud, complete_boxes
from scene_freshness import scene_age,SceneError
from scene_versions import SCENE
from cloud_transport import unpack_points
from observed_ground import estimate_ground
from cloud_visibility import visible_outside_sphere
from apple_reconstruction import sphere_points,reconcile_obstacles,supported_raw_points,clear_apple_region
from simulation_model import configure_finger_dynamics

CHANNEL=SCENE
LOGGER = logging.getLogger(__name__)
CAPACITY=6000
VOXEL=.01
MAX_AGE=2.0
ENVIRONMENT_DISPLAY_MAX_AGE=5.0
APPLE_DISPLAY_MAX_AGE=5.0
ENVIRONMENT_DRAW_LIMIT=600
ENVIRONMENT_DRAW_RADIUS_M=.15
ENVIRONMENT_DRAW_VOXEL_M=.012
APPLE_DRAW_LIMIT=128
APPLE_DRAW_VOXEL_M=.003
COLLISION_LEAVES=(.01,.0125,.016,.02,.025,.032,.04,.05)


def collision_voxels(points, capacity=CAPACITY):
    for leaf in COLLISION_LEAVES:
        keys=np.unique(np.floor(points/leaf).astype(np.int64),axis=0)
        if len(keys)<=capacity:return keys,leaf
    raise ValueError('Collision voxel capacity exceeded even at 50 mm; observations remain visible, collision scene unavailable')


def observed_support_box(points, center, radius, source_groups=None):
    """Complete a small occluded tabletop patch only with local, surrounding evidence."""
    delta = points - center
    radial = np.linalg.norm(delta[:, :2], axis=1)
    bottom = center[2] - radius
    ring = points[(radial >= radius * .65) & (radial <= radius * 1.9)
                  & (np.abs(points[:, 2] - bottom) <= .003)]
    if len(ring) < 24:
        return None
    angles = np.sort(np.arctan2(ring[:, 1] - center[1], ring[:, 0] - center[0]))
    if np.max(np.diff(angles, append=angles[0] + 2*np.pi)) >= np.pi:
        return None
    top = min(bottom, float(np.median(ring[:, 2])))
    half = min(radius * .4, .012)
    if source_groups is not None:
        source_groups.append(ring)
    return ([center[0], center[1], top - .002], [half, half, .002])


def load_model(path, *, fixed_apple=False, grasp_playback=False, reference_model=None):
    path=Path(path).resolve()
    with scene_timing.span('mjcf_xml_parse'):
        root=ET.parse(path).getroot()
    compiler=root.find('compiler');compiler.set('meshdir',str(path.parent/compiler.get('meshdir','.')))
    world=root.find('worldbody')
    if fixed_apple or grasp_playback:
        apple = world.find("body[@name='apple']")
        equality = root.find('equality')
        if equality is None:
            equality = ET.SubElement(root, 'equality')
        if grasp_playback:
            ET.SubElement(world, 'body', name='playback_apple_anchor', mocap='true', pos=apple.get('pos'))
            ET.SubElement(equality, 'weld', name='playback_apple_anchor', body1='playback_apple_anchor',
                          body2='apple', relpose='0 0 0 1 0 0 0', solref='.004 1')
            configure_finger_dynamics(root)
        else:
            apple.remove(apple.find("joint[@name='apple_free']"))
            apple.set('mocap', 'true')
        for finger in ('finger_left_joint', 'finger_right_joint'):
            ET.SubElement(equality, 'joint', name=f'playback_hold_{finger}', joint1=finger, active='false',
                          solref='.004 1', solimp='.99 .99 .001 .5 2')
    size=root.find('size')
    if size is None:size=ET.SubElement(root,'size')
    size.set('memory','256M')
    for index in range(CAPACITY):
        body=ET.SubElement(world,'body',name='scene_voxel_'+str(index),mocap='true',
                           pos='{} {} -10'.format(10+(index%100)*.03,10+(index//100)*.03))
        ET.SubElement(body,'geom',name='scene_voxel_geom_'+str(index),type='box',size='.005 .005 .005',
                      group='4',contype='1',conaffinity='1',rgba='.1 .4 .9 .3')
    # Remote inactive voxel positions must not determine camera framing or
    # global debug-glyph sizes. These statistics only configure visualization.
    if reference_model is None:
        with scene_timing.span('mjmodel_reference_compile'):
            reference_model=mujoco.MjModel.from_xml_path(str(path))
    statistic=root.find('statistic')
    if statistic is None:statistic=ET.SubElement(root,'statistic')
    statistic.set('extent',str(float(reference_model.stat.extent)))
    statistic.set('meansize',str(float(reference_model.stat.meansize)))
    statistic.set('center',' '.join(str(float(v)) for v in reference_model.stat.center))
    with scene_timing.span('mjmodel_proxy_compile', proxy_capacity=CAPACITY):
        model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    for index in range(CAPACITY):
        geom=model.geom('scene_voxel_geom_'+str(index)).id
        model.geom_contype[geom]=0;model.geom_conaffinity[geom]=0
    # Live camera data replaces demonstration objects in this in-memory model.
    for name in ['obstacle_left','obstacle_back','obstacle_left_collision','obstacle_back_collision']:
        geom=model.geom(name);model.geom_contype[geom.id]=0;model.geom_conaffinity[geom.id]=0;model.geom_rgba[geom.id,3]=0
    model.geom_rgba[model.geom('apple_geom').id,3]=0
    return model


class LiveCloudScene:
    def __init__(self, model, data, *, trace_sources=False):
        self.model=model;self.data=data;self.snapshot=None
        self.latest_raw = None
        self.verified_display_source = None
        self.verified_display = None
        self.target=np.empty((0,3));self.obstacles=np.empty((0,3));self.seen=0;self.last_poll=0
        self.mocaps=[int(model.body('scene_voxel_'+str(i)).mocapid[0]) for i in range(CAPACITY)]
        self.voxel_geoms=[model.geom('scene_voxel_geom_'+str(i)).id for i in range(CAPACITY)]
        self.voxel_bodies=np.asarray([int(model.geom_bodyid[g]) for g in self.voxel_geoms])
        self.parking=np.asarray([[10+(i%100)*.03,10+(i//100)*.03,-10] for i in range(CAPACITY)])
        self.error='Waiting for camera clouds'
        self.physics_active=False
        self.physics_enabled=False
        self.apple_mocap = int(model.body('apple').mocapid[0])
        self.apple_anchor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, 'playback_apple_anchor')
        self.last_quality_log=0
        self.show_environment=True
        self.show_ambiguous=False
        self.environment_display=np.empty((0,3));self.ambiguous_environment=np.empty((0,3))
        self.occlude_environment=True
        self.occlusion_scene=mujoco.MjvScene(model,maxgeom=1)
        self.observed_center=None;self.observed_radius=None
        self.display_snapshot = None
        self.apple_display_snapshot = None
        self.display_center = None
        self.display_target = np.empty((0, 3))
        self.display_environment = np.empty((0, 3))
        self._display_preview = None
        self.display_radius = None
        self.show_apple_fit = False
        self.last_draw_log = 0.
        self.target_display_limit=APPLE_DRAW_LIMIT
        self.completed_point_count=80
        self.completed_target=np.empty((0,3))
        self.reassigned_apple_points=np.empty((0,3))
        self.candidate_obstacles=np.empty((0,3))
        self.trace_sources=trace_sources
        self.proxy_source_groups=None
        self.environment_correction={}
        self.refine_obstacles=True
        self.apple_clearance_m=.001
        self.local_obstacle_range_m=.10
        self.completion_boxes=[]
        self.completion_metrics={}
        self.sphere_center=None
        self.sphere_radius=None
        self.physical_target_origin=None
        self.collision_leaf=VOXEL
        self.last_capacity_log=0
        self.last_timings={}
        self.ground_plane=None
        self.voxel_bvh=[int(model.body_bvhadr[model.geom_bodyid[g]]) for g in self.voxel_geoms]

    def apply(self, snapshot, require_fresh=True):
        try:
            self._apply(snapshot, require_fresh)
        finally:
            preview = self._display_preview
            self._display_preview = None
            if preview is not None:
                obstacles, center = preview
                delta = obstacles - center
                nearby = obstacles[np.einsum('ij,ij->i', delta, delta) <= ENVIRONMENT_DRAW_RADIUS_M**2]
                self.display_environment = self._sample_points(
                    filter_cloud(nearby, .008, 3, min_z=-2), ENVIRONMENT_DRAW_VOXEL_M, ENVIRONMENT_DRAW_LIMIT)

    def _apply(self, snapshot, require_fresh):
        processing_started=time.perf_counter()
        timing = {} if scene_timing.enabled() else None
        if timing is not None:
            prepare_start_ns=time.perf_counter_ns()
            tags=scene_timing.snapshot_tags(snapshot)
        if snapshot.get('frame')!='base_link':raise ValueError('Cloud frame must be base_link')
        if require_fresh and not 0<=scene_age(snapshot)<=MAX_AGE:raise ValueError('Camera clouds expired')
        target=unpack_points(snapshot['target'])
        obstacles=unpack_points(snapshot['obstacles'])
        raw_environment_count=len(obstacles)
        self.error = 'Collision scene update incomplete'
        center = radius = None
        try:
            if len(target)<8:
                self.error = '当前帧苹果有效点不足'
                raise SceneError('TARGET_MISSING', self.error)
            if not np.all(np.isfinite(target)) or not np.all(np.isfinite(obstacles)):
                raise ValueError('Invalid target or obstacle cloud')
            filtered_apple = snapshot.get('stabilized_apple')
            if filtered_apple is None:
                center, radius = sphere_from_cloud(target, snapshot.get('cloud_source') == 'observed',
                                                   snapshot.get('sensor_origin_base'))
            else:
                center = np.asarray(filtered_apple['center_m'], dtype=float)
                radius = float(filtered_apple['radius_m'])
                if center.shape != (3,) or not np.isfinite(center).all() or not .01 <= radius <= .08:
                    raise ValueError('Invalid versioned apple fit')
        finally:
            if require_fresh:
                self.display_snapshot = snapshot
                view_center = center if center is not None else self.display_center
                if view_center is not None:
                    # Evaluate the raw display fallback only when the accepted
                    # observation does not supply supported representatives.
                    self._display_preview = obstacles, view_center
        original_target=target.copy()
        raw_environment=obstacles.copy()
        converted=time.perf_counter()
        if snapshot.get('cloud_source')=='observed':
            plane=snapshot.get('ground_plane')
            if plane is None and self.ground_plane is None:
                plane=estimate_ground(obstacles,float(np.median(target[:,2])))
            if plane is not None:
                normal=np.asarray(plane['normal'],float);position=np.asarray(plane['position'],float)
                if (plane.get('frame')!='base_link' or normal.shape!=(3,) or position.shape!=(3,)
                    or not np.isfinite(np.r_[normal,position]).all() or abs(np.linalg.norm(normal)-1)>.001
                    or normal[2]<np.cos(np.radians(10))):
                    raise SceneError('GROUND_INVALID','观测地面坐标系/法向无效')
                w=np.sqrt((1+normal[2])/2)
                quaternion=np.array([w,-normal[1]/(2*w),normal[0]/(2*w),0.])
                changed=(self.ground_plane is None or self.ground_plane['position']!=plane['position']
                         or self.ground_plane['normal']!=plane['normal'])
                for name in ('ground','ground_collision'):
                    geom=self.model.geom(name).id
                    self.model.geom_pos[geom]=position
                    self.model.geom_quat[geom]=quaternion
                if changed:
                    # World-fixed geoms are cached by MuJoCo; mj_forward alone
                    # leaves an old z=0 plane in newly-created probes as well.
                    stats=(self.model.stat.extent,self.model.stat.meansize,self.model.stat.center.copy())
                    scratch=mujoco.MjData(self.model);mujoco.mj_setConst(self.model,scratch)
                    self.model.stat.extent=stats[0];self.model.stat.meansize=stats[1];self.model.stat.center[:]=stats[2]
                    for name in ('ground','ground_collision'):
                        geom=self.model.geom(name).id
                        self.data.geom_xpos[geom]=scratch.geom_xpos[geom]
                        self.data.geom_xmat[geom]=scratch.geom_xmat[geom]
                if self.ground_plane is None:
                    LOGGER.info('Observed ground installed: %s', plane)
                self.ground_plane=plane
            # Real floor observations may be below the robot mounting origin.
            # Preserve them; negative base_link Z is not invalid depth.
            target=filter_cloud(target,.003,2,min_z=-2)
            if len(target)<8:raise ValueError('Filtered observed target has too few points')
        filtered=time.perf_counter()
        # Observation rendering is independent of collision-scene readiness.
        self.error='Collision scene update incomplete'
        observation_center=center.copy();observation_radius=radius
        collision_points=obstacles
        supported_environment = obstacles
        candidate_obstacles = raw_environment
        if snapshot.get('cloud_source')=='observed':
            with scene_timing.span('obstacle_apple_separation', **(tags if timing is not None else {})):
                corrected,reassigned,statistics=reconcile_obstacles(
                    target,raw_environment,center,radius,snapshot.get('sensor_origin_base'))
            # Keep unclassified samples for grasp checks, including samples
            # inside the inferred sphere without evidence of apple ownership.
            candidate_obstacles = corrected
            if self.apple_clearance_m>0:
                corrected,cleared=clear_apple_region(corrected,center,radius,self.apple_clearance_m)
                statistics.update(apple_region_cleared_points=cleared,
                                  apple_clearance_m=self.apple_clearance_m,
                                  corrected_environment_points=len(corrected))
            if self.local_obstacle_range_m is not None:
                filter_started = time.perf_counter_ns()
                corrected,obstacles,filter_statistics=local_obstacle_cloud(
                    corrected,center,radius,self.local_obstacle_range_m,timing=timing,diagnostics=statistics)
                statistics.update(filter_statistics)
                if timing is not None:
                    scene_timing.emit('T5_local_obstacle_filter',filter_started,**tags,
                                      backend=statistics['spatial_filter_backend'],
                                      kernel_ms=statistics.get('pcl_kernel_ms'),**filter_statistics)
                    if 'crop_start_ns' in timing and 'voxel_start_ns' in timing:
                        scene_timing.emit('obstacle_roi_crop', timing['crop_start_ns'],
                                          end_ns=timing['voxel_start_ns'], **tags)
            else:
                obstacles=filter_cloud(corrected,.008,3,min_z=-2)
            retained=supported_raw_points(corrected,obstacles)
            supported_environment = retained
            statistics['unsupported_points_removed'] = len(corrected) - len(retained)
            if require_fresh:
                nearby = obstacles[np.linalg.norm(obstacles-center, axis=1) <= ENVIRONMENT_DRAW_RADIUS_M]
                self.display_environment = self._sample_points(
                    nearby, ENVIRONMENT_DRAW_VOXEL_M, ENVIRONMENT_DRAW_LIMIT)
                self._display_preview = None
            # Near the apple, build bounds from all supported measured points;
            # a single 8 mm representative must not erase local surface detail.
            detailed_radius=(radius+self.local_obstacle_range_m
                             if self.local_obstacle_range_m is not None else .20)
            near=np.linalg.norm(retained-center,axis=1)<=detailed_radius
            far=np.linalg.norm(obstacles-center,axis=1)>detailed_radius
            collision_points=np.vstack((retained[near],obstacles[far])) if self.refine_obstacles else obstacles
            self.reassigned_apple_points=reassigned;self.environment_correction=statistics
        filtered=time.perf_counter()
        if timing is not None:
            build_start_ns=time.perf_counter_ns()
            scene_timing.emit('T5_cloud_filter',prepare_start_ns,end_ns=build_start_ns,**tags,
                              input_points=raw_environment_count,output_points=len(collision_points),
                              representative_points=len(obstacles),subphases=timing)
        keys,leaf=collision_voxels(collision_points)
        self.collision_leaf=leaf
        if leaf>VOXEL and time.monotonic()-self.last_capacity_log>3:
            LOGGER.info('Collision voxel resolution adapted: %.1f mm, %s cells', leaf * 1000, len(keys))
            self.last_capacity_log=time.monotonic()
        if (snapshot.get('cloud_source')=='observed' and self.ground_plane is None
            and center[2]-radius<-.002):
            raise SceneError('GROUND_UNCERTAIN','苹果下缘 z={:.3f} m 低于演示地板 z=0，未观测到可靠低位平面；需确认真实地板相对 base_link 的高度'.format(center[2]-radius))
        fit_residual=float(np.median(np.abs(np.linalg.norm(original_target-observation_center,axis=1)-observation_radius)))
        budget=.002
        if snapshot.get('cloud_source')=='observed':budget=max(.002,min(.005,3*fit_residual))
        clearance=self.apple_clearance_m if snapshot.get('cloud_source')=='observed' else 0.
        if clearance>0:
            collision_points,_=clear_apple_region(collision_points,center,radius,clearance)
        source_groups=[] if self.trace_sources else None
        boxes,excluded_radius,metrics=complete_boxes(collision_points,center,radius+clearance,leaf,CAPACITY,
                                           max_adjustment=0. if self.physics_active or clearance>0 else budget,
                                           refine_local=snapshot.get('cloud_source')=='observed' and self.refine_obstacles,
                                           local_padding=max(.0015,min(.003,3*fit_residual)),
                                           source_groups=source_groups)
        # Proxy padding must not grow back into the cleared shell.
        radius=excluded_radius-clearance
        metrics.update(apple_clearance_m=clearance,excluded_radius_m=excluded_radius)
        metrics.update(fit_median_residual_m=fit_residual,radius_adjustment_budget_m=budget)
        if (not self.physics_active and snapshot.get('cloud_source')=='observed'
            and np.median(np.abs(np.linalg.norm(original_target-center,axis=1)-radius))>.005):
            raise SceneError('GEOMETRY_CONFLICT','约束球体后的观测残差超过 5 mm，未接受几何补全')
        if snapshot.get('cloud_source') == 'observed':
            if not self.physics_active:
                self.support_box = observed_support_box(supported_environment, center, radius, source_groups)
            support = getattr(self, 'support_box', None)
            if support is not None:
                if len(boxes) >= CAPACITY:
                    raise ValueError('Local support exceeds collision proxy capacity')
                boxes = list(boxes) + [support]
                if source_groups is not None and self.physics_active:
                    source_groups.append(None)
        self.completion_boxes=boxes;self.completion_metrics=metrics
        self.proxy_source_groups=source_groups
        self.sphere_center=center.copy();self.sphere_radius=radius
        self.candidate_obstacles=candidate_obstacles
        self.completed_target=sphere_points(center,radius,self.completed_point_count)
        completed=time.perf_counter()
        # Use the existing pool for completed boxes, with exact local bounds.
        self.data.mocap_pos[self.mocaps]=self.parking
        self.model.geom_contype[self.voxel_geoms]=0
        self.model.geom_conaffinity[self.voxel_geoms]=0
        # mj_setConst (e.g. after ground/inertia updates) rebuilds per-body
        # aggregate masks. Geom masks alone cannot re-enable broad-phase pairs.
        self.model.body_contype[self.voxel_bodies]=0
        self.model.body_conaffinity[self.voxel_bodies]=0
        if boxes:
            positions=np.asarray([position for position,half in boxes])
            halves=np.asarray([half for position,half in boxes])
            indices=self.voxel_geoms[:len(boxes)]
            self.model.geom_size[indices,:]=halves
            self.model.geom_rbound[indices]=np.linalg.norm(halves,axis=1)
            self.model.geom_aabb[indices,3:]=halves
            self.model.bvh_aabb[self.voxel_bvh[:len(boxes)],3:]=halves
            self.model.geom_contype[indices]=1;self.model.geom_conaffinity[indices]=1
            self.model.body_contype[self.voxel_bodies[:len(boxes)]]=1
            self.model.body_conaffinity[self.voxel_bodies[:len(boxes)]]=1
            self.data.mocap_pos[self.mocaps[:len(boxes)]]=positions
        if not self.physics_active:
            if self.apple_mocap >= 0:
                self.data.mocap_pos[self.apple_mocap] = center
            else:
                address=int(self.model.joint('apple_free').qposadr[0]);self.data.qpos[address:address+3]=center
                if self.apple_anchor >= 0:
                    anchor = int(self.model.body('playback_apple_anchor').mocapid[0])
                    self.data.mocap_pos[anchor] = center
                    self.data.qpos[address+3:address+7] = (1., 0., 0., 0.)
                    dof = int(self.model.joint('apple_free').dofadr[0])
                    self.data.qvel[dof:dof+6] = 0.
                    self.data.eq_active[self.apple_anchor] = True
            geom=self.model.geom('apple_geom_collision').id
            self.model.geom_size[geom,0]=radius;self.model.geom_rbound[geom]=radius
            self.model.geom_aabb[geom,3:]=radius
            body=int(self.model.geom_bodyid[geom]);start=int(self.model.body_bvhadr[body])
            count=int(self.model.body_bvhnum[body])
            if start>=0:
                self.model.bvh_aabb[start:start+count,3:]=radius
            self.physical_target_origin=center.copy()
            if self.physics_enabled:
                self.model.body_inertia[body,:]=.4*self.model.body_mass[body]*radius*radius
                # Recompute model constants before dynamics begins, using a
                # separate data object so the current initial state is kept.
                mujoco.mj_setConst(self.model,mujoco.MjData(self.model))
        self.target=target;self.obstacles=obstacles;self.snapshot=snapshot;self.error=None
        if require_fresh:
            self._update_apple_display(snapshot, original_target, center, radius)
        # Legacy messages may classify eroded apple-edge pixels as environment.
        # Separate their display layer only; native collision keeps every point.
        ambiguous=np.linalg.norm(obstacles-observation_center,axis=1)<=observation_radius+.0015
        self.environment_display=obstacles[~ambiguous]
        self.ambiguous_environment=obstacles[ambiguous]
        self.observed_center=observation_center;self.observed_radius=observation_radius
        # Native Viewer Reset copies qpos0, including the free apple translation.
        if self.apple_mocap < 0:
            address=int(self.model.joint('apple_free').qposadr[0])
            self.model.qpos0[address:address+3]=observation_center
        mujoco.mj_forward(self.model,self.data)
        if timing is not None:
            scene_timing.emit('T6_scene_reconstruction',build_start_ns,**tags,
                              input_points=len(collision_points),boxes=len(boxes),
                              apple_center_m=center.tolist(),apple_radius_m=radius)
        self.last_timings=dict(convert_ms=(converted-processing_started)*1000,
                               filter_ms=(filtered-converted)*1000,
                               completion_ms=(completed-filtered)*1000,
                               install_ms=(time.perf_counter()-completed)*1000)
        if time.monotonic()-self.last_quality_log>3:
            LOGGER.info('Cloud quality raw_target=%s target=%s displayed_target=%s raw_environment=%s environment=%s '
                        'completed_boxes=%s sphere_radius_m=%.4f radius_adjust_mm=%.2f age_s=%.3f processing_ms=%.1f',
                len(original_target),len(target),len(self.display_target),raw_environment_count,len(obstacles),len(boxes),radius,
                metrics['radius_adjustment_m']*1000,scene_age(snapshot),
                (time.perf_counter()-processing_started)*1000)
            if self.environment_correction:
                LOGGER.info('Apple reconstruction: inferred_surface=%s correction=%s local_collision_points=%s',
                    len(self.completed_target),self.environment_correction,
                    metrics.get('refined_local_points',0))
            self.last_quality_log=time.monotonic()

    def _update_apple_display(self, snapshot, target, center, radius):
        sample = self._sample_points(target, APPLE_DRAW_VOXEL_M, self.target_display_limit)
        if (self.apple_display_snapshot is not None
                and 0 <= scene_age(self.apple_display_snapshot) <= APPLE_DISPLAY_MAX_AGE
                and np.linalg.norm(center - self.display_center) <= .002
                and abs(radius - self.display_radius) <= .001):
            delta = sample[:, None, :] - self.display_target[None, :, :]
            squared = np.einsum('ijk,ijk->ij', delta, delta)
            # Keep measured points in a still scene, but update when the visible
            # surface changes even if the fitted sphere has barely moved.
            if max(np.median(squared.min(axis=0)), np.median(squared.min(axis=1))) <= APPLE_DRAW_VOXEL_M**2:
                self.apple_display_snapshot = snapshot
                return
        self.display_target, self.display_center, self.display_radius = sample, center.copy(), radius
        self.apple_display_snapshot = snapshot

    def apple_display_status(self):
        if self.apple_display_snapshot is None:
            return 'missing'
        if not 0 <= scene_age(self.apple_display_snapshot) <= APPLE_DISPLAY_MAX_AGE:
            return 'missing'
        return 'current' if self.apple_display_snapshot is self.snapshot and self.valid() else 'held'

    def display_valid(self):
        return (self.display_snapshot is not None
                and 0 <= scene_age(self.display_snapshot) <= ENVIRONMENT_DISPLAY_MAX_AGE)

    def valid(self):
        return self.snapshot is not None and 0<=scene_age(self.snapshot)<=MAX_AGE and self.error is None

    def poll(self):
        now=time.monotonic()
        if now-self.last_poll<.2:return False
        self.last_poll=now
        try:
            stamp = CHANNEL.stat().st_mtime_ns
        except FileNotFoundError:
            self.seen = 0
            self.latest_raw = None
            self.error = 'Waiting for camera clouds'
            return False
        if stamp and stamp!=self.seen:
            self.seen=stamp
            self.latest_raw = None
            try:
                self.latest_raw = json.loads(CHANNEL.read_text())
                self.apply(self.latest_raw)
                return True
            except Exception as exc:
                self.error = str(exc)
                if getattr(exc, 'code', None) != 'TARGET_MISSING':
                    LOGGER.warning('Live cloud rejected: %s', exc)
        return False

    def prepare_verified_display(self, snapshot, apple):
        """Build only display layers from the observation that produced the cache."""
        if snapshot is self.verified_display_source:
            return
        center = np.asarray(apple['center_m'], dtype=float)
        radius = float(apple['radius_m'])
        points = unpack_points(snapshot['target'])
        obstacles = unpack_points(snapshot['obstacles'])
        if (center.shape != (3,) or not np.isfinite(center).all() or not .01 <= radius <= .08
                or len(points) < 8 or not np.isfinite(points).all() or not np.isfinite(obstacles).all()):
            raise ValueError('Invalid verified observation for display')
        delta = obstacles - center
        nearby = obstacles[np.einsum('ij,ij->i', delta, delta) <= ENVIRONMENT_DRAW_RADIUS_M**2]
        target = self._sample_points(points, APPLE_DRAW_VOXEL_M, self.target_display_limit)
        environment = self._sample_points(filter_cloud(nearby, .008, 3, min_z=-2),
                                          ENVIRONMENT_DRAW_VOXEL_M, ENVIRONMENT_DRAW_LIMIT)
        self.verified_display = target, environment, center, radius
        self.verified_display_source = snapshot

    @staticmethod
    def _sample_points(points, leaf, limit):
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            return points
        _, indices = np.unique(np.floor(points / leaf), axis=0, return_index=True)
        indices = indices[np.linspace(0, len(indices)-1, min(len(indices), limit), dtype=int)]
        return points[indices]

    def draw(self, viewer, *, frozen=False, verified=False):
        visual = viewer.user_scn
        visual.ngeom = 0
        now = time.monotonic()
        log = now - self.last_draw_log >= 3.
        if log:
            self.last_draw_log = now
        apple_status = 'verified' if verified else 'current' if frozen else self.apple_display_status()
        environment_visible = verified or frozen or self.display_valid()
        if not environment_visible and apple_status == 'missing':
            if log:
                age = scene_age(self.display_snapshot) if self.display_snapshot is not None else None
                LOGGER.info('[CLOUD DRAW] submitted=0 age_s=%s reason=%s', age, self.error or 'expired')
            return

        # Bridge gaps must not blank the whole obstacle view as soon as the
        # collision scene TTL expires. The held observations are display-only.
        display_age = scene_age(self.display_snapshot) if self.display_snapshot is not None else float('inf')
        stale_display = not frozen and display_age > MAX_AGE
        target = self.display_target if apple_status != 'missing' else self.display_target[:0]
        environment = (self.display_environment if self.show_environment and environment_visible
                       else self.display_environment[:0])
        same_scene = not stale_display and self.display_snapshot is self.snapshot and self.error is None
        center, radius = self.display_center, self.display_radius
        if verified:
            target, verified_environment, center, radius = self.verified_display
            environment = verified_environment if self.show_environment else target[:0]
            display_age = scene_age(self.verified_display_source)
            stale_display = same_scene = False
        elif frozen:
            target = self._sample_points(self.target, .003, self.target_display_limit)
            environment = self._sample_points(self.environment_display, ENVIRONMENT_DRAW_VOXEL_M,
                                              ENVIRONMENT_DRAW_LIMIT) if self.show_environment else target[:0]
            center, radius = self.sphere_center, self.sphere_radius
            same_scene = True
        if apple_status == 'current' and self.physics_active:
            center = self.data.xpos[self.model.body('apple').id]
            if frozen:
                target = target[:0]
        camera = getattr(viewer, 'cam', None)
        if apple_status != 'missing' and self.occlude_environment and camera is not None and len(environment):
            mujoco.mjv_updateCamera(self.model, self.data, camera, self.occlusion_scene)
            eye = np.mean([cam.pos for cam in self.occlusion_scene.camera], axis=0)
            direction = (np.mean([cam.forward for cam in self.occlusion_scene.camera], axis=0)
                         if getattr(camera, 'orthographic', False) else None)
            environment = environment[visible_outside_sphere(
                environment, eye, center, radius, direction)]
        layers = [(target, .0015, [.95, .25, .08, 1.]),
                  (environment, .0015, [.1, .5, 1., .45 if stale_display else 1.])]
        if same_scene and self.show_environment and self.show_ambiguous:
            layers.append((self._sample_points(self.ambiguous_environment[
                               np.linalg.norm(self.ambiguous_environment-center, axis=1)
                               <= ENVIRONMENT_DRAW_RADIUS_M], .008, 128),
                           .0015, [.8, .8, .8, .5]))
        show_sphere = apple_status != 'missing' and (self.show_apple_fit or frozen and self.physics_active)
        if show_sphere:
            layers.append(([center], radius, [1., .70, .15, .85 if self.physics_active else .22]))
        if len(target):
            layers.insert(0, ([center], .004, [1., .8, 0., .85]))
        for points, glyph_radius, color in layers:
            size = np.full(3, glyph_radius)
            rgba = np.asarray(color, dtype=np.float32)
            for point in points:
                if visual.ngeom >= visual.maxgeom:
                    break
                mujoco.mjv_initGeom(visual.geoms[visual.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                   size, point, np.eye(3).ravel(), rgba)
                visual.ngeom += 1
        if log:
            LOGGER.info('[CLOUD DRAW] submitted=%s observed_apple=%s apple_display=%s environment=%s '
                        'apple_fit_overlay_radius_m=%s header=%s frame=base_link/world '
                        'age_s=%.3f held_environment=%s scene_valid=%s error=%s',
                      visual.ngeom, len(target), apple_status, len(environment), radius if show_sphere else None,
                        (self.verified_display_source if verified else
                         self.snapshot if frozen else self.display_snapshot or {}).get('source_stamps'),
                      display_age, stale_display, self.valid(), self.error)
