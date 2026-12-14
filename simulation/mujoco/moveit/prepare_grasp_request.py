#!/usr/bin/env python3
"""Freeze one synchronized MuJoCo scene and rank its collision-checked grasps."""

import argparse
from dataclasses import asdict
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

from planning_model import ARM_JOINTS, FINGER_JOINTS, MODEL, SIMULATION, TCP, collision_scene_checksum
sys.path.insert(0, str(SIMULATION))
from grasp_candidate_view import GraspCandidateView
from grasp_cloud_collision import collision_query_backend
from grasp_screen import audit_candidates
from live_cloud_scene import CHANNEL, MAX_AGE, LiveCloudScene, load_model
from scene_freshness import scene_age
import scene_timing

PREPARATION_EXPIRED_EXIT = 3


class LiveInputUnavailable(ValueError):
    pass


class PreparationExpired(ValueError):
    def __init__(self, snapshot, stage):
        age = scene_age(snapshot)
        super().__init__(f'Camera scene expired during {stage}: age={age:.3f}s, limit={MAX_AGE:.3f}s')
        self.details = dict(expiration_stage=stage, scene_age_s=age, captured_monotonic=snapshot['received_monotonic'],
                            source_stamps=snapshot['source_stamps'])


def read_input(scene_path, joints_path, replay, captured_after):
    try:
        snapshot = json.loads(scene_path.read_text())
    except FileNotFoundError as exc:
        raise LiveInputUnavailable(f'CAMERA_SCENE_MISSING: {scene_path}') from exc
    try:
        joints = json.loads(joints_path.read_text())
    except FileNotFoundError as exc:
        raise LiveInputUnavailable(f'ARM_STATE_MISSING: {joints_path}') from exc
    stamp = float(joints['received_monotonic'])
    positions = np.asarray(joints['positions_rad'], dtype=float)
    if tuple(joints['joint_names']) != ARM_JOINTS or positions.shape != (6,) or not np.isfinite(positions).all():
        raise ValueError('Invalid six-axis start state')
    if not replay:
        now = time.monotonic()
        cloud_age, arm_age = scene_age(snapshot, now_monotonic=now), now - stamp
        if scene_timing.enabled():
            scene_timing.check_age('read_input',cloud_age,MAX_AGE,arm_age_s=arm_age,
                                   joint_gap_s=abs(cloud_age-arm_age),**scene_timing.snapshot_tags(snapshot))
        ages = f'cloud_age={cloud_age:.3f}s arm_age={arm_age:.3f}s'
        if not 0 <= cloud_age <= MAX_AGE:
            raise LiveInputUnavailable(f'CAMERA_SCENE_EXPIRED: {ages}; waiting for a synchronized RGB-D pair')
        if not 0 <= arm_age <= 1.:
            raise LiveInputUnavailable(f'ARM_STATE_EXPIRED: {ages}; waiting for measured joints')
        if abs(cloud_age - arm_age) > 1.:
            raise LiveInputUnavailable(f'SCENE_ARM_TIME_MISMATCH: {ages}; capture gap exceeds 1 s')
        if captured_after is not None and now - cloud_age <= captured_after:
            raise LiveInputUnavailable('WAITING_FOR_CONFIRMED_TARGET: RGB-D scene predates target confirmation')
    return snapshot, joints, positions


def new_preparation_scene(*, reference_model=None):
    with scene_timing.span('mujoco_model_load'):
        model = load_model(MODEL, reference_model=reference_model)
    with scene_timing.span('mjdata_proxy_initialize'):
        data = mujoco.MjData(model)
        scene = LiveCloudScene(model, data)
    return model, data, scene


def prepare(scene_path, joints_path, replay=False, json_reachability=False, captured_after=None, *,
            shadow=None, prepared_scene=None, audit=False, reduced_candidate_grid=False,
            versioned_input=None, resident_motion_model=None, validate_previous=None):
    motion_model = resident_motion_model
    if motion_model is None and reduced_candidate_grid:
        motion_model = mujoco.MjModel.from_xml_path(str(MODEL))
    model, data, scene = (new_preparation_scene(reference_model=motion_model)
                          if prepared_scene is None else prepared_scene)
    deadline = time.monotonic() + (4. if captured_after is not None else 0.)
    with scene_timing.span('synchronized_input_wait',mode='replay' if replay else 'live') as input_trace:
        retries = 0
        while True:
            try:
                with scene_timing.span('snapshot_file_read') as read:
                    snapshot, joints, positions = (versioned_input if versioned_input is not None else
                                             read_input(scene_path, joints_path, replay, captured_after))
                    if scene_timing.enabled():
                        read.update(scene_timing.snapshot_tags(snapshot))
                break
            except LiveInputUnavailable as exc:
                retries += 1
                input_trace.update(retries=retries,last_wait_reason=str(exc))
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.1)
        if scene_timing.enabled():
            input_trace.update(scene_timing.snapshot_tags(snapshot))
            transforms = snapshot.get('source_transforms', {})
            input_trace.update(joint_stamp_ns=joints.get('stamp_ns'),captured_after=captured_after,
                               cloud_age_s=scene_age(snapshot) if not replay else None,
                               target_points=(snapshot['target'].get('count') if isinstance(snapshot['target'],dict)
                                              else len(snapshot['target'])),
                               environment_points=(snapshot['obstacles'].get('count') if isinstance(snapshot['obstacles'],dict)
                                                   else len(snapshot['obstacles'])),
                               validation_time_ns=time.monotonic_ns(),
                               source_capture_monotonic_s=snapshot.get('received_monotonic'),
                               source_received_wall_s=snapshot.get('received_wall'),
                               source_received_ros_s=snapshot.get('received_ros'),
                               source_header_age_at_receipt_s=snapshot.get('source_age_at_receipt'),
                               tf_query_stamp_ros_s={kind: tf.get('stamp') for kind, tf in transforms.items()},
                               cloud_transport=snapshot.get('cloud_transport'),
                               snapshot_file_commit_monotonic_s=snapshot.get('cache_updated_monotonic'))
    validation_input = dict(scene_snapshot=snapshot, measured_joint_state=joints,
                            mjcf_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest())
    joint_ids = [model.joint(name).id for name in ARM_JOINTS]
    limits = model.jnt_range[joint_ids]
    if np.any(positions < limits[:, 0]) or np.any(positions > limits[:, 1]):
        raise ValueError('Measured arm start state is outside the MuJoCo joint limits')
    if not snapshot.get('ground_plane'):
        raise ValueError('MoveIt requires the observed ground plane in the scene snapshot')
    data.qpos[model.jnt_qposadr[joint_ids]] = positions
    if replay and versioned_input is None:
        snapshot = dict(snapshot, received_monotonic=time.monotonic())
    tags=scene_timing.snapshot_tags(snapshot) if scene_timing.enabled() else {}
    if scene_timing.enabled():
        with scene_timing.span('diagnostic_snapshot_hash',**tags) as info:
            info['snapshot_hash']=scene_timing.snapshot_hash(validation_input['scene_snapshot'])
    with redirect_stdout(sys.stderr), scene_timing.span('mujoco_scene_apply',**tags):
        try:
            scene.apply(snapshot, require_fresh=versioned_input is None)
        except ValueError as exc:
            if not replay and str(exc) == 'Camera clouds expired':
                raise PreparationExpired(snapshot, 'scene reconstruction') from exc
            raise
    if not replay and scene_timing.enabled():
        scene_timing.check_age('after_scene_reconstruction',scene_age(snapshot),MAX_AGE,**tags)
    view = GraspCandidateView(reduced=reduced_candidate_grid, motion_model=motion_model,
                              prefer_wrist=versioned_input is None, trace=validate_previous is not None)
    with scene_timing.span('mujoco_candidate_update',**tags):
        view.update(model, data, scene, collision_observer=None if shadow is None else shadow.evaluate_a,
                    versioned=versioned_input is not None)
    if validate_previous is not None:
        validate_previous(view.detector)
    with scene_timing.span('T9_candidate_ranking',**tags) as ranked:
        rank_start = time.perf_counter_ns() if shadow is not None else None
        current_tcp = data.site(TCP).xpos.copy()
        goals = view.ranked_goals(data)
        if audit:
            if view.generation is None:
                raise ValueError(view.last_status)
            return audit_candidates(view, scene, goals)
        if shadow is not None:
            shadow.freeze(validation_input['scene_snapshot'], joints, current_tcp, goals, view.verdicts,
                          time.perf_counter_ns() - rank_start)
        if scene_timing.enabled():
            counts=view.summary()['counts']
            ranked.update(candidate_count=len(view.verdicts),valid_count=len(goals),counts=counts,
                          candidate_ids=[goal['candidate_id'] for goal in goals])
    if not replay and versioned_input is None:
        age=scene_age(snapshot)
        scene_timing.check_age('after_candidate_preparation',age,MAX_AGE,**tags)
        if not 0 <= age <= MAX_AGE:
            raise PreparationExpired(snapshot, 'candidate preparation')
    apple = dict(center_m=scene.sphere_center.tolist(), radius_m=scene.sphere_radius)
    if not goals:
        reason = 'No green grasp candidates: ' + str(view.summary()['counts'])
        if view.generation is not None and view.generation.candidates:
            left, right = view.generation.candidates[0].face_centers_world_m
            opening = float(np.linalg.norm(left - right))
            diameter = 2 * scene.sphere_radius
            if diameter > opening:
                reason += (f' | Fitted apple diameter {diameter * 1000:.1f} mm exceeds '
                           f'modeled jaw opening {opening * 1000:.1f} mm')
        raise ValueError(reason)
    if json_reachability:
        return reachability_targets(data, goals, positions, snapshot, joints, replay, apple)
    if versioned_input is not None:
        by_id = {pose.id: (pose, verdict) for pose, verdict in zip(view.generation.candidates, view.verdicts)}
        for goal in goals:
            pose, verdict = by_id[goal['candidate_id']]
            goal['preview_pose'] = {key: value.tolist() if isinstance(value, np.ndarray) else value
                                    for key, value in asdict(pose).items()}
            goal['preview_verdict'] = asdict(verdict)

    # The jaw joints stay outside the six-axis planning group, in the same
    # configuration used to check all of these candidates.
    fingers = [float(data.joint(name).qpos[0]) for name in FINGER_JOINTS]
    tcp_site, end_site = data.site(TCP), data.site('robot_end')
    end_axes = end_site.xmat.reshape(3, 3)
    model_end_to_tcp = dict(xyz_m=(end_axes.T @ (tcp_site.xpos - end_site.xpos)).tolist(),
                            rotation=(end_axes.T @ tcp_site.xmat.reshape(3, 3)).tolist())
    boxes = np.asarray(scene.completion_boxes).tolist()
    ground = {key: scene.ground_plane[key] for key in ('normal', 'position')}
    validation_input['collision_scene_sha256'] = collision_scene_checksum(
        boxes, scene.sphere_center.tolist(), scene.sphere_radius, ground)
    return dict(frame='base_link', tcp_link=TCP, model_end_to_tcp=model_end_to_tcp,
                source_stamps=snapshot['source_stamps'], joint_stamp_ns=joints.get('stamp_ns'),
                captured_monotonic=snapshot['received_monotonic'], replay=replay,
                start_joint_names=list(ARM_JOINTS + FINGER_JOINTS), start_rad_m=positions.tolist() + fingers,
                apple=apple,
                ground=ground, boxes=boxes, goals=goals, validation_input=validation_input,
                candidate_grid_size=len(view.verdicts), collision_backend=view.collision_backend)


def reachability_targets(data, goals, positions, snapshot, joints, replay, apple):
    from validate_realman_ik import as_pose, from_pose, transform

    tcp = data.site(TCP)
    world_tcp = transform(tcp.xpos, tcp.xmat)
    link6, robot_end = data.body('Link6'), data.site('robot_end')
    current = {name: transform(frame.xpos, frame.xmat)
               for name, frame in (('Link6', link6), ('robot_end', robot_end))}
    flange_from_tcp = {name: np.linalg.solve(world_tcp, world_frame) for name, world_frame in current.items()}
    for goal in goals:
        candidate = from_pose(goal['position_m'] + goal['quaternion_wxyz'])
        goal['target_xyz_wxyz_by_flange'] = {name: as_pose(candidate @ offset)
                                             for name, offset in flange_from_tcp.items()}
    return dict(frame='base_link', source_stamps=snapshot['source_stamps'], joint_stamp_ns=joints.get('stamp_ns'),
                captured_monotonic=snapshot['received_monotonic'], replay=replay, start_rad=positions.tolist(), apple=apple,
                start_xyz_wxyz_by_flange={name: as_pose(pose) for name, pose in current.items()}, goals=goals)


def main():
    scene_timing.emit('mujoco_child_entry')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, default=CHANNEL)
    parser.add_argument('--joints', type=Path, default=CHANNEL.with_name('live_arm.json'))
    parser.add_argument('--replay', action='store_true', help='Explicitly accept saved inputs without a live age check')
    parser.add_argument('--json-reachability', action='store_true', help='Export TCP and flange targets for the JSON probe')
    parser.add_argument('--captured-after', type=float, help='Wait briefly for an RGB-D frame after target confirmation')
    parser.add_argument('--audit', action='store_true', help='Return per-candidate evidence without requesting a plan')
    parser.add_argument('--reduced-candidate-grid', action='store_true', help='Use the reduced MuJoCo simulation grid')
    args = parser.parse_args()
    if args.replay and (args.scene.resolve() == CHANNEL or args.joints.resolve() == CHANNEL.with_name('live_arm.json')):
        parser.error('--replay requires separate saved --scene and --joints files')
    shadow = None
    shadow_dir = os.environ.get('ORCHARD_SHADOW_DIR')
    if shadow_dir and not args.json_reachability:
        try:
            if collision_query_backend() == 'A':
                project = SIMULATION.parents[1]
                sys.path.insert(0, str(project / 'experiments/pointcloud_benchmark/realtime_shadow_validation'))
                from capture import Shadow
                shadow = Shadow(Path(shadow_dir), 'replay' if args.replay else 'planner')
        except (ImportError, OSError, ValueError) as exc:
            print(f'[SHADOW] Setup unavailable: {exc}', file=sys.stderr)
    try:
        output=prepare(args.scene, args.joints, args.replay, args.json_reachability,args.captured_after,
                       shadow=shadow, audit=args.audit, reduced_candidate_grid=args.reduced_candidate_grid)
        with scene_timing.span('prepared_output_encode'):
            content=json.dumps(output,allow_nan=False)
        scene_timing.emit('prepared_stdout_write_begin', payload_bytes=len(content))
        print(content, flush=True)
    except PreparationExpired as exc:
        scene_timing.emit('MuJoCo_input_failure',outcome='ERROR',error=str(exc),**exc.details)
        print(json.dumps(exc.details, allow_nan=False), flush=True)
        parser.exit(PREPARATION_EXPIRED_EXIT, f'[MUJOCO INPUT] {exc}\n')
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        scene_timing.emit('MuJoCo_input_failure',outcome='ERROR',error=str(exc))
        parser.exit(1, f'[MUJOCO INPUT] {exc}\n')
    finally:
        if shadow is not None:
            shadow.finish()


if __name__ == '__main__':
    main()
