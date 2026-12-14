#!/usr/bin/env python3
"""Independently audit a saved MoveIt trajectory in MuJoCo without ROS or motion."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import mujoco
import numpy as np
from numpy.polynomial import Polynomial

from planning_model import (ACCELERATION_SCALE, ARM_ACCELERATION_LIMIT, ARM_JOINTS, FINGER_JOINTS,
                            MODEL, ORIENTATION_TOLERANCE_RAD, POSITION_TOLERANCE_M,
                            SIMULATION, TCP, VELOCITY_SCALE, arm_limits, collision_scene_checksum)

sys.path.insert(0, str(SIMULATION))
from collision_checker import CollisionChecker, ROBOT_BODIES
from grasp_cloud_collision import GraspCloudCollision, observed_clouds, read_collision_boxes
from grasp_pose_generator import read_gripper_geometry
from live_cloud_scene import LiveCloudScene, load_model
import scene_timing

START_TOLERANCE_RAD = .001
NUMERIC_TOLERANCE = 1e-8
MAX_SAMPLE_SECONDS = .02
MAX_SAMPLE_JOINT_RAD = .01
GRIPPER_ENVIRONMENT_PARTS = {
    'finger_left_geom_collision': 'left_finger',
    'finger_right_geom_collision': 'right_finger',
    'gripper_body_collision': 'palm',
    'gripper_transmission_collision': 'transmission',
}


def array(value, shape, description):
    values = np.asarray(value, dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f'{description} has missing, mismatched, or non-finite values')
    return values


def polynomial_range(poly):
    roots = poly.deriv().roots()
    roots = roots.real[(abs(roots.imag) < 1e-9) & (roots.real > 0.) & (roots.real < 1.)]
    values = poly(np.r_[0., roots, 1.])
    return float(values.min()), float(values.max())


def interpolate(t, q, v, a):
    """Quintic interpolation using the positions, velocities and accelerations."""
    segments = []
    ranges = []
    for i, dt in enumerate(np.diff(t)):
        linear = dt * v[i]
        quadratic = .5 * dt**2 * a[i]
        dq = q[i+1] - q[i] - linear - quadratic
        dv = dt * v[i+1] - linear - 2 * quadratic
        da = dt**2 * a[i+1] - 2 * quadratic
        coefficients = np.stack((q[i], linear, quadratic,
                                 10*dq - 4*dv + .5*da,
                                 -15*dq + 7*dv - da,
                                 6*dq - 3*dv + .5*da))
        edges = np.array([[polynomial_range(Polynomial(coeff).deriv(order) / dt**order)
                           for coeff in coefficients.T] for order in range(3)])
        ranges.append(edges)
        velocity = np.max(np.abs(edges[1]))
        count = max(1, math.ceil(dt / MAX_SAMPLE_SECONDS),
                    math.ceil(dt * velocity / MAX_SAMPLE_JOINT_RAD))
        segments.append((t[i], dt, coefficients, count))
    combined = np.stack(ranges)
    return segments, np.stack((combined[..., 0].min(axis=0), combined[..., 1].max(axis=0)), axis=-1)


def limits_check(ranges, limits, vmax, amax):
    low, high = ranges[0].T
    vpeak, apeak = np.max(abs(ranges[1:]), axis=-1)
    outside = (low < limits[:, 0] - NUMERIC_TOLERANCE) | (high > limits[:, 1] + NUMERIC_TOLERANCE)
    return dict(
        position_min_rad=low.tolist(), position_max_rad=high.tolist(),
        velocity_peak_rad_s=vpeak.tolist(), acceleration_peak_rad_s2=apeak.tolist(),
        position_limit_violations=[name for name, bad in zip(ARM_JOINTS, outside) if bad],
        velocity_limit_violations=[name for name, peak, limit in zip(ARM_JOINTS, vpeak, vmax)
                                   if peak > limit + NUMERIC_TOLERANCE],
        acceleration_limit_violations=[name for name, peak, limit in zip(ARM_JOINTS, apeak, amax)
                                       if peak > limit + NUMERIC_TOLERANCE])


def endpoint(model, data, plan, scene):
    tcp = data.site(TCP)
    selected = plan['selected']
    expected_pos = array(selected['position_m'], (3,), 'Candidate TCP position')
    expected_q = array(selected['quaternion_wxyz'], (4,), 'Candidate orientation')
    if abs(np.linalg.norm(expected_q) - 1.) > 1e-6:
        raise ValueError('Selected candidate quaternion is not normalized')
    native_q = np.empty(4)
    error_rot = np.empty(3)
    mujoco.mju_mat2Quat(native_q, tcp.xmat)
    mujoco.mju_subQuat(error_rot, native_q, expected_q)
    world_error = np.empty(3)
    mujoco.mju_rotVecQuat(world_error, error_rot, expected_q)
    geometry = read_gripper_geometry(model, data)
    native_tips = geometry.fingertip_centers_tcp @ tcp.xmat.reshape(3, 3).T + tcp.xpos
    inferred_offset = np.empty(3)
    mujoco.mju_rotVecQuat(inferred_offset, geometry.fingertip_midpoint_tcp, expected_q)
    center = scene.sphere_center if scene is not None else expected_pos + inferred_offset
    difference = native_tips.mean(axis=0) - center
    feed = tcp.xmat.reshape(3, 3) @ geometry.approach_tcp
    axial_error = float(difference @ feed)
    position_error = float(np.linalg.norm(tcp.xpos - expected_pos))
    return dict(candidate_id=selected['candidate_id'], tcp_world_m=tcp.xpos.tolist(),
                tcp_quaternion_wxyz=native_q.tolist(), target_tcp_world_m=expected_pos.tolist(),
                position_error_m=position_error, rotation_error_rad=float(np.linalg.norm(world_error)),
                rotation_error_base_xyz_rad=world_error.tolist(),
                meets_position_goal=position_error <= POSITION_TOLERANCE_M + NUMERIC_TOLERANCE,
                meets_orientation_goal=bool(np.all(abs(world_error) <= ORIENTATION_TOLERANCE_RAD + NUMERIC_TOLERANCE)),
                fingertip_centers_world_m=native_tips.tolist(), apple_center_world_m=center.tolist(),
                apple_center_source='archived_scene' if scene is not None else 'inferred_from_candidate_tcp',
                apple_radius_m=scene.sphere_radius if scene is not None else None,
                fingertip_midpoint_to_center_m=float(np.linalg.norm(difference)),
                fingertip_axial_error_m=axial_error,
                fingertip_lateral_error_m=float(np.linalg.norm(difference - axial_error * feed)),
                fingertip_depth_from_surface_m=scene.sphere_radius + axial_error if scene is not None else None)


def archived_scene(plan, args, model, data):
    archive = plan.get('validation_input', {})
    snapshot = json.loads(args.scene.read_text()) if args.scene else archive.get('scene_snapshot')
    if snapshot is None:
        return None, 'Original point cloud snapshot was not archived with this plan'
    if snapshot.get('source_stamps') != plan.get('source_stamps'):
        return None, 'Point-cloud timestamps differ from the saved plan'
    model_hash = archive.get('mjcf_sha256')
    if model_hash and model_hash != hashlib.sha256(MODEL.read_bytes()).hexdigest():
        return None, 'Current MJCF hash differs from the model used for planning'
    scene = LiveCloudScene(model, data)
    scene.apply(snapshot, require_fresh=False)
    boxes = np.asarray(scene.completion_boxes).tolist()
    if len(boxes) != plan['scene_box_count']:
        return None, 'Reconstructed obstacle count differs from the planned scene'
    expected = archive.get('collision_scene_sha256')
    if expected:
        ground = {key: scene.ground_plane[key] for key in ('normal', 'position')}
        if collision_scene_checksum(boxes, scene.sphere_center.tolist(), scene.sphere_radius, ground) != expected:
            return None, 'Reconstructed collision scene differs from the archived planning geometry'
    return scene, None


def clearance(model, data, robot, obstacle, best, time_s):
    if not len(obstacle):
        return best
    cutoff = 10. if best is None else max(best['distance_m'], NUMERIC_TOLERANCE)
    delta = data.geom_xpos[robot, None, :] - data.geom_xpos[obstacle][None, :, :]
    lower = np.linalg.norm(delta, axis=2) - model.geom_rbound[robot, None] - model.geom_rbound[obstacle]
    for i, j in zip(*np.nonzero(lower < cutoff)):
        if lower[i, j] >= cutoff:
            continue
        first, second = robot[i], obstacle[j]
        distance = float(mujoco.mj_geomDistance(model, data, first, second, cutoff, None))
        if distance < cutoff and (best is None or distance < best['distance_m']):
            best = dict(distance_m=distance, time_s=float(time_s),
                        robot_geom=model.geom(first).name, obstacle_geom=model.geom(second).name)
            cutoff = max(distance, NUMERIC_TOLERANCE)
    return best


def ground_clearance(model, data, robot, best, time_s):
    ground = model.geom('ground_collision').id
    normal = data.geom_xmat[ground].reshape(3, 3)[:, 2]
    lower = (data.geom_xpos[robot] - data.geom_xpos[ground]) @ normal - model.geom_rbound[robot]
    cutoff = 10. if best is None else max(best['distance_m'], NUMERIC_TOLERANCE)
    for geom in robot[lower < cutoff]:
        distance = float(mujoco.mj_geomDistance(model, data, geom, ground, cutoff, None))
        if distance < cutoff and (best is None or distance < best['distance_m']):
            best = dict(distance_m=distance, time_s=float(time_s), robot_geom=model.geom(geom).name)
            cutoff = max(distance, NUMERIC_TOLERANCE)
    return best


def collision_audit(plan, model, data, scene, scene_reason, addresses, segments):
    checker = CollisionChecker(model)
    robot = np.array([g for g in range(model.ngeom) if model.geom_contype[g]
                      and model.body(int(model.geom_bodyid[g])).name in ROBOT_BODIES])
    obstacles = np.array([g for g in scene.voxel_geoms if model.geom_contype[g]], dtype=int) if scene else None
    apple = None
    if scene is not None:
        geometry = read_gripper_geometry(model, data)
        apple_cloud, tree_cloud = observed_clouds(scene.snapshot, data)
        apple = GraspCloudCollision(apple_cloud, tree_cloud, scene.sphere_center, scene.sphere_radius,
                                    read_collision_boxes(model, data, geometry))

    result = dict(scene_status='VERIFIED' if scene is not None else 'UNVERIFIED', scene_reason=scene_reason,
                  scene_source_stamps=plan.get('source_stamps'), samples=0,
                  interpolation='quintic Hermite from stored position, velocity and acceleration',
                  maximum_time_step_s=MAX_SAMPLE_SECONDS, maximum_joint_step_rad=MAX_SAMPLE_JOINT_RAD,
                  self_collision='PASS', environment_collision='PASS' if scene is not None else 'UNVERIFIED',
                  apple_contact='PASS' if scene is not None else 'UNVERIFIED',
                  allowed_apple_contact_samples=0 if scene is not None else None,
                  forbidden_samples={}, first_forbidden={},
                  minimum_obstacle_distance=None, minimum_ground_distance=None)
    counts = Counter()
    part_counts = Counter()
    closest = None
    ground_closest = None
    for index, (t0, dt, coeff, steps) in enumerate(segments):
        for sample in range(int(index != 0), steps + 1):
            fraction = sample / steps
            time_s = float(t0 + dt * fraction)
            data.qpos[addresses] = np.polynomial.polynomial.polyval(fraction, coeff)
            mujoco.mj_forward(model, data)
            result['samples'] += 1
            contacts = checker.read(data)
            failures = {c.category: asdict(c) for c in contacts
                        if c.forbidden and (scene is not None or c.category == 'self_collision')}
            if scene is not None:
                parts = {GRIPPER_ENVIRONMENT_PARTS.get(c.geom1, GRIPPER_ENVIRONMENT_PARTS.get(c.geom2, 'other_arm'))
                         for c in contacts if c.category == 'environment' and c.forbidden}
                part_counts.update(parts)
                closest = clearance(model, data, robot, obstacles, closest, time_s)
                ground_closest = ground_clearance(model, data, robot, ground_closest, time_s)
                for box in apple.boxes:
                    geom = data.geom(box.name)
                    hit = apple._apple_hit(box, geom.xpos, geom.xmat.reshape(3, 3), None, approach=False)
                    if hit:
                        failures['target_collision'] = asdict(hit)
                        break
                if 'target_collision' not in failures and any(c.category == 'legal_grasp' for c in contacts):
                    result['allowed_apple_contact_samples'] += 1
            for category, failure in failures.items():
                counts[category] += 1
                result['first_forbidden'].setdefault(category, dict(time_s=time_s, contact=failure))
    result['forbidden_samples'] = dict(counts)
    result['environment_by_part'] = {
        part: dict(status=('FAIL' if part_counts[part] else 'PASS') if scene is not None else 'UNVERIFIED',
                   forbidden_samples=part_counts[part] if scene is not None else None)
        for part in (*GRIPPER_ENVIRONMENT_PARTS.values(), 'other_arm')
    }
    result['minimum_obstacle_distance'] = closest
    result['minimum_ground_distance'] = ground_closest
    for key, category in (('self_collision', 'self_collision'), ('environment_collision', 'environment'),
                          ('apple_contact', 'target_collision')):
        if counts[category]:
            result[key] = 'FAIL'
    return result


def trajectory_inputs(plan):
    names = plan['trajectory']['joint_names']
    if len(names) != len(ARM_JOINTS) or set(names) != set(ARM_JOINTS):
        raise ValueError('Trajectory must contain exactly joint1 through joint6')
    n = len(ARM_JOINTS)
    order = [names.index(name) for name in ARM_JOINTS]
    rows = plan['trajectory']['points']
    if plan.get('status') != 'PLANNED' or plan.get('plan_only') is not True or len(rows) < 2:
        raise ValueError('A successful plan with at least two trajectory points is required')
    t = array([row['time_s'] for row in rows], (len(rows),), 'Trajectory timestamps')
    if t[0] < 0 or np.any(np.diff(t) <= 0):
        raise ValueError('Trajectory timestamps must be nonnegative and strictly increasing')
    q, v, a = (array([row[key] for row in rows], (len(rows), n), key)[:, order]
               for key in ('positions_rad', 'velocities_rad_s', 'accelerations_rad_s2'))
    return t, q, v, a


def configured_motion_limits():
    configured = arm_limits()
    velocity = [float(configured[name]['velocity']) * VELOCITY_SCALE for name in ARM_JOINTS]
    acceleration = [ARM_ACCELERATION_LIMIT * ACCELERATION_SCALE] * len(ARM_JOINTS)
    return velocity, acceleration


def validate(plan, args):
    t, q, v, a = trajectory_inputs(plan)
    n = len(ARM_JOINTS)
    start = array(plan['start_rad_m'], (n + len(FINGER_JOINTS),), 'Captured start state')
    max_start_error = float(np.max(np.abs(q[0] - start[:n])))
    archive = plan.get('validation_input', {})
    independent = json.loads(args.joints.read_text()) if args.joints else archive.get('measured_joint_state')
    measured_status = 'UNVERIFIED'
    if independent is not None and independent.get('stamp_ns') == plan.get('joint_stamp_ns') and plan.get('joint_stamp_ns'):
        original = array(independent['positions_rad'], (n,), 'Measured start state')
        measured_status = ('PASS' if tuple(independent['joint_names']) == ARM_JOINTS
                           and np.max(abs(original - start[:n])) <= START_TOLERANCE_RAD else 'FAIL')

    model = load_model(MODEL)
    data = mujoco.MjData(model)
    ids = [model.joint(name).id for name in ARM_JOINTS + FINGER_JOINTS]
    addresses = model.jnt_qposadr[ids]
    limits = model.jnt_range[ids[:n]]
    jaw_limits = model.jnt_range[ids[n:]]
    if np.any(start[n:] < jaw_limits[:, 0]) or np.any(start[n:] > jaw_limits[:, 1]):
        raise ValueError('Captured jaw positions are outside the model limits')
    data.qpos[addresses] = start
    mujoco.mj_forward(model, data)
    scene, scene_reason = archived_scene(plan, args, model, data)
    vmax, amax = configured_motion_limits()
    waypoint_ranges = np.stack([[values.min(axis=0), values.max(axis=0)] for values in (q, v, a)]).transpose(0, 2, 1)
    with scene_timing.span('T13_continuous_trajectory_validation',waypoint_count=len(t)):
        segments, interpolated_ranges = interpolate(t, q, v, a)
        check = limits_check(waypoint_ranges, limits, vmax, amax)
        quintic = limits_check(interpolated_ranges, limits, vmax, amax)
    with scene_timing.span('T14_mujoco_replay',waypoint_count=len(t),
                           observed_scene_available=scene is not None) as audit:
        collisions = collision_audit(plan, model, data, scene, scene_reason, addresses[:n], segments)
        audit['collision_samples']=collisions.get('samples')
    data.qpos[addresses[:n]] = q[-1]
    mujoco.mj_forward(model, data)
    final = endpoint(model, data, plan, scene)

    failed = (max_start_error > START_TOLERANCE_RAD or measured_status == 'FAIL'
              or not final['meets_position_goal'] or not final['meets_orientation_goal']
              or any(value for report in (check, quintic) for name, value in report.items() if name.endswith('_violations')))
    missing = measured_status == 'UNVERIFIED'
    trajectory = dict(status='FAIL' if failed else 'PARTIAL' if missing else 'PASS',
                      waypoint_count=len(t), duration_s=float(t[-1] - t[0]), timestamps_strictly_increasing=True,
                      joint_names=list(ARM_JOINTS), start_capture_stamp_ns=plan.get('joint_stamp_ns'),
                      max_start_error_rad=max_start_error, start_matches_archived_plan=max_start_error <= START_TOLERANCE_RAD,
                      independent_measured_start=measured_status,
                      independent_start_note=('No independent joint feedback with the plan timestamp'
                                              if missing else None),
                      configured_position_limits_rad=limits.tolist(),
                      scaled_velocity_limit_rad_s=vmax, scaled_acceleration_limit_rad_s2=amax,
                      waypoint_limits=check, quintic_interpolation_limits=quintic, endpoint=final)
    collisions['status'] = 'FAIL' if collisions['forbidden_samples'] else 'PARTIAL' if scene is None else 'PASS'
    return trajectory, collisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=SIMULATION / 'runtime/moveit_plan.json')
    parser.add_argument('--scene', type=Path, help='Optional historical cloud snapshot with matching timestamps')
    parser.add_argument('--joints', type=Path, help='Optional historical measured joints with matching timestamp')
    parser.add_argument('--output', type=Path, default=SIMULATION / 'reports/moveit_trajectory_validation')
    args = parser.parse_args()
    try:
        plan = json.loads(args.plan.read_text())
        if scene_timing.enabled():
            if plan.get('planning_id'):
                os.environ['ORCHARD_PLANNING_ID'] = plan['planning_id']
            elif not os.environ.get('ORCHARD_PLANNING_ID'):
                scene_timing.new_plan()
        trajectory, collision = validate(plan, args)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        trajectory = dict(status='FAIL', reason=str(exc))
        collision = dict(status='UNVERIFIED', reason='Trajectory or scene input could not be validated')
    scene_timing.emit('trajectory_audit_finished',trajectory_status=trajectory['status'],
                      collision_status=collision['status'],reason=trajectory.get('reason') or collision.get('scene_reason'))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, result in (('trajectory', trajectory), ('collision', collision)):
        (args.output / (name + '_validation.json')).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    log = ('Plan: ' + str(args.plan.resolve()) + '\nTrajectory:\n' + json.dumps(trajectory, indent=2)
           + '\nCollision:\n' + json.dumps(collision, indent=2) + '\n')
    (args.output / 'validation.log').write_text(log)
    print(f"Trajectory: {trajectory['status']}, collision: {collision['status']}. Reports: {args.output}")
    return 1 if 'FAIL' in (trajectory['status'], collision['status']) else 0 if collision['status'] == trajectory['status'] == 'PASS' else 2


if __name__ == '__main__':
    sys.exit(main())
