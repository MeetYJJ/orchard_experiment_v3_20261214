#!/usr/bin/env python3
"""Cross-check candidate poses with RealMan's offline algorithms and MuJoCo FK."""

import argparse
import importlib
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

from planning_model import ARM_JOINTS, FINGER_JOINTS, MODEL, SIMULATION, TCP

FLANGE = 'Link6'
DEFAULT_SDK_MODEL = 'RM_MODEL_RM_63_II_E'
POSITION_TOLERANCE_M = .002
ROTATION_TOLERANCE_RAD = .005


class SDKUnavailable(RuntimeError):
    pass


def vector(values, size, name):
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f'{name} must contain {size} finite numbers')
    return result


def transform(position, rotation):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation.reshape(3, 3), position
    return matrix


def from_pose(values):
    p = vector(values, 7, 'metres / quaternion wxyz pose')
    norm = np.linalg.norm(p[3:])
    if abs(norm - 1.) > .001:
        raise ValueError('Pose quaternion is not unit length')
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, p[3:] / norm)
    return transform(p[:3], matrix)


def as_pose(matrix):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, matrix[:3, :3].ravel())
    return np.r_[matrix[:3, 3], q].tolist()


def difference(target, actual):
    q1, q2 = (np.asarray(as_pose(m)[3:]) for m in (target, actual))
    error = np.empty(3)
    mujoco.mju_subQuat(error, q2, q1)
    return dict(position_error_m=float(np.linalg.norm(actual[:3, 3] - target[:3, 3])),
                orientation_error_rad=float(np.linalg.norm(error)))


def load_algorithm(sdk_path, model_name):
    if sdk_path is not None:
        root = sdk_path.resolve()
        if not (root / 'Robotic_Arm' / 'rm_robot_interface.py').is_file():
            raise SDKUnavailable(f'SDK path must contain Robotic_Arm/rm_robot_interface.py: {root}')
        sys.path.insert(0, str(root))
    try:
        sdk = importlib.import_module('Robotic_Arm.rm_robot_interface')
        algorithm = sdk.Algo(getattr(sdk.rm_robot_arm_model_e, model_name),
                             sdk.rm_force_type_e.RM_MODEL_RM_B_E)
        identity = sdk.rm_frame_t('', [0.] * 6)
        algorithm.rm_algo_set_workframe(identity)
        algorithm.rm_algo_set_toolframe(identity)
    except (ImportError, OSError, AttributeError) as exc:
        raise SDKUnavailable(str(exc)) from exc
    return sdk, algorithm


def sdk_forward(algorithm, q):
    return from_pose(algorithm.rm_algo_forward_kinematics(np.degrees(q).tolist(), 0))


def aligned_sdk_flange(algorithm, fk, seed, limits):
    # Per-probe SDK and simulated flange poses must differ by the same mount transform.
    offsets_deg = [[0, 0, 0, 0, 0, 0], [25, 15, -25, 15, -20, 30], [-35, -20, 20, -25, 30, -40]]
    offsets = np.radians(offsets_deg)
    probes = np.clip(seed + offsets, limits[:, 0], limits[:, 1])
    matrices = [np.linalg.solve(fk(q)[0], sdk_forward(algorithm, q)) for q in probes]
    discrepancies = [difference(matrices[0], other) for other in matrices]
    diagnostics = dict(
        probe_joint_degrees=np.degrees(probes).tolist(), residuals=discrepancies,
        link6_to_sdk_flange_xyz_wxyz=as_pose(matrices[0]),
        consistent=all(e['position_error_m'] <= POSITION_TOLERANCE_M
                       and e['orientation_error_rad'] <= ROTATION_TOLERANCE_RAD for e in discrepancies))
    return matrices[0], diagnostics


def candidate_solution(candidate, target, sdk_flange, fk, seed, limits, sdk, algorithm):
    flange = as_pose(sdk_flange)
    params = sdk.rm_inverse_kinematics_params_t(np.degrees(seed).tolist(), flange, 0)
    began = time.perf_counter()
    result = algorithm.rm_algo_inverse_kinematics_all(params)
    elapsed_ms = (time.perf_counter() - began) * 1000
    candidate.update(sdk_flange_xyz_wxyz=flange, sdk_return_code=int(result.result),
                     sdk_solution_count=int(result.num), sdk_elapsed_ms=elapsed_ms, solutions=[])
    if result.result != 0 or not 0 < result.num <= len(result.q_solve):
        candidate['status'] = 'SDK_NO_SOLUTION' if result.result == 1 or result.num == 0 else 'SDK_REJECTED'
        return
    valid = []
    for row in result.q_solve[:result.num]:
        raw = np.asarray(row[:6], dtype=float)
        if raw.shape != seed.shape or not np.isfinite(raw).all():
            candidate['solutions'].append(dict(status='INVALID_SDK_NUMERIC_RESULT'))
            continue
        q = np.radians(raw)
        # J6 has two possible turns in the simulation. Pick the equivalent
        # angle nearest the saved starting state while respecting model limits.
        equivalents = q[5] + np.arange(-2, 3) * (2 * np.pi)
        options = equivalents[(equivalents >= limits[5, 0]) & (equivalents <= limits[5, 1])]
        if len(options):
            q[5] = options[np.argmin(np.abs(options - seed[5]))]
        within = bool(np.all((q >= limits[:, 0]) & (q <= limits[:, 1])))
        entry = dict(sdk_joint_degrees=raw.tolist(), joint_degrees=np.degrees(q).tolist(),
                     joint_rad=q.tolist(), within_mujoco_limits=within)
        candidate['solutions'].append(entry)
        if not within:
            continue
        actual = fk(q)[1]
        error = difference(target, actual)
        entry.update(tcp_xyz_wxyz=as_pose(actual), **error)
        if error['position_error_m'] <= POSITION_TOLERANCE_M and error['orientation_error_rad'] <= ROTATION_TOLERANCE_RAD:
            valid.append((float(np.linalg.norm(q - seed)), entry))
    candidate['status'] = 'PASS' if valid else 'SDK_SOLUTIONS_FAILED_MUJOCO_FK'
    candidate['nearest_verified_solution'] = min(valid, key=lambda item: item[0])[1] if valid else None


def verify(document, args, report):
    if document.get('frame', 'base_link') != 'base_link':
        raise ValueError('Candidates must be in base_link')
    goals = document['goals'] if args.request else [document['selected']]
    if args.candidate_id is not None:
        goals = [goal for goal in goals if goal['candidate_id'] == args.candidate_id]
    if not goals:
        raise ValueError('No matching candidates in the input file')
    start = vector(document['start_rad_m'], 8, 'saved start state')
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    joint_ids = [model.joint(name).id for name in ARM_JOINTS]
    addresses = model.jnt_qposadr[joint_ids]
    limits = model.jnt_range[joint_ids]
    for name, position in zip(FINGER_JOINTS, start[6:]):
        data.joint(name).qpos[0] = position
    seed = start[:6]
    if np.any(seed < limits[:, 0]) or np.any(seed > limits[:, 1]):
        raise ValueError('Saved IK seed is outside MuJoCo joint limits')

    def fk(q):
        data.qpos[addresses] = q
        mujoco.mj_kinematics(model, data)
        flange = data.body(FLANGE)
        tcp = data.site(TCP)
        return transform(flange.xpos, flange.xmat), transform(tcp.xpos, tcp.xmat)

    flange, tcp = fk(seed)
    link6_to_tcp = np.linalg.solve(flange, tcp)
    tcp_to_link6 = np.linalg.inv(link6_to_tcp)
    report.update(source_stamps=document.get('source_stamps'), joint_stamp_ns=document.get('joint_stamp_ns'),
                  frame='base_link', sdk_model=args.sdk_model, seed_joint_degrees=np.degrees(seed).tolist(),
                  link6_to_tcp_xyz_wxyz=as_pose(link6_to_tcp),
                  position_tolerance_m=POSITION_TOLERANCE_M, orientation_tolerance_rad=ROTATION_TOLERANCE_RAD,
                  candidates=[])
    targets = [from_pose(goal['position_m'] + goal['quaternion_wxyz']) for goal in goals]
    for goal, target in zip(goals, targets):
        entry = dict(candidate_id=goal['candidate_id'], tcp_xyz_wxyz=as_pose(target),
                     link6_target_xyz_wxyz=as_pose(target @ tcp_to_link6), status='SDK_NOT_RUN')
        if not args.request:
            track = document.get('trajectory', {})
            points = track.get('points')
            if points:
                positions = dict(zip(track['joint_names'], points[-1]['positions_rad']))
                final = vector([positions[name] for name in ARM_JOINTS], 6, 'MoveIt endpoint joints')
                _, final_tcp = fk(final)
                entry['moveit_endpoint_reference'] = dict(joint_degrees=np.degrees(final).tolist(),
                                                         **difference(target, final_tcp))
        report['candidates'].append(entry)

    sdk, algorithm = load_algorithm(args.sdk_path, args.sdk_model)
    report.update(sdk_available=True, sdk_module=str(Path(sdk.__file__).resolve()))
    link6_to_sdk, calibration = aligned_sdk_flange(algorithm, fk, seed, limits)
    report['sdk_frame_check'] = calibration
    if not calibration['consistent']:
        report.update(status='SDK_FRAME_MISMATCH', reason='SDK and MuJoCo FK did not agree on one flange transform')
        return
    for entry, target in zip(report['candidates'], targets):
        candidate_solution(entry, target, target @ tcp_to_link6 @ link6_to_sdk, fk, seed, limits, sdk, algorithm)
    report['status'] = 'PASS' if all(c['status'] == 'PASS' for c in report['candidates']) else 'IK_NOT_VERIFIED'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument('--plan', type=Path, default=SIMULATION / 'runtime/moveit_plan.json')
    formats.add_argument('--request', type=Path, help='Output of prepare_grasp_request.py, with ranked candidate targets')
    parser.add_argument('--candidate-id', type=int)
    parser.add_argument('--sdk-path', type=Path, help='Directory containing the installed or extracted Robotic_Arm package')
    parser.add_argument('--sdk-model', default=DEFAULT_SDK_MODEL)
    parser.add_argument('--output', type=Path, default=SIMULATION / 'reports/realman_ik_validation.json')
    args = parser.parse_args()
    source = (args.request or args.plan).resolve()
    if args.output.resolve() == source:
        parser.error('Report and input files must be different')
    report = dict(status='INVALID_INPUT', source=str(source), sdk_available=False)
    try:
        verify(json.loads(source.read_text()), args, report)
    except SDKUnavailable as exc:
        report.update(status='SDK_UNAVAILABLE', reason=str(exc))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, np.linalg.LinAlgError) as exc:
        report.update(status='SDK_ERROR' if report['sdk_available'] else 'INVALID_INPUT', reason=str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f"{report['status']} {args.output}")
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
