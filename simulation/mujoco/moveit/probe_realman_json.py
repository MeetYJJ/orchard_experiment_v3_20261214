#!/usr/bin/env python3
"""Test one grasp endpoint through the existing RealMan JSON bridge."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import subprocess
import time

import rclpy
from geometry_msgs.msg import Pose
from orchard_picker.protocol import pose_to_protocol
from orchard_picker.srv import GetArmState, MovePose
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor

BRIDGE = '/rm_json_bridge'
REPORT_DIR = Path(__file__).resolve().parents[1] / 'reports'
MUJOCO_PYTHON = str(Path.home() / 'miniconda3/bin/python')
POSITION_TOLERANCE_M = .002
ORIENTATION_TOLERANCE_RAD = .02
START_JOINT_TOLERANCE_RAD = math.radians(.5)
SCENE_TTL_S = 2.


def ros_pose(xyz_wxyz):
    if len(xyz_wxyz) != 7 or not all(math.isfinite(v) for v in xyz_wxyz):
        raise ValueError('Invalid target pose')
    p = Pose()
    p.position.x, p.position.y, p.position.z = xyz_wxyz[:3]
    p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = xyz_wxyz[3:]
    return p


def pose_values(pose):
    return [pose.position.x, pose.position.y, pose.position.z,
            pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z]


def pose_error(actual, expected):
    qa, qe = actual[3:], expected[3:]
    dot = sum(x*y for x, y in zip(qa, qe))
    denominator = math.sqrt(sum(x*x for x in qa) * sum(x*x for x in qe))
    if not all(math.isfinite(x) for x in [*actual, *expected]) or denominator < .9:
        raise ValueError('Invalid flange pose feedback')
    return dict(position_error_m=math.sqrt(sum((x-y)**2 for x, y in zip(actual[:3], expected[:3]))),
                orientation_error_rad=2*math.acos(min(1., abs(dot / denominator))))


def within_tolerance(errors):
    return (errors['position_error_m'] <= POSITION_TOLERANCE_M
            and errors['orientation_error_rad'] <= ORIENTATION_TOLERANCE_RAD)


def read_arm(call):
    state = call('get_arm_state', GetArmState.Request(), 8.)
    reply = json.loads(state.response_json or '{}').get('ack', {})
    fields = reply.get('arm_state', reply)
    errors = fields.get('err', fields.get('arm_err', state.err))
    errors = errors if isinstance(errors, list) else [errors]
    if not state.success or state.err or any(errors) or len(state.joint_deg) != 6:
        raise RuntimeError('Controller state unavailable or contains an error: ' + state.message)
    if not all(math.isfinite(q) for q in state.joint_deg):
        raise RuntimeError('Controller returned non-finite joint angles')
    return state


def probe(inputs, goal, call, report, *, speed, timeout, execute):
    start = read_arm(call)
    report['start_joint_deg'] = list(start.joint_deg)
    start_error = max(abs(expected-math.radians(actual))
                      for expected, actual in zip(inputs['start_rad'], start.joint_deg))
    report['start_joint_error_rad'] = start_error
    if start_error > START_JOINT_TOLERANCE_RAD:
        raise RuntimeError('Measured arm pose no longer matches the captured candidate scene')
    measured_flange = pose_values(start.pose)
    frame_errors = {name: pose_error(measured_flange, target)
                    for name, target in inputs['start_xyz_wxyz_by_flange'].items()}
    report['controller_flange_match'] = frame_errors
    matches = [name for name, errors in frame_errors.items() if within_tolerance(errors)]
    if len(matches) != 1:
        raise RuntimeError('Current controller pose did not uniquely match a model flange frame')
    frame = matches[0]
    target = goal['target_xyz_wxyz_by_flange'][frame]
    pose = ros_pose(target)
    age = time.monotonic() - inputs['captured_monotonic']
    if not 0 <= age <= SCENE_TTL_S:
        raise RuntimeError('Camera scene expired before the JSON test')
    report.update(flange_model_frame=frame, scene_age_at_dispatch_s=age, target_xyz_wxyz=target,
                  json_preview=dict(command='movej_p', pose=pose_to_protocol(pose), v=speed,
                                    r=0, trajectory_connect=0))
    if not execute:
        report['status'] = 'PREVIEW'
        return

    req = MovePose.Request(pose=pose, speed=speed, blend_radius=0, wait=True)
    response = call('movej_p', req, timeout)
    frames = json.loads(response.response_json or '{}')
    report.update(controller_reply=frames, controller_message=response.message)
    done = frames.get('done', {})
    if not response.success or done.get('trajectory_state') is not True:
        raise RuntimeError('Controller did not confirm arrival: ' + response.message)
    final = read_arm(call)
    report['end_joint_deg'] = list(final.joint_deg)
    report['end_xyz_wxyz'] = pose_values(final.pose)
    report['endpoint_error'] = pose_error(report['end_xyz_wxyz'], target)
    report['status'] = 'REACHED' if within_tolerance(report['endpoint_error']) else 'ENDPOINT_MISMATCH'


def live_probe(inputs, goal, report, *, speed, timeout, dispatch, cancelled):
    context = Context()
    with ExitStack() as stack:
        rclpy.init(context=context)
        stack.callback(rclpy.shutdown, context=context)
        node = rclpy.create_node('orchard_json_reachability', context=context)
        stack.callback(node.destroy_node)
        executor = SingleThreadedExecutor(context=context)
        stack.callback(executor.shutdown)
        executor.add_node(node)
        stack.callback(executor.remove_node, node)
        services = {'get_arm_state': GetArmState}
        if dispatch is not None:
            services['movej_p'] = MovePose
        clients = {}
        for name, service in services.items():
            client = clients[name] = node.create_client(service, BRIDGE + '/' + name)
            stack.callback(node.destroy_client, client)
            deadline = time.monotonic() + 4.
            while not client.wait_for_service(timeout_sec=.1):
                check_cancelled(cancelled)
                if time.monotonic() >= deadline:
                    raise RuntimeError(f'Service unavailable: {BRIDGE}/{name}')

        def call(name, request, timeout):
            check_cancelled(cancelled)
            if name == 'movej_p':
                if not 0 <= time.monotonic() - inputs['captured_monotonic'] <= SCENE_TTL_S:
                    raise RuntimeError('Camera scene expired before dispatch')
                future = dispatch(clients[name], request)
                report.update(status='MOTION_UNCONFIRMED', motion_request_submitted=True)
            else:
                future = clients[name].call_async(request)
            deadline = time.monotonic() + timeout
            while not future.done():
                remaining = deadline - time.monotonic()
                if cancelled() or remaining <= 0:
                    future.cancel()
                    check_cancelled(cancelled)
                    raise RuntimeError(f'{BRIDGE}/{name} timed out. No automatic retry.')
                executor.spin_once(timeout_sec=min(.05, remaining))
            return future.result()

        probe(inputs, goal, call, report, speed=speed, timeout=timeout, execute=dispatch is not None)


def check_cancelled(cancelled):
    if cancelled():
        raise RuntimeError('JSON request cancelled')


def prepare_inputs(mujoco_python, captured_after, cancelled):
    exporter = Path(__file__).with_name('prepare_grasp_request.py')
    command = [mujoco_python, str(exporter), '--json-reachability']
    if captured_after is not None:
        command += ['--captured-after', str(captured_after)]
    deadline = time.monotonic() + 15.
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        try:
            while True:
                check_cancelled(cancelled)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError('MuJoCo candidate preparation timed out')
                try:
                    stdout, stderr = process.communicate(timeout=min(.1, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.kill()
        if process.returncode:
            raise RuntimeError(stderr.strip().splitlines()[-1] if stderr.strip()
                               else 'Failed to prepare current candidate')
        return json.loads(stdout)


def run_probe(output, *, candidate_id=None, speed=5, timeout=75., mujoco_python=MUJOCO_PYTHON,
              captured_after=None, apple_id=None, dispatch=None, cancelled=lambda: False):
    report = dict(status='BLOCKED', motion_request_submitted=False, controller_path_validated=False)
    if apple_id is not None:
        report['operator_apple_id'] = apple_id
    try:
        inputs = prepare_inputs(mujoco_python, captured_after, cancelled)
        goals = [goal for goal in inputs['goals'] if candidate_id is None or goal['candidate_id'] == candidate_id]
        if inputs['frame'] != 'base_link' or inputs['replay'] or not goals:
            raise RuntimeError('A currently observed green candidate in base_link is required')
        report.update(candidate_id=goals[0]['candidate_id'], source_stamps=inputs['source_stamps'],
                      joint_stamp_ns=inputs['joint_stamp_ns'], apple=inputs['apple'])
        check_cancelled(cancelled)
        live_probe(inputs, goals[0], report, speed=speed, timeout=timeout, dispatch=dispatch, cancelled=cancelled)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        report['reason'] = str(exc)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description='Preview one grasp endpoint through the RealMan JSON bridge.')
    parser.add_argument('--candidate-id', type=int, help='Select a green candidate by ID; default is the largest clearance')
    parser.add_argument('--speed', type=int, default=5, choices=range(1, 101), metavar='1..100')
    parser.add_argument('--mujoco-python', default=MUJOCO_PYTHON)
    parser.add_argument('--output', type=Path, default=REPORT_DIR / 'realman_json_preview.json')
    args = parser.parse_args()
    report = run_probe(args.output, candidate_id=args.candidate_id, speed=args.speed,
                       mujoco_python=args.mujoco_python)
    print(f"{report['status']} {args.output}" + (f" {report['reason']}" if 'reason' in report else ''))
    return 0 if report['status'] in ('PREVIEW', 'REACHED') else 1


if __name__ == '__main__':
    raise SystemExit(main())
