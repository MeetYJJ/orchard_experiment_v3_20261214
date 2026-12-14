#!/usr/bin/env python3
"""Ask MoveIt 2 for a plan to a green MuJoCo grasp and save the joint path."""

import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Pose
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (CollisionObject, Constraints, JointConstraint, MoveItErrorCodes,
                             OrientationConstraint, PositionConstraint)
from rclpy.action import ActionClient
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import JointState, PointCloud2, PointField
from shape_msgs.msg import SolidPrimitive

from planning_model import (ACCELERATION_SCALE, ARM_JOINTS, GROUP, NAMESPACE,
                            ORIENTATION_TOLERANCE_RAD, POSITION_TOLERANCE_M,
                            SIMULATION, TCP, VELOCITY_SCALE)
sys.path.insert(0,str(SIMULATION))
import scene_timing
from scene_versions import assert_current, read_ready

LIVE_SCENE_TTL_S = 2.
MAX_SCENE_REFRESHES = 2
JOINT_GOAL_TOLERANCE_RAD = .0001
PICK_CLOUD_TOPICS = ('/apple/target_cloud', '/apple/obstacle_cloud')


class ObservedTarget:
    """Bind a live plan to the selected ID via the two stamped pick topics."""

    def __init__(self, node, target_id):
        self.target_id = target_id
        self.frames = [{}, {}]
        self.subscriptions = [node.create_subscription(
            PointCloud2, topic, lambda cloud, i=i: self.record(i, cloud), 32)
            for i, topic in enumerate(PICK_CLOUD_TOPICS)]

    def record(self, stream, cloud):
        field = next((f for f in cloud.fields if f.name == 'target_id'), None)
        if (cloud.is_bigendian or not cloud.width or field is None
                or field.datatype != PointField.INT32 or field.count != 1
                or not 0 <= field.offset <= min(cloud.point_step, len(cloud.data)) - 4):
            return
        stamp = cloud.header.stamp.sec * 10**9 + cloud.header.stamp.nanosec
        key = (stamp, cloud.header.frame_id)
        self.frames[stream][key] = struct.unpack_from('<i', cloud.data, field.offset)[0]
        if len(self.frames[stream]) > 32:
            del self.frames[stream][min(self.frames[stream])]

    def matches(self, snapshot):
        stamps, frames = snapshot['source_stamps'], snapshot['source_frames']
        # The bridge stores ROS stamps as doubles. Allow conversion rounding
        # while requiring the two selected-ID messages to match exactly.
        expected_ns = round(stamps[0] * 1e9)
        return any(first_id == self.target_id and self.frames[1].get(key) == self.target_id
                   and frames[0] == frames[1] == key[1] and stamps[0] == stamps[1]
                   and abs(key[0] - expected_ns) <= 512
                   for key, first_id in self.frames[0].items())


@contextmanager
def measured_ms(timings, stage):
    start = time.perf_counter_ns()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0.) + (time.perf_counter_ns() - start) / 1e6


def pose_at(position):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = position
    pose.orientation.w = 1.
    return pose


def controller_goal_for_tcp(target, calibration):
    """Convert a model TCP target to a controller flange target for reporting."""
    from scipy.spatial.transform import Rotation

    tcp_quat = target['quaternion_wxyz']
    tcp_rotation = Rotation.from_quat(tcp_quat[1:] + tcp_quat[:1])
    flange_rotation = tcp_rotation * Rotation.from_quat(calibration['quaternion_xyzw']).inv()
    position = (target['position_m'] - flange_rotation.apply(calibration['xyz_m'])).tolist()
    return dict(frame='base_link', link='robot_end', position_m=position,
                quaternion_xyzw=flange_rotation.as_quat().tolist())


def scene_objects(snapshot):
    frame = snapshot['frame']
    if frame != 'base_link':
        raise ValueError('Planning snapshot must be in base_link')
    def obstacle(name, kind, dimensions, pose):
        obj = CollisionObject(id=name, operation=CollisionObject.ADD)
        obj.header.frame_id = frame
        obj.pose.orientation.w = 1.
        obj.primitives = [SolidPrimitive(type=kind, dimensions=dimensions)]
        obj.primitive_poses = [pose]
        return obj

    objects = [obstacle(f'observed_box_{i}', SolidPrimitive.BOX, [2 * value for value in half], pose_at(center))
               for i, (center, half) in enumerate(snapshot['boxes'])]
    # FCL 0.5 cannot safely build the broad phase for an infinite plane mixed
    # with the observed boxes. A slab covers the arm workspace with the same top face.
    normal = snapshot['ground']['normal']
    ground = pose_at([p - .05 * n for p, n in zip(snapshot['ground']['position'], normal)])
    w = math.sqrt((1. + normal[2]) / 2.)
    ground.orientation.w = w
    ground.orientation.x, ground.orientation.y = -normal[1] / (2 * w), normal[0] / (2 * w)
    objects.append(obstacle('observed_ground', SolidPrimitive.BOX, [4., 4., .1], ground))
    objects.append(obstacle('observed_apple', SolidPrimitive.SPHERE,
                            [snapshot['apple']['radius_m']], pose_at(snapshot['apple']['center_m'])))
    return objects


def build_goal(snapshot, target, start, objects, seconds):
    goal = MoveGroup.Goal()
    request = goal.request
    request.group_name, request.pipeline_id, request.planner_id = GROUP, 'ompl', 'RRTConnect'
    request.start_state.joint_state = start
    request.start_state.is_diff = False
    request.allowed_planning_time = seconds
    request.num_planning_attempts = 1
    request.max_velocity_scaling_factor = VELOCITY_SCALE
    request.max_acceleration_scaling_factor = ACCELERATION_SCALE

    position = PositionConstraint(link_name=TCP, weight=1.)
    position.header.frame_id = snapshot['frame']
    position.constraint_region.primitives = [SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[POSITION_TOLERANCE_M])]
    position.constraint_region.primitive_poses = [pose_at(target['position_m'])]
    orientation = OrientationConstraint(link_name=TCP, weight=1.)
    orientation.header.frame_id = snapshot['frame']
    w, x, y, z = target['quaternion_wxyz']
    orientation.orientation.w, orientation.orientation.x, orientation.orientation.y, orientation.orientation.z = w, x, y, z
    orientation.parameterization = OrientationConstraint.ROTATION_VECTOR
    orientation.absolute_x_axis_tolerance = ORIENTATION_TOLERANCE_RAD
    orientation.absolute_y_axis_tolerance = ORIENTATION_TOLERANCE_RAD
    orientation.absolute_z_axis_tolerance = ORIENTATION_TOLERANCE_RAD
    constraints = Constraints(position_constraints=[position], orientation_constraints=[orientation])
    estimate = target.get('joint_travel_estimate')
    if estimate is not None:
        # Match the collision-screened TCP goal and the selected IK branch.
        constraints.joint_constraints = [
            JointConstraint(joint_name=name, position=math.radians(angle),
                            tolerance_above=JOINT_GOAL_TOLERANCE_RAD,
                            tolerance_below=JOINT_GOAL_TOLERANCE_RAD, weight=1.)
            for name, angle in zip(ARM_JOINTS, estimate['grasp_joint_deg'])
        ]
    request.goal_constraints = [constraints]

    goal.planning_options.plan_only = True
    goal.planning_options.replan = False
    goal.planning_options.look_around = False
    scene = goal.planning_options.planning_scene_diff
    scene.is_diff = scene.robot_state.is_diff = True
    scene.world.collision_objects = objects
    return goal


class ActionTimeout(RuntimeError):
    pass


class DispatchSceneExpired(RuntimeError):
    def __init__(self, details):
        age = details['scene_age_s']
        phase = details['expiration_stage']
        super().__init__(details.get('reason') or
                         f'Live scene expired during {phase}: age={age:.3f}s, limit={LIVE_SCENE_TTL_S:.3f}s')
        self.details = details


def wait(executor, future, timeout, operation):
    executor.spin_until_future_complete(future, timeout_sec=timeout)
    if not future.done():
        raise ActionTimeout(f'MoveIt {operation} timed out')
    return future.result()


def trajectory_data(trajectory, start, joint_goal=()):
    names = list(trajectory.joint_names)
    if len(names) != 6 or set(names) != set(ARM_JOINTS) or not trajectory.points:
        raise ValueError('MoveIt returned an empty or mismatched arm trajectory')
    points = [dict(positions_rad=list(p.positions),
                   time_s=p.time_from_start.sec + p.time_from_start.nanosec * 1e-9,
                   velocities_rad_s=list(p.velocities), accelerations_rad_s2=list(p.accelerations))
              for p in trajectory.points]
    for point in points:
        if len(point['positions_rad']) != len(names) or not all(map(math.isfinite, point['positions_rad'])):
            raise ValueError('MoveIt returned invalid positions')
    times = [point['time_s'] for point in points]
    if times[0] < 0 or any(t <= previous for previous, t in zip(times, times[1:])):
        raise ValueError('MoveIt returned inconsistent trajectory timestamps')
    initial = dict(zip(start.name, start.position))
    if any(abs(initial[name] - value) > .001 for name, value in zip(names, points[0]['positions_rad'])):
        raise ValueError('MoveIt trajectory does not begin at the captured arm state')
    final = dict(zip(names, points[-1]['positions_rad']))
    if any(abs(final[constraint.joint_name] - constraint.position) > JOINT_GOAL_TOLERANCE_RAD + 1e-8
           for constraint in joint_goal):
        raise ValueError('MoveIt trajectory does not end at the selected joint solution')
    return dict(joint_names=names, points=points)


def reap_preparation(process):
    try:
        process.wait(timeout=2.)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def prepare_snapshot(args, captured_after, workers):
    if args.cached_target_id is not None:
        return read_ready(args.cached_target_id, allow_replay=args.cached_replay,
                          require_current=args.real_target_id is not None)
    command = [args.mujoco_python, str(Path(__file__).with_name('prepare_grasp_request.py'))]
    if args.reduced_candidate_grid:
        command.append('--reduced-candidate-grid')
    if args.replay:
        command += ['--replay', '--scene', str(args.replay[0]), '--joints', str(args.replay[1])]
    if captured_after is not None:
        command += ['--captured-after', str(captured_after)]
    stderr = workers.enter_context(tempfile.TemporaryFile(mode='w+b'))
    with scene_timing.span('mujoco_child_spawn') as child:
        process = workers.enter_context(subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr))
        child['child_pid'] = process.pid
    workers.callback(reap_preparation, process)
    # The single flushed JSON line is complete before the MuJoCo process tears down.
    with scene_timing.span('preparation_subprocess', phase_kind='child_result_wait') as child:
        with ThreadPoolExecutor(max_workers=1) as reader:
            try:
                raw = reader.submit(process.stdout.readline).result(timeout=15.)
            except BaseException as exc:
                if process.poll() is None:
                    process.kill()
                if isinstance(exc, FutureTimeout):
                    raise subprocess.TimeoutExpired(command, 15.) from exc
                raise
        child.update(child_pid=process.pid, stdout_bytes=len(raw))
    if not raw:
        stderr.seek(0)
        lines = stderr.read().decode(errors='replace').strip().splitlines()
        raise ValueError(lines[-1] if lines else 'MuJoCo candidate preparation failed')
    with scene_timing.span('prepared_output_decode'):
        snapshot = json.loads(raw)
    if 'expiration_stage' in snapshot:
        raise DispatchSceneExpired(snapshot)
    return snapshot


def plan(node, executor, client, args, report):
    # The isolated move_group monitors its own measured-state topic.
    publisher = node.create_publisher(JointState, f'/{NAMESPACE}/joint_states', 1)
    start = None

    def publish_start():
        if start is not None:
            start.header.stamp = node.get_clock().now().to_msg()
            publisher.publish(start)

    timer = node.create_timer(.05, publish_start)
    snapshot = None
    captured_after = args.captured_after
    tried = set()
    workers = ExitStack()
    target_observation = (ObservedTarget(node, args.real_target_id)
                          if args.real_target_id is not None and args.cached_target_id is None else None)
    timings = report.setdefault('timings_ms', {})
    try:
        while len(tried) < args.candidates:
            try:
                if snapshot is None:
                    with measured_ms(timings, 'prepare'):
                        snapshot = prepare_snapshot(args, captured_after, workers)
                    start = JointState(name=snapshot['start_joint_names'], position=snapshot['start_rad_m'])
                    original = snapshot['validation_input']['scene_snapshot']
                    if snapshot['tcp_link'] != TCP:
                        raise ValueError('Candidate scene uses a different grasp reference')
                    if target_observation is not None:
                        deadline = time.monotonic() + .2
                        while not target_observation.matches(original) and time.monotonic() < deadline:
                            executor.spin_once(timeout_sec=.01)
                        if not target_observation.matches(original):
                            raise DispatchSceneExpired(dict(
                                expiration_stage='selected apple ID and cloud stamp matching',
                                scene_age_s=time.monotonic() - snapshot['captured_monotonic'],
                                captured_monotonic=snapshot['captured_monotonic'],
                                reason=f'Selected apple ID {args.real_target_id} has no matching stamped cloud pair',
                                source_stamps=snapshot['source_stamps']))
                    if args.real_target_id is not None:
                        from scipy.spatial.transform import Rotation

                        calibration = args.controller_calibration
                        configured_axes = Rotation.from_quat(calibration['quaternion_xyzw'])
                        model_tcp = snapshot['model_end_to_tcp']
                        model_axes = Rotation.from_matrix(model_tcp['rotation'])
                        axis_delta = (configured_axes.inv() * model_axes).as_rotvec()
                        if sum(angle * angle for angle in axis_delta) > 1e-12:
                            raise ValueError('GUI TCP axis calibration differs from the MuJoCo/MoveIt reference')
                        report['controller_tcp_calibration'] = calibration
                        report['model_robot_end_to_tcp'] = model_tcp
                        translation_error = math.dist(calibration['xyz_m'], model_tcp['xyz_m'])
                        report['tcp_calibration'] = dict(translation_error_m=translation_error,
                                                         matches=translation_error <= .001)
                    tags = scene_timing.snapshot_tags(original) if scene_timing.enabled() else {}
                    with measured_ms(timings, 'request_build'), scene_timing.span('moveit_scene_message_build', **tags) as packed:
                        objects = scene_objects(snapshot)
                        packed['collision_objects'] = len(objects)
                    report.update(scene_version=snapshot.get('scene_version'), target_id=snapshot.get('target_id'),
                                  source_stamps=snapshot['source_stamps'], replay=snapshot['replay'],
                                  joint_stamp_ns=snapshot['joint_stamp_ns'], candidate_count=len(snapshot['goals']),
                                  scene_box_count=len(snapshot['boxes']), planner='ompl/RRTConnect')
                    if scene_timing.enabled():
                        scene_timing.emit('moveit_scene_snapshot', **tags,
                                          source_snapshot_hash=scene_timing.snapshot_hash(original),
                                          collision_scene_sha256=snapshot['validation_input']['collision_scene_sha256'],
                                          joint_stamp_ns=snapshot['joint_stamp_ns'], candidate_count=len(snapshot['goals']),
                                          source_capture_monotonic_s=original.get('received_monotonic'), apple=snapshot['apple'])
                target = next((goal for goal in snapshot['goals'] if goal['candidate_id'] not in tried), None)
                if target is None:
                    break
                candidate = dict(candidate_id=target['candidate_id'], **tags)
                with measured_ms(timings, 'request_build'), scene_timing.span('moveit_goal_build', **candidate):
                    pregrasp = None
                    if snapshot.get('scene_version'):
                        if args.real_target_id is not None:
                            assert_current(snapshot)
                        pregrasp = dict(target, position_m=target['pregrasp_position_m'])
                        estimate = target.get('joint_travel_estimate')
                        if estimate is not None:
                            pregrasp['joint_travel_estimate'] = dict(estimate, grasp_joint_deg=estimate['pregrasp_joint_deg'])
                    goal = build_goal(snapshot, pregrasp or target, start, objects, args.seconds)
                with scene_timing.span('T11_moveit_goal_ack', phase_kind='action_transport_and_server_wait', **candidate):
                    check_started_ns = time.perf_counter_ns() if scene_timing.enabled() else None
                    dispatch_started_ns = time.monotonic_ns()
                    age = (None if snapshot['replay'] or snapshot.get('scene_version')
                           else dispatch_started_ns / 1e9 - snapshot['captured_monotonic'])
                    if check_started_ns is not None:
                        check_ended_ns = time.perf_counter_ns()
                    if age is not None and not 0 <= age <= LIVE_SCENE_TTL_S:
                        if check_started_ns is not None:
                            scene_timing.emit('dispatch_ttl_guard', check_started_ns, end_ns=check_ended_ns,
                                              age_s=age, expired=True, **candidate)
                        scene_timing.check_age('before_moveit_request', age, LIVE_SCENE_TTL_S, **candidate)
                        raise DispatchSceneExpired(dict(expiration_stage='MoveIt dispatch preparation', scene_age_s=age,
                                                        captured_monotonic=snapshot['captured_monotonic'],
                                                        source_stamps=snapshot['source_stamps']))
                    attempt = dict(candidate_id=target['candidate_id'], clearance_m=target['clearance_m'],
                                   source_stamps=snapshot['source_stamps'], joint_stamp_ns=snapshot['joint_stamp_ns'],
                                   scene_age_at_dispatch_s=age)
                    tried.add(target['candidate_id'])
                    report['attempts'].append(attempt)
                    age_at_send = (time.monotonic_ns() / 1e9 - snapshot['captured_monotonic']
                                   if check_started_ns is not None and age is not None else None)
                    send_started_ns = time.perf_counter_ns() if check_started_ns is not None else None
                    submitted = False
                    with measured_ms(timings, 'moveit_round_trip'):
                        try:
                            future = client.send_goal_async(goal)
                            submitted = True
                        finally:
                            if send_started_ns is not None:
                                send_ended_ns = time.perf_counter_ns()
                                scene_timing.emit('dispatch_ttl_guard', check_started_ns, end_ns=check_ended_ns,
                                                  age_s=age, expired=False, **candidate)
                                scene_timing.emit('moveit_action_submit', send_started_ns, end_ns=send_ended_ns,
                                                  source_age_s=age, source_age_at_send_s=age_at_send,
                                                  submitted=submitted, **candidate)
                                if age is not None:
                                    scene_timing.check_age('before_moveit_request', age, LIVE_SCENE_TTL_S, **candidate)
                                scene_timing.emit('moveit_dispatch_enter', send_started_ns, **candidate,
                                                  end_ns=send_started_ns, planner='ompl/RRTConnect', source_age_s=age,
                                                  plan_only=goal.planning_options.plan_only,
                                                  ik_time_status='not exposed by MoveGroup action')
                        handle = wait(executor, future, 3., 'goal acknowledgement')
            except DispatchSceneExpired as exc:
                refreshes = report.setdefault('scene_refreshes', [])
                refreshes.append(exc.details)
                if args.replay or len(refreshes) > MAX_SCENE_REFRESHES:
                    raise RuntimeError(f'{exc}; scene refresh limit reached ({MAX_SCENE_REFRESHES})') from exc
                scene_timing.emit('planning_scene_refresh', retry=len(refreshes), **exc.details)
                captured_after = max(captured_after if captured_after is not None else -math.inf,
                                     exc.details['captured_monotonic'])
                snapshot = start = None
                continue
            if not handle.accepted:
                attempt['reason'] = 'Action rejected'
                continue
            result_future = handle.get_result_async()
            try:
                with measured_ms(timings, 'moveit_round_trip'), scene_timing.span(
                        'T11_moveit_result_wait', phase_kind='queue_compute_and_transport', **candidate):
                    response = wait(executor, result_future, args.seconds + 6., 'planning result')
            except ActionTimeout:
                wait(executor, handle.cancel_goal_async(), 3., 'cancellation acknowledgement')
                wait(executor, result_future, 5., 'terminal result after cancellation')
                raise
            result = response.result
            if math.isfinite(result.planning_time) and result.planning_time >= 0.:
                timings['moveit_reported_plan'] = timings.get('moveit_reported_plan', 0.) + 1000. * result.planning_time
            code = result.error_code.val
            scene_timing.emit('moveit_response_received',**candidate,moveit_error_code=code,
                              action_status=response.status,moveit_reported_planning_s=result.planning_time,
                              source_age_s=None if snapshot['replay'] else time.monotonic()-snapshot['captured_monotonic'])
            attempt.update(moveit_error_code=code, action_status=response.status, planning_time_s=result.planning_time)
            if response.status != GoalStatus.STATUS_SUCCEEDED or code != MoveItErrorCodes.SUCCESS:
                continue
            try:
                with measured_ms(timings, 'trajectory_check'), scene_timing.span('T13_trajectory_verify',**candidate) as verified:
                    joint_goal = goal.request.goal_constraints[0].joint_constraints
                    trajectory = trajectory_data(result.planned_trajectory.joint_trajectory, start, joint_goal)
                    verified['waypoint_count']=len(trajectory['points'])
                if pregrasp is not None:
                    trajectory = append_grasp_segment(executor, client, args, snapshot, target,
                                                      start, objects, trajectory, attempt, timings)
            except (ValueError, ActionTimeout) as exc:
                attempt['reason'] = str(exc)
                continue
            report.update(status='PLANNED', selected=target, start_rad_m=list(start.position), trajectory=trajectory,
                          validation_input=snapshot['validation_input'])
            if args.real_target_id is not None:
                report['controller_flange_goal'] = controller_goal_for_tcp(target, args.controller_calibration)
            return
        raise RuntimeError('No collision-checked MoveIt path for the attempted green candidates')
    finally:
        node.destroy_timer(timer)
        workers.close()


def append_grasp_segment(executor, client, args, snapshot, target, start, objects, pre, attempt, timings):
    last = dict(zip(pre['joint_names'], pre['points'][-1]['positions_rad']))
    middle = JointState(name=start.name, position=[last.get(name, value) for name, value in zip(start.name, start.position)])
    with measured_ms(timings, 'request_build'):
        goal = build_goal(snapshot, target, middle, objects, args.seconds)
    with measured_ms(timings, 'moveit_round_trip'):
        handle = wait(executor, client.send_goal_async(goal), 3., 'grasp goal acknowledgement')
        if not handle.accepted:
            raise ValueError('MoveIt rejected the grasp segment')
        pending = handle.get_result_async()
        try:
            response = wait(executor, pending, args.seconds + 6., 'grasp segment')
        except ActionTimeout:
            wait(executor, handle.cancel_goal_async(), 3., 'grasp segment cancellation')
            wait(executor, pending, 5., 'grasp segment terminal result')
            raise
    result = response.result
    if math.isfinite(result.planning_time) and result.planning_time >= 0.:
        timings['moveit_reported_plan'] = timings.get('moveit_reported_plan', 0.) + 1000. * result.planning_time
    attempt['grasp_segment'] = dict(moveit_error_code=result.error_code.val, action_status=response.status,
                                    planning_time_s=result.planning_time)
    if response.status != GoalStatus.STATUS_SUCCEEDED or result.error_code.val != MoveItErrorCodes.SUCCESS:
        raise ValueError('MoveIt did not find a collision-checked grasp segment')
    arm = trajectory_data(result.planned_trajectory.joint_trajectory, middle, goal.request.goal_constraints[0].joint_constraints)
    order = [arm['joint_names'].index(name) for name in pre['joint_names']]
    join = pre['points'][-1]
    # Keep the phase boundary stopped on both sides of the join.
    join['velocities_rad_s'] = [0.] * len(order)
    join['accelerations_rad_s2'] = [0.] * len(order)
    offset = join['time_s'] - arm['points'][0]['time_s']
    for point in arm['points'][1:]:
        point['time_s'] += offset
        for field in ('positions_rad', 'velocities_rad_s', 'accelerations_rad_s2'):
            if point[field]:
                point[field] = [point[field][i] for i in order]
        pre['points'].append(point)
    attempt['pregrasp_end_time_s'] = join['time_s']
    return pre


def stop_planner(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=3.)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_planner(args, report):
    context = Context()
    with ExitStack() as cleanup:
        rclpy.init(context=context)
        cleanup.callback(rclpy.shutdown, context=context)
        node = rclpy.create_node('orchard_grasp_planner', context=context)
        cleanup.callback(node.destroy_node)
        executor = SingleThreadedExecutor(context=context)
        cleanup.callback(executor.shutdown)
        executor.add_node(node)
        cleanup.callback(executor.remove_node, node)
        client = ActionClient(node, MoveGroup, f'/{NAMESPACE}/move_action')
        cleanup.callback(client.destroy)
        with scene_timing.span('moveit_server_discovery',phase_kind='ros_wait') as availability:
            ready=client.wait_for_server(timeout_sec=1. if args.start_server else 5.)
            availability['ready']=ready
        if not ready:
            if not args.start_server:
                raise RuntimeError('MoveIt plan-only action missing. Start plan_only.launch.py first.')
            ros2 = shutil.which('ros2')
            if ros2 is None:
                raise RuntimeError('ROS2 Foxy environment is missing ros2')
            launch = Path(__file__).with_name('plan_only.launch.py')
            process = subprocess.Popen([ros2, 'launch', str(launch)], start_new_session=True)
            cleanup.callback(stop_planner, process)
            deadline = time.monotonic() + 15.
            with scene_timing.span('moveit_server_startup',phase_kind='child_process_and_discovery_wait'):
                while not client.wait_for_server(timeout_sec=.25):
                    if process.poll() is not None:
                        raise RuntimeError('MoveIt plan-only launcher exited')
                    if time.monotonic() >= deadline:
                        raise RuntimeError('MoveIt plan-only action failed to start')
        plan(node, executor, client, args, report)


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as temporary:
        json.dump(report, temporary, indent=2, allow_nan=False)
    os.replace(temporary.name, path)


def verify_real_trajectory(args, report):
    """Audit the actual returned trajectory against its archived scene."""
    saved = args.output.with_name(args.output.stem + '_moveit_raw.json')
    validation = args.output.with_name(args.output.stem + '_validation')
    save_report(saved, report)
    validation.mkdir(parents=True, exist_ok=True)
    with (validation / 'process.log').open('w') as log:
        with measured_ms(report['timings_ms'], 'continuous_trajectory_check'):
            result = subprocess.run([args.mujoco_python, str(Path(__file__).with_name('retime_trajectory.py')),
                                     '--plan', str(saved), '--output', str(validation)],
                                    stdout=log, stderr=subprocess.STDOUT, timeout=60., check=False)
    report['continuous_validation'] = dict(directory=str(validation), status='PASS' if not result.returncode else 'NOT_PASSED',
                                           return_code=result.returncode)
    if result.returncode:
        raise RuntimeError(f'MoveIt returned a trajectory, but continuous validation did not pass: {validation}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mujoco-python', default=str(Path.home() / 'miniconda3/bin/python'))
    parser.add_argument('--output', type=Path, default=SIMULATION / 'runtime/moveit_plan.json')
    parser.add_argument('--replay', nargs=2, metavar=('SCENE_JSON', 'JOINTS_JSON'), type=Path)
    parser.add_argument('--candidates', type=int, default=3, help='Maximum ranked candidates attempted')
    parser.add_argument('--reduced-candidate-grid', action='store_true', help='Use the reduced MuJoCo simulation grid')
    parser.add_argument('--seconds', type=float, default=4., help='Planning budget per candidate')
    parser.add_argument('--captured-after', type=float, help='Only use RGB-D captured after target confirmation')
    parser.add_argument('--start-server', action='store_true', help='Start the isolated plan-only server if unavailable')
    parser.add_argument('--timing-target-id',type=int,help='GUI target identity for timing logs')
    parser.add_argument('--cached-target-id', type=int, help='Read the resident scene and candidate cache')
    parser.add_argument('--cached-replay', action='store_true', help='Permit a cache from archived data for offline tests')
    parser.add_argument('--real-target-id', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--controller-calibration', help=argparse.SUPPRESS)
    parser.add_argument('--gui-click-perf-ns', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.candidates < 1 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('--candidates and --seconds must be positive')
    if args.real_target_id is not None and args.cached_target_id is not None and args.real_target_id != args.cached_target_id:
        parser.error('Real target and cache target must match')
    if args.cached_replay and (args.cached_target_id is None or args.real_target_id is not None):
        parser.error('--cached-replay requires an offline cached target')
    if args.real_target_id is not None and (args.replay or args.real_target_id < 0):
        parser.error('--real-target-id requires a non-negative ID and live input')
    if args.real_target_id is not None:
        try:
            calibration = json.loads(args.controller_calibration)
            xyz, quaternion = calibration['xyz_m'], calibration['quaternion_xyzw']
            if (calibration['parent_frame'] != 'robot_end' or calibration['child_frame'] != TCP
                    or len(xyz) != 3 or len(quaternion) != 4 or not all(map(math.isfinite, xyz + quaternion))
                    or abs(sum(value * value for value in quaternion) - 1.) > 1e-6):
                raise ValueError('invalid controller TCP transform')
        except (KeyError, TypeError, ValueError) as exc:
            parser.error(f'The real planning route requires its GUI TCP calibration: {exc}')
        args.controller_calibration = calibration

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    report = dict(status='PLANNING', plan_only=True, tcp_link=TCP, attempts=[], timings_ms={}, real_target_id=args.real_target_id,
                  gui_click_perf_ns=args.gui_click_perf_ns)
    if os.environ.get('ORCHARD_SHADOW_DIR') and not scene_timing.enabled():
        os.environ['ORCHARD_TIMING_DIR'] = os.environ['ORCHARD_SHADOW_DIR']
    planning_id=scene_timing.new_plan()
    if planning_id:
        report['planning_id']=planning_id
        if args.gui_click_perf_ns is not None:
            scene_timing.emit('gui_plan_click', args.gui_click_perf_ns, end_ns=args.gui_click_perf_ns,
                              target_id=args.timing_target_id)
        scene_timing.emit('planning_started',target_id=args.timing_target_id,replay=bool(args.replay),
                          captured_after=args.captured_after,wall_clock_ns=time.time_ns())
    save_report(args.output, report)
    try:
        with measured_ms(report['timings_ms'], 'total'), scene_timing.span('planning_process',replay=bool(args.replay)):
            run_planner(args, report)
            if args.real_target_id is not None:
                verify_real_trajectory(args, report)
                if report.get('scene_version'):
                    try:
                        assert_current(report)
                    except ValueError as exc:
                        report['execution_scene_check'] = dict(status='BLOCKED', detail=str(exc))
                    else:
                        report['execution_scene_check'] = dict(status='PASS')
    except KeyboardInterrupt:
        report.update(status='FAILED', reason='MuJoCo planning cancelled')
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report['status'] = 'FAILED'
        report['reason'] = str(exc)
    save_report(args.output, report)
    scene_timing.emit('planning_finished',outcome=report['status'],reason=report.get('reason'),
                      attempts=len(report['attempts']))
    print(f"{report['status']} {args.output}")
    if report['status'] != 'PLANNED':
        parser.exit(1, report['reason'] + '\n')


if __name__ == '__main__':
    main()
