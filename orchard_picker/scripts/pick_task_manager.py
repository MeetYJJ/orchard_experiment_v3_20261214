#!/usr/bin/env python3
import json
import math
import struct
import threading
import time

import numpy as np
import rclpy
import tf2_geometry_msgs  # noqa: F401 - registers geometry message transforms
import tf2_ros
from geometry_msgs.msg import Point, PointStamped, Pose, PoseStamped, Quaternion
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.time import Time
from rcl_interfaces.msg import SetParametersResult
from std_msgs.msg import Bool, Empty, Int32, String
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray
from apple_interfaces.msg import ApplePositionArray
from std_srvs.srv import Trigger

try:
    from rclpy.qos import DurabilityPolicy
except ImportError:  # ROS2 Foxy compatibility
    from rclpy.qos import QoSDurabilityPolicy as DurabilityPolicy

from orchard_picker.protocol import quaternion_from_euler
from simulation.mujoco.scene_versions import MAX_START_CHANGE_RAD, TARGET, read_message
from simulation.mujoco.pick_snapshots import (
    PICK_ACTIVE, claim_pick_candidate, read_pick_candidate, release_pick_candidate,
)
from orchard_picker.srv import (
    GetArmState,
    GripperPick,
    GripperRelease,
    MoveJ,
    MovePose,
    PickApple,
)


def _transient_local_durability():
    if hasattr(DurabilityPolicy, "TRANSIENT_LOCAL"):
        return DurabilityPolicy.TRANSIENT_LOCAL
    return DurabilityPolicy.RMW_QOS_POLICY_DURABILITY_TRANSIENT_LOCAL


class PickTaskManager(Node):
    _PICK_CLOUD_BUFFER_SIZE = 8
    _PICK_CLOUD_WAIT_S = 1.0

    # Joint origins and limits are taken directly from the supplied
    # rm_63_b_description.urdf.  Keeping the small FK chain here avoids adding
    # a second robot-control dependency merely for the Z safety guard.
    _JOINT_CHAIN = (
        ((0.0, 0.0, 0.172), (0.0, 0.0, 0.0), (-3.107, 3.107)),
        ((-0.086, 0.0, 0.0), (-1.5708, -1.5708, 0.0), (-3.107, 3.107)),
        ((0.38, 0.0, -0.00030011), (0.0, 0.0, 1.5708), (-3.107, 2.531)),
        ((0.067482, -0.405, -0.00051458), (1.5708, 0.0, 0.0), (-3.107, 3.107)),
        ((0.0, 0.0, 0.0), (1.5708, 0.0, 3.1416), (-3.107, 3.107)),
        ((-0.0015175, 0.115, 0.00081415), (1.5708, 0.0, 3.1416), (-6.283, 6.283)),
    )

    def __init__(self):
        super().__init__("pick_task_manager")
        self.callback_group = ReentrantCallbackGroup()

        self.base_frame = self._param("base_frame", "base_link")
        self.use_tf = bool(self._param("use_tf", True))
        self.target_timeout = float(self._param("target_timeout", 2.0))
        self.target_use_latest_tf = bool(self._param("target_use_latest_tf", True))
        self.clear_target_on_success = bool(self._param("clear_target_on_success", True))
        self.clear_target_on_failure = bool(self._param("clear_target_on_failure", False))
        self.transform_timeout = float(self._param("transform_timeout", 0.5))
        self.service_call_timeout = float(self._param("service_call_timeout", 90.0))
        # A controller trajectory acknowledgement can mean that a command was
        # accepted, not that the TCP has physically settled at its target.
        # Verify the measured arm state before allowing the next action.
        self.motion_verify_timeout = float(
            self._param("motion_verify_timeout", 20.0)
        )
        self.motion_position_tolerance = float(
            self._param("motion_position_tolerance_m", 0.005)
        )
        self.motion_orientation_tolerance_deg = float(
            self._param("motion_orientation_tolerance_deg", 2.0)
        )
        if not 0.0 < self.motion_orientation_tolerance_deg <= 180.0:
            raise ValueError("motion_orientation_tolerance_deg must be in (0, 180]")
        self.home_joint_tolerance = float(
            self._param("home_joint_tolerance_deg", 1.0)
        )
        self.dry_run = bool(self._param("dry_run", True))
        self.robot_end_frame = self._param("robot_end_frame", "robot_end")
        self.max_robot_end_tf_age = float(
            self._param("max_robot_end_tf_age", 1.0)
        )

        self.approach_vector = self._normalized(
            self._param("approach_vector_base", [1.0, 0.0, 0.0])
        )
        self.approach_along_gripper_axis = bool(
            self._param("approach_along_gripper_axis", True)
        )
        self.use_current_gripper_orientation = bool(
            self._param("use_current_gripper_orientation", True)
        )
        self.approach_distance = float(self._param("approach_distance", 0.05))
        self.retreat_distance = float(self._param("retreat_distance", 0.05))
        self.candidate_count = int(self._param("candidate_count", 8))
        self.candidate_step_deg = float(self._param("candidate_step_deg", 45.0))
        self.candidate_clearance = float(self._param("candidate_obstacle_clearance_m", 0.03))
        self.candidate_swept_radius = float(self._param("candidate_swept_radius_m", 0.01))
        self.gripper_j6_reference_deg = float(self._param("gripper_j6_reference_deg", 117.0))
        self.gripper_opening_m = float(self._param("gripper_opening_m", 0.07))
        self.gripper_finger_thickness_m = float(self._param("gripper_finger_thickness_m", 0.008))
        self.grasp_offset = [float(v) for v in self._param("grasp_offset_base", [0.0, 0.0, 0.0])]
        self.gripper_tip_rpy = [
            float(v)
            for v in self._param(
                "gripper_tip_rpy_rad", [2.555, -0.397, 3.048]
            )
        ]
        self.gripper_length_to_tip = float(
            self._param("gripper_length_to_tip_m", 0.158)
        )
        self.flange_adapter_length = float(
            self._param("flange_adapter_length_m", 0.010)
        )
        if self.gripper_length_to_tip < 0.0 or self.flange_adapter_length < 0.0:
            raise ValueError("gripper and flange adapter lengths must be non-negative")
        self.gripper_tcp_xyz = self._three_finite_values(
            self._param(
                "gripper_tcp_xyz_m",
                [
                    0.0,
                    0.0,
                    self.gripper_length_to_tip + self.flange_adapter_length,
                ],
            ),
            "gripper_tcp_xyz_m",
        )
        self.gripper_tcp_rpy_deg = self._three_finite_values(
            self._param("gripper_tcp_rpy_deg", [0.0, 0.0, 0.0]),
            "gripper_tcp_rpy_deg",
        )
        self.gripper_tcp_quaternion = quaternion_from_euler(
            *[math.radians(value) for value in self.gripper_tcp_rpy_deg]
        )

        self.min_axis_endpoint_z = float(
            self._param("min_axis_endpoint_z_m", 0.010)
        )
        if not math.isfinite(self.min_axis_endpoint_z) or self.min_axis_endpoint_z < 0.0:
            raise ValueError("min_axis_endpoint_z_m must be a non-negative finite value")

        self.workspace_min = [float(v) for v in self._param("workspace_min", [0.05, -0.50, 0.02])]
        self.workspace_max = [float(v) for v in self._param("workspace_max", [0.80, 0.50, 0.80])]
        self.enforce_workspace_limits = bool(
            self._param("enforce_workspace_limits", False)
        )
        self.home_joint_deg = [
            float(v)
            for v in self._param(
                "home_joint_deg",
                [-0.267, -26.516, 101.196, -159.288, -98.282, 210.182],
            )
        ]
        self._validate_home_joint_values(self.home_joint_deg)
        self._check_axis_endpoint_z(self.home_joint_deg, "configured Home")

        self.movej_p_speed = int(self._param("movej_p_speed", 8))
        self.movel_speed = int(self._param("movel_speed", 5))
        self.home_speed = int(self._param("home_speed", 8))
        self.twist_speed = int(self._param("twist_speed", 5))
        self.blend_radius = int(self._param("blend_radius", 0))

        self.gripper_release_speed = int(self._param("gripper_release_speed", 300))
        self.gripper_pick_speed = int(self._param("gripper_pick_speed", 150))
        self.gripper_pick_force = int(self._param("gripper_pick_force", 150))

        self.twist_joint_index = int(self._param("twist_joint_index", 5))
        self.twist_delta_deg = float(self._param("twist_delta_deg", 45.0))
        self.twist_min_deg = float(self._param("twist_min_deg", -360.0))
        self.twist_max_deg = float(self._param("twist_max_deg", 360.0))
        self.enable_twist = bool(self._param("enable_twist", False))
        # Complete the configured sequence by default: retreat, Home, release.
        self.stop_after_grasp = bool(self._param("stop_after_grasp", False))
        self.sleep_after_release = float(self._param("sleep_after_release", 0.5))
        self.sleep_after_grip = float(self._param("sleep_after_grip", 0.3))
        self.gripper_settle_time = float(self._param("gripper_settle_time", 1.0))
        self.sleep_after_twist = float(self._param("sleep_after_twist", 0.2))

        self.return_home_on_failure = bool(self._param("return_home_on_failure", False))
        self.release_on_failure = bool(self._param("release_on_failure", False))

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.latest_target_base = None
        self.latest_target_stamp = None
        self.latest_target_received_monotonic = None
        self.latest_target_source_frame = ""
        self.latest_target_source_point = None
        self.latest_target_kind = None
        self.selected_target_id = -1
        self.selection_revision = 0
        self._apple_pick_needs_confirmation = False
        self.last_seen_target_ids = set()
        self.auto_mode = False
        self.auto_waiting = False
        self._marker_snapshot_id = None
        self._last_cloud_diag_log = 0.0
        self.lock = threading.RLock()
        self.pick_cloud_ready = threading.Condition(self.lock)
        self.pick_cloud_frames = {}
        self.pick_cloud_after_ns = None
        self.waiting_for_pick_clouds = False
        self.active = False
        self._plan_only_active = False
        self._locked_pick = None
        self._safety_stop_reason = None
        self.abort_requested = False
        self._pending_stop_calls = 0
        self._driver_connected = False
        self._driver_heartbeat = 0.0
        self._safety_state_future = None
        self.add_on_set_parameters_callback(self._on_parameters_set)

        latched_qos = QoSProfile(depth=1)
        latched_qos.durability = _transient_local_durability()
        self.state_pub = self.create_publisher(String, "~/state", latched_qos)
        self.active_pub = self.create_publisher(Bool, "~/active", latched_qos)
        # Expose the already validated Camera -> Base result to operator UIs.
        # The GUI must not duplicate hand-eye or TF calculations.
        self.target_base_pub = self.create_publisher(
            PointStamped, "~/target_base", 10
        )
        self.reset_ids_pub = self.create_publisher(Empty, "/apple/reset_ids", 10)
        self.select_target_pub = self.create_publisher(Int32, "/apple/select_target_id", 10)
        marker_qos = QoSProfile(depth=1)
        marker_qos.durability = _transient_local_durability()
        self.grasp_candidate_pub = self.create_publisher(
            MarkerArray, "~/grasp_candidates", marker_qos
        )
        self.target_cloud_points = []
        self.obstacle_cloud_points = []
        self.target_cloud_frame = ""
        self.obstacle_cloud_frame = ""
        self.target_cloud_stamp = None
        self.obstacle_cloud_stamp = None

        pose_topic = self._param("target_pose_topic", "/apple/target_pose")
        point_topic = self._param("target_point_topic", "/apple/target_point")
        self.create_subscription(
            PoseStamped,
            pose_topic,
            self._pose_target_cb,
            1,
            callback_group=self.callback_group,
        )
        self.create_subscription(
            PointStamped,
            point_topic,
            self._point_target_cb,
            1,
            callback_group=self.callback_group,
        )
        self.create_subscription(
            ApplePositionArray, "/apple_positions", self._apple_positions_cb, 10,
            callback_group=self.callback_group,
        )
        self.create_subscription(
            Int32, "/apple/select_target_id", self._select_target_id_cb, 10,
            callback_group=self.callback_group,
        )
        self.create_subscription(PointCloud2, "/apple/target_cloud", self._target_cloud_cb, 2, callback_group=self.callback_group)
        self.create_subscription(PointCloud2, "/apple/obstacle_cloud", self._obstacle_cloud_cb, 2, callback_group=self.callback_group)

        self._connect_services()
        self.create_timer(
            0.20, self._safety_monitor_tick, callback_group=self.callback_group
        )
        self.create_timer(
            0.20, self._candidate_marker_tick, callback_group=self.callback_group
        )

        self.create_service(Trigger, "~/run_once", self.handle_run_once, callback_group=self.callback_group)
        self.create_service(PickApple, "~/pick_apple", self.handle_pick_apple, callback_group=self.callback_group)
        self.create_service(Trigger, "~/auto_pick", self.handle_auto_pick, callback_group=self.callback_group)
        self.create_service(Trigger, "~/start", self.handle_start, callback_group=self.callback_group)
        self.create_service(Trigger, "~/abort", self.handle_abort, callback_group=self.callback_group)
        self.create_service(Trigger, "~/home", self.handle_home, callback_group=self.callback_group)

        self.start_on_target = bool(self._param("start_on_target", False))
        if self.start_on_target:
            self.get_logger().warning("抓取需要检查过的候选身份，请通过 GUI 显式提交")
        self.get_logger().info(
            "tool center: xyz_m={} rpy_deg={}; min_axis_z={:.3f} m; dry_run={}".format(
                self._format_point(self.gripper_tcp_xyz),
                self._format_point(self.gripper_tcp_rpy_deg),
                self.min_axis_endpoint_z,
                self.dry_run,
            )
        )
        self._set_state("IDLE")

    def _param(self, name, default):
        self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def _connect_services(self):
        prefix = self._param("driver_ns", "/rm_json_bridge")
        wait_for_driver = bool(self._param("wait_for_driver", True))
        service_names = {
            "get_state": prefix + "/get_arm_state",
            "movej": prefix + "/movej",
            "movej_p": prefix + "/movej_p",
            "movel": prefix + "/movel",
            "gripper_release": prefix + "/gripper_release",
            "gripper_pick": prefix + "/gripper_pick",
            "stop": prefix + "/stop",
        }

        self.get_state_srv = self.create_client(
            GetArmState, service_names["get_state"], callback_group=self.callback_group
        )
        self.movej_srv = self.create_client(MoveJ, service_names["movej"], callback_group=self.callback_group)
        self.movej_p_srv = self.create_client(
            MovePose, service_names["movej_p"], callback_group=self.callback_group
        )
        self.movel_srv = self.create_client(MovePose, service_names["movel"], callback_group=self.callback_group)
        self.gripper_release_srv = self.create_client(
            GripperRelease, service_names["gripper_release"], callback_group=self.callback_group
        )
        self.gripper_pick_srv = self.create_client(
            GripperPick, service_names["gripper_pick"], callback_group=self.callback_group
        )
        self.stop_srv = self.create_client(
            Trigger, service_names["stop"], callback_group=self.callback_group
        )
        connected_qos = QoSProfile(depth=1)
        connected_qos.durability = _transient_local_durability()
        self.create_subscription(Bool, prefix + "/connected", self._driver_connected_cb,
                                 connected_qos, callback_group=self.callback_group)

        if wait_for_driver:
            for name, client in (
                (service_names["get_state"], self.get_state_srv),
                (service_names["movej"], self.movej_srv),
                (service_names["movej_p"], self.movej_p_srv),
                (service_names["movel"], self.movel_srv),
                (service_names["gripper_release"], self.gripper_release_srv),
                (service_names["gripper_pick"], self.gripper_pick_srv),
                (service_names["stop"], self.stop_srv),
            ):
                while rclpy.ok() and not client.wait_for_service(timeout_sec=1.0):
                    self.get_logger().info("Waiting for service {}".format(name))

    def _driver_connected_cb(self, message):
        with self.lock:
            self._driver_connected = bool(message.data)
            self._driver_heartbeat = time.monotonic()

    def _pose_target_cb(self, msg):
        self._accept_target(msg, "pose")

    def _point_target_cb(self, msg):
        with self.lock:
            if self.selected_target_id < 0:
                return
        self._accept_target(msg, "point")

    def _apple_positions_cb(self, msg):
        with self.lock:
            self.last_seen_target_ids = {int(apple.id) for apple in msg.apples}
            if self.active and not (self.auto_mode or self.waiting_for_pick_clouds):
                return
            selected = self.selected_target_id
            if self.waiting_for_pick_clouds and selected not in self.last_seen_target_ids:
                self.pick_cloud_ready.notify_all()
        if selected >= 0 and selected not in self.last_seen_target_ids:
            self.get_logger().warning("Selected apple ID {} is temporarily missing".format(selected))

    def _select_target_id_cb(self, msg):
        target_id = int(msg.data)
        with self.lock:
            if self.abort_requested or (self.active and not self.auto_mode):
                self.get_logger().warning("Cannot change apple target while picker is active or stopping")
                return
            self.selected_target_id = target_id
            self.selection_revision += 1
            self._apple_pick_needs_confirmation = target_id < 0
            self.latest_target_base = None
            self.latest_target_received_monotonic = None
            self.pick_cloud_frames.clear()
            self.pick_cloud_after_ns = self.get_clock().now().nanoseconds if target_id >= 0 else None
        self._delete_grasp_candidates()
        self.get_logger().info("Operator selected apple ID {}".format(target_id))

    @staticmethod
    def _cloud_points(msg):
        step = int(msg.point_step)
        return [struct.unpack_from('<fff', msg.data, offset)
                for offset in range(0, len(msg.data) - 11, step)]

    @staticmethod
    def _cloud_target_id(msg):
        field = next((field for field in msg.fields if field.name == "target_id"), None)
        if (field is None or field.datatype != PointField.INT32 or field.count != 1
                or msg.is_bigendian or field.offset + 4 > min(msg.point_step, len(msg.data))):
            return None
        return struct.unpack_from("<i", msg.data, field.offset)[0]

    def _target_cloud_cb(self, msg):
        points = self._cloud_points(msg)
        with self.lock:
            self.target_cloud_points = points
            self.target_cloud_frame = msg.header.frame_id
            self.target_cloud_stamp = msg.header.stamp
            self._record_pick_cloud("target", msg.header, points, self._cloud_target_id(msg))
        if time.monotonic() - self._last_cloud_diag_log >= 1.0:
            self.get_logger().info("[GRASP] cloud input target_points={} frame={} obstacle_points={} obstacle_frame={}".format(
                len(self.target_cloud_points), self.target_cloud_frame,
                len(self.obstacle_cloud_points), self.obstacle_cloud_frame))
            self._last_cloud_diag_log = time.monotonic()

    def _obstacle_cloud_cb(self, msg):
        points = self._cloud_points(msg)
        with self.lock:
            self.obstacle_cloud_points = points
            self.obstacle_cloud_frame = msg.header.frame_id
            self.obstacle_cloud_stamp = msg.header.stamp
            self._record_pick_cloud("obstacles", msg.header, points, self._cloud_target_id(msg))

    def _record_pick_cloud(self, kind, header, points, target_id):
        """Called under self.lock. Match the selected apple, exposure and frame."""
        stamp_ns = header.stamp.sec * 1000000000 + header.stamp.nanosec
        if (self.pick_cloud_after_ns is None or stamp_ns <= self.pick_cloud_after_ns
                or target_id != self.selected_target_id or not header.frame_id or not points):
            return
        key = (stamp_ns, header.frame_id)
        pair = self.pick_cloud_frames.setdefault(key, {})
        pair[kind] = points
        if len(self.pick_cloud_frames) > self._PICK_CLOUD_BUFFER_SIZE:
            del self.pick_cloud_frames[min(self.pick_cloud_frames)]
        if len(pair) == 2:
            self.pick_cloud_ready.notify_all()

    def _obstacles_in_base(self):
        """Return a bounded obstacle sample in base_link for geometric checking."""
        with self.lock:
            points = list(self.obstacle_cloud_points)
            frame = self.obstacle_cloud_frame
        if not points:
            return []
        if not frame or frame == self.base_frame:
            return points
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame, frame, Time(),
                timeout=Duration(seconds=self.transform_timeout))
            t = transform.transform.translation
            q = transform.transform.rotation
            return [
                [p[0] + 0.0, p[1] + 0.0, p[2] + 0.0]
                for p in (self._transform_point_values(point, t, q) for point in points)
            ]
        except Exception as exc:
            self.get_logger().warning("candidate obstacle transform unavailable: {}".format(exc))
            return []

    def _target_points_in_base(self):
        with self.lock:
            points = list(self.target_cloud_points)
            frame = self.target_cloud_frame
        if not points:
            return []
        if not frame or frame == self.base_frame:
            return points
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame, frame, Time(),
                timeout=Duration(seconds=self.transform_timeout))
            t = transform.transform.translation
            q = transform.transform.rotation
            return [self._transform_point_values(point, t, q) for point in points]
        except Exception as exc:
            self.get_logger().warning("candidate target transform unavailable: {}".format(exc))
            return []

    def _transform_point_values(self, point, translation, rotation):
        rotated = self._rotate_vector_by_quaternion(point, (rotation.x, rotation.y, rotation.z, rotation.w))
        return [rotated[0] + translation.x, rotated[1] + translation.y, rotated[2] + translation.z]

    @staticmethod
    def _point_segment_distances(points, start, end):
        start = np.asarray(start, dtype=np.float64)
        direction = np.asarray(end, dtype=np.float64) - start
        length_sq = np.sum(direction * direction)
        if length_sq < 1e-12:
            return np.sqrt(np.sum((points - start) ** 2, axis=1))
        fraction = np.sum((points - start) * direction, axis=1) / length_sq
        closest = start + np.clip(fraction, 0.0, 1.0)[:, None] * direction
        return np.sqrt(np.sum((points - closest) ** 2, axis=1))

    def _pick_clouds_at_capture(self):
        started = time.monotonic()
        deadline = started + self._PICK_CLOUD_WAIT_S
        with self.pick_cloud_ready:
            self.waiting_for_pick_clouds = True
            try:
                while True:
                    self._check_abort()
                    if self.selected_target_id not in self.last_seen_target_ids:
                        raise RuntimeError("等待同步点云期间，已确认的苹果离开视野")
                    now = self.get_clock().now()
                    max_age_ns = self.target_timeout * 1e9
                    eligible = [key for key, pair in self.pick_cloud_frames.items()
                                if len(pair) == 2 and now.nanoseconds >= key[0]
                                and (max_age_ns <= 0 or now.nanoseconds - key[0] <= max_age_ns)]
                    if eligible:
                        stamp_ns, frame = max(eligible)
                        pair = self.pick_cloud_frames[stamp_ns, frame]
                        target, obstacles = pair["target"], pair["obstacles"]
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        self.get_logger().warning(
                            "[PICK CLOUD] sync timeout: target_stamp={} obstacle_stamp={}".format(
                                self.target_cloud_stamp, self.obstacle_cloud_stamp))
                        raise RuntimeError("1 秒内未收到已确认苹果的同帧目标点云和环境点云")
                    self.pick_cloud_ready.wait(remaining)
            finally:
                self.waiting_for_pick_clouds = False
        captured = Time(nanoseconds=stamp_ns, clock_type=now.clock_type)
        self._check_pick_cloud_age(captured)

        if any(not all(map(math.isfinite, point)) for points in (target, obstacles) for point in points):
            raise RuntimeError("抓取点云含无效坐标")
        if frame != self.base_frame:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame, frame, captured, timeout=Duration(seconds=self.transform_timeout))
            t, q = tf.transform.translation, tf.transform.rotation
            target = [self._transform_point_values(point, t, q) for point in target]
            obstacles = [self._transform_point_values(point, t, q) for point in obstacles]
        self.get_logger().info(
            "[PICK CLOUD] matched stamp_ns={} frame={} target_points={} obstacle_points={} elapsed_ms={:.1f}".format(
                stamp_ns, frame, len(target), len(obstacles), (time.monotonic() - started) * 1000))

        return captured, (target, obstacles)

    def _check_pick_cloud_age(self, captured):
        age = (self.get_clock().now() - captured).nanoseconds / 1e9
        if not captured.nanoseconds or age < 0 or (self.target_timeout > 0 and age > self.target_timeout):
            raise RuntimeError("抓取点云已过期或时间戳无效")

    def _select_safe_candidate(self, target, base_orientation, clouds=None):
        """Screen tool-roll candidates using the approximate finger sweeps."""
        if clouds is None:
            target_points, obstacles = self._target_points_in_base(), self._obstacles_in_base()
        else:
            target_points, obstacles = clouds
        screen_started = time.perf_counter_ns()
        # Vision has already separated the target from the environment. Keep
        # the published environment points around the apple in this check.
        obstacle_points = np.asarray(obstacles, dtype=np.float64).reshape(-1, 3)
        if not len(obstacle_points) or not np.isfinite(obstacle_points).all():
            raise RuntimeError("环境障碍点云缺失或坐标无效，无法进行抓取候选碰撞初筛")
        obstacle_input_ready = time.perf_counter_ns()
        if hasattr(base_orientation, "orientation"):
            base_quaternion = self._pose_quaternion(base_orientation)
        else:
            base_quaternion = (
                base_orientation.x,
                base_orientation.y,
                base_orientation.z,
                base_orientation.w,
            )
        candidates = []
        fixed_approach = self._normalized(
            self._rotate_vector_by_quaternion([0.0, 0.0, 1.0], base_quaternion)
        )
        required_clearance = self.candidate_clearance + self.candidate_swept_radius
        for index in range(max(1, self.candidate_count)):
            angle = math.radians(index * self.candidate_step_deg)
            # Keep the feed axis fixed. Tool roll specifies a Cartesian target,
            # while the controller's IK would determine the actual joint angles.
            approach = fixed_approach
            orientation = self._quaternion_message(
                self._quaternion_multiply(
                    base_quaternion,
                    self._quaternion_axis_angle([0.0, 0.0, 1.0], angle)))
            tip_poses, end_poses = self._build_pick_poses(target, orientation, approach)
            center_segments = ((self._pose_point(tip_poses[0]), self._pose_point(tip_poses[1])),
                               (self._pose_point(tip_poses[1]), self._pose_point(tip_poses[2])))
            # The two fingers sweep parallel paths on either side of the
            # approach centerline. Their separation is the opening width.
            # The finger opening axis must come from this candidate's actual
            # wrist orientation. Using the fixed approach vector here would
            # make every J6 candidate test the same finger sweep.
            lateral = self._normalized(
                self._rotate_vector_by_quaternion(
                    [1.0, 0.0, 0.0], self._pose_quaternion(tip_poses[1])))
            finger_offset = self.gripper_opening_m * 0.5 + self.gripper_finger_thickness_m * 0.5
            segments = []
            for start, end in center_segments:
                for sign in (-1.0, 1.0):
                    offset = [sign * finger_offset * lateral[i] for i in range(3)]
                    segments.append(
                        ([start[i] + offset[i] for i in range(3)],
                         [end[i] + offset[i] for i in range(3)])
                    )
                segments.append((start, end))
            clearance = float("inf")
            collision_support = 0
            for start, end in segments:
                distances = self._point_segment_distances(obstacle_points, start, end)
                clearance = float(np.fmin.reduce(distances, initial=clearance))
                # Count obstacle/segment pairs as before, including when one
                # obstacle intersects multiple swept segments.
                collision_support += int(np.count_nonzero(distances < required_clearance))
            # Require several nearby obstacle samples before rejecting a path.
            # This suppresses isolated depth speckles while retaining solid
            # obstacle surfaces.
            safe = collision_support < 3
            self.get_logger().info("[GRASP] tool-roll candidate {} deg clearance={:.3f} m status={}".format(
                index * self.candidate_step_deg, clearance,
                "SCREEN_PASS" if safe else "BLOCKED"))
            candidates.append((safe, clearance, index, orientation, approach, tip_poses, end_poses))
        self.get_logger().info(
            "[GRASP TIMING] obstacle_input_ms={:.1f} candidates_ms={:.1f} obstacle_points={}".format(
                (obstacle_input_ready - screen_started) / 1e6,
                (time.perf_counter_ns() - obstacle_input_ready) / 1e6, len(obstacle_points)))
        safe_candidates = [candidate for candidate in candidates if candidate[0]]
        if not safe_candidates:
            best = max(candidates, key=lambda candidate: candidate[1])
            raise RuntimeError("{} 个候选均未通过夹爪扫掠初筛，最佳净空 {:.3f} m，邻近判定距离 {:.3f} m".format(
                len(candidates), best[1], required_clearance))
        # Rank only candidates that passed screening. Prefer the smaller roll
        # and use clearance to break ties between equally large rotations.
        selected = min(
            safe_candidates,
            key=lambda candidate: (
                abs(math.remainder(candidate[2] * self.candidate_step_deg, 360.0)),
                -candidate[1],
            ),
        )
        self.get_logger().info(
            "[GRASP] strategy={} plane={} angle={} deg, target_points={}, obstacle_points={}, "
            "finger_opening={:.3f} m, finger_thickness={:.3f} m, safety={:.3f} m".format(
                "multi-plane-finger-clearance",
                "tool-roll",
                selected[2] * self.candidate_step_deg,
                len(target_points), len(obstacles), self.gripper_opening_m,
                self.gripper_finger_thickness_m, self.candidate_swept_radius))
        self.get_logger().info("[GRASP] selected tool roll {:.1f} deg, approximate clearance={:.3f} m".format(
            math.remainder(selected[2] * self.candidate_step_deg, 360.0), selected[1]))
        self.get_logger().info("[GRASP] selected_tip_grasp={} selected_approach={} selected_quaternion={}".format(
            self._format_point(self._pose_point(selected[5][1])),
            self._format_point(selected[4]),
            self._format_quaternion(selected[5][1])))
        return selected[3], selected[4], selected[5], selected[6], selected[2]

    def _candidate_marker_tick(self):
        request = read_message(TARGET)
        try:
            snapshot, _ = read_pick_candidate(request.get("target_id"), request.get("request_id"))
        except (OSError, ValueError):
            with self.lock:
                if self._marker_snapshot_id is not None:
                    self._delete_grasp_candidates()
            return
        with self.lock:
            if snapshot["target_id"] != self.selected_target_id or snapshot["snapshot_id"] == self._marker_snapshot_id:
                return
            if read_message(PICK_ACTIVE).get("snapshot_id") != snapshot["snapshot_id"]:
                return
            markers = MarkerArray()
            stamp = self.get_clock().now().to_msg()
            goals = snapshot["goals"][:8]
            for index in range(8):
                marker = Marker()
                marker.header.frame_id = snapshot["frame"]
                marker.header.stamp = stamp
                marker.ns = "grasp_candidates"
                marker.id = index
                if index < len(goals):
                    goal = goals[index]
                    marker.type = Marker.ARROW
                    marker.action = Marker.ADD
                    marker.points = [Point(x=x, y=y, z=z) for x, y, z in
                                     (goal["pregrasp_position_m"], goal["position_m"])]
                    marker.scale.x, marker.scale.y, marker.scale.z = (0.006, 0.012, 0.018)
                    marker.color.r, marker.color.g, marker.color.b, marker.color.a = (0.1, 0.8, 1.0, 1.0)
                else:
                    marker.action = Marker.DELETE
                markers.markers.append(marker)
            self.grasp_candidate_pub.publish(markers)
            self._marker_snapshot_id = snapshot["snapshot_id"]
            self.get_logger().debug("[MARKERS] committed snapshot {} displayed {}".format(
                self._marker_snapshot_id, len(goals)))

    def _delete_grasp_candidates(self):
        self._marker_snapshot_id = None
        markers = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for index in range(8):
            marker = Marker()
            marker.header.frame_id = self.base_frame
            marker.header.stamp = stamp
            marker.ns = "grasp_candidates"
            marker.id = index
            marker.action = Marker.DELETE
            markers.markers.append(marker)
        self.grasp_candidate_pub.publish(markers)
        self.get_logger().debug("[MARKERS] Cleared candidate display")

    def _accept_target(self, msg, kind):
        # The current task has already locked its target.  Ignore subsequent
        # camera frames while the arm is moving; transforming them is both
        # unnecessary and can produce stale-TF warning spam.
        stamp = msg.header.stamp
        source_frame = msg.header.frame_id
        with self.lock:
            if self.active and not (self.auto_mode and self.auto_waiting):
                return False
            if self.selected_target_id < 0:
                return False
            selected = self.selected_target_id
            revision = self.selection_revision
            if ((stamp.sec or stamp.nanosec) and self.latest_target_base is not None
                    and self.latest_target_stamp == stamp and self.latest_target_source_frame == source_frame):
                return False
        try:
            source_point = self._target_message_point(msg, kind)
            target_base = self._target_message_to_base_point(msg, kind)
        except Exception as exc:
            self.get_logger().warning("Rejected apple target: {}".format(exc))
            return False

        with self.lock:
            if (self.selected_target_id != selected or self.selection_revision != revision
                    or (self.active and not (self.auto_mode and self.auto_waiting))):
                return False
            if ((stamp.sec or stamp.nanosec) and self.latest_target_base is not None
                    and self.latest_target_stamp == stamp and self.latest_target_source_frame == source_frame):
                return False
            self.latest_target_base = target_base
            self.latest_target_stamp = msg.header.stamp
            self.latest_target_received_monotonic = time.monotonic()
            self.latest_target_source_frame = msg.header.frame_id
            self.latest_target_source_point = source_point
            self.latest_target_kind = kind

        target_message = PointStamped()
        target_message.header.stamp = self.get_clock().now().to_msg()
        target_message.header.frame_id = self.base_frame
        target_message.point.x = float(target_base[0])
        target_message.point.y = float(target_base[1])
        target_message.point.z = float(target_base[2])
        self.target_base_pub.publish(target_message)

        self.get_logger().debug(
            "[VISION] Apple observation in {} from {}: x={:.4f}, y={:.4f}, z={:.4f}".format(
                self.base_frame,
                msg.header.frame_id or self.base_frame,
                target_base[0],
                target_base[1],
                target_base[2],
            )
        )
        return True

    def handle_run_once(self, _req, resp):
        resp.message = "请通过 GUI 提交包含确认请求、场景版本和候选 ID 的 PickApple 请求"
        return resp

    handle_auto_pick = handle_start = handle_run_once

    def _require_driver(self):
        with self.lock:
            if not self._driver_connected or not 0. <= time.monotonic() - self._driver_heartbeat <= 8.:
                raise RuntimeError("RealMan JSON 控制器未连接")
        required = (self.get_state_srv, self.movej_p_srv, self.movel_srv, self.gripper_release_srv,
                    self.gripper_pick_srv, self.stop_srv)
        if not self.stop_after_grasp:
            required += (self.movej_srv,)
        if not all(client.service_is_ready() for client in required):
            raise RuntimeError("RealMan JSON 抓取服务不可用")

    def handle_pick_apple(self, req, resp):
        resp.dry_run = self.dry_run
        with self.lock:
            if self.abort_requested:
                resp.message = "当前任务正在停止，结束后请重新确认苹果"
                return resp
            if self._apple_pick_needs_confirmation:
                resp.message = "请重新确认苹果目标"
                return resp
            if not req.request_id or not req.scene_version or not req.snapshot_id or req.candidate_id < 0 or req.target_id < 0:
                resp.message = "缺少确认请求、场景版本、候选 ID 或快照标识"
                return resp
            if req.target_id != self.selected_target_id or req.target_id not in self.last_seen_target_ids:
                resp.message = "指定苹果未确认或已离开视野"
                return resp
            if not self._claim_active(plan_only=True):
                resp.message = "抓取节点已有任务在运行"
                return resp
        started = time.perf_counter_ns()
        timings = {}
        try:
            self._set_state("VALIDATING_PICK")
            resp.success, resp.message = self._execute_json_pick(req, timings)
        finally:
            timings["total"] = (time.perf_counter_ns() - started) / 1e6
            resp.stages = list(timings)
            resp.durations_ms = list(timings.values())
            try:
                release_pick_candidate(req.snapshot_id)
            except OSError as exc:
                self.get_logger().error("清理任务候选锁定记录失败：{}".format(exc))
            finally:
                self._release_active()
        self.get_logger().info("[JSON PICK] target={} request={} scene={} candidate={} snapshot={} success={} dry_run={}".format(
            req.target_id, req.request_id, req.scene_version, req.candidate_id, req.snapshot_id, resp.success, resp.dry_run))
        return resp

    def _begin_stop(self, state):
        # Called under self.lock so an abort and motion dispatch cannot cross.
        self.abort_requested = True
        self._pending_stop_calls += 1
        self.selected_target_id = -1
        self._apple_pick_needs_confirmation = True
        self.pick_cloud_ready.notify_all()
        self._set_state(state)

    def _finish_abort_if_idle(self):
        if self.abort_requested and not self.active and not self._pending_stop_calls:
            self.abort_requested = False
            self._set_state("IDLE")

    def _send_stop(self):
        try:
            return self._call_service(self.stop_srv, Trigger.Request(),
                                      timeout=min(5.0, self.service_call_timeout))
        finally:
            with self.lock:
                self._pending_stop_calls -= 1
                self._finish_abort_if_idle()

    def handle_abort(self, _req, resp):
        with self.lock:
            self._begin_stop("ABORT_REQUESTED")
        try:
            result = self._send_stop()
            resp.success = bool(result.success)
            resp.message = result.message
        except Exception as exc:
            resp.message = "已请求中止当前任务，控制器停止指令失败：{}".format(exc)
        return resp

    def _request_safety_stop(self, *, locked_pick=None, state_future=None, reason=None):
        with self.lock:
            if not self.active or self._plan_only_active or self.abort_requested:
                return
            if locked_pick is not None and self._locked_pick is not locked_pick:
                return
            if state_future is not None and self._safety_state_future is not state_future:
                return
            self._safety_stop_reason = reason
            self._begin_stop("SAFETY_STOP")
        try:
            result = self._send_stop()
            if not result.success:
                self.get_logger().error("控制器停止指令失败：{}".format(result.message))
        except Exception as exc:
            self.get_logger().error("发送停止指令失败：{}".format(exc))

    def handle_home(self, _req, resp):
        if self.dry_run:
            resp.success = False
            resp.message = "home motion is disabled while dry_run=true"
            return resp
        if not self._claim_active():
            resp.success = False
            resp.message = "picker is already active"
            return resp
        try:
            self._set_state("HOME")
            home_ok, home_message = self._home()
            if not home_ok:
                self._set_state("FAILED")
                resp.success = False
                resp.message = home_message
                return resp
            self._set_state("RELEASE_GRIPPER")
            release_ok, release_message = self._gripper_release()
            if not release_ok:
                self._set_state("FAILED")
                resp.success = False
                resp.message = "Home reached, but gripper release failed: {}".format(
                    release_message
                )
                return resp
            self._set_state("IDLE")
            resp.success = True
            resp.message = "Home reached and gripper opened"
            return resp
        finally:
            self._release_active()

    def _claim_active(self, *, plan_only=False):
        with self.lock:
            if self.active or self.abort_requested:
                return False
            self.active = True
            self._plan_only_active = plan_only
            self._safety_stop_reason = None
            self.active_pub.publish(Bool(data=True))
            return True

    def _release_active(self):
        with self.lock:
            self.active = False
            self._plan_only_active = False
            self._locked_pick = None
            self._safety_stop_reason = None
            self._safety_state_future = None
            self.active_pub.publish(Bool(data=False))
            self._finish_abort_if_idle()

    def _check_pick_target(self, req):
        self._check_abort()
        request = read_message(TARGET)
        if request.get("preview_only") is True:
            raise RuntimeError("请先确认苹果目标")
        with self.lock:
            if (self._apple_pick_needs_confirmation or req.target_id != self.selected_target_id
                    or req.target_id not in self.last_seen_target_ids
                    or request.get("target_id") != req.target_id or request.get("request_id") != req.request_id):
                raise RuntimeError("抓取请求已改变或目标已离开视野")

    def _read_bound_pick(self, req):
        self._check_pick_target(req)
        return claim_pick_candidate(req.target_id, req.request_id, scene_version=req.scene_version,
                                    candidate_id=req.candidate_id, snapshot_id=req.snapshot_id)

    def _verify_pick_start(self, plan):
        self._require_driver()
        state = self._get_checked_arm_state()
        expected = np.asarray(plan.get("start_rad_m", [])[:6], dtype=float)
        actual = np.radians(np.asarray(state.joint_deg, dtype=float))
        if (expected.shape != (6,) or actual.shape != (6,) or not np.isfinite(expected).all()
                or not np.isfinite(actual).all() or np.max(np.abs(actual - expected)) > MAX_START_CHANGE_RAD):
            raise RuntimeError("实时六轴反馈与候选起点不匹配")
        self._check_axis_endpoint_z(state.joint_deg, "JSON pick start")

    def _json_pick_poses(self, goal):
        poses = []
        w, x, y, z = goal["quaternion_wxyz"]
        quaternion = self._quaternion_message((x, y, z, w))
        with self.lock:
            for key in ("pregrasp_position_m", "position_m"):
                point = goal[key]
                pose = self._robot_end_pose_for_tip_pose(self._make_tip_pose(point, quaternion))
                self._check_workspace(point, key)
                self._check_workspace(self._pose_point(pose), key + " robot_end")
                self._check_robot_end_z(pose, key)
                poses.append(pose)
        return poses

    def _execute_json_pick(self, req, timings):
        activated = False

        def step(state, action):
            started = time.perf_counter_ns()
            try:
                self._require_driver()
                self._step(state, action)
            finally:
                timings[state.lower()] = (time.perf_counter_ns() - started) / 1e6

        try:
            self._require_driver()
            plan, goal = self._read_bound_pick(req)
            pregrasp, grasp = self._json_pick_poses(goal)
            if not self.stop_after_grasp:
                self._validate_home_joint_values(self.home_joint_deg)
                self._check_axis_endpoint_z(self.home_joint_deg, "Home target")
            self._verify_pick_start(plan)
            self._check_abort()
            if self.dry_run:
                self._set_state("DRY_RUN_DONE")
                return True, "JSON 候选 #{} 复核通过，未发送运动命令".format(req.candidate_id)

            with self.lock:
                self._check_abort()
                self._locked_pick = req, plan
                self._plan_only_active = False
            activated = True
            step("OPEN_GRIPPER", self._gripper_release)
            if self.sleep_after_release > 0.:
                time.sleep(self.sleep_after_release)

            # Verify the measured start again, using the same pinned payload.
            self._verify_pick_start(plan)
            step("MOVE_PRE_GRASP", lambda: self._move_pose(self.movej_p_srv, pregrasp, self.movej_p_speed))
            step("MOVE_GRASP", lambda: self._move_pose(self.movel_srv, grasp, self.movel_speed))
            step("CLOSE_GRIPPER", self._gripper_pick)
            settle = max(self.sleep_after_grip, self.gripper_settle_time)
            if settle > 0.:
                self._set_state("GRIPPER_SETTLE")
                time.sleep(settle)
                self._check_abort()
            if self.stop_after_grasp:
                with self.lock:
                    self._check_abort()
                    self._locked_pick = None
                self._set_state("GRASPED_HOLDING")
                return True, "JSON 候选 #{} 已到位并闭爪".format(req.candidate_id)
            step("RETREAT", lambda: self._move_pose(self.movel_srv, pregrasp, self.movel_speed))
            step("HOME", self._home)
            step("RELEASE_GRIPPER", self._gripper_release)
            with self.lock:
                self._check_abort()
                self._locked_pick = None
            if self.clear_target_on_success:
                self._clear_locked_target()
            self._set_state("DONE")
            return True, "JSON 候选 #{} 已完成进给、闭爪、回撤和回初始位".format(req.candidate_id)
        except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
            if activated and not self.abort_requested:
                self._request_safety_stop(reason=str(exc))
            elif not self.abort_requested:
                self._set_state("FAILED")
            detail = str(exc)
            with self.lock:
                stop_reason = self._safety_stop_reason
            if stop_reason and stop_reason != detail:
                detail = "安全停止：{}（随后返回：{}）".format(stop_reason, detail)
            self.get_logger().error("RealMan JSON pickup failed: {}".format(detail))
            return False, detail

    def _failure_recovery(self):
        if self.return_home_on_failure:
            ok, message = self._home()
            self.get_logger().warning("Failure recovery home: {} {}".format(ok, message))
        if self.release_on_failure:
            ok, message = self._gripper_release()
            self.get_logger().warning("Failure recovery release: {} {}".format(ok, message))

    def _step(self, state, action):
        self._check_abort()
        self._set_state(state)
        ok, message = action()
        if not ok:
            raise RuntimeError("{} failed: {}".format(state, message))

    def _check_abort(self):
        with self.lock:
            if self.abort_requested:
                raise RuntimeError("aborted by user")

    def _get_target_in_base(self):
        with self.lock:
            target = None if self.latest_target_base is None else list(self.latest_target_base)
            received = self.latest_target_received_monotonic

        if target is None:
            raise RuntimeError("no locked apple target has been received")
        if (
            self.target_timeout > 0.0
            and received is not None
            and time.monotonic() - received > self.target_timeout
        ):
            raise RuntimeError(
                "locked apple target is stale: {:.2f}s".format(
                    time.monotonic() - received
                )
            )

        return target

    def _target_message_to_base_point(self, target, kind):
        stamp = target.header.stamp
        if self.target_timeout > 0.0 and (stamp.sec != 0 or stamp.nanosec != 0):
            age = (self.get_clock().now() - Time.from_msg(stamp)).nanoseconds / 1e9
            if age > self.target_timeout:
                raise RuntimeError("apple target is stale: {:.2f}s".format(age))

        if not self.use_tf or target.header.frame_id in ("", self.base_frame):
            return self._target_message_point(target, kind)

        self._check_robot_end_tf_freshness()
        target_for_tf = self._copy_target_with_stamp(target, kind, use_latest=self.target_use_latest_tf)
        try:
            transformed = self.tf_buffer.transform(
                target_for_tf,
                self.base_frame,
                timeout=Duration(seconds=self.transform_timeout),
            )
        except Exception as exc:
            raise RuntimeError("failed to transform target to {}: {}".format(self.base_frame, exc))

        if kind == "pose":
            return [
                transformed.pose.position.x,
                transformed.pose.position.y,
                transformed.pose.position.z,
            ]
        return [transformed.point.x, transformed.point.y, transformed.point.z]

    def _check_robot_end_tf_freshness(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame,
                self.robot_end_frame,
                Time(),
                timeout=Duration(seconds=self.transform_timeout),
            )
        except Exception as exc:
            raise RuntimeError(
                "failed to read dynamic TF {} -> {}: {}".format(
                    self.base_frame, self.robot_end_frame, exc
                )
            )
        stamp = transform.header.stamp
        if stamp.sec == 0 and stamp.nanosec == 0:
            raise RuntimeError(
                "dynamic TF {} -> {} has no timestamp".format(
                    self.base_frame, self.robot_end_frame
                )
            )
        age = (self.get_clock().now() - Time.from_msg(stamp)).nanoseconds / 1e9
        if self.max_robot_end_tf_age > 0.0 and age > self.max_robot_end_tf_age:
            raise RuntimeError(
                "dynamic TF {} -> {} is stale: {:.3f}s > {:.3f}s".format(
                    self.base_frame,
                    self.robot_end_frame,
                    age,
                    self.max_robot_end_tf_age,
                )
            )
        if age < -0.1:
            raise RuntimeError(
                "dynamic TF {} -> {} is {:.3f}s in the future".format(
                    self.base_frame, self.robot_end_frame, -age
                )
            )

    @staticmethod
    def _target_message_point(target, kind):
        point = target.pose.position if kind == "pose" else target.point
        return [point.x, point.y, point.z]

    @staticmethod
    def _copy_target_with_stamp(target, kind, use_latest):
        if kind == "pose":
            copied = PoseStamped()
            copied.pose = target.pose
        else:
            copied = PointStamped()
            copied.point = target.point
        copied.header.frame_id = target.header.frame_id
        copied.header.stamp = Time().to_msg() if use_latest else target.header.stamp
        return copied

    def _clear_locked_target(self):
        self._delete_grasp_candidates()
        with self.lock:
            self.latest_target_base = None
            self.latest_target_stamp = None
            self.latest_target_received_monotonic = None
            self.latest_target_source_frame = ""
            self.latest_target_source_point = None
            self.latest_target_kind = None

    def _check_workspace(self, point, label="target"):
        if not self.enforce_workspace_limits:
            return
        for i, axis in enumerate(("x", "y", "z")):
            if point[i] < self.workspace_min[i] or point[i] > self.workspace_max[i]:
                raise RuntimeError(
                    "{} {}={} outside workspace [{}, {}]".format(
                        label, axis, point[i], self.workspace_min[i], self.workspace_max[i]
                    )
                )

    @staticmethod
    def _three_finite_values(values, label):
        result = [float(value) for value in values]
        if len(result) != 3 or not all(math.isfinite(value) for value in result):
            raise ValueError("{} must contain three finite values".format(label))
        return result

    def _validate_home_joint_values(self, values):
        joints = [float(value) for value in values]
        if len(joints) != len(self._JOINT_CHAIN):
            raise ValueError("home_joint_deg must contain six values")
        if not all(math.isfinite(value) for value in joints):
            raise ValueError("home_joint_deg must contain only finite values")
        for index, (joint_deg, (_xyz, _rpy, limits_rad)) in enumerate(
            zip(joints, self._JOINT_CHAIN)
        ):
            lower_deg = math.degrees(limits_rad[0])
            upper_deg = math.degrees(limits_rad[1])
            if joint_deg < lower_deg or joint_deg > upper_deg:
                raise ValueError(
                    "J{}={:.4f} deg is outside URDF limit [{:.4f}, {:.4f}] deg".format(
                        index + 1, joint_deg, lower_deg, upper_deg
                    )
                )

    @staticmethod
    def _matrix_multiply(first, second):
        return [
            [
                sum(first[row][index] * second[index][column] for index in range(3))
                for column in range(3)
            ]
            for row in range(3)
        ]

    @staticmethod
    def _matrix_vector(rotation, vector):
        return [
            sum(rotation[row][column] * vector[column] for column in range(3))
            for row in range(3)
        ]

    @staticmethod
    def _rpy_rotation(rpy):
        roll, pitch, yaw = [float(value) for value in rpy]
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        return [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]

    @staticmethod
    def _z_rotation(angle):
        cosine, sine = math.cos(angle), math.sin(angle)
        return [
            [cosine, -sine, 0.0],
            [sine, cosine, 0.0],
            [0.0, 0.0, 1.0],
        ]

    def _axis_endpoints(self, joint_deg):
        joints = [float(value) for value in joint_deg]
        if len(joints) != len(self._JOINT_CHAIN):
            raise RuntimeError("arm state must contain six joint values")
        if not all(math.isfinite(value) for value in joints):
            raise RuntimeError("arm state contains a non-finite joint value")

        position = [0.0, 0.0, 0.0]
        rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        endpoints = []
        for joint_value, (origin_xyz, origin_rpy, _limits) in zip(
            joints, self._JOINT_CHAIN
        ):
            translated = self._matrix_vector(rotation, origin_xyz)
            position = [position[index] + translated[index] for index in range(3)]
            rotation = self._matrix_multiply(
                rotation, self._rpy_rotation(origin_rpy)
            )
            endpoints.append(tuple(position))
            rotation = self._matrix_multiply(
                rotation, self._z_rotation(math.radians(joint_value))
            )
        return endpoints

    def _check_axis_endpoint_z(self, joint_deg, label="arm"):
        endpoints = self._axis_endpoints(joint_deg)
        violations = [
            (index + 1, point[2])
            for index, point in enumerate(endpoints)
            if point[2] < self.min_axis_endpoint_z
        ]
        if violations:
            details = ", ".join(
                "J{} axis z={:.4f} m".format(index, height)
                for index, height in violations
            )
            raise RuntimeError(
                "{} violates minimum axis height {:.4f} m: {}".format(
                    label, self.min_axis_endpoint_z, details
                )
            )
        return endpoints

    def _check_robot_end_z(self, pose, label="robot_end"):
        height = float(pose.position.z)
        if not math.isfinite(height):
            raise RuntimeError("{} z is not finite".format(label))
        if height < self.min_axis_endpoint_z:
            raise RuntimeError(
                "{} z={:.4f} m is below minimum {:.4f} m".format(
                    label, height, self.min_axis_endpoint_z
                )
            )

    def _safety_monitor_tick(self):
        with self.lock:
            if not self.active or self._plan_only_active or self.abort_requested:
                return
            locked_pick = self._locked_pick
        if locked_pick is not None:
            req, _ = locked_pick
            try:
                self._require_driver()
            except (OSError, RuntimeError, ValueError) as exc:
                self.get_logger().error(
                    "JSON pick connection safety stop: {} [request={} candidate={} snapshot={}]".format(
                        exc, req.request_id, req.candidate_id, req.snapshot_id))
                self._request_safety_stop(locked_pick=locked_pick, reason=str(exc))
                return
        if not self.get_state_srv.service_is_ready():
            return

        with self.lock:
            if (not self.active or self._plan_only_active or self.abort_requested
                    or self._locked_pick is not locked_pick):
                return
            future = self._safety_state_future
            if future is None:
                self._safety_state_future = self.get_state_srv.call_async(GetArmState.Request())
                return
            if not future.done():
                return
        try:
            state = future.result()
            if state is None or not state.success or int(state.err) != 0:
                return
            self._check_axis_endpoint_z(state.joint_deg, "live arm state")
        except Exception as exc:
            # A missing state sample is handled by the normal connection
            # monitor.  Only an explicit height violation triggers a stop.
            if "violates minimum axis height" not in str(exc):
                return
            self.get_logger().error("Axis-height safety stop: {}".format(exc))
            self._request_safety_stop(state_future=future, reason=str(exc))
        finally:
            with self.lock:
                if self._safety_state_future is future:
                    self._safety_state_future = None

    def _on_parameters_set(self, parameters):
        speed_attributes = {
            "movej_p_speed": "movej_p_speed",
            "movel_speed": "movel_speed",
            "home_speed": "home_speed",
        }
        updates = {}
        try:
            for parameter in parameters:
                attribute = speed_attributes.get(parameter.name)
                if attribute is not None:
                    value = int(parameter.value)
                    if value < 1 or value > 100:
                        raise ValueError(
                            "{} must be in [1, 100]".format(parameter.name)
                        )
                    updates[attribute] = value
                elif parameter.name == "home_joint_deg":
                    home = [float(value) for value in parameter.value]
                    self._validate_home_joint_values(home)
                    self._check_axis_endpoint_z(home, "new Home")
                    updates["home_joint_deg"] = home
                elif parameter.name == "gripper_tcp_xyz_m":
                    xyz = self._three_finite_values(
                        parameter.value, parameter.name
                    )
                    if any(abs(value) > 1.0 for value in xyz):
                        raise ValueError(
                            "gripper_tcp_xyz_m must be within +/-1 m"
                        )
                    updates["gripper_tcp_xyz"] = xyz
                elif parameter.name == "gripper_tcp_rpy_deg":
                    rpy = self._three_finite_values(
                        parameter.value, parameter.name
                    )
                    if any(abs(value) > 360.0 for value in rpy):
                        raise ValueError(
                            "gripper_tcp_rpy_deg must be within +/-360 deg"
                        )
                    updates["gripper_tcp_rpy_deg"] = rpy
                    updates["gripper_tcp_quaternion"] = quaternion_from_euler(
                        *[math.radians(value) for value in rpy]
                    )
        except ValueError as exc:
            return SetParametersResult(successful=False, reason=str(exc))

        if updates:
            with self.lock:
                if self.active:
                    return SetParametersResult(
                        successful=False,
                        reason="cannot change motion parameters during an active task",
                    )
                for attribute, value in updates.items():
                    setattr(self, attribute, value)
            self.get_logger().info(
                "Motion parameters updated: speeds={}/{}/{}%, Home={}, tool center xyz_m={} rpy_deg={}".format(
                    self.movej_p_speed,
                    self.movel_speed,
                    self.home_speed,
                    self._format_point(self.home_joint_deg),
                    self._format_point(self.gripper_tcp_xyz),
                    self._format_point(self.gripper_tcp_rpy_deg),
                )
            )
        return SetParametersResult(successful=True)

    def _build_pick_poses(self, target, orientation, approach_vector):
        grasp_point = [target[i] + self.grasp_offset[i] for i in range(3)]
        pre_point = [
            grasp_point[i] - approach_vector[i] * self.approach_distance
            for i in range(3)
        ]
        retreat_point = [
            grasp_point[i] - approach_vector[i] * self.retreat_distance
            for i in range(3)
        ]
        tip_poses = (
            self._make_tip_pose(pre_point, orientation),
            self._make_tip_pose(grasp_point, orientation),
            self._make_tip_pose(retreat_point, orientation),
        )
        end_poses = tuple(
            self._robot_end_pose_for_tip_pose(pose) for pose in tip_poses
        )
        return tip_poses, end_poses

    def _make_tip_pose(self, point, orientation):
        pose = Pose()
        pose.position.x = point[0]
        pose.position.y = point[1]
        pose.position.z = point[2]
        pose.orientation.x = orientation.x
        pose.orientation.y = orientation.y
        pose.orientation.z = orientation.z
        pose.orientation.w = orientation.w
        return pose

    def _robot_end_pose_for_tip_pose(self, tip_pose):
        tip_quaternion = self._pose_quaternion(tip_pose)
        end_quaternion = self._quaternion_multiply(
            tip_quaternion,
            self._quaternion_conjugate(self.gripper_tcp_quaternion),
        )
        offset_base = self._rotate_vector_by_quaternion(
            self.gripper_tcp_xyz, end_quaternion
        )
        pose = Pose()
        pose.position.x = tip_pose.position.x - offset_base[0]
        pose.position.y = tip_pose.position.y - offset_base[1]
        pose.position.z = tip_pose.position.z - offset_base[2]
        pose.orientation = self._quaternion_message(end_quaternion)
        return pose

    def _log_pick_plan(self, apple_center_base, tip_poses, end_poses):
        prefix = "DRY_RUN" if self.dry_run else "PLAN"
        with self.lock:
            source_frame = self.latest_target_source_frame or self.base_frame
            source_point = (
                None
                if self.latest_target_source_point is None
                else list(self.latest_target_source_point)
            )
        if source_point is not None:
            self.get_logger().info(
                "[{}] apple_center_{} xyz_m={}".format(
                    prefix, source_frame, self._format_point(source_point)
                )
            )
        self.get_logger().info(
            "[{}] apple_center_{} xyz_m={}".format(
                prefix, self.base_frame, self._format_point(apple_center_base)
            )
        )
        self.get_logger().info(
            "[{}] T_robot_end_gripper_tip_center xyz_m={} quat_xyzw={}".format(
                prefix,
                self._format_point(self.gripper_tcp_xyz),
                self._format_values(self.gripper_tcp_quaternion),
            )
        )
        pose_names = ("pre_grasp", "grasp")
        if not self.stop_after_grasp:
            pose_names += ("retreat",)
        for name, tip_pose, end_pose in zip(pose_names, tip_poses, end_poses):
            self.get_logger().info(
                "[{}] {} desired_gripper_tip_center_{} xyz_m={} quat_xyzw={}".format(
                    prefix,
                    name,
                    self.base_frame,
                    self._format_point(self._pose_point(tip_pose)),
                    self._format_quaternion(tip_pose),
                )
            )
            self.get_logger().info(
                "[{}] {} desired_robot_end_{} xyz_m={} quat_xyzw={}".format(
                    prefix,
                    name,
                    self.base_frame,
                    self._format_point(self._pose_point(end_pose)),
                    self._format_quaternion(end_pose),
                )
            )

    def _move_pose(self, client, pose, speed):
        try:
            self._check_robot_end_z(pose, "motion target robot_end")
        except Exception as exc:
            return False, str(exc)
        req = MovePose.Request()
        req.pose = pose
        req.speed = int(speed)
        req.blend_radius = int(self.blend_radius)
        req.wait = True
        try:
            resp = self._call_service(client, req)
            if not resp.success:
                return False, resp.message
            return self._wait_for_pose_reached(pose)
        except Exception as exc:
            return False, str(exc)

    @classmethod
    def _pose_orientation_error_deg(cls, current, target):
        current_q = cls._normalized_quaternion(cls._pose_quaternion(current))
        target_q = cls._normalized_quaternion(cls._pose_quaternion(target))
        dot = abs(sum(a * b for a, b in zip(current_q, target_q)))
        return math.degrees(2.0 * math.acos(min(1.0, dot)))

    def _wait_for_pose_reached(self, pose):
        target = self._pose_point(pose)
        deadline = time.monotonic() + self.motion_verify_timeout
        last_error = None
        while time.monotonic() < deadline:
            self._check_abort()
            try:
                state = self._get_checked_arm_state()
                self._check_axis_endpoint_z(state.joint_deg, "live arm state")
                current = self._pose_point(state.pose)
                error = math.sqrt(
                    sum((current[i] - target[i]) ** 2 for i in range(3))
                )
                angle_error = self._pose_orientation_error_deg(state.pose, pose)
                last_error = "position error {:.4f} m, orientation error {:.2f} deg, J6 {:.3f} deg".format(
                    error, angle_error, state.joint_deg[5])
                if (error <= self.motion_position_tolerance
                        and angle_error <= self.motion_orientation_tolerance_deg):
                    self.get_logger().info("[MOTION FEEDBACK] " + last_error)
                    return True, "motion reached target ({})".format(last_error)
            except Exception as exc:
                last_error = str(exc)
            time.sleep(0.1)
        return False, "motion target not reached within {:.1f}s (last error {})".format(
            self.motion_verify_timeout, last_error
        )

    def _retreat_with_current_orientation(self, retreat_tip_pose):
        try:
            state = self._get_checked_arm_state()
        except Exception as exc:
            return False, str(exc)

        retreat_tip_pose.orientation = self._quaternion_message(
            self._quaternion_multiply(
                self._pose_quaternion(state.pose),
                self.gripper_tcp_quaternion,
            )
        )
        retreat_end_pose = self._robot_end_pose_for_tip_pose(retreat_tip_pose)
        return self._move_pose(self.movel_srv, retreat_end_pose, self.movel_speed)

    def _home(self):
        try:
            self._validate_home_joint_values(self.home_joint_deg)
            self._check_axis_endpoint_z(self.home_joint_deg, "Home target")
        except Exception as exc:
            return False, str(exc)
        req = MoveJ.Request()
        req.joint_deg = list(self.home_joint_deg)
        req.speed = int(self.home_speed)
        req.blend_radius = int(self.blend_radius)
        req.wait = True
        try:
            resp = self._call_service(self.movej_srv, req)
            if not resp.success:
                return False, resp.message
            return self._wait_for_home_reached()
        except Exception as exc:
            return False, str(exc)

    def _wait_for_home_reached(self):
        deadline = time.monotonic() + self.motion_verify_timeout
        last_error = None
        while time.monotonic() < deadline:
            self._check_abort()
            try:
                state = self._get_checked_arm_state()
                self._check_axis_endpoint_z(state.joint_deg, "live arm state")
                if len(state.joint_deg) != len(self.home_joint_deg):
                    last_error = "arm state did not return six joints"
                else:
                    error = max(
                        abs(state.joint_deg[i] - self.home_joint_deg[i])
                        for i in range(len(self.home_joint_deg))
                    )
                    if error <= self.home_joint_tolerance:
                        return True, "home reached (max joint error {:.3f} deg)".format(error)
                    last_error = "max joint error {:.3f} deg".format(error)
            except Exception as exc:
                last_error = str(exc)
            time.sleep(0.1)
        return False, "home target not reached within {:.1f}s ({})".format(
            self.motion_verify_timeout, last_error
        )

    def _gripper_release(self):
        req = GripperRelease.Request()
        req.speed = int(self.gripper_release_speed)
        req.wait = True
        try:
            resp = self._call_service(self.gripper_release_srv, req)
            return resp.success, resp.message
        except Exception as exc:
            return False, str(exc)

    def _gripper_pick(self):
        req = GripperPick.Request()
        req.speed = int(self.gripper_pick_speed)
        req.force = int(self.gripper_pick_force)
        req.wait = True
        try:
            resp = self._call_service(self.gripper_pick_srv, req)
            return resp.success, resp.message
        except Exception as exc:
            return False, str(exc)

    def _twist_joint(self):
        try:
            state = self._get_checked_arm_state()
        except Exception as exc:
            return False, str(exc)
        joints = list(state.joint_deg)
        if len(joints) <= self.twist_joint_index:
            return False, "arm state did not return joint {}".format(self.twist_joint_index + 1)
        joints[self.twist_joint_index] += self.twist_delta_deg
        if joints[self.twist_joint_index] < self.twist_min_deg or joints[self.twist_joint_index] > self.twist_max_deg:
            return False, "twist target joint limit exceeded: {:.3f} deg".format(joints[self.twist_joint_index])
        try:
            self._check_axis_endpoint_z(joints, "twist target")
        except Exception as exc:
            return False, str(exc)

        req = MoveJ.Request()
        req.joint_deg = joints
        req.speed = int(self.twist_speed)
        req.blend_radius = int(self.blend_radius)
        req.wait = True
        try:
            resp = self._call_service(self.movej_srv, req)
            return resp.success, resp.message
        except Exception as exc:
            return False, str(exc)

    def _get_checked_arm_state(self):
        state = self._call_service(self.get_state_srv, GetArmState.Request())
        if not state.success:
            raise RuntimeError(state.message)
        if int(state.err) != 0:
            raise RuntimeError("mechanical arm reports error code {}".format(state.err))
        return state

    def _call_service(self, client, request, timeout=None):
        done = threading.Event()
        if client in (self.movej_srv, self.movej_p_srv, self.movel_srv,
                      self.gripper_release_srv, self.gripper_pick_srv):
            with self.lock:
                self._check_abort()
                future = client.call_async(request)
        else:
            future = client.call_async(request)
        future.add_done_callback(lambda _future: done.set())
        wait_timeout = self.service_call_timeout if timeout is None else float(timeout)
        if not done.wait(wait_timeout):
            future.cancel()
            raise RuntimeError("timeout waiting for service response")
        if future.exception() is not None:
            raise future.exception()
        result = future.result()
        if result is None:
            raise RuntimeError("service returned no response")
        return result

    def _set_state(self, state):
        self.get_logger().info("picker state: {}".format(state))
        self.state_pub.publish(String(data=state))

    @staticmethod
    def _normalized(values):
        vector = [float(v) for v in values]
        norm = math.sqrt(sum(v * v for v in vector))
        if norm < 1e-9:
            raise ValueError("approach_vector_base must not be zero")
        return [v / norm for v in vector]

    @staticmethod
    def _normalized_quaternion(quaternion):
        values = [float(value) for value in quaternion]
        if len(values) != 4 or not all(math.isfinite(value) for value in values):
            raise ValueError("quaternion must contain four finite values")
        norm = math.sqrt(sum(value * value for value in values))
        if norm < 1e-9:
            raise ValueError("quaternion must not be zero")
        return tuple(value / norm for value in values)

    @classmethod
    def _quaternion_multiply(cls, first, second):
        ax, ay, az, aw = cls._normalized_quaternion(first)
        bx, by, bz, bw = cls._normalized_quaternion(second)
        return cls._normalized_quaternion(
            (
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz,
            )
        )

    @classmethod
    def _quaternion_from_axes(cls, axis_x, axis_y, axis_z):
        """Build a normalized xyzw quaternion from a right-handed tool frame."""
        x = cls._normalized(axis_x)
        y = cls._normalized(axis_y)
        z = cls._normalized(axis_z)
        trace = x[0] + y[1] + z[2]
        if trace > 0.0:
            scale = math.sqrt(trace + 1.0) * 2.0
            return cls._normalized_quaternion((
                (y[2] - z[1]) / scale,
                (z[0] - x[2]) / scale,
                (x[1] - y[0]) / scale,
                0.25 * scale,
            ))
        if x[0] > y[1] and x[0] > z[2]:
            scale = math.sqrt(1.0 + x[0] - y[1] - z[2]) * 2.0
            return cls._normalized_quaternion((
                0.25 * scale,
                (x[1] + y[0]) / scale,
                (x[2] + z[0]) / scale,
                (y[2] - z[1]) / scale,
            ))
        if y[1] > z[2]:
            scale = math.sqrt(1.0 + y[1] - x[0] - z[2]) * 2.0
            return cls._normalized_quaternion((
                (x[1] + y[0]) / scale,
                0.25 * scale,
                (y[2] + z[1]) / scale,
                (z[0] - x[2]) / scale,
            ))
        scale = math.sqrt(1.0 + z[2] - x[0] - y[1]) * 2.0
        return cls._normalized_quaternion((
            (x[2] + z[0]) / scale,
            (y[2] + z[1]) / scale,
            0.25 * scale,
            (x[1] - y[0]) / scale,
        ))

    @classmethod
    def _quaternion_axis_angle(cls, axis, angle):
        unit_axis = cls._normalized(axis)
        half_angle = 0.5 * float(angle)
        sine = math.sin(half_angle)
        return cls._normalized_quaternion((
            unit_axis[0] * sine,
            unit_axis[1] * sine,
            unit_axis[2] * sine,
            math.cos(half_angle),
        ))

    @classmethod
    def _quaternion_conjugate(cls, quaternion):
        x, y, z, w = cls._normalized_quaternion(quaternion)
        return (-x, -y, -z, w)

    @staticmethod
    def _pose_quaternion(pose):
        return (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )

    @classmethod
    def _quaternion_message(cls, quaternion):
        x, y, z, w = cls._normalized_quaternion(quaternion)
        return Quaternion(x=x, y=y, z=z, w=w)

    @staticmethod
    def _rotate_vector_by_quaternion(vector, quaternion):
        qx, qy, qz, qw = [float(v) for v in quaternion]
        norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if norm < 1e-9:
            raise ValueError("gripper tip orientation quaternion must not be zero")
        qx, qy, qz, qw = [v / norm for v in (qx, qy, qz, qw)]
        vx, vy, vz = [float(v) for v in vector]
        return [
            (1.0 - 2.0 * (qy * qy + qz * qz)) * vx
            + 2.0 * (qx * qy - qz * qw) * vy
            + 2.0 * (qx * qz + qy * qw) * vz,
            2.0 * (qx * qy + qz * qw) * vx
            + (1.0 - 2.0 * (qx * qx + qz * qz)) * vy
            + 2.0 * (qy * qz - qx * qw) * vz,
            2.0 * (qx * qz - qy * qw) * vx
            + 2.0 * (qy * qz + qx * qw) * vy
            + (1.0 - 2.0 * (qx * qx + qy * qy)) * vz,
        ]

    @staticmethod
    def _pose_point(pose):
        return [pose.position.x, pose.position.y, pose.position.z]

    @staticmethod
    def _format_point(point):
        return "[{:.6f}, {:.6f}, {:.6f}]".format(*point)

    @staticmethod
    def _format_values(values):
        return "[{}]".format(
            ", ".join("{:.6f}".format(float(value)) for value in values)
        )

    @staticmethod
    def _format_quaternion(pose):
        return "[{:.6f}, {:.6f}, {:.6f}, {:.6f}]".format(
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )


def main(args=None):
    rclpy.init(args=args)
    node = PickTaskManager()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
