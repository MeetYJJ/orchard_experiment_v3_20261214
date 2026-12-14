import json
import math
import time
from threading import Lock

import rclpy
from geometry_msgs.msg import PointStamped
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool, String
from std_msgs.msg import Int32
from std_srvs.srv import Trigger
from simulation.mujoco.scene_versions import apple_tracks
from apple_interfaces.msg import ApplePositionArray

try:
    from rclpy.qos import DurabilityPolicy
except ImportError:
    from rclpy.qos import QoSDurabilityPolicy as DurabilityPolicy

from orchard_picker.srv import GetArmState, GripperPick, GripperRelease, MoveJ, MovePose, PickApple
from rml63_gui.config import (
    ANNOTATED_IMAGE_TOPIC,
    PICK_ACTIVE_TOPIC,
    PICK_STATE_TOPIC,
    PICK_TARGET_BASE_TOPIC,
    ROBOT_CONNECTED_TOPIC,
    ROBOT_STATE_SERVICE,
    TARGET_INFO_TOPIC,
    APPLE_POSITIONS_TOPIC,
    SELECT_TARGET_ID_TOPIC,
    SELECTED_PICK_SERVICE,
)


def _latched_qos():
    qos = QoSProfile(depth=1)
    qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
    return qos


def quaternion_to_euler_deg(quaternion):
    x = float(quaternion.x)
    y = float(quaternion.y)
    z = float(quaternion.z)
    w = float(quaternion.w)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return [math.degrees(value) for value in (roll, pitch, yaw)]


class GuiRosNode(Node):
    def __init__(self, owner):
        super().__init__("rml63_gui_monitor")
        self.owner = owner
        self.last_robot_message = 0.0
        self.last_image = 0.0
        self.robot_connected = False
        self.camera_connected = False
        self.task_active = False
        self.pending_state = None
        self.pending_state_started = 0.0
        self.last_image_emit = 0.0

        self.create_subscription(
            Bool,
            ROBOT_CONNECTED_TOPIC,
            self._robot_connected_cb,
            _latched_qos(),
        )
        self.create_subscription(
            String, PICK_STATE_TOPIC, self._pick_state_cb, _latched_qos()
        )
        self.create_subscription(
            Bool, PICK_ACTIVE_TOPIC, self._pick_active_cb, _latched_qos()
        )
        self.create_subscription(
            PointStamped,
            PICK_TARGET_BASE_TOPIC,
            self._target_base_cb,
            10,
        )
        self.create_subscription(
            String, TARGET_INFO_TOPIC, self._target_info_cb, 10
        )
        self.create_subscription(ApplePositionArray, APPLE_POSITIONS_TOPIC, self._apple_positions_cb, 10)
        self.select_target_pub = self.create_publisher(Int32, SELECT_TARGET_ID_TOPIC, 10)
        self.create_subscription(
            CompressedImage, ANNOTATED_IMAGE_TOPIC, self._image_cb, 2
        )

        self.state_client = self.create_client(
            GetArmState, ROBOT_STATE_SERVICE
        )
        self.pick_clients = [self.state_client] + [
            self.create_client(service_type, service)
            for service_type, service in (
                (PickApple, SELECTED_PICK_SERVICE),
                (MoveJ, "/rm_json_bridge/movej"),
                (MovePose, "/rm_json_bridge/movej_p"),
                (MovePose, "/rm_json_bridge/movel"),
                (GripperRelease, "/rm_json_bridge/gripper_release"),
                (GripperPick, "/rm_json_bridge/gripper_pick"),
                (Trigger, "/rm_json_bridge/stop"),
            )
        ]
        self.pick_availability = False
        self.create_timer(0.10, self._poll_robot_state)
        self.create_timer(0.50, self._check_liveness)

    def _robot_connected_cb(self, message):
        self.last_robot_message = time.monotonic()
        connected = bool(message.data)
        if connected != self.robot_connected:
            self.robot_connected = connected
            self.owner.robot_connection.emit(connected)

    def _pick_state_cb(self, message):
        self.owner.task_state.emit(str(message.data))

    def _pick_active_cb(self, message):
        self.task_active = bool(message.data)
        self.owner.task_active.emit(self.task_active)

    def _target_base_cb(self, message):
        self.owner.target_base.emit(
            {
                "frame": message.header.frame_id or "base_link",
                "x_mm": float(message.point.x) * 1000.0,
                "y_mm": float(message.point.y) * 1000.0,
                "z_mm": float(message.point.z) * 1000.0,
                "received": time.monotonic(),
            }
        )

    def _target_info_cb(self, message):
        try:
            payload = json.loads(message.data)
        except (TypeError, ValueError):
            return
        payload["received"] = time.monotonic()
        self.owner.target_info.emit(payload)

    def _apple_positions_cb(self, message):
        stamp = message.header.stamp
        tracks = apple_tracks(stamp.sec * 10**9 + stamp.nanosec)
        self.owner.apple_positions.emit([
            {"id": int(a.id), "confidence": float(a.confidence),
             "x": float(a.x), "y": float(a.y), "z": float(a.z), "track": tracks.get(str(a.id))}
            for a in message.apples
        ])

    def select_target_id(self, target_id):
        message = Int32()
        message.data = int(target_id)
        self.select_target_pub.publish(message)

    def _image_cb(self, message):
        now = time.monotonic()
        self.last_image = now
        if not self.camera_connected:
            self.camera_connected = True
            self.owner.camera_connection.emit(True)
        if now - self.last_image_emit < 0.06:
            return
        self.last_image_emit = now
        qt_image = QImage.fromData(bytes(message.data), "JPG")
        if qt_image.isNull():
            return
        self.owner.store_camera_frame(qt_image)

    def _poll_robot_state(self):
        now = time.monotonic()
        if self.pending_state is not None:
            if self.pending_state.done():
                future = self.pending_state
                self.pending_state = None
                self._consume_state_future(future)
            elif not self.task_active and now - self.pending_state_started > 3.0:
                self.pending_state.cancel()
                self.pending_state = None
            return
        if not self.state_client.service_is_ready():
            return
        self.pending_state = self.state_client.call_async(
            GetArmState.Request()
        )
        self.pending_state_started = now

    def _consume_state_future(self, future):
        try:
            response = future.result()
        except Exception as exc:
            self.owner.log.emit("ERROR", "机械臂状态请求失败：{}".format(exc))
            return
        if response is None or not response.success:
            return
        # A successful arm-state reply is stronger liveness evidence than a
        # periodic heartbeat and prevents false disconnect/reconnect flapping
        # when the heartbeat callback is briefly delayed.
        self.last_robot_message = time.monotonic()
        if not self.robot_connected:
            self.robot_connected = True
            self.owner.robot_connection.emit(True)
        joints = [float(value) for value in response.joint_deg]
        rpy = quaternion_to_euler_deg(response.pose.orientation)
        self.owner.robot_state.emit(
            {
                "joint_deg": joints,
                "position_mm": [
                    float(response.pose.position.x) * 1000.0,
                    float(response.pose.position.y) * 1000.0,
                    float(response.pose.position.z) * 1000.0,
                ],
                "rpy_deg": rpy,
                "err": int(response.err),
                "received_monotonic": self.last_robot_message,
            }
        )

    def _check_liveness(self):
        now = time.monotonic()
        availability = all(client.service_is_ready() for client in self.pick_clients)
        if availability != self.pick_availability:
            self.pick_availability = availability
            self.owner.pick_availability.emit(availability)
        if (
            self.robot_connected
            and not self.task_active
            and now - self.last_robot_message > 8.0
        ):
            self.robot_connected = False
            self.owner.robot_connection.emit(False)
        if self.camera_connected and now - self.last_image > 2.5:
            self.camera_connected = False
            self.owner.camera_connection.emit(False)


class RosWorker(QThread):
    robot_connection = pyqtSignal(bool)
    camera_connection = pyqtSignal(bool)
    robot_state = pyqtSignal(object)
    pick_availability = pyqtSignal(bool)
    task_state = pyqtSignal(str)
    task_active = pyqtSignal(bool)
    target_base = pyqtSignal(object)
    target_info = pyqtSignal(object)
    apple_positions = pyqtSignal(object)
    log = pyqtSignal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stop_requested = False
        self._node = None
        self._camera_lock = Lock()
        self._latest_camera_frame = None

    def store_camera_frame(self, frame):
        with self._camera_lock:
            self._latest_camera_frame = frame

    def take_camera_frame(self):
        with self._camera_lock:
            frame, self._latest_camera_frame = self._latest_camera_frame, None
        return frame

    def run(self):
        node = None
        executor = None
        try:
            node = GuiRosNode(self)
            self._node = node
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            while not self._stop_requested and rclpy.ok():
                executor.spin_once(timeout_sec=0.05)
        except Exception as exc:
            self.log.emit("ERROR", "ROS 监视线程已停止：{}".format(exc))
        finally:
            if executor is not None and node is not None:
                executor.remove_node(node)
            if node is not None:
                node.destroy_node()
            self._node = None
            self.pick_availability.emit(False)

    def select_target_id(self, target_id):
        """Publish the operator's confirmed target ID to the ROS graph."""
        node = self._node
        if node is None:
            self.log.emit("ERROR", "ROS 监视节点尚未启动，无法确认目标")
            return False
        try:
            node.select_target_id(int(target_id))
            return True
        except Exception as exc:
            self.log.emit("ERROR", "发送目标 ID 失败：{}".format(exc))
            return False

    def stop(self):
        self._stop_requested = True
