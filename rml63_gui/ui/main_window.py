import fcntl
import shutil
import hashlib
import json
import math
import os
from pathlib import Path
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from PyQt5.QtCore import QIODevice, QProcess, QProcessEnvironment, QTimer, Qt
from PyQt5.QtGui import QCloseEvent, QFont, QTextCursor
from PyQt5.QtWidgets import (
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from orchard_picker.srv import PickApple
from rml63_gui.config import (
    ARM_CONFIG,
    AUTO_PICK_SERVICE,
    HOME_SERVICE,
    PROJECT_ROOT,
    SELECTED_PICK_SERVICE,
    STOP_SERVICE,
    URDF_PATH,
    VISION_CONFIG,
)
from rml63_gui.ui.camera_widget import CameraWidget
from rml63_gui.ui.parameter_widget import ParameterWidget
from rml63_gui.utils.gui_logger import format_log_html
from rml63_gui.visualization.robot_viewer import RobotViewer
from rml63_gui.workers.cleanup_worker import (
    ProcessCleanupWorker,
    terminate_project_processes,
)
from rml63_gui.workers.process_manager import StackProcessManager
from rml63_gui.workers.ros_worker import RosWorker
from rml63_gui.workers.service_worker import (
    ParameterServiceWorker,
    TriggerServiceWorker,
)
from simulation.mujoco.grasp_playback_request import (
    ACCEPT_TIMEOUT_S, GUI_PLAN as MUJOCO_PLAN, PLAYBACK_TIMEOUT_S, REQUEST, STATUS, read_message, write_message,
)
from simulation.mujoco.scene_versions import (
    RUNTIME as SCENE_RUNTIME, TARGET as SCENE_TARGET, get_status, read_ready,
)
from simulation.mujoco.pick_snapshots import PickSnapshotError, pin_pick_candidate, read_pick_candidate


TASK_STATE_NAMES = {
    "DISCONNECTED": "未连接机械臂",
    "IDLE": "空闲",
    "PLANNING_PICK": "正在规划真机抓取",
    "VALIDATING_PICK": "正在复核真机候选",
    "OPEN_GRIPPER": "打开夹爪",
    "MOVE_PRE_GRASP": "移动至预抓取点",
    "MOVE_GRASP": "移动至抓取点",
    "VERIFY_GRASP_POSE": "核对抓取点反馈",
    "CLOSE_GRIPPER": "闭合夹爪",
    "GRIPPER_SETTLE": "等待夹爪闭合完成",
    "GRASPED_HOLDING": "已夹持",
    "TWIST_J6": "旋转第六轴",
    "RETREAT": "回撤",
    "HOME": "返回初始位",
    "RELEASE_GRIPPER": "松开夹爪",
    "ABORT_REQUESTED": "软件停止已请求",
    "DRY_RUN_DONE": "规划检查完成",
    "DONE": "完成",
    "FAILED": "失败",
    "SAFETY_STOP": "安全停止",
}

SIM_TIMING = (
    ("prepare", "场景与候选"), ("request_build", "请求构造"),
    ("moveit_round_trip", "MoveIt 往返"), ("moveit_reported_plan", "MoveIt 报告规划"),
    ("trajectory_check", "轨迹检查"), ("total", "规划子进程总耗时"),
)
SIM_PLAYBACK_STAGES = {
    "VALIDATING": "校验冻结场景与轨迹",
    "PRE_GRASP": "前往预抓取位姿",
    "APPROACH": "进给到抓取位姿",
    "CLOSE_GRIPPER": "闭爪并检验双指接触",
    "RETREAT": "夹持苹果回撤",
    "HOLD": "保持夹持",
    "COMPLETED": "完整抓取仿真完成",
    "TARGET_MISS": "仿真末端未到达抓取位姿",
    "NO_BILATERAL_GRASP": "未形成双指夹持",
    "APPLE_SLIPPED": "回撤时苹果滑落",
    "APPLE_NOT_CARRIED": "苹果未随夹爪回撤",
    "COLLISION": "仿真检测到禁止碰撞",
    "VIEWER_CLOSED": "MuJoCo Viewer 已关闭",
    "ABORTED": "仿真已中止",
    "FAILED": "仿真失败",
}
PICK_TIMING = SIM_TIMING[:-1] + (("continuous_trajectory_check", "连续轨迹与碰撞复核"),) + tuple(
    (name, TASK_STATE_NAMES[name]) for name in
    ("OPEN_GRIPPER", "MOVE_PRE_GRASP", "MOVE_GRASP", "VERIFY_GRASP_POSE", "CLOSE_GRIPPER", "GRIPPER_SETTLE",
     "TWIST_J6", "RETREAT", "HOME", "RELEASE_GRIPPER")
) + (("planning", "候选与目标准备"), ("total", "真机任务总耗时"))

AUTO_PICK_WAIT_S = 3.0


@dataclass
class AutoPickBatch:
    handled: set = field(default_factory=set)
    deferred: set = field(default_factory=set)
    target_track: Optional[str] = None
    deadline: float = 0.0
    after_pick_frame: Optional[int] = None
    picked: int = 0


def format_phase_times(timings, fields):
    return " · ".join("{} {:.2f} s".format(label, timings[key] / 1000.)
                      for key, label in fields if key in timings)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RML63-B 视觉抓取系统")
        self.resize(1480, 900)
        self.setMinimumSize(1120, 720)

        self.robot_connected = False
        self.camera_connected = False
        self.task_active = False
        self.task_state_value = "IDLE"
        self._pick_services_ready = False
        self._pick_block_reason = None
        self._pick_identity = None
        self.latest_target_base = None
        self.latest_target_info = None
        self.latest_joint_deg = None
        self.pending_target_id = None
        self.confirmed_target_id = None
        self.confirmed_request_id = None
        self.preview_request = None
        self.target_confirmed_at = 0.0
        self.confirmed_target_observed = None
        self.sim_planner = QProcess(self)
        self.sim_planner.setWorkingDirectory(str(PROJECT_ROOT))
        self.sim_planner.setProcessEnvironment(self._scene_child_environment())
        self.sim_planner.setProcessChannelMode(QProcess.MergedChannels)
        self.sim_planner.finished.connect(self._mujoco_plan_finished)
        self.sim_planner.errorOccurred.connect(self._mujoco_plan_error)
        self.sim_started_ns = None
        self.sim_playback_request = None
        self.sim_plan_timing = ""
        self.sim_phase = ""
        self.sim_viewer_log = ""
        self.sim_viewer = QProcess(self)
        self.sim_viewer.setWorkingDirectory(str(PROJECT_ROOT))
        self.sim_viewer.setProcessEnvironment(self._scene_child_environment())
        self.sim_viewer.setProcessChannelMode(QProcess.MergedChannels)
        self.sim_viewer.readyReadStandardOutput.connect(self._read_viewer_log)
        self.sim_viewer.finished.connect(self._sim_viewer_finished)
        self.sim_viewer.errorOccurred.connect(self._sim_viewer_error)
        self.pick_started_ns = None
        self.pick_worker = None
        self.visible_apple_ids = ()
        self.visible_apple_tracks = {}
        self.apple_frame = 0
        self.auto_pick = None
        self.auto_pick_timer = QTimer(self)
        self.auto_pick_timer.setInterval(100)
        self.auto_pick_timer.timeout.connect(self._poll_auto_pick)
        self.service_workers = []
        self.cleanup_worker = None
        self._closing = False
        self._exit_requested = False
        self._last_repeated_log = {}
        self.camera_display_times = deque(maxlen=30)
        self.background = []
        self.perception = {}

        self.process_manager = StackProcessManager(self)
        self.process_manager.log.connect(self.append_log)
        self.process_manager.process_state.connect(self._process_state_changed)

        self.ros_worker = RosWorker(self)
        self.ros_worker.robot_connection.connect(self._set_robot_connected)
        self.ros_worker.camera_connection.connect(self._set_camera_connected)
        self.ros_worker.robot_state.connect(self._update_robot_state)
        self.ros_worker.pick_availability.connect(self._set_pick_availability)
        self.ros_worker.task_state.connect(self._set_task_state)
        self.ros_worker.task_active.connect(self._set_task_active)
        self.ros_worker.target_base.connect(self._update_target_base)
        self.ros_worker.target_info.connect(self._update_target_info)
        self.ros_worker.apple_positions.connect(self._update_apple_positions)
        self.ros_worker.log.connect(self.append_log)

        self._build_ui()
        self._apply_style()
        self._set_task_state("DISCONNECTED")
        self._refresh_controls()
        self.ros_worker.start()
        self._start_background()

        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self._poll_sim_playback)
        self.refresh_timer.timeout.connect(self._update_perception)
        self.refresh_timer.timeout.connect(self._refresh_controls)
        self.refresh_timer.start(500)
        self.camera_timer = QTimer(self)
        self.camera_timer.timeout.connect(self._take_camera_frame)
        self.camera_timer.start(33)
        self.append_log("INFO", "界面已启动，请按需连接相机和机械臂")

    def _build_ui(self):
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(7)
        root_layout.addWidget(self._build_top_bar())

        vertical_splitter = QSplitter(Qt.Vertical)
        horizontal_splitter = QSplitter(Qt.Horizontal)
        horizontal_splitter.addWidget(self._build_left_panel())
        horizontal_splitter.addWidget(self._build_main_tabs())
        horizontal_splitter.setSizes([350, 1050])

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setAcceptRichText(True)
        log_group = QGroupBox("系统日志")
        log_layout = QVBoxLayout(log_group)
        log_layout.setContentsMargins(6, 8, 6, 6)
        log_controls = QHBoxLayout()
        self.pause_log_button = QPushButton("暂停日志滚动")
        self.pause_log_button.setCheckable(True)
        self.pause_log_button.toggled.connect(self._toggle_log_pause)
        clear_log_button = QPushButton("清空日志")
        clear_log_button.clicked.connect(self.log_view.clear)
        log_controls.addWidget(self.pause_log_button)
        log_controls.addWidget(clear_log_button)
        log_controls.addStretch(1)
        log_layout.addLayout(log_controls)
        log_layout.addWidget(self.log_view)

        vertical_splitter.addWidget(horizontal_splitter)
        vertical_splitter.addWidget(log_group)
        vertical_splitter.setSizes([680, 210])
        root_layout.addWidget(vertical_splitter, 1)
        self.setCentralWidget(root)

    def _build_top_bar(self):
        frame = QFrame()
        frame.setObjectName("topBar")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(12, 7, 12, 7)

        title = QLabel("RML63-B 视觉抓取系统")
        title.setObjectName("titleLabel")
        title.setFont(QFont("Sans Serif", 14, QFont.Bold))
        layout.addWidget(title)
        layout.addSpacing(18)

        self.top_robot = QLabel()
        self.top_camera = QLabel()
        layout.addWidget(self.top_robot)
        layout.addWidget(self.top_camera)
        layout.addStretch(1)

        self.robot_button = QPushButton("连接机械臂")
        self.camera_button = QPushButton("连接相机")
        self.home_button = QPushButton("返回初始位")
        self.stop_button = QPushButton("急停")
        self.exit_button = QPushButton("退出软件")
        self.stop_button.setObjectName("stopButton")
        self.exit_button.setObjectName("exitButton")
        self.robot_button.clicked.connect(self._toggle_robot)
        self.camera_button.clicked.connect(self._toggle_camera)
        self.home_button.clicked.connect(self._move_home)
        self.stop_button.clicked.connect(self._stop_motion)
        self.exit_button.clicked.connect(self._exit_application)
        for button in (
            self.robot_button,
            self.camera_button,
            self.home_button,
            self.stop_button,
            self.exit_button,
        ):
            layout.addWidget(button)

        self._set_indicator(self.top_robot, "机械臂", False)
        self._set_indicator(self.top_camera, "相机", False)
        return frame

    def _build_left_panel(self):
        self.left_tabs = QTabWidget()
        self.left_tabs.setMinimumWidth(320)
        self.left_tabs.addTab(self._build_status_page(), "状态与控制")

        self.parameter_widget = ParameterWidget(ARM_CONFIG, VISION_CONFIG)
        self.parameter_widget.log.connect(self.append_log)
        self.parameter_widget.parameters_saved.connect(
            self._parameters_saved
        )
        self.parameter_widget.current_home_requested.connect(
            self._use_current_pose_as_home
        )
        parameter_scroll = QScrollArea()
        parameter_scroll.setWidgetResizable(True)
        parameter_scroll.setWidget(self.parameter_widget)
        self.left_tabs.addTab(parameter_scroll, "参数设置")
        return self.left_tabs

    def _build_status_page(self):
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)

        robot_group = QGroupBox("机械臂状态")
        robot_form = QFormLayout(robot_group)
        self.connection_value = QLabel("未连接")
        self.motion_value = QLabel("空闲")
        self.tcp_values = [QLabel("--") for _ in range(6)]

        def add_state_row(form, name, value, compact=False):
            name_label = QLabel(name)
            name_label.setAlignment(Qt.AlignCenter)
            name_label.setMinimumWidth(125)
            name_label.setMinimumHeight(22)
            name_label.setObjectName("compactStateField" if compact else "stateField")
            value.setAlignment(Qt.AlignCenter)
            value.setMinimumWidth(100)
            value.setMinimumHeight(22)
            value.setObjectName("compactStateValue" if compact else "stateValue")
            form.addRow(name_label, value)

        add_state_row(robot_form, "连接状态", self.connection_value, True)
        add_state_row(robot_form, "运动状态", self.motion_value, True)
        for name, label in zip(
            ("TCP X（毫米）", "TCP Y（毫米）", "TCP Z（毫米）", "RX（°）", "RY（°）", "RZ（°）"),
            self.tcp_values,
        ):
            add_state_row(robot_form, name, label, True)

        joint_group = QGroupBox("关节状态")
        joint_form = QFormLayout(joint_group)
        self.joint_values = [QLabel("--") for _ in range(6)]
        for index, label in enumerate(self.joint_values):
            add_state_row(joint_form, "J{} (°)".format(index + 1), label, True)

        apple_group = QGroupBox("苹果目标")
        apple_layout = QVBoxLayout(apple_group)
        apple_form = QFormLayout()
        self.apple_id = QLabel("--")
        self.apple_confidence = QLabel("--")
        self.apple_values = [QLabel("--") for _ in range(3)]
        add_state_row(apple_form, "苹果编号", self.apple_id, True)
        add_state_row(apple_form, "置信度", self.apple_confidence, True)
        for name, label in zip(("基座 X（毫米）", "基座 Y（毫米）", "基座 Z（毫米）"), self.apple_values):
            add_state_row(apple_form, name, label, True)

        apple_layout.addLayout(apple_form)
        self.apple_table = QTableWidget(0, 5)
        self.apple_table.setHorizontalHeaderLabels(["ID", "置信度", "X (m)", "Y (m)", "Z (m)"])
        self.apple_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.apple_table.setSelectionMode(QTableWidget.SingleSelection)
        self.apple_table.itemSelectionChanged.connect(self._apple_row_selected)
        apple_layout.addWidget(self.apple_table)
        self.confirm_target_button = QPushButton("确认目标")
        self.confirm_target_button.clicked.connect(self._confirm_target)

        action_group = QGroupBox("抓取任务")
        action_layout = QVBoxLayout(action_group)
        self.task_detail = QLabel("未连接机械臂")
        self.task_detail.setWordWrap(True)
        self.task_detail.setAlignment(Qt.AlignCenter)
        self.task_detail.setMinimumHeight(54)
        self.task_detail.setFont(QFont("Sans Serif", 17, QFont.Bold))
        self.start_button = QPushButton("规划仿真")
        self.start_button.setObjectName("startButton")
        self.start_button.setMinimumHeight(42)
        self.start_button.clicked.connect(self._start_simulation_plan)
        self.start_button.setToolTip("在 MuJoCo 中自动模拟进给、闭爪夹持和带苹果回撤")
        self.pick_button = QPushButton("抓取苹果")
        self.pick_button.clicked.connect(self._start_apple_pick)
        self.pick_button.setToolTip("通过 RealMan JSON 抓取已确认的苹果")
        self.auto_pick_button = QPushButton("一键自动抓取")
        self.auto_pick_button.clicked.connect(self._start_auto_pick)
        self.auto_pick_button.setToolTip("连续抓取当前 1 号苹果；每次抓取后按新画面重新确定 1 号")
        self.pick_readiness_label = QLabel("等待真机抓取检查")
        self.pick_readiness_label.setWordWrap(True)
        action_layout.addWidget(self.task_detail)
        action_buttons = QHBoxLayout()
        action_buttons.addWidget(self.confirm_target_button)
        action_buttons.addWidget(self.start_button)
        action_buttons.addWidget(self.pick_button)
        action_layout.addLayout(action_buttons)
        action_layout.addWidget(self.auto_pick_button)
        action_layout.addWidget(self.pick_readiness_label)
        self.sim_timing_value = QLabel("规划仿真耗时 · —")
        self.pick_timing_value = QLabel("真机抓取耗时 · —")
        self.perception_label = QLabel("等待后台视觉")
        self.perception_label.setWordWrap(True)
        action_layout.addWidget(self.perception_label)
        for label in (self.sim_timing_value, self.pick_timing_value):
            label.setWordWrap(True)
            action_layout.addWidget(label)

        layout.addWidget(action_group)
        layout.addWidget(robot_group)
        layout.addWidget(joint_group)
        layout.addWidget(apple_group)
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(container)
        return scroll

    def _build_main_tabs(self):
        tabs = QTabWidget()
        self.camera_widget = CameraWidget()
        self.robot_viewer = RobotViewer(URDF_PATH)
        robot_tab = QWidget()
        robot_layout = QVBoxLayout(robot_tab)
        robot_layout.setContentsMargins(6, 6, 6, 6)
        view_controls = QHBoxLayout()
        view_hint = QLabel("RML63-B 机械臂模型    拖动：旋转   滚轮：缩放")
        view_hint.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        view_controls.addWidget(view_hint)
        view_controls.addStretch(1)
        self.reset_view_button = QPushButton("重置视角")
        self.reset_view_button.clicked.connect(self.robot_viewer.reset_view)
        view_controls.addWidget(self.reset_view_button)
        robot_layout.addLayout(view_controls)
        robot_layout.addWidget(self.robot_viewer, 1)
        if self.robot_viewer.load_error:
            QTimer.singleShot(
                0,
                lambda: self.append_log(
                    "ERROR",
                    "URDF 显示失败：{}".format(self.robot_viewer.load_error),
                ),
            )
        else:
            QTimer.singleShot(
                0,
                lambda: self.append_log(
                    "SUCCESS", "RML63-B URDF 已加载"
                ),
            )
        tabs.addTab(self.camera_widget, "相机")
        tabs.addTab(robot_tab, "机械臂三维模型")
        return tabs

    def _apply_style(self):
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background:#f4f6f8; color:#263442; font-size:13px; }
            QFrame#topBar { background:#ffffff; border:1px solid #cfd6dc; }
            QLabel#titleLabel { color:#174f86; }
            QGroupBox { background:#ffffff; border:1px solid #cbd3da; margin-top:10px; padding-top:8px; font-weight:600; }
            QGroupBox::title { subcontrol-origin:margin; left:8px; padding:0 4px; }
            QPushButton { background:#1976d2; color:white; border:0; padding:7px 12px; min-height:20px; }
            QPushButton:hover { background:#1565c0; }
            QPushButton:disabled { background:#aab4bd; }
            QPushButton#startButton { background:#16833b; font-weight:700; }
            QPushButton#startButton:hover { background:#126f32; }
            QPushButton#stopButton { background:#c62828; font-weight:700; }
            QPushButton#stopButton:hover { background:#a91f21; }
            QPushButton#exitButton { background:#4f5963; font-weight:700; }
            QPushButton#exitButton:hover { background:#343b42; }
            QTabWidget::pane { border:1px solid #c8d0d7; background:#ffffff; }
            QTabBar::tab { background:#e3e8ed; padding:8px 16px; }
            QTabBar::tab:selected { background:#1976d2; color:white; }
            QTextEdit, QTableWidget { background:#ffffff; border:1px solid #cbd3da; }
            QLabel#noteLabel { color:#7a4b00; font-size:11px; }
            QLabel#stateField { font-size:14px; }
            QLabel#stateValue { font-size:15px; font-weight:600; }
            QLabel#compactStateField, QLabel#compactStateValue { font-size:13px; }
            """
        )

    @staticmethod
    def _set_indicator(label, name, connected):
        color = "#16833b" if connected else "#c62828"
        state = "已连接" if connected else "未连接"
        label.setText(
            '{}: <span style="color:{};font-size:16px">●</span> {}'.format(
                name, color, state
            )
        )

    def append_log(self, level, message):
        message = str(message).strip()
        if not message or self._closing:
            return
        if "QObject::moveToThread" in message or "Cannot move to target thread" in message:
            return
        if "Locked apple target" in message:
            now = time.monotonic()
            if now - self._last_repeated_log.get("target", 0.0) < 1.0:
                return
            self._last_repeated_log["target"] = now
        self.log_view.append(format_log_html(level, message))
        document = self.log_view.document()
        if document.blockCount() > 2000:
            cursor = QTextCursor(document)
            cursor.movePosition(QTextCursor.Start)
            cursor.movePosition(QTextCursor.Down, QTextCursor.KeepAnchor, 500)
            cursor.removeSelectedText()
        if not self.pause_log_button.isChecked():
            scrollbar = self.log_view.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    def _toggle_log_pause(self, paused):
        self.pause_log_button.setText("继续日志滚动" if paused else "暂停日志滚动")

    def _set_robot_connected(self, connected):
        previous = self.robot_connected
        self.robot_connected = bool(connected)
        self._set_indicator(self.top_robot, "机械臂", self.robot_connected)
        self.connection_value.setText(
            "已连接" if self.robot_connected else "未连接"
        )
        self.connection_value.setStyleSheet(
            "color:{};font-weight:600".format(
                "#16833b" if self.robot_connected else "#c62828"
            )
        )
        if previous != self.robot_connected:
            self.append_log(
                "SUCCESS" if self.robot_connected else "WARNING",
                "机械臂已连接" if self.robot_connected else "机械臂连接中断",
            )
        if self.robot_connected:
            if self.task_state_value == "DISCONNECTED":
                self._set_task_state("IDLE")
        else:
            self._set_task_state("DISCONNECTED")
        self._refresh_controls()

    def _set_camera_connected(self, connected):
        previous = self.camera_connected
        self.camera_connected = bool(connected)
        self._set_indicator(self.top_camera, "相机", self.camera_connected)
        if previous != self.camera_connected:
            if not self.camera_connected:
                self.visible_apple_ids = ()
                self.visible_apple_tracks = {}
                self.confirmed_target_id = None
                self.confirmed_request_id = None
                self.confirmed_target_observed = None
                self.preview_request = None
            self.append_log(
                "SUCCESS" if self.camera_connected else "WARNING",
                "相机已连接" if self.camera_connected else "相机连接中断",
            )
        self._refresh_controls()

    def _update_robot_state(self, state):
        joints = state.get("joint_deg", [])
        if len(joints) == 6:
            self.latest_joint_deg = [float(value) for value in joints]
            for label, value in zip(self.joint_values, joints):
                label.setText("{:.3f}".format(value))
            self.robot_viewer.set_joint_degrees(joints)
        pose_values = state.get("position_mm", []) + state.get("rpy_deg", [])
        if len(pose_values) == 6:
            for label, value in zip(self.tcp_values, pose_values):
                label.setText("{:.2f}".format(value))
    def _set_task_state(self, state):
        state = str(state)
        if state in ("ABORT_REQUESTED", "SAFETY_STOP"):
            self._clear_pick_confirmation()
        self.task_state_value = state
        display = TASK_STATE_NAMES.get(
            self.task_state_value,
            self.task_state_value.replace("_", " "),
        )
        self.task_detail.setText(display)
        if self.task_state_value == "DONE":
            color, background = "#126f32", "#e4f4e8"
        elif self.task_state_value == "FAILED":
            color, background = "#a91f21", "#fbe8e8"
        elif self.task_state_value in ("ABORT_REQUESTED", "SAFETY_STOP"):
            color, background = "#a85a00", "#fff0db"
        elif self.task_state_value in ("IDLE", "DISCONNECTED"):
            color, background = "#44515d", "#edf1f4"
        else:
            color, background = "#174f86", "#e5f0fa"
        self.task_detail.setStyleSheet(
            "color:{};background:{};border:1px solid {};padding:8px;"
            "font-size:20px;font-weight:700;".format(
                color, background, color
            )
        )
        if self.task_state_value == "DONE":
            self.append_log("SUCCESS", "抓取流程已完成")
        elif self.task_state_value == "FAILED":
            self.append_log("ERROR", "抓取流程失败")
        self._refresh_controls()

    def _set_pick_availability(self, pick_ready):
        self._pick_services_ready = pick_ready
        self._refresh_controls()

    def _set_task_active(self, active):
        self.task_active = bool(active)
        self._refresh_controls()

    def _update_target_base(self, target):
        self.latest_target_base = target
        for label, key in zip(self.apple_values, ("x_mm", "y_mm", "z_mm")):
            label.setText("{:.1f}".format(target[key]))
        self._refresh_controls()

    def _update_target_info(self, target):
        if target.get("track") is None or self.visible_apple_tracks.get(target.get("id")) != target["track"]:
            return
        self.latest_target_info = target
        if (self.confirmed_target_id is not None
                and target.get("id") == self.confirmed_target_id
                and target["received"] > self.target_confirmed_at
                and self.confirmed_target_observed is None):
            self.confirmed_target_observed = target["received"]
        self.apple_id.setText(str(target.get("id", "--")))
        self.apple_confidence.setText(
            "{:.3f}".format(float(target.get("confidence", 0.0)))
        )

    def _update_apple_positions(self, apples):
        selected_id = self.pending_target_id
        selected_track = self.visible_apple_tracks.get(selected_id)
        visible_ids = set()
        visible_tracks = {}
        self.apple_table.blockSignals(True)
        self.apple_table.setUpdatesEnabled(False)
        try:
            self.apple_table.clearContents()
            self.apple_table.setRowCount(len(apples))
            selected_row = -1
            for row, apple in enumerate(apples):
                target_id = int(apple["id"])
                visible_ids.add(target_id)
                track = apple.get("track")
                if track is not None:
                    visible_tracks[target_id] = track
                values = [apple["id"], apple["confidence"], apple["x"], apple["y"], apple["z"]]
                for column, value in enumerate(values):
                    text = str(value) if column == 0 else "{:.3f}".format(float(value))
                    self.apple_table.setItem(row, column, QTableWidgetItem(text))
                if (selected_track is not None and track == selected_track
                        or selected_track is None and target_id == selected_id):
                    selected_row = row
            if selected_row >= 0:
                self.apple_table.selectRow(selected_row)
                self.pending_target_id = int(apples[selected_row]["id"])
            else:
                self.pending_target_id = None
        except (KeyError, TypeError, ValueError) as exc:
            self.append_log("ERROR", "苹果列表更新失败：{}".format(exc))
            return
        finally:
            self.apple_table.setUpdatesEnabled(True)
            self.apple_table.blockSignals(False)
        self.visible_apple_ids = tuple(sorted(target for target in visible_ids if target >= 0))
        self.visible_apple_tracks = visible_tracks
        info = self.latest_target_info
        if info and visible_tracks.get(info.get("id")) != info.get("track"):
            self.latest_target_info = None
            self.apple_id.setText("--")
            self.apple_confidence.setText("--")
        self.apple_frame += 1
        # Feed the resident preview while keeping real-pick confirmation explicit.
        if (self.visible_apple_ids and self.auto_pick is None and self.confirmed_target_id is None and not self._closing
                and not self.task_active and self.pick_worker is None and self.sim_started_ns is None
                and self.task_state_value not in ("ABORT_REQUESTED", "SAFETY_STOP")):
            if (self.preview_request is None or self.preview_request["target_id"] not in self.visible_apple_ids
                    or self.preview_request.get("target_track") != visible_tracks.get(self.preview_request["target_id"])):
                self.preview_request = self._request_visual_target(self.visible_apple_ids[0], preview_only=True)
        self._refresh_controls()

    def _apple_row_selected(self):
        row = self.apple_table.currentRow()
        item = self.apple_table.item(row, 0) if row >= 0 else None
        self.pending_target_id = None if item is None else int(item.text())
        self._refresh_controls()

    def _confirm_target(self):
        if not self.confirm_target_button.isEnabled():
            return
        self.target_confirmed_at = time.monotonic()
        self.confirmed_target_observed = None
        self.confirmed_target_id = self.pending_target_id
        self.confirmed_request_id = None
        self.perception = {}
        request = self._request_visual_target(self.confirmed_target_id, reuse=self.preview_request)
        if request is None:
            self.confirmed_target_id = None
        else:
            self.preview_request = request
            self.confirmed_request_id = request["request_id"]
            self.append_log("INFO", "已确认苹果目标 ID={}".format(self.confirmed_target_id))
        self._refresh_controls()

    def _request_visual_target(self, target_id, *, reuse=None, preview_only=False):
        track = self.visible_apple_tracks.get(target_id)
        if track is None:
            return None
        if not self.ros_worker.select_target_id(target_id):
            return None
        if (reuse and reuse["target_id"] == target_id and reuse.get("target_track") == track
                and read_message(SCENE_TARGET) == reuse):
            request = dict(reuse, preview_only=preview_only)
        else:
            selected_at = time.monotonic_ns()
            request = dict(target_id=target_id, request_id=str(selected_at),
                           confirmed_monotonic=selected_at / 1e9, preview_only=preview_only, target_track=track)
        if self.auto_pick is not None and self.auto_pick.deferred:
            request["deferred_tracks"] = sorted(self.auto_pick.deferred)
        try:
            write_message(SCENE_TARGET, request)
        except OSError as exc:
            self.append_log("ERROR", "写入视觉目标失败：{}".format(exc))
            return None
        return request

    def _start_background(self):
        if os.environ.get('ORCHARD_GUI_EXTERNAL_BACKGROUND') == '1':
            return
        log_dir = SCENE_RUNTIME / 'logs'
        launched_at = str(time.monotonic())
        python = str(Path.home() / 'miniconda3/bin/python')
        ros2 = shutil.which('ros2') or '/opt/ros/foxy/bin/ros2'
        for label, log_name, program, args in (
            ('场景桥接', 'scene_bridge.log', '/usr/bin/python3', ['simulation/mujoco/ros_trajectory_bridge.py']),
            ('候选后台', 'resident_perception.log', python,
             ['simulation/mujoco/resident_perception.py', '--confirmed-after', launched_at]),
            ('MoveIt', 'moveit.log', ros2, ['launch', 'simulation/mujoco/moveit/plan_only.launch.py']),
        ):
            log_file = str(log_dir / log_name)
            try:
                log_dir.mkdir(parents=True, exist_ok=True)
                with open(log_file, 'a', encoding='utf-8'):
                    pass
            except OSError as exc:
                self.append_log('WARNING', f'{label} 日志不可写 {log_file}：{exc}')
                log_file = os.devnull
            process = QProcess(self)
            process.setWorkingDirectory(str(PROJECT_ROOT))
            process.setProcessEnvironment(self._scene_child_environment())
            process.setProcessChannelMode(QProcess.MergedChannels)
            process.setStandardOutputFile(log_file, QIODevice.Append)
            process.errorOccurred.connect(
                lambda error, name=label, path=log_file: self.append_log('ERROR', f'{name} 启动失败 {error} · {path}'))
            process.finished.connect(
                lambda code, _status, name=label, path=log_file:
                self.append_log('ERROR', f'{name} 已退出 {code} · {path}') if not self._closing else None)
            self.background.append(process)
            process.start('/usr/bin/python3', ['simulation/mujoco/gui_child.py', str(os.getpid()), program, *args])

    @staticmethod
    def _scene_child_environment():
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert('ORCHARD_SCENE_RUNTIME', str(SCENE_RUNTIME))
        return environment

    def _take_camera_frame(self):
        image = self.ros_worker.take_camera_frame()
        if image is not None:
            self._update_camera_frame(image)

    def _update_camera_frame(self, image):
        self.camera_widget.set_image(image)
        if self.camera_widget.isVisible():
            self.camera_display_times.append(time.monotonic())

    def _update_perception(self):
        self.perception = get_status()
        rates = read_message(SCENE_RUNTIME / 'vision_fps.json')
        now = time.monotonic()
        if now - rates.get('updated_monotonic', 0) > 5.:
            rates = {}
        samples = self.camera_display_times
        display = (len(samples)-1)/(samples[-1]-samples[0]) if len(samples) > 1 and now-samples[-1] < 5. else None
        values = [rates.get(key) for key in ('camera', 'inference', 'cloud')] + [display]
        rate_text = ' · '.join(f'{name} {value:.1f}' if value is not None else f'{name} —'
                                for name, value in zip(('采集', '推理', '点云', '显示'), values))
        apple = self.perception.get('apple') or {}
        center = apple.get('center_m')
        apple_text = '' if center is None else f" · 球心 {tuple(round(v, 3) for v in center)} m · 半径 {apple['radius_m']*1000:.1f} mm"
        version = self.perception.get('version')
        self.perception_label.setText(
            f"FPS {rate_text}\n场景 {version or '—'} · 苹果 {self.perception.get('target_id', '—')}"
            f" · 时间戳 {self.perception.get('source_stamp') or '—'}{apple_text}\n"
            f"{self.perception.get('reason') or self.perception.get('state', '等待后台')} · 最优 #{self.perception.get('best', '—')}"
            f" · 有效 {self.perception.get('valid_candidates', 0)}/{self.perception.get('candidate_grid') or '—'}")

    def _check_pick_button(self, motion_busy, cleanup_busy, *, pin=False, pin_before=None):
        if motion_busy or cleanup_busy or self.service_workers:
            return None, "BUSY", "已有任务或服务正在运行"
        if not self.robot_connected:
            return None, "INVALID", "机械臂未连接"
        if not self._pick_services_ready:
            return None, "INVALID", "RealMan JSON 或抓取服务不可用"
        if not self.camera_connected:
            return None, "INVALID", "相机未连接"
        if self.confirmed_target_id is None or not self.confirmed_request_id:
            return None, "INVALID", "请先确认苹果目标"
        target = self.confirmed_target_id
        try:
            if pin:
                plan, best = pin_pick_candidate(target, self.confirmed_request_id, before=pin_before)
            else:
                plan, best = read_pick_candidate(target, self.confirmed_request_id)
        except PickSnapshotError as exc:
            return None, exc.state, str(exc)
        except (OSError, ValueError) as exc:
            return None, "INVALID", str(exc)
        return PickApple.Request(target_id=target, request_id=self.confirmed_request_id,
                                 scene_version=plan["scene_version"], candidate_id=best["candidate_id"],
                                 snapshot_id=plan["snapshot_id"]), "READY", ""

    def _refresh_controls(self):
        robot_running = self.process_manager.is_running("robot")
        camera_running = self.process_manager.is_running("camera")
        cleanup_busy = (
            self.cleanup_worker is not None and self.cleanup_worker.isRunning()
        )
        planning = self.sim_started_ns is not None or self.sim_planner.state() != QProcess.NotRunning
        picking = self.auto_pick is not None or self.pick_worker is not None or any(
            getattr(worker, "service_name", None) == AUTO_PICK_SERVICE
            for worker in self.service_workers
        )
        stopping = self.task_state_value in ("ABORT_REQUESTED", "SAFETY_STOP") or any(
            getattr(worker, "service_name", None) == STOP_SERVICE for worker in self.service_workers
        )
        motion_busy = planning or picking or self.task_active
        self.motion_value.setText("规划仿真中" if planning else "抓取任务中" if picking or self.task_active else "空闲")
        if self.sim_started_ns is not None:
            elapsed = (time.perf_counter_ns() - self.sim_started_ns) / 1e9
            self.sim_timing_value.setText(f"{self.sim_phase or '规划仿真进行中'} · {elapsed:.2f} s")
        if self.pick_started_ns is not None:
            elapsed = (time.perf_counter_ns() - self.pick_started_ns) / 1e9
            self.pick_timing_value.setText("抓取苹果进行中 · {:.2f} s".format(elapsed))
        if cleanup_busy:
            self.robot_button.setText("正在清理进程…")
            self.robot_button.setStyleSheet(
                "QPushButton { background:#d47b00; color:white; }"
            )
            self.camera_button.setText("正在清理进程…")
            self.camera_button.setStyleSheet(
                "QPushButton { background:#d47b00; color:white; }"
            )
        else:
            self._set_connect_button(
                self.robot_button,
                robot_running or self.robot_connected,
                "连接机械臂",
                "断开机械臂",
            )
            self._set_connect_button(
                self.camera_button,
                camera_running or self.camera_connected,
                "连接相机",
                "断开相机",
            )
        self.robot_button.setEnabled(not cleanup_busy and not planning and not picking)
        self.camera_button.setEnabled(not cleanup_busy and not planning and not picking)
        self.confirm_target_button.setEnabled(self.pending_target_id is not None and not motion_busy and not stopping)
        self._pick_identity, state, reason = self._check_pick_button(picking or self.task_active, cleanup_busy)
        self._pick_block_reason = (state, reason)
        self.pick_readiness_label.setText(f"真机抓取 · {state} · " + (reason or f"候选 #{self._pick_identity.candidate_id} 已就绪"))
        self.home_button.setEnabled(self.robot_connected and not motion_busy and not stopping and not self.service_workers)
        self.parameter_widget.apply_button.setEnabled(
            not any(isinstance(worker, ParameterServiceWorker) for worker in self.service_workers))
        self.auto_pick_button.setEnabled(bool(self.visible_apple_tracks.get(1) and self.camera_connected
                                              and self.robot_connected and self._pick_services_ready
                                              and not motion_busy and not stopping and not cleanup_busy
                                              and not self.service_workers))
        # Keep software stop available even if the heartbeat is temporarily
        # stale; the service call itself will report if the driver is absent.
        self.stop_button.setEnabled(True)

    @staticmethod
    def _set_connect_button(button, running, connect_text, disconnect_text):
        button.setText(disconnect_text if running else connect_text)
        if running:
            button.setStyleSheet(
                "QPushButton { background:#c62828; color:white; }"
                "QPushButton:hover { background:#a91f21; }"
            )
        else:
            button.setStyleSheet("")

    def _toggle_robot(self):
        if self.process_manager.is_running("robot"):
            if self.task_active:
                QMessageBox.warning(
                    self, "机械臂忙碌", "请先停止当前任务，再断开机械臂。"
                )
                return
            self.process_manager.stop("robot")
        elif self.robot_connected:
            self._start_process_cleanup(
                ("robot",), "正在断开外部机械臂进程"
            )
        else:
            # Network/IP configuration is intentionally manual.  The existing
            # launch script only checks connectivity before starting ROS nodes.
            self.process_manager.start_robot()
        self._refresh_controls()

    def _toggle_camera(self):
        if self.process_manager.is_running("camera"):
            self.process_manager.stop("camera")
        elif self.camera_connected:
            self._start_process_cleanup(
                ("camera",), "正在断开相机程序"
            )
        else:
            self.process_manager.start_camera()
        self._refresh_controls()

    def _start_process_cleanup(self, kinds, message):
        if self.cleanup_worker is not None and self.cleanup_worker.isRunning():
            return
        self.append_log("INFO", message)
        worker = ProcessCleanupWorker(kinds, self)
        self.cleanup_worker = worker
        worker.completed.connect(
            lambda success, detail, current=worker: self._cleanup_completed(
                current, success, detail
            )
        )
        worker.finished.connect(
            lambda current=worker: self._cleanup_worker_finished(current)
        )
        worker.start()

    def _cleanup_completed(self, worker, success, message):
        if worker is not self.cleanup_worker:
            return
        self.append_log("SUCCESS" if success else "ERROR", message)
        self._refresh_controls()

    def _cleanup_worker_finished(self, worker):
        if worker is self.cleanup_worker:
            self.cleanup_worker = None
        worker.deleteLater()
        self._refresh_controls()

    def _start_simulation_plan(self):
        if self.auto_pick is not None:
            self.append_log("WARNING", "规划仿真 · 一键自动抓取正在运行")
            return
        if self.sim_started_ns is not None or self.sim_planner.state() != QProcess.NotRunning:
            self.append_log("WARNING", "规划仿真 · 已有仿真任务在运行")
            return
        target_id = self.confirmed_target_id
        if target_id is None and self.preview_request:
            target_id = self.preview_request["target_id"]
        try:
            if target_id is None:
                raise ValueError("等待视觉发现苹果目标")
            plan = read_ready(target_id, require_current=False)
            start = plan.get("start_rad_m", [])[:6]
            if len(start) != 6 or not all(math.isfinite(value) for value in start):
                raise ValueError("仿真候选缺少有效的起始六轴")
        except (OSError, TypeError, ValueError) as exc:
            self._finish_simulation("规划仿真未启动", str(exc))
            return
        self.sim_started_ns = time.perf_counter_ns()
        self.sim_phase = ""
        self.sim_plan_timing = ""
        self.append_log("INFO", f"已请求 MuJoCo 仿真规划，苹果 ID={target_id}")
        arguments = [
            "simulation/mujoco/moveit/plan_grasp.py", "--cached-target-id", str(target_id),
            "--output", str(MUJOCO_PLAN),
            "--timing-target-id", str(target_id),
            "--gui-click-perf-ns", str(self.sim_started_ns),
        ]
        self.sim_planner.start("/usr/bin/python3", arguments)
        self._refresh_controls()

    def _mujoco_plan_finished(self, exit_code, exit_status):
        log = bytes(self.sim_planner.readAllStandardOutput()).decode("utf-8", errors="replace")
        if self._closing or self.sim_started_ns is None:
            return
        try:
            raw = MUJOCO_PLAN.read_bytes()
            plan = json.loads(raw)
        except (OSError, ValueError):
            plan = {}
        started = self.sim_started_ns
        if not isinstance(plan, dict) or plan.get("gui_click_perf_ns") != started:
            plan = {}
        self.sim_plan_timing = format_phase_times(plan.get("timings_ms", {}), SIM_TIMING)
        if (exit_status != QProcess.NormalExit or exit_code != 0 or plan.get("status") != "PLANNED"
                or plan.get("plan_only") is not True):
            failure = plan.get("reason") if plan.get("status") == "FAILED" else None
            lines = log.strip().splitlines()
            self._finish_simulation("MuJoCo 仿真规划失败", str(failure or (lines[-1] if lines else exit_code)))
            return
        try:
            request = dict(id=started, candidate_id=plan["selected"]["candidate_id"],
                           digest=hashlib.sha256(raw).hexdigest(), submitted_ns=time.perf_counter_ns())
            write_message(REQUEST, request)
            self.sim_playback_request = request
            self.sim_phase = "等待 MuJoCo Viewer"
            self._ensure_sim_viewer()
        except (OSError, KeyError, TypeError) as exc:
            self._cancel_sim_playback()
            self._finish_simulation("未能启动完整抓取仿真", str(exc))
            return
        self.append_log("INFO", f"候选 #{request['candidate_id']} 已规划，正在启动完整抓取仿真")
        self._refresh_controls()

    def _ensure_sim_viewer(self):
        lock = SCENE_RUNTIME / f"viewer-{os.geteuid()}.lock"
        with lock.open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
        if self.sim_viewer.state() == QProcess.NotRunning:
            self.sim_viewer_log = ""
            self.sim_viewer.start(str(Path.home() / "miniconda3/bin/python"), [
                "simulation/mujoco/run_sim.py", "--ros-bridge", "--contacts", "--valid-grasp-candidates-only",
            ])

    def _read_viewer_log(self):
        chunk = bytes(self.sim_viewer.readAllStandardOutput()).decode("utf-8", errors="replace")
        self.sim_viewer_log = (self.sim_viewer_log + chunk)[-4000:]

    def _sim_viewer_error(self, error):
        if error == QProcess.FailedToStart and self.sim_playback_request is not None and not self._closing:
            self._cancel_sim_playback()
            self._finish_simulation("MuJoCo Viewer 启动失败", self.sim_viewer.errorString())

    def _sim_viewer_finished(self, exit_code, _exit_status):
        self._read_viewer_log()
        if self.sim_playback_request is not None and not self._closing:
            self._poll_sim_playback()
            if self.sim_playback_request is not None:
                self._cancel_sim_playback()
                lines = self.sim_viewer_log.strip().splitlines()
                self._finish_simulation("MuJoCo Viewer 已退出", lines[-1] if lines else str(exit_code))

    def _poll_sim_playback(self):
        request = self.sim_playback_request
        if request is None:
            return
        status = read_message(STATUS)
        if status.get("id") == request["id"]:
            state = status.get("state")
            phase = status.get("phase") if state == "RUNNING" else state
            self.sim_phase = SIM_PLAYBACK_STAGES.get(phase, phase or "等待仿真")
            if state not in ("VALIDATING", "RUNNING"):
                self._finish_simulation(self.sim_phase, status.get("detail"), success=state == "COMPLETED")
                return
            limit = PLAYBACK_TIMEOUT_S
        else:
            limit = ACCEPT_TIMEOUT_S
        if (time.perf_counter_ns() - request["submitted_ns"]) / 1e9 > limit:
            self._cancel_sim_playback()
            self._finish_simulation("等待 MuJoCo 仿真超时", "请确认 Viewer 正在运行且已加载当前代码")

    def _cancel_sim_playback(self):
        if self.sim_playback_request is not None:
            try:
                write_message(REQUEST, dict(self.sim_playback_request, cancelled=True))
            except OSError as exc:
                self.append_log("ERROR", str(exc))

    def _finish_simulation(self, label, detail=None, *, success=False):
        started = self.sim_started_ns
        self.sim_started_ns = self.sim_playback_request = None
        if started is not None:
            total = "按钮到结果 {:.2f} s".format((time.perf_counter_ns() - started) / 1e9)
            self.sim_timing_value.setText(label + "\n" + " · ".join(filter(None, (self.sim_plan_timing, total))))
        self.append_log("SUCCESS" if success else "ERROR", f"{label} · {detail}" if detail else label)
        self._refresh_controls()

    def _mujoco_plan_error(self, error):
        if error == QProcess.FailedToStart:
            self._finish_simulation("规划仿真未启动", self.sim_planner.errorString())

    def _start_apple_pick(self):
        if self.auto_pick is not None:
            self.append_log("WARNING", "抓取苹果 · 一键自动抓取正在运行")
            return
        cleanup_busy = self.cleanup_worker is not None and self.cleanup_worker.isRunning()
        request, _, reason = self._check_pick_button(
            self.task_active or self.pick_worker is not None, cleanup_busy, pin=True)
        if request is None:
            self.append_log("WARNING", f"抓取苹果 · {reason}")
            return
        self._submit_apple_pick(request, "抓取苹果")

    def _submit_apple_pick(self, request, purpose):
        self.pick_started_ns = time.perf_counter_ns()
        self.append_log("ROBOT", "请求苹果 ID={} 场景 {} 候选 #{} 快照 {}".format(
            request.target_id, request.scene_version, request.candidate_id, request.snapshot_id))
        self._run_service(SELECTED_PICK_SERVICE, 900.0, purpose, pick_request=request)

    def _start_auto_pick(self):
        if not self.auto_pick_button.isEnabled():
            return
        self.auto_pick = AutoPickBatch()
        self.append_log("INFO", f"一键自动抓取开始，视野内 {len(self.visible_apple_ids)} 个苹果")
        self.auto_pick_timer.start()
        self._poll_auto_pick()
        self._refresh_controls()

    def _poll_auto_pick(self):
        batch = self.auto_pick
        if batch is None or self._closing:
            return
        if self.task_state_value in ("ABORT_REQUESTED", "SAFETY_STOP"):
            self._finish_auto_pick("停止状态已触发")
            return
        if self.pick_worker is not None or self.task_active:
            return
        if not (self.camera_connected and self.robot_connected and self._pick_services_ready):
            self._finish_auto_pick("相机、机械臂或抓取服务不可用")
            return
        track = self.visible_apple_tracks.get(1)
        if batch.target_track is None:
            if batch.after_pick_frame is not None:
                if self.apple_frame <= batch.after_pick_frame or track is None or track in batch.handled:
                    if time.monotonic() >= batch.deadline:
                        reason = "未收到抓取结束后的视觉帧" if self.apple_frame <= batch.after_pick_frame else ""
                        if not reason and track in batch.handled and track not in batch.deferred:
                            reason = "上一颗苹果仍是 1 号，避免重复抓取"
                        self._finish_auto_pick(reason)
                    return
                batch.after_pick_frame = None
            if track is None or track in batch.handled:
                self._finish_auto_pick()
                return
            batch.target_track = track
            batch.deadline = time.monotonic() + AUTO_PICK_WAIT_S
            request = self._request_visual_target(1)
            if request is None:
                self._finish_auto_pick("无法发送视觉目标")
                return
            self.preview_request = request
            self.confirmed_target_id = 1
            self.confirmed_request_id = request["request_id"]
            self.target_confirmed_at = time.monotonic()
            self.confirmed_target_observed = None
            self.append_log("INFO", "自动选择当前 1 号苹果，等待已通过初筛的候选")

        if time.monotonic() < batch.deadline:
            if track is not None and track != batch.target_track:
                batch.target_track = None
                self._clear_pick_confirmation()
                return
            if track is None:
                return
            cleanup_busy = self.cleanup_worker is not None and self.cleanup_worker.isRunning()
            request, _, _ = self._check_pick_button(False, cleanup_busy, pin=True, pin_before=batch.deadline)
            if request is not None:
                batch.handled.add(batch.target_track)
                self._submit_apple_pick(request, "自动抓取 1 号苹果")
                return
            if time.monotonic() < batch.deadline:
                return
        self.append_log("WARNING", "1 号苹果在 3 秒内无合适的预抓取位姿，本批跳过")
        batch.deferred.add(batch.target_track)
        batch.handled.add(batch.target_track)
        try:
            request = read_message(SCENE_TARGET)
            write_message(SCENE_TARGET, dict(request, deferred_tracks=sorted(batch.deferred)))
        except OSError:
            self._finish_auto_pick("无法更新视觉队列")
            return
        self._clear_pick_confirmation()
        batch.target_track = None
        batch.after_pick_frame = self.apple_frame
        batch.deadline = time.monotonic() + AUTO_PICK_WAIT_S

    def _finish_auto_pick(self, reason=""):
        batch = self.auto_pick
        if batch is None:
            return
        self.auto_pick = None
        self.auto_pick_timer.stop()
        self._clear_pick_confirmation()
        if batch.deferred:
            try:
                request = read_message(SCENE_TARGET)
                if "deferred_tracks" in request:
                    request.pop("deferred_tracks")
                    write_message(SCENE_TARGET, request)
            except OSError:
                self.append_log("WARNING", "未能清除自动抓取队列，下一次选择目标时重置")
        status = f"已结束 · {reason}" if reason else "已完成"
        self.append_log("WARNING" if reason else "INFO",
                        f"一键自动抓取{status} · 成功 {batch.picked} 个 · 跳过 {len(batch.deferred)} 个")
        self._refresh_controls()

    def _move_home(self):
        if not self.home_button.isEnabled():
            return
        self.append_log("ROBOT", "正在移动至配置的初始位姿")
        self._run_service(HOME_SERVICE, 90.0, "返回初始位")

    def _stop_motion(self):
        self._finish_auto_pick("操作者请求停止")
        self._cancel_sim_playback()
        if self.sim_planner.state() != QProcess.NotRunning:
            self.sim_planner.terminate()
        self._cancel_pending_pick_requests()
        self._clear_pick_confirmation()
        self.append_log("WARNING", "正在向控制器发送急停指令")
        self._run_service(STOP_SERVICE, 3.0, "急停")

    def _clear_pick_confirmation(self):
        if self.confirmed_target_id is not None:
            self.preview_request = None
        self.confirmed_target_id = self.confirmed_request_id = self.confirmed_target_observed = None

    def _cancel_pending_pick_requests(self):
        for worker in self.service_workers:
            if getattr(worker, "service_name", None) in (SELECTED_PICK_SERVICE, AUTO_PICK_SERVICE):
                worker.cancel_if_unsent()

    def _exit_application(self):
        self._exit_requested = True
        self.close()

    def _run_service(self, service_name, timeout, purpose, *, pick_request=None):
        if pick_request is None:
            worker = TriggerServiceWorker(service_name, timeout, self)
        else:
            worker = TriggerServiceWorker(service_name, timeout, self, service_type=PickApple,
                                          request=pick_request)
            self.pick_worker = worker
        self.service_workers.append(worker)
        worker.completed.connect(
            lambda success, message, current=worker, task=purpose: self._service_completed(
                current, task, success, message
            )
        )
        worker.finished.connect(
            lambda current=worker: self._service_worker_finished(current)
        )
        self._refresh_controls()
        worker.start()

    def _service_completed(self, worker, purpose, success, message):
        level = "SUCCESS" if success else "ERROR"
        if worker is self.pick_worker:
            response = worker.response
            timings = format_phase_times(dict(zip(response.stages, response.durations_ms)), PICK_TIMING) if response else ""
            total = "按钮到结果 {:.2f} s".format((time.perf_counter_ns() - self.pick_started_ns) / 1e9)
            self.pick_started_ns = None
            label = "真机抓取复核" if response is not None and response.dry_run else "真机 JSON 抓取"
            self.pick_timing_value.setText(label + "\n" + " · ".join(filter(None, (timings, total))))
            if response is not None and response.dry_run and success:
                level = "INFO"
            if response is not None and success and not response.dry_run:
                self.confirmed_target_id = self.confirmed_target_observed = None
                self.confirmed_request_id = None
                self.preview_request = None
            if self.auto_pick is not None:
                if not success or response is None:
                    self._finish_auto_pick("1 号苹果执行失败")
                elif response.dry_run:
                    self._finish_auto_pick("控制器处于演练模式")
                elif "release_gripper" not in response.stages:
                    self._finish_auto_pick("当前任务未完成释放夹爪")
                else:
                    self.auto_pick.picked += 1
                    self.auto_pick.target_track = None
                    self.auto_pick.after_pick_frame = self.apple_frame
                    self.auto_pick.deadline = time.monotonic() + AUTO_PICK_WAIT_S
        self.append_log(level, "{}: {}".format(purpose, message))
        self._refresh_controls()

    def _process_state_changed(self, _name, _running):
        self._refresh_controls()

    def _parameters_saved(self, values):
        if self.camera_connected:
            self._run_parameter_update(
                "/apple_detector",
                {"confidence_threshold": values["confidence_threshold"]},
                "苹果检测参数",
            )
        else:
            self.append_log("INFO", "视觉参数将在下次连接相机时生效")

        if (self.task_active or self.pick_worker is not None or self.auto_pick is not None
                or any(getattr(worker, "service_name", None) == HOME_SERVICE for worker in self.service_workers)):
            self.append_log(
                "WARNING", "运动参数已保存；任务结束后重新点击应用，或下次连接机械臂时生效"
            )
            return
        if not self.robot_connected:
            self.append_log(
                "INFO", "参数已保存，将在下次连接机械臂时生效"
            )
            return

        picker_values = {
            key: values[key]
            for key in (
                "movej_p_speed",
                "movel_speed",
                "home_speed",
                "home_joint_deg",
                "gripper_tcp_xyz_m",
                "gripper_tcp_rpy_deg",
            )
        }
        tcp_values = {
            "gripper_tcp_xyz_m": values["gripper_tcp_xyz_m"],
            "gripper_tcp_rpy_deg": values["gripper_tcp_rpy_deg"],
        }
        self._run_parameter_update(
            "/pick_task_manager", picker_values, "抓取/初始位姿/工具中心点参数",
            on_success=lambda: self._run_parameter_update(
                "/gripper_tcp_static_tf_publisher", tcp_values, "工具中心点 TF 配置"),
        )
        calibration_values = {
            "rotation_matrix": values["rotation_matrix"],
            "translation_m": values["translation_m"],
        }
        self._run_parameter_update(
            "/hand_eye_static_tf_publisher",
            calibration_values,
            "手眼标定坐标变换",
        )

    def _use_current_pose_as_home(self):
        if not self.robot_connected or self.latest_joint_deg is None:
            self.append_log("WARNING", "无法获取机械臂当前位姿")
            return
        try:
            self.parameter_widget.set_home_joint_deg(self.latest_joint_deg)
            self.append_log("SUCCESS", "当前位姿已同步至初始位姿")
        except Exception as exc:
            self.append_log("ERROR", "同步当前位姿失败：{}".format(exc))

    def _run_parameter_update(self, node_name, values, label, *, on_success=None):
        worker = ParameterServiceWorker(node_name, values, self)
        self.service_workers.append(worker)
        worker.completed.connect(
            lambda success, message: self._parameter_update_completed(label, success, message, on_success)
        )
        worker.finished.connect(
            lambda current=worker: self._service_worker_finished(current)
        )
        self._refresh_controls()
        worker.start()

    def _parameter_update_completed(self, label, success, message, on_success):
        self.append_log(
            "SUCCESS" if success else "ERROR",
            "{}: {}".format(label, message),
        )
        if success and on_success is not None and not self._closing:
            on_success()
    def _service_worker_finished(self, worker):
        if worker in self.service_workers:
            self.service_workers.remove(worker)
        if worker is self.pick_worker:
            self.pick_worker = None
        worker.deleteLater()
        self._refresh_controls()

    def closeEvent(self, event: QCloseEvent):
        if not self._exit_requested and not event.spontaneous():
            event.ignore()
            return
        self._closing = True
        self.auto_pick_timer.stop()
        if self.auto_pick is not None:
            self._finish_auto_pick("界面关闭")
        self.refresh_timer.stop()
        self.camera_timer.stop()
        self._cancel_sim_playback()
        if self.sim_viewer.state() != QProcess.NotRunning:
            self.sim_viewer.terminate()
            if not self.sim_viewer.waitForFinished(1500):
                self.sim_viewer.kill()
                self.sim_viewer.waitForFinished(1000)
        self._cancel_pending_pick_requests()
        if self.sim_planner.state() != QProcess.NotRunning:
            self.sim_planner.terminate()
            if not self.sim_planner.waitForFinished(5000):
                self.sim_planner.kill()
                self.sim_planner.waitForFinished(1000)
        if self.cleanup_worker is not None:
            self.cleanup_worker.cancel()
            self.cleanup_worker.wait(5000)
            self.cleanup_worker = None
        robot_task_pending = self.task_active or self.pick_worker is not None or any(
            getattr(worker, "service_name", None) == HOME_SERVICE for worker in self.service_workers
        )
        if robot_task_pending:
            stop_worker = TriggerServiceWorker(STOP_SERVICE, 1.0)
            stop_worker.start()
            if not stop_worker.wait(5000):
                stop_worker.cancel()
                stop_worker.wait(2500)
        for worker in list(self.service_workers):
            worker.cancel()
            worker.wait(7000)
        self.service_workers.clear()
        for child in self.background:
            if child.state() != QProcess.NotRunning:
                child.terminate()
                if not child.waitForFinished(3000):
                    child.kill()
                    child.waitForFinished(1000)
        self.process_manager.stop_all()
        # Also remove matching nodes that were started from another terminal or
        # survived an earlier abnormal GUI exit.
        terminate_project_processes(("camera", "robot"))
        self.ros_worker.stop()
        self.ros_worker.wait(3000)
        event.accept()
