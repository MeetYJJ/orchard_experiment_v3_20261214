import os
import signal
import threading
import time
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal
from rml63_gui.config import PROJECT_ROOT


PROCESS_MARKERS = {
    "camera": (
        str(Path(__file__).resolve().parents[2] / "run_vision.sh"),
        "/apple_vision/lib/apple_vision/apple_detector",
        "ros2 run apple_vision apple_detector",
        "simulation/mujoco/ros_dense_cloud_node.py",
        "-m apple_vision.apple_detector_node",
    ),
    "robot": (
        str(Path(__file__).resolve().parents[2] / "run_arm_stack.sh"),
        "ros2 launch orchard_picker orchard_picker.launch.py",
        "/orchard_picker/lib/orchard_picker/rm_json_bridge.py",
        "/orchard_picker/lib/orchard_picker/tcp_tf_publisher.py",
        "/orchard_picker/lib/orchard_picker/hand_eye_static_tf_publisher.py",
        "/orchard_picker/lib/orchard_picker/gripper_tcp_static_tf_publisher.py",
        "/orchard_picker/lib/orchard_picker/pick_task_manager.py",
    ),
}


def _matching_processes(kinds):
    markers = tuple(
        marker
        for kind in kinds
        for marker in PROCESS_MARKERS.get(kind, ())
    )
    if not markers:
        return {}
    own_pid = os.getpid()
    own_uid = os.getuid()
    matches = {}
    for proc_path in Path("/proc").iterdir():
        if not proc_path.name.isdigit():
            continue
        pid = int(proc_path.name)
        if pid == own_pid:
            continue
        try:
            if proc_path.stat().st_uid != own_uid:
                continue
            raw = (proc_path / "cmdline").read_bytes()
        except (OSError, PermissionError):
            continue
        command = raw.replace(b"\0", b" ").decode("utf-8", errors="replace")
        if not any(marker in command for marker in markers):
            continue
        try:
            cwd = (proc_path / 'cwd').resolve(strict=True)
            environment = (proc_path / 'environ').read_bytes().split(b'\0')
        except OSError:
            continue
        own_domain = os.fsencode(os.environ.get('ROS_DOMAIN_ID', '0'))
        domain = next((part.split(b'=', 1)[1] for part in environment if part.startswith(b'ROS_DOMAIN_ID=')), b'0')
        if domain != own_domain:
            continue
        if str(PROJECT_ROOT) + '/' in command or cwd == PROJECT_ROOT or PROJECT_ROOT in cwd.parents:
            matches[pid] = command.strip()
    return matches


def project_processes_running(kinds):
    return bool(_matching_processes(tuple(kinds)))


def terminate_project_processes(kinds=("camera", "robot"), cancel_event=None):
    """Stop only known orchard camera/robot processes owned by this user."""
    kinds = tuple(kinds)
    cancel_event = cancel_event or threading.Event()
    affected = set()
    phases = (
        (signal.SIGINT, 2.5),
        (signal.SIGTERM, 1.5),
        (signal.SIGKILL, 0.5),
    )
    for stop_signal, timeout in phases:
        matches = _matching_processes(kinds)
        if not matches:
            break
        affected.update(matches)
        for pid in matches:
            try:
                os.kill(pid, stop_signal)
            except (ProcessLookupError, PermissionError):
                pass
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if cancel_event.wait(0.1):
                return len(affected), bool(_matching_processes(kinds))
            if not _matching_processes(kinds):
                return len(affected), False
    return len(affected), bool(_matching_processes(kinds))


class ProcessCleanupWorker(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(self, kinds, parent=None):
        super().__init__(parent)
        self.kinds = tuple(kinds)
        self._cancel_requested = threading.Event()

    def run(self):
        try:
            count, remaining = terminate_project_processes(
                self.kinds, self._cancel_requested
            )
            if self._cancel_requested.is_set():
                self.completed.emit(False, "进程清理已取消")
            elif remaining:
                self.completed.emit(False, "仍有项目进程未能退出")
            elif count:
                self.completed.emit(True, "已清理 {} 个旧进程".format(count))
            else:
                self.completed.emit(True, "未发现需要清理的旧进程")
        except Exception as exc:
            self.completed.emit(False, "进程清理失败：{}".format(exc))

    def cancel(self):
        self._cancel_requested.set()
