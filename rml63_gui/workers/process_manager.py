import os
import re
from pathlib import Path

from PyQt5.QtCore import QObject, QProcess, pyqtSignal

from rml63_gui.config import ARM_SCRIPT, CAMERA_SERIAL, ENV_SCRIPT, VISION_SCRIPT


class StackProcessManager(QObject):
    log = pyqtSignal(str, str)
    process_state = pyqtSignal(str, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._processes = {
            "camera": self._make_process("camera"),
            "robot": self._make_process("robot"),
        }

    def _make_process(self, name):
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(
            lambda current=name: self._drain_output(current)
        )
        process.started.connect(
            lambda current=name: self.process_state.emit(current, True)
        )
        process.finished.connect(
            lambda _code, _status, current=name: self.process_state.emit(
                current, False
            )
        )
        process.errorOccurred.connect(
            lambda error, current=name: self.log.emit(
                "ERROR", "{}进程错误：{}".format(
                    "相机" if current == "camera" else "机械臂", int(error)
                )
            )
        )
        return process

    def _drain_output(self, name):
        process = self._processes[name]
        raw = bytes(process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        category = "VISION" if name == "camera" else "ROBOT"
        for line in raw.replace("\r", "\n").splitlines():
            line = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
            if line:
                self.log.emit(category, line)

    def is_running(self, name):
        return self._processes[name].state() != QProcess.NotRunning

    def start_camera(self):
        if self.is_running("camera"):
            return False
        command = (
            "source {env} && exec env -u QT_QPA_PLATFORM "
            "CAMERA_SERIAL={serial} SHOW_IMAGE=false "
            "{script}"
        ).format(
            env=ENV_SCRIPT,
            serial=CAMERA_SERIAL,
            script=VISION_SCRIPT,
        )
        self._start("camera", command)
        return True

    def start_robot(self):
        if self.is_running("robot"):
            return False
        command = (
            "source {env} && exec env ORCHARD_ARM_ENABLE=YES {script}"
        ).format(env=ENV_SCRIPT, script=ARM_SCRIPT)
        self._start("robot", command)
        return True

    def _start(self, name, command):
        process = self._processes[name]
        process.setWorkingDirectory(str(Path(__file__).resolve().parents[2]))
        display_name = "相机" if name == "camera" else "机械臂"
        self.log.emit("INFO", "正在启动{}程序".format(display_name))
        if name == "camera":
            process.start("/usr/bin/python3", ["simulation/mujoco/gui_child.py", str(os.getpid()),
                                               "/bin/bash", "-lc", command])
        else:
            process.start("/bin/bash", ["-lc", command])

    def stop(self, name, timeout_ms=5000):
        process = self._processes[name]
        if process.state() == QProcess.NotRunning:
            return
        display_name = "相机" if name == "camera" else "机械臂"
        self.log.emit("INFO", "正在停止{}程序".format(display_name))
        process.terminate()
        if not process.waitForFinished(timeout_ms):
            self.log.emit(
                "WARNING",
                "{}程序未在规定时间内退出，正在终止启动进程".format(display_name),
            )
            process.kill()
            process.waitForFinished(2000)

    def stop_all(self):
        self.stop("robot")
        self.stop("camera")
