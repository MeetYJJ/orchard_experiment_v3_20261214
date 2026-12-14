#!/usr/bin/env python3
import signal
import sys

import rclpy
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication


def main():
    rclpy.init(args=None)
    application = QApplication(sys.argv)
    application.setApplicationName("RML63-B 视觉抓取系统")
    application.setStyle("Fusion")

    # Create QApplication before importing the window modules.  This keeps Qt
    # platform-plugin discovery deterministic even when the Python environment
    # also contains an OpenCV wheel with its own Qt plugin directory.
    from rml63_gui.ui.main_window import MainWindow

    window = MainWindow()
    window.show()

    signal.signal(signal.SIGINT, lambda *_args: None)
    signal_timer = QTimer()
    signal_timer.timeout.connect(lambda: None)
    signal_timer.start(250)

    exit_code = application.exec_()
    if rclpy.ok():
        rclpy.shutdown()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
