import math
import os
import re
import tempfile

import yaml
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


class ParameterWidget(QWidget):
    log = pyqtSignal(str, str)
    parameters_saved = pyqtSignal(object)
    current_home_requested = pyqtSignal()

    DEFAULT_MATRIX = [
        [-0.85684041, -0.51514442, 0.02123071, 0.0757663],
        [0.51506258, -0.85709906, -0.00957856, 0.0625736],
        [0.02313116, 0.00272785, 0.99972872, 0.01734084],
        [0.0, 0.0, 0.0, 1.0],
    ]
    DEFAULT_HOME = [-0.267, -26.516, 101.196, -159.288, -98.282, 210.182]
    DEFAULT_TCP_XYZ_M = [0.0005, -0.005, 0.158]
    DEFAULT_TCP_RPY_DEG = [0.0, 0.0, 0.0]
    DEFAULT_SPEEDS = (20, 18, 20)
    DEFAULT_CONFIDENCE = 0.9

    def __init__(self, config_path, vision_config_path=None, parent=None):
        super().__init__(parent)
        self.config_path = str(config_path)
        self.vision_config_path = (
            None if vision_config_path is None else str(vision_config_path)
        )
        self.current_speeds = {
            "movej_p_speed": 8,
            "movel_speed": 5,
            "home_speed": 8,
        }
        self._loading_matrix = False
        self._matrix_precise = [[0.0] * 4 for _ in range(4)]
        self._matrix_dirty = set()

        self.matrix_table = QTableWidget(4, 4)
        self.matrix_table.horizontalHeader().setVisible(False)
        self.matrix_table.verticalHeader().setVisible(False)
        self.matrix_table.setMinimumHeight(150)
        self.matrix_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Stretch
        )
        self.matrix_table.verticalHeader().setSectionResizeMode(
            QHeaderView.Stretch
        )
        self.matrix_table.itemChanged.connect(self._matrix_item_changed)

        matrix_group = QGroupBox("手眼标定矩阵")
        matrix_layout = QVBoxLayout(matrix_group)
        matrix_layout.addWidget(self.matrix_table)

        self.home_inputs = [self._angle_spinbox() for _ in range(6)]
        home_group = QGroupBox("初始位姿")
        home_layout = QGridLayout(home_group)
        self._populate_two_column_grid(
            home_layout,
            ["J{}".format(index + 1) for index in range(6)],
            self.home_inputs,
        )
        self.current_home_button = QPushButton("获取当前位姿")
        self.current_home_button.clicked.connect(
            self.current_home_requested.emit
        )
        home_layout.addWidget(self.current_home_button, 3, 0, 1, 4)

        self.tcp_inputs = [
            self._linear_spinbox(),
            self._linear_spinbox(),
            self._linear_spinbox(),
            self._angle_spinbox(),
            self._angle_spinbox(),
            self._angle_spinbox(),
        ]
        tcp_group = QGroupBox("工具中心点 · robot_end 到指尖中点")
        tcp_layout = QGridLayout(tcp_group)
        self._populate_two_column_grid(
            tcp_layout,
            ["X", "Y", "Z", "RX", "RY", "RZ"],
            self.tcp_inputs,
        )

        self.movej_speed = self._speed_spinbox()
        self.movel_speed = self._speed_spinbox()
        self.home_speed = self._speed_spinbox()
        speed_group = QGroupBox("运动速度")
        speed_layout = QFormLayout(speed_group)
        speed_layout.addRow("预抓取", self.movej_speed)
        speed_layout.addRow("直线抓取/回撤", self.movel_speed)
        speed_layout.addRow("返回初始位", self.home_speed)

        self.confidence_threshold = QDoubleSpinBox()
        self.confidence_threshold.setRange(0.0, 1.0)
        self.confidence_threshold.setDecimals(2)
        self.confidence_threshold.setSingleStep(0.05)
        detection_group = QGroupBox("目标检测")
        detection_layout = QFormLayout(detection_group)
        detection_layout.addRow("苹果置信度阈值", self.confidence_threshold)

        self.apply_button = QPushButton("应用并保存")
        self.default_button = QPushButton("恢复默认设置")
        self.apply_button.clicked.connect(self.save)
        self.default_button.clicked.connect(self.restore_defaults)
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.default_button)
        button_layout.addWidget(self.apply_button)

        layout = QVBoxLayout(self)
        layout.addWidget(matrix_group)
        layout.addWidget(home_group)
        layout.addWidget(tcp_group)
        layout.addWidget(speed_group)
        layout.addWidget(detection_group)
        layout.addLayout(button_layout)
        layout.addStretch(1)
        self.load()

    @staticmethod
    def _populate_two_column_grid(layout, names, widgets):
        for index, (name, widget) in enumerate(zip(names, widgets)):
            row = index % 3
            column = 0 if index < 3 else 2
            label = QLabel(name)
            label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            layout.addWidget(label, row, column)
            layout.addWidget(widget, row, column + 1)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(3, 1)

    @staticmethod
    def _speed_spinbox():
        widget = QSpinBox()
        widget.setRange(1, 100)
        widget.setSuffix(" %")
        return widget

    @staticmethod
    def _angle_spinbox():
        widget = QDoubleSpinBox()
        widget.setRange(-360.0, 360.0)
        widget.setDecimals(4)
        widget.setSingleStep(0.1)
        widget.setSuffix(" °")
        return widget

    @staticmethod
    def _linear_spinbox():
        widget = QDoubleSpinBox()
        widget.setRange(-1000.0, 1000.0)
        widget.setDecimals(3)
        widget.setSingleStep(0.1)
        widget.setSuffix(" mm")
        return widget

    def _matrix_item_changed(self, item):
        if not self._loading_matrix and item.row() < 3:
            self._matrix_dirty.add((item.row(), item.column()))

    def _set_matrix(self, matrix):
        self._loading_matrix = True
        self._matrix_precise = [list(row) for row in matrix]
        for row in range(4):
            for column in range(4):
                item = QTableWidgetItem("{:.4f}".format(matrix[row][column]))
                item.setTextAlignment(Qt.AlignCenter)
                if row == 3:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    item.setBackground(QColor("#edf0f2"))
                self.matrix_table.setItem(row, column, item)
        self._matrix_dirty.clear()
        self._loading_matrix = False

    def load(self):
        try:
            with open(self.config_path, "r", encoding="utf-8") as stream:
                data = yaml.safe_load(stream)
            picker = data["pick_task_manager"]["ros__parameters"]
            calibration = data["hand_eye_static_tf_publisher"][
                "ros__parameters"
            ]
            rotation = [float(value) for value in calibration["rotation_matrix"]]
            translation = [float(value) for value in calibration["translation_m"]]
            matrix = [
                [rotation[0], rotation[1], rotation[2], translation[0]],
                [rotation[3], rotation[4], rotation[5], translation[1]],
                [rotation[6], rotation[7], rotation[8], translation[2]],
                [0.0, 0.0, 0.0, 1.0],
            ]
            self._set_matrix(matrix)

            home = [float(value) for value in picker["home_joint_deg"]]
            for widget, value in zip(self.home_inputs, home):
                widget.setValue(value)

            default_tcp_z = float(picker["gripper_length_to_tip_m"]) + float(
                picker["flange_adapter_length_m"]
            )
            tcp_xyz = [
                float(value)
                for value in picker.get(
                    "gripper_tcp_xyz_m", [0.0, 0.0, default_tcp_z]
                )
            ]
            tcp_rpy = [
                float(value)
                for value in picker.get("gripper_tcp_rpy_deg", [0.0, 0.0, 0.0])
            ]
            for widget, value in zip(self.tcp_inputs[:3], tcp_xyz):
                widget.setValue(value * 1000.0)
            for widget, value in zip(self.tcp_inputs[3:], tcp_rpy):
                widget.setValue(value)

            self.movej_speed.setValue(int(picker["movej_p_speed"]))
            self.movel_speed.setValue(int(picker["movel_speed"]))
            self.home_speed.setValue(int(picker["home_speed"]))
            self.current_speeds = {
                "movej_p_speed": self.movej_speed.value(),
                "movel_speed": self.movel_speed.value(),
                "home_speed": self.home_speed.value(),
            }
            if self.vision_config_path is not None:
                with open(
                    self.vision_config_path, "r", encoding="utf-8"
                ) as stream:
                    vision_data = yaml.safe_load(stream)
                confidence = float(
                    vision_data["apple_detector"]["ros__parameters"][
                        "confidence_threshold"
                    ]
                )
            else:
                confidence = self.DEFAULT_CONFIDENCE
            self.confidence_threshold.setValue(confidence)
            self.log.emit("INFO", "参数已加载")
        except Exception as exc:
            self._loading_matrix = False
            self.log.emit("ERROR", "参数加载失败：{}".format(exc))

    def restore_defaults(self):
        self._set_matrix(self.DEFAULT_MATRIX)
        for widget, value in zip(self.home_inputs, self.DEFAULT_HOME):
            widget.setValue(value)
        for widget, value in zip(
            self.tcp_inputs[:3], self.DEFAULT_TCP_XYZ_M
        ):
            widget.setValue(value * 1000.0)
        for widget, value in zip(
            self.tcp_inputs[3:], self.DEFAULT_TCP_RPY_DEG
        ):
            widget.setValue(value)
        self.movej_speed.setValue(self.DEFAULT_SPEEDS[0])
        self.movel_speed.setValue(self.DEFAULT_SPEEDS[1])
        self.home_speed.setValue(self.DEFAULT_SPEEDS[2])
        self.confidence_threshold.setValue(self.DEFAULT_CONFIDENCE)
        self.log.emit("INFO", "已恢复默认设置")

    def set_home_joint_deg(self, joint_deg):
        values = [float(value) for value in joint_deg]
        if len(values) != 6 or not all(math.isfinite(value) for value in values):
            raise ValueError("当前位姿必须包含六个有效关节角")
        for widget, value in zip(self.home_inputs, values):
            widget.setValue(value)

    def _matrix_values(self):
        values = []
        for row in range(3):
            row_values = []
            for column in range(4):
                if (row, column) in self._matrix_dirty:
                    item = self.matrix_table.item(row, column)
                    value = float(item.text())
                else:
                    value = self._matrix_precise[row][column]
                if not math.isfinite(value):
                    raise ValueError("手眼矩阵不能包含非有限数值")
                row_values.append(value)
            values.append(row_values)
        return values

    @staticmethod
    def _number(value):
        text = "{:.12g}".format(float(value))
        mantissa, exponent, power = text.partition("e")
        if "." not in mantissa:
            mantissa += ".0"
        return mantissa + exponent + power

    @classmethod
    def _replace_inline_list(cls, text, key, values):
        replacement = "    {}: [{}]".format(
            key, ", ".join(cls._number(value) for value in values)
        )
        updated, count = re.subn(
            r"(?m)^    {}:\s*\[[^\]]*\]".format(re.escape(key)),
            replacement,
            text,
            count=1,
        )
        if count != 1:
            raise ValueError("未找到 {} 配置项".format(key))
        return updated

    def save(self):
        try:
            matrix = self._matrix_values()
            home = [widget.value() for widget in self.home_inputs]
            tcp_xyz = [widget.value() / 1000.0 for widget in self.tcp_inputs[:3]]
            tcp_rpy = [widget.value() for widget in self.tcp_inputs[3:]]
            confidence = float(self.confidence_threshold.value())
            with open(self.config_path, "r", encoding="utf-8") as stream:
                text = stream.read()
            vision_text = None
            if self.vision_config_path is not None:
                with open(
                    self.vision_config_path, "r", encoding="utf-8"
                ) as stream:
                    vision_text = stream.read()
                vision_text, count = re.subn(
                    r"(?m)^(    confidence_threshold:)\s*[^\s#]+",
                    r"\g<1> {}".format(self._number(confidence)),
                    vision_text,
                    count=1,
                )
                if count != 1:
                    raise ValueError("未找到 confidence_threshold 配置项")

            rotation = [
                matrix[row][column]
                for row in range(3)
                for column in range(3)
            ]
            translation = [matrix[row][3] for row in range(3)]
            numbers = [self._number(value) for value in rotation]
            rotation_text = (
                "    rotation_matrix:\n"
                "      [{0}, {1}, {2},\n"
                "        {3}, {4}, {5},\n"
                "        {6}, {7}, {8}]"
            ).format(*numbers)
            text, count = re.subn(
                r"(?ms)^    rotation_matrix:\s*\[.*?\]",
                rotation_text,
                text,
                count=1,
            )
            if count != 1:
                raise ValueError("未找到 rotation_matrix 配置项")
            translation_text = "    translation_m: [{}]".format(
                ", ".join(self._number(value) for value in translation)
            )
            text, count = re.subn(
                r"(?m)^    translation_m:\s*\[[^\]]+\]",
                translation_text,
                text,
                count=1,
            )
            if count != 1:
                raise ValueError("未找到 translation_m 配置项")

            text = self._replace_inline_list(text, "home_joint_deg", home)
            # Both picker and static-TF sections contain the two TCP keys.
            for key, values in (
                ("gripper_tcp_xyz_m", tcp_xyz),
                ("gripper_tcp_rpy_deg", tcp_rpy),
            ):
                replacement = "    {}: [{}]".format(
                    key, ", ".join(self._number(value) for value in values)
                )
                text, count = re.subn(
                    r"(?m)^    {}:\s*\[[^\]]*\]".format(re.escape(key)),
                    replacement,
                    text,
                )
                if count != 2:
                    raise ValueError(
                        "{} 应同时存在于抓取和工具中心点配置中".format(key)
                    )

            replacements = {
                "movej_p_speed": self.movej_speed.value(),
                "movel_speed": self.movel_speed.value(),
                "home_speed": self.home_speed.value(),
            }
            for key, value in replacements.items():
                text, count = re.subn(
                    r"(?m)^(    {}:)\s*\d+\s*$".format(re.escape(key)),
                    r"\g<1> {}".format(value),
                    text,
                    count=1,
                )
                if count != 1:
                    raise ValueError("未找到 {} 配置项".format(key))

            directory = os.path.dirname(self.config_path)
            descriptor, temporary_path = tempfile.mkstemp(
                prefix="picker_params.", suffix=".yaml", dir=directory
            )
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    stream.write(text)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary_path, self.config_path)
            except Exception:
                try:
                    os.unlink(temporary_path)
                except OSError:
                    pass
                raise

            if self.vision_config_path is not None:
                vision_directory = os.path.dirname(self.vision_config_path)
                descriptor, temporary_path = tempfile.mkstemp(
                    prefix="apple_detector.",
                    suffix=".yaml",
                    dir=vision_directory,
                )
                try:
                    with os.fdopen(
                        descriptor, "w", encoding="utf-8"
                    ) as stream:
                        stream.write(vision_text)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary_path, self.vision_config_path)
                except Exception:
                    try:
                        os.unlink(temporary_path)
                    except OSError:
                        pass
                    raise

            self._matrix_precise = [
                list(row) for row in matrix
            ] + [[0.0, 0.0, 0.0, 1.0]]
            self._matrix_dirty.clear()
            self._loading_matrix = True
            for row in range(3):
                for column in range(4):
                    self.matrix_table.item(row, column).setText(
                        "{:.4f}".format(matrix[row][column])
                    )
            self._loading_matrix = False
            payload = {
                "rotation_matrix": rotation,
                "translation_m": translation,
                "movej_p_speed": self.movej_speed.value(),
                "movel_speed": self.movel_speed.value(),
                "home_speed": self.home_speed.value(),
                "home_joint_deg": home,
                "gripper_tcp_xyz_m": tcp_xyz,
                "gripper_tcp_rpy_deg": tcp_rpy,
                "confidence_threshold": confidence,
            }
            self.parameters_saved.emit(payload)
            self.log.emit("SUCCESS", "参数已保存")
        except Exception as exc:
            self.log.emit("ERROR", "参数保存失败：{}".format(exc))
            QMessageBox.critical(self, "保存失败", str(exc))
