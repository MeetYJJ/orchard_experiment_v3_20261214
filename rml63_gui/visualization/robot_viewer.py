import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QPointF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QWidget


def _numbers(text, count, default):
    if not text:
        return np.array(default, dtype=float)
    values = [float(value) for value in text.split()]
    if len(values) != count:
        return np.array(default, dtype=float)
    return np.array(values, dtype=float)


def _rpy_matrix(rpy):
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz.dot(ry).dot(rx)


def _transform(xyz, rpy):
    matrix = np.eye(4)
    matrix[:3, :3] = _rpy_matrix(rpy)
    matrix[:3, 3] = xyz
    return matrix


def _axis_rotation(axis, angle):
    axis = np.array(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm < 1e-9:
        return np.eye(4)
    x, y, z = axis / norm
    c, s = math.cos(angle), math.sin(angle)
    one_c = 1.0 - c
    rotation = np.array(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ]
    )
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    return matrix


def _load_stl(path):
    raw = Path(path).read_bytes()
    triangles = None
    if len(raw) >= 84:
        count = struct.unpack("<I", raw[80:84])[0]
        if 84 + count * 50 == len(raw):
            dtype = np.dtype(
                [
                    ("normal", "<f4", (3,)),
                    ("vertices", "<f4", (3, 3)),
                    ("attribute", "<u2"),
                ]
            )
            triangles = np.frombuffer(
                raw, dtype=dtype, count=count, offset=84
            )["vertices"].astype(float)
    if triangles is None:
        vertices = []
        for line in raw.decode("ascii", errors="ignore").splitlines():
            words = line.strip().split()
            if len(words) == 4 and words[0].lower() == "vertex":
                vertices.append([float(value) for value in words[1:]])
        triangles = np.array(vertices, dtype=float).reshape((-1, 3, 3))
    return triangles


def _sample_rows(values, maximum):
    if len(values) <= maximum:
        return values
    indices = np.linspace(0, len(values) - 1, maximum, dtype=int)
    return values[indices]


def _convex_hull(points):
    """Return a compact 2-D outline used to keep every link visually solid."""
    if len(points) < 3:
        return points
    ordered = np.unique(np.round(points, decimals=3), axis=0)
    if len(ordered) < 3:
        return ordered
    ordered = ordered[np.lexsort((ordered[:, 1], ordered[:, 0]))]

    def cross(origin, first, second):
        return (
            (first[0] - origin[0]) * (second[1] - origin[1])
            - (first[1] - origin[1]) * (second[0] - origin[0])
        )

    lower = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def _shade(color, factor):
    factor = max(0.55, min(1.15, float(factor)))
    return QColor(
        min(255, int(color.red() * factor)),
        min(255, int(color.green() * factor)),
        min(255, int(color.blue() * factor)),
    )


class RobotViewer(QWidget):
    status_message = pyqtSignal(str, str)
    DEFAULT_AZIMUTH_DEG = -45.0
    DEFAULT_ELEVATION_DEG = 25.0
    DEFAULT_ZOOM = 1.0

    def __init__(self, urdf_path, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 420)
        self.setMouseTracking(True)
        self.urdf_path = Path(urdf_path)
        self.joint_deg = [0.0] * 6
        self.azimuth_deg = self.DEFAULT_AZIMUTH_DEG
        self.elevation_deg = self.DEFAULT_ELEVATION_DEG
        self.zoom = self.DEFAULT_ZOOM
        self.last_mouse = None
        self.load_error = ""
        self.joints = []
        self.visuals = {}
        try:
            self._load_urdf_once()
        except Exception as exc:
            self.load_error = str(exc)

    def _load_urdf_once(self):
        root = ET.parse(str(self.urdf_path)).getroot()
        package_root = self.urdf_path.parent.parent
        mesh_lookup = {
            path.name.lower(): path
            for path in (package_root / "meshes").glob("*")
            if path.is_file()
        }
        for link in root.findall("link"):
            link_name = link.attrib["name"]
            visual = link.find("visual")
            if visual is None:
                continue
            origin = visual.find("origin")
            xyz = _numbers(
                None if origin is None else origin.get("xyz"),
                3,
                [0, 0, 0],
            )
            rpy = _numbers(
                None if origin is None else origin.get("rpy"),
                3,
                [0, 0, 0],
            )
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            filename = mesh.get("filename", "")
            mesh_name = Path(filename).name.lower()
            mesh_path = mesh_lookup.get(mesh_name)
            if mesh_path is None:
                raise FileNotFoundError("未找到 URDF 网格文件：{}".format(filename))
            triangles = _load_stl(mesh_path)
            self.visuals[link_name] = {
                "origin": _transform(xyz, rpy),
                # The projected outline is filled as one continuous body.  This
                # avoids the disconnected appearance caused by sparse STL faces.
                "outline": _sample_rows(triangles.reshape((-1, 3)), 700),
            }

        for joint in root.findall("joint"):
            if joint.get("type") not in ("revolute", "continuous"):
                continue
            origin = joint.find("origin")
            axis = joint.find("axis")
            self.joints.append(
                {
                    "name": joint.get("name", ""),
                    "parent": joint.find("parent").get("link"),
                    "child": joint.find("child").get("link"),
                    "origin": _transform(
                        _numbers(
                            None if origin is None else origin.get("xyz"),
                            3,
                            [0, 0, 0],
                        ),
                        _numbers(
                            None if origin is None else origin.get("rpy"),
                            3,
                            [0, 0, 0],
                        ),
                    ),
                    "axis": _numbers(
                        None if axis is None else axis.get("xyz"),
                        3,
                        [0, 0, 1],
                    ),
                }
            )
        if len(self.joints) != 6:
            raise ValueError(
                "URDF 应包含 6 个可运动关节，实际找到 {} 个".format(
                    len(self.joints)
                )
            )

    def set_joint_degrees(self, joint_deg):
        if len(joint_deg) != 6:
            return
        self.joint_deg = [float(value) for value in joint_deg]
        self.update()

    def reset_view(self):
        """Restore only the display camera; robot joint state is unchanged."""
        self.azimuth_deg = self.DEFAULT_AZIMUTH_DEG
        self.elevation_deg = self.DEFAULT_ELEVATION_DEG
        self.zoom = self.DEFAULT_ZOOM
        self.last_mouse = None
        self.update()

    def _link_transforms(self):
        transforms = {"base_link": np.eye(4)}
        for index, joint in enumerate(self.joints):
            parent = transforms.get(joint["parent"], np.eye(4))
            transforms[joint["child"]] = (
                parent
                .dot(joint["origin"])
                .dot(
                    _axis_rotation(
                        joint["axis"], math.radians(self.joint_deg[index])
                    )
                )
            )
        return transforms

    def _view_rotation(self):
        azimuth = math.radians(self.azimuth_deg)
        elevation = math.radians(self.elevation_deg)
        # Camera basis expressed in Base.  The screen horizontal basis has no
        # Base-Z component, therefore Base +Z always projects vertically up.
        right = np.array([-math.sin(azimuth), math.cos(azimuth), 0.0])
        up = np.array(
            [
                -math.cos(azimuth) * math.sin(elevation),
                -math.sin(azimuth) * math.sin(elevation),
                math.cos(elevation),
            ]
        )
        depth = np.array(
            [
                math.cos(azimuth) * math.cos(elevation),
                math.sin(azimuth) * math.cos(elevation),
                math.sin(elevation),
            ]
        )
        return np.vstack([right, up, depth])

    @staticmethod
    def _apply(transform, points):
        homogeneous = np.concatenate(
            [points, np.ones((points.shape[0], 1))], axis=1
        )
        return homogeneous.dot(transform.T)[:, :3]

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#f5f7f9"))
        if self.load_error:
            painter.setPen(QColor("#c62828"))
            painter.drawText(
                self.rect(),
                Qt.AlignCenter | Qt.TextWordWrap,
                "URDF 加载失败\n{}".format(self.load_error),
            )
            return

        transforms = self._link_transforms()
        rotation = self._view_rotation()
        rendered_links = []
        all_projected = []
        link_colors = [
            QColor("#d9e2ec"),
            QColor("#c8d8e8"),
            QColor("#b7cde1"),
            QColor("#a6c2da"),
            QColor("#95b7d3"),
            QColor("#84accb"),
            QColor("#73a1c4"),
        ]
        for link_index, (link_name, visual) in enumerate(self.visuals.items()):
            transform = transforms.get(link_name)
            if transform is None:
                continue
            visual_transform = transform.dot(visual["origin"])
            outline_world = self._apply(visual_transform, visual["outline"])
            outline_view = outline_world.dot(rotation.T)
            all_projected.append(outline_view[:, :2])
            rendered_links.append(
                (
                    float(outline_view[:, 2].mean()),
                    outline_view,
                    link_colors[link_index % len(link_colors)],
                )
            )

        if not all_projected:
            return
        projected = np.concatenate(all_projected, axis=0)
        minimum = projected.min(axis=0)
        maximum = projected.max(axis=0)
        span = np.maximum(maximum - minimum, 1e-4)
        margin = 36.0
        scale = min(
            max(1.0, self.width() - 2.0 * margin) / span[0],
            max(1.0, self.height() - 2.0 * margin) / span[1],
        ) * self.zoom
        center = (minimum + maximum) * 0.5
        screen_center = np.array([self.width() * 0.5, self.height() * 0.52])

        def screen(points):
            result = (points - center) * scale
            result[:, 1] *= -1.0
            return result + screen_center

        self._draw_ground_grid(painter, screen, rotation)

        for _depth, outline, color in sorted(
            rendered_links, key=lambda item: item[0]
        ):
            hull = _convex_hull(screen(outline[:, :2].copy()))
            if len(hull) >= 3:
                painter.setPen(QPen(QColor("#71869a"), 1.0))
                painter.setBrush(_shade(color, 0.88))
                painter.drawPolygon(
                    QPolygonF(
                        [QPointF(float(x), float(y)) for x, y in hull]
                    )
                )

        self._draw_axes(painter, screen, rotation, np.eye(4), 0.09, "基座")
        end_transform = transforms.get("Link6", np.eye(4))
        self._draw_axes(
            painter, screen, rotation, end_transform, 0.065, "机械臂末端"
        )

    @staticmethod
    def _draw_ground_grid(painter, screen_fn, view_rotation):
        painter.setPen(QPen(QColor("#d7dde3"), 0.8))
        extent = 0.45
        for value in np.linspace(-extent, extent, 7):
            lines = (
                np.array([[-extent, value, 0.0], [extent, value, 0.0]]),
                np.array([[value, -extent, 0.0], [value, extent, 0.0]]),
            )
            for line in lines:
                view = line.dot(view_rotation.T)
                points = screen_fn(view[:, :2].copy())
                painter.drawLine(
                    QPointF(float(points[0][0]), float(points[0][1])),
                    QPointF(float(points[1][0]), float(points[1][1])),
                )

    def _draw_axes(self, painter, screen_fn, view_rotation, transform, length, label):
        origin = transform[:3, 3]
        endpoints = np.vstack(
            [
                origin,
                origin + transform[:3, :3].dot(np.array([length, 0, 0])),
                origin + transform[:3, :3].dot(np.array([0, length, 0])),
                origin + transform[:3, :3].dot(np.array([0, 0, length])),
            ]
        )
        view = endpoints.dot(view_rotation.T)
        points = screen_fn(view[:, :2].copy())
        colors = [QColor("#d32f2f"), QColor("#2e9d50"), QColor("#1976d2")]
        for index, color in enumerate(colors, start=1):
            painter.setPen(QPen(color, 2.2))
            painter.drawLine(
                QPointF(float(points[0][0]), float(points[0][1])),
                QPointF(float(points[index][0]), float(points[index][1])),
            )
            painter.drawText(
                QPointF(float(points[index][0] + 3), float(points[index][1] - 3)),
                ("X", "Y", "Z")[index - 1],
            )
        painter.setPen(QColor("#293845"))
        painter.drawText(QPointF(points[0][0] + 4, points[0][1] - 4), label)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.last_mouse = event.pos()

    def mouseMoveEvent(self, event):
        if self.last_mouse is None or not (event.buttons() & Qt.LeftButton):
            return
        delta = event.pos() - self.last_mouse
        self.last_mouse = event.pos()
        self.azimuth_deg += delta.x() * 0.5
        self.elevation_deg = max(
            -80.0, min(80.0, self.elevation_deg + delta.y() * 0.5)
        )
        self.update()

    def mouseReleaseEvent(self, _event):
        self.last_mouse = None

    def wheelEvent(self, event):
        factor = 1.12 if event.angleDelta().y() > 0 else 1.0 / 1.12
        self.zoom = max(0.45, min(3.0, self.zoom * factor))
        self.update()
