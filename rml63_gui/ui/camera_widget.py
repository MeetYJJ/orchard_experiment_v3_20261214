from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QLabel,
    QVBoxLayout,
    QWidget,
)


class CameraWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._last_image = None
        self.image_label = QLabel("暂无相机画面")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(640, 400)
        self.image_label.setStyleSheet(
            "QLabel { background:#20262c; color:#d7dde2; border:1px solid #adb7c0; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.image_label, 1)

    def set_image(self, image):
        if not isinstance(image, QImage) or image.isNull():
            return
        self._last_image = image
        self._refresh_pixmap()

    def _refresh_pixmap(self):
        if self._last_image is None:
            return
        pixmap = QPixmap.fromImage(self._last_image)
        pixmap = pixmap.scaled(
            self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmap(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_pixmap()
