from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QDialog, QLabel, QPushButton, QVBoxLayout


class ImageViewerDialog(QDialog):
    def __init__(self, image_path: Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(image_path.name)
        self.resize(920, 700)

        layout = QVBoxLayout(self)
        label = QLabel()
        label.setAlignment(Qt.AlignCenter)
        pixmap = QPixmap(str(image_path))
        if pixmap.isNull():
            label.setText("Preview unavailable")
        else:
            label.setPixmap(
                pixmap.scaled(880, 620, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )

        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        layout.addWidget(label, 1)
        layout.addWidget(close, alignment=Qt.AlignRight)

