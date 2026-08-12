from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget


class AnalysisView(QWidget):
    cancel_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(42, 42, 42, 42)
        layout.setSpacing(18)
        layout.setAlignment(Qt.AlignCenter)

        self.title = QLabel("Analysis Progress")
        self.title.setObjectName("PageTitle")
        self.progress = QProgressBar()
        self.progress.setMinimumWidth(520)
        self.progress.setTextVisible(True)
        self.current = QLabel("")
        self.current.setObjectName("Muted")
        self.cancel = QPushButton("Cancel Analysis")
        self.cancel.clicked.connect(self.cancel_requested.emit)

        layout.addWidget(self.title, alignment=Qt.AlignCenter)
        layout.addWidget(self.progress, alignment=Qt.AlignCenter)
        layout.addWidget(self.current, alignment=Qt.AlignCenter)
        layout.addWidget(self.cancel, alignment=Qt.AlignCenter)

    def start(self, title: str, total: int, cancel_text: str) -> None:
        self.title.setText(title)
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(0)
        self.current.setText("")
        self.cancel.setText(cancel_text)
        self.cancel.setEnabled(True)

    def update_progress(self, current: int, total: int, message: str) -> None:
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(current)
        self.current.setText(f"{current} / {total}   {message}")

    def set_message(self, message: str) -> None:
        self.current.setText(message)

    def finish(self, message: str) -> None:
        self.current.setText(message)
        self.cancel.setEnabled(False)

