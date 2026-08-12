from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from image_sorter.models.image_item import AnalysisMode


class DropZone(QFrame):
    paths_dropped = Signal(list)

    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.setObjectName("DropZone")
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        self.title = QLabel("Drag images or folders here")
        self.title.setObjectName("DropTitle")
        self.count = QLabel("0 images selected")
        self.count.setObjectName("DropCount")
        self.unsupported = QLabel("")
        self.unsupported.setObjectName("Muted")
        layout.addWidget(self.title)
        layout.addWidget(self.count)
        layout.addWidget(self.unsupported)

    def set_counts(self, selected: int, unsupported: int) -> None:
        self.count.setText(f"{selected} images selected")
        if unsupported:
            self.unsupported.setText(f"{unsupported} unsupported files skipped")
        else:
            self.unsupported.setText("")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [
            Path(url.toLocalFile())
            for url in event.mimeData().urls()
            if url.isLocalFile()
        ]
        if paths:
            self.paths_dropped.emit(paths)
            event.acceptProposedAction()


class ImportView(QWidget):
    add_images_clicked = Signal()
    add_folder_clicked = Signal()
    analyze_requested = Signal(object)
    paths_dropped = Signal(list)

    def __init__(self) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 28)
        root.setSpacing(20)

        header = QHBoxLayout()
        title_block = QVBoxLayout()
        title = QLabel("IMAGE SORTER")
        title.setObjectName("AppTitle")
        privacy = QLabel("Your images are analyzed locally and are not uploaded by Image Sorter.")
        privacy.setObjectName("Muted")
        title_block.addWidget(title)
        title_block.addWidget(privacy)

        actions = QHBoxLayout()
        self.add_images = QPushButton("Add Images")
        self.add_folder = QPushButton("Add Folder")
        self.add_images.clicked.connect(self.add_images_clicked.emit)
        self.add_folder.clicked.connect(self.add_folder_clicked.emit)
        actions.addWidget(self.add_images)
        actions.addWidget(self.add_folder)
        actions.addStretch()

        mode_box = QVBoxLayout()
        mode_title = QLabel("Mode")
        mode_title.setObjectName("SectionLabel")
        self.rename_sort = QRadioButton("Rename + Sort")
        self.rename_only = QRadioButton("Rename Only")
        self.rename_sort.setChecked(True)
        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.rename_sort)
        self.mode_group.addButton(self.rename_only)
        mode_box.addWidget(mode_title)
        mode_box.addWidget(self.rename_sort)
        mode_box.addWidget(self.rename_only)

        header.addLayout(title_block, 1)
        header.addLayout(actions)
        header.addSpacing(24)
        header.addLayout(mode_box)

        self.drop_zone = DropZone()
        self.drop_zone.paths_dropped.connect(self.paths_dropped.emit)

        self.analyze = QPushButton("Analyze Images")
        self.analyze.setObjectName("PrimaryButton")
        self.analyze.clicked.connect(lambda: self.analyze_requested.emit(self.mode()))

        root.addLayout(header)
        root.addWidget(self.drop_zone, 1)
        root.addWidget(self.analyze, alignment=Qt.AlignCenter)

    def mode(self) -> AnalysisMode:
        if self.rename_only.isChecked():
            return AnalysisMode.RENAME_ONLY
        return AnalysisMode.RENAME_SORT

    def set_counts(self, selected: int, unsupported: int) -> None:
        self.drop_zone.set_counts(selected, unsupported)

