from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QContextMenuEvent, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QLineEdit,
    QMenu,
    QVBoxLayout,
)

from image_sorter.services.categories import UNSORTED_CATEGORY
from image_sorter.models.image_item import ImageItem


class ImageCard(QFrame):
    selected = Signal(object)
    rename_requested = Signal(object, str)
    move_requested = Signal(object, str)
    mark_unsorted_requested = Signal(object)
    reanalyze_requested = Signal(object)
    view_original_requested = Signal(object)
    reset_requested = Signal(object)

    def __init__(self, item: ImageItem, available_categories: list[str] | None = None) -> None:
        super().__init__()
        self.item = item
        self.available_categories = available_categories or [UNSORTED_CATEGORY]
        self.setObjectName("ImageCard")
        self.setFrameShape(QFrame.StyledPanel)
        self.setFixedWidth(224)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        self.preview = QLabel()
        self.preview.setFixedSize(204, 148)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setObjectName("Thumbnail")

        self.filename = QLineEdit()
        self.filename.setObjectName("FilenameEdit")
        self.filename.editingFinished.connect(self._rename)

        self.original = QLabel()
        self.original.setObjectName("SmallMuted")
        self.folder = QLabel()
        self.folder.setObjectName("SmallMuted")
        self.status = QLabel()
        self.status.setObjectName("StatusBadge")

        layout.addWidget(self.preview)
        layout.addWidget(self.filename)
        layout.addWidget(self.original)
        layout.addWidget(self.folder)
        layout.addWidget(self.status)
        self.refresh()

    def refresh(self) -> None:
        self.filename.setText(self.item.proposed_filename)
        self.original.setText(f"Original: {self.item.original_filename}")
        self.folder.setText(self.item.proposed_category or "Root")
        self.status.setText(self.item.status.value)

        pixmap = QPixmap()
        if self.item.thumbnail_path:
            pixmap = QPixmap(str(self.item.thumbnail_path))
        if pixmap.isNull() and self.item.source_path.exists():
            pixmap = QPixmap(str(self.item.source_path))
        if pixmap.isNull():
            self.preview.setText("Preview unavailable")
            self.preview.setPixmap(QPixmap())
        else:
            self.preview.setText("")
            self.preview.setPixmap(
                pixmap.scaled(204, 148, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )

    def mousePressEvent(self, event) -> None:
        self.selected.emit(self.item)
        super().mousePressEvent(event)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        menu = QMenu(self)
        view = QAction("View Original", self)
        view.triggered.connect(lambda: self.view_original_requested.emit(self.item))
        reanalyze = QAction("Analyze Again", self)
        reanalyze.triggered.connect(lambda: self.reanalyze_requested.emit(self.item))
        mark_unsorted = QAction("Mark as Unsorted", self)
        mark_unsorted.triggered.connect(lambda: self.mark_unsorted_requested.emit(self.item))
        reset = QAction("Reset to AI Suggestion", self)
        reset.triggered.connect(lambda: self.reset_requested.emit(self.item))

        move_menu = menu.addMenu("Move to Folder")
        for category in self.available_categories:
            action = QAction(category, self)
            action.triggered.connect(
                lambda checked=False, value=category: self.move_requested.emit(self.item, value)
            )
            move_menu.addAction(action)

        menu.addAction(view)
        menu.addAction(reanalyze)
        menu.addAction(mark_unsorted)
        menu.addAction(reset)
        menu.exec(event.globalPos())

    def _rename(self) -> None:
        new_name = self.filename.text().strip()
        if new_name and new_name != self.item.proposed_filename:
            self.rename_requested.emit(self.item, new_name)
