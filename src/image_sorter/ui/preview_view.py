from __future__ import annotations

from collections import Counter
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from image_sorter.models.image_item import AnalysisMode, ImageItem
from image_sorter.services.categories import CategoryService, UNSORTED_CATEGORY
from image_sorter.services.collision_resolver import CollisionResolver


class PreviewView(QWidget):
    back_requested = Signal()
    export_requested = Signal()
    reanalyze_requested = Signal(object)
    view_original_requested = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.items: list[ImageItem] = []
        self.mode = AnalysisMode.RENAME_SORT
        self.selected_item: ImageItem | None = None
        self.collision_resolver = CollisionResolver()
        self.category_service = CategoryService()

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = QHBoxLayout()
        self.title = QLabel("Image Sorter")
        self.title.setObjectName("PageTitle")
        self.count = QLabel("0 Images")
        self.count.setObjectName("Muted")
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search preview")
        self.search.textChanged.connect(self.refresh_grid)
        header.addWidget(self.title)
        header.addStretch()
        header.addWidget(self.search)
        header.addWidget(self.count)

        splitter = QSplitter()
        self.folder_list = QListWidget()
        self.folder_list.setObjectName("FolderList")
        self.folder_list.setMaximumWidth(230)
        self.folder_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.folder_list.currentItemChanged.connect(lambda current, previous: self.refresh_grid())

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(14, 0, 0, 0)

        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(12)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.grid_host)

        self.details = QLabel("Select an image to compare original and export copy.")
        self.details.setObjectName("DetailsPanel")
        self.details.setWordWrap(True)

        right_layout.addWidget(scroll, 1)
        right_layout.addWidget(self.details)

        splitter.addWidget(self.folder_list)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)

        footer = QHBoxLayout()
        self.back = QPushButton("Back")
        self.reanalyze = QPushButton("Reanalyze Selected")
        self.export = QPushButton("Export Copies")
        self.export.setObjectName("PrimaryButton")
        self.back.clicked.connect(self.back_requested.emit)
        self.reanalyze.clicked.connect(self._reanalyze_selected)
        self.export.clicked.connect(self.export_requested.emit)
        footer.addWidget(self.back)
        footer.addStretch()
        footer.addWidget(self.reanalyze)
        footer.addWidget(self.export)

        root.addLayout(header)
        root.addWidget(splitter, 1)
        root.addLayout(footer)

    def set_items(self, items: list[ImageItem], mode: AnalysisMode) -> None:
        self.items = items
        self.mode = mode
        self.count.setText(f"{len(items)} Images")
        self.selected_item = items[0] if items else None
        self.refresh_folders()
        self.refresh_grid()
        self._update_details()

    def refresh_folders(self) -> None:
        current = self.current_folder()
        self.folder_list.clear()
        counts = Counter(self._folder_for(item) for item in self.items)
        ordered = ["Root"] if self.mode is AnalysisMode.RENAME_ONLY else self._ordered_folders(counts)
        for folder in ordered:
            count = counts.get(folder, 0)
            if count:
                row = QListWidgetItem(f"{folder} ({count})")
                row.setData(Qt.UserRole, folder)
                self.folder_list.addItem(row)
        if self.folder_list.count() == 0:
            return
        for index in range(self.folder_list.count()):
            item = self.folder_list.item(index)
            if item.data(Qt.UserRole) == current:
                self.folder_list.setCurrentRow(index)
                return
        self.folder_list.setCurrentRow(0)

    def refresh_grid(self) -> None:
        while self.grid.count():
            child = self.grid.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        folder = self.current_folder()
        query = self.search.text().strip().lower()
        visible = [
            item
            for item in self.items
            if self._folder_for(item) == folder
            and (
                not query
                or query in item.proposed_filename.lower()
                or query in item.original_filename.lower()
                or query in (item.ai_caption or "").lower()
            )
        ]

        columns = 3
        for index, item in enumerate(visible):
            from image_sorter.ui.image_card import ImageCard

            card = ImageCard(item, available_categories=self.category_service.available_categories(self.items))
            card.selected.connect(self._select_item)
            card.rename_requested.connect(self._rename_item)
            card.move_requested.connect(self._move_item)
            card.mark_unsorted_requested.connect(self._mark_unsorted)
            card.reanalyze_requested.connect(self.reanalyze_requested.emit)
            card.view_original_requested.connect(self.view_original_requested.emit)
            card.reset_requested.connect(self._reset_item)
            self.grid.addWidget(card, index // columns, index % columns)

        self.grid.setRowStretch((len(visible) + columns - 1) // columns, 1)

    def current_folder(self) -> str:
        item = self.folder_list.currentItem()
        if item is None:
            return "Root" if self.mode is AnalysisMode.RENAME_ONLY else UNSORTED_CATEGORY
        return item.data(Qt.UserRole)

    def _folder_for(self, item: ImageItem) -> str:
        if self.mode is AnalysisMode.RENAME_ONLY:
            return "Root"
        return item.proposed_category or UNSORTED_CATEGORY

    def _select_item(self, item: ImageItem) -> None:
        self.selected_item = item
        self._update_details()

    def _rename_item(self, item: ImageItem, filename: str) -> None:
        item.set_manual_filename(filename)
        self.collision_resolver.assign_preview_filenames(self.items, self.mode)
        self.refresh_folders()
        self.refresh_grid()
        self._select_item(item)

    def _move_item(self, item: ImageItem, category: str) -> None:
        item.move_to_category(category)
        self.collision_resolver.assign_preview_filenames(self.items, self.mode)
        self.refresh_folders()
        self.refresh_grid()
        self._select_item(item)

    def _mark_unsorted(self, item: ImageItem) -> None:
        item.mark_unsorted(self.mode)
        self.collision_resolver.assign_preview_filenames(self.items, self.mode)
        self.refresh_folders()
        self.refresh_grid()
        self._select_item(item)

    def _reset_item(self, item: ImageItem) -> None:
        item.reset_ai_suggestion(self.mode)
        self.collision_resolver.assign_preview_filenames(self.items, self.mode)
        self.refresh_folders()
        self.refresh_grid()
        self._select_item(item)

    def _reanalyze_selected(self) -> None:
        if self.selected_item:
            self.reanalyze_requested.emit(self.selected_item)

    def _update_details(self) -> None:
        item = self.selected_item
        if not item:
            self.details.setText("Select an image to compare original and export copy.")
            return
        export_path = item.export_relative_path(self.mode)
        self.details.setText(
            "ORIGINAL\n"
            f"{item.original_filename}\n"
            f"{Path(item.source_path)}\n\n"
            "->\n\n"
            "EXPORT COPY\n"
            f"{export_path}\n\n"
            f"{item.status.value}"
        )

    def _ordered_folders(self, counts: Counter[str]) -> list[str]:
        folders = [folder for folder in counts if folder != UNSORTED_CATEGORY]
        folders.sort(key=lambda folder: (-counts[folder], folder.lower()))
        if counts.get(UNSORTED_CATEGORY, 0):
            folders.append(UNSORTED_CATEGORY)
        return folders
