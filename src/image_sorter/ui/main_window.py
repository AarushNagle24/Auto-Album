from __future__ import annotations

from pathlib import Path
import sys

from PySide6.QtCore import QThread, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
)

from image_sorter.config.settings import AppSettings, SUPPORTED_IMAGE_EXTENSIONS
from image_sorter.models.image_item import AnalysisMode, ImageItem
from image_sorter.services.collision_resolver import CollisionResolver
from image_sorter.services.categories import CategoryService
from image_sorter.services.image_loader import ImageLoader
from image_sorter.services.similarity import SimilarityService
from image_sorter.ui.analysis_view import AnalysisView
from image_sorter.ui.image_viewer import ImageViewerDialog
from image_sorter.ui.import_view import ImportView
from image_sorter.ui.preview_view import PreviewView
from image_sorter.ui.settings_dialog import SettingsDialog
from image_sorter.workers.analysis_worker import AnalysisWorker, SingleImageAnalysisWorker
from image_sorter.workers.export_worker import ExportWorker


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Image Sorter")
        self.resize(1180, 780)

        self.settings = AppSettings()
        self.loader = ImageLoader()
        self.selected_paths: list[Path] = []
        self.unsupported_paths: list[Path] = []
        self.items: list[ImageItem] = []
        self.mode = AnalysisMode.RENAME_SORT
        self.analysis_thread: QThread | None = None
        self.analysis_worker: AnalysisWorker | None = None
        self.export_thread: QThread | None = None
        self.export_worker: ExportWorker | None = None
        self.single_thread: QThread | None = None

        self.stack = QStackedWidget()
        self.import_view = ImportView()
        self.analysis_view = AnalysisView()
        self.preview_view = PreviewView()
        self.stack.addWidget(self.import_view)
        self.stack.addWidget(self.analysis_view)
        self.stack.addWidget(self.preview_view)
        self.setCentralWidget(self.stack)

        self._create_menu()
        self._connect_views()

    def _create_menu(self) -> None:
        settings_action = QAction("Settings", self)
        settings_action.triggered.connect(self._open_settings)
        self.menuBar().addAction(settings_action)

    def _connect_views(self) -> None:
        self.import_view.add_images_clicked.connect(self._add_images)
        self.import_view.add_folder_clicked.connect(self._add_folder)
        self.import_view.paths_dropped.connect(self._add_paths)
        self.import_view.analyze_requested.connect(self._start_analysis)
        self.analysis_view.cancel_requested.connect(self._cancel_current_operation)
        self.preview_view.back_requested.connect(lambda: self.stack.setCurrentWidget(self.import_view))
        self.preview_view.export_requested.connect(self._start_export)
        self.preview_view.reanalyze_requested.connect(self._reanalyze_item)
        self.preview_view.view_original_requested.connect(self._view_original)

    def _add_images(self) -> None:
        extensions = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_IMAGE_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Images",
            str(Path.home()),
            f"Images ({extensions});;All Files (*)",
        )
        self._add_paths([Path(file) for file in files])

    def _add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Add Folder", str(Path.home()))
        if folder:
            self._add_paths([Path(folder)])

    def _add_paths(self, paths: list[Path]) -> None:
        result = self.loader.discover(paths)
        existing = {path.resolve() for path in self.selected_paths if path.exists()}
        for path in result.supported:
            if path not in existing:
                self.selected_paths.append(path)
                existing.add(path)
        self.unsupported_paths.extend(result.unsupported)
        self.import_view.set_counts(len(self.selected_paths), len(self.unsupported_paths))

    def _start_analysis(self, mode: AnalysisMode, allow_download: bool = False) -> None:
        if not self.selected_paths:
            QMessageBox.information(self, "No Images", "Add images or a folder before analysis.")
            return

        self.mode = mode
        self.analysis_view.start(
            "Analysis Progress",
            len(self.selected_paths),
            "Cancel Analysis",
        )
        self.stack.setCurrentWidget(self.analysis_view)

        thread = QThread(self)
        worker = AnalysisWorker(
            self.selected_paths,
            mode,
            self.settings,
            allow_download=allow_download,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._analysis_progress)
        worker.finished.connect(self._analysis_finished)
        worker.cancelled.connect(self._analysis_cancelled)
        worker.model_required.connect(self._model_required)
        worker.failed.connect(self._operation_failed)
        for signal in (worker.finished, worker.cancelled, worker.model_required, worker.failed):
            signal.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self.analysis_thread = thread
        self.analysis_worker = worker
        thread.start()

    def _analysis_progress(self, current: int, total: int, item: ImageItem) -> None:
        self.analysis_view.update_progress(current, total, f"Analyzing: {item.original_filename}")

    def _analysis_finished(self, items: list[ImageItem]) -> None:
        self.items = items
        self.preview_view.set_items(self.items, self.mode)
        self.stack.setCurrentWidget(self.preview_view)

    def _analysis_cancelled(self, items: list[ImageItem]) -> None:
        self.items = items
        self.analysis_view.finish("Analysis cancelled.")
        if items:
            self.preview_view.set_items(self.items, self.mode)
            self.stack.setCurrentWidget(self.preview_view)

    def _model_required(self, message: str) -> None:
        if message.startswith("Setup is incomplete."):
            QMessageBox.critical(self, "Setup Incomplete", message)
            self.stack.setCurrentWidget(self.import_view)
            return

        reply = QMessageBox.question(
            self,
            "AI Model Required",
            "Image Sorter uses a local computer vision model.\n\n"
            f"{message}\n\n"
            "Download the model now?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.analysis_view.set_message("Downloading and loading the local AI model...")
            QTimer.singleShot(250, lambda: self._start_analysis(self.mode, allow_download=True))
        else:
            self.stack.setCurrentWidget(self.import_view)

    def _start_export(self) -> None:
        if not self.items:
            return
        destination = QFileDialog.getExistingDirectory(
            self,
            "Choose Export Destination",
            str(Path.home() / "Pictures"),
        )
        if not destination:
            return

        CollisionResolver().assign_preview_filenames(self.items, self.mode)
        self.analysis_view.start("Exporting Images", len(self.items), "Cancel Export")
        self.stack.setCurrentWidget(self.analysis_view)

        thread = QThread(self)
        worker = ExportWorker(self.items, Path(destination), self.mode)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._export_progress)
        worker.finished.connect(lambda summary: self._export_finished(summary, Path(destination)))
        worker.cancelled.connect(self._export_cancelled)
        worker.failed.connect(self._operation_failed)
        for signal in (worker.finished, worker.cancelled, worker.failed):
            signal.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self.export_thread = thread
        self.export_worker = worker
        thread.start()

    def _export_progress(self, current: int, total: int, item: ImageItem, target: Path) -> None:
        self.analysis_view.update_progress(current, total, f"Creating: {target}")

    def _export_finished(self, summary, destination: Path) -> None:
        message = (
            "Export Complete\n\n"
            f"{summary.processed} images processed\n"
            f"{summary.exported} exported successfully\n"
            f"{summary.unsorted} placed in Unsorted\n"
            "0 original files modified"
        )
        box = QMessageBox(self)
        box.setWindowTitle("Export Complete")
        box.setText(message)
        open_button = box.addButton("Open Export Folder", QMessageBox.AcceptRole)
        box.addButton("Done", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() == open_button:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(destination)))
        self.preview_view.set_items(self.items, self.mode)
        self.stack.setCurrentWidget(self.preview_view)

    def _export_cancelled(self, summary) -> None:
        QMessageBox.information(
            self,
            "Export Cancelled",
            f"{summary.exported} copies were exported before cancellation.",
        )
        self.stack.setCurrentWidget(self.preview_view)

    def _reanalyze_item(self, item: ImageItem) -> None:
        self.analysis_view.start("Analyzing One Image", 1, "Cancel Analysis")
        self.stack.setCurrentWidget(self.analysis_view)
        thread = QThread(self)
        worker = SingleImageAnalysisWorker(item, self.mode, self.settings, allow_download=False)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._single_analysis_finished)
        worker.model_required.connect(self._model_required)
        worker.failed.connect(self._operation_failed)
        for signal in (worker.finished, worker.model_required, worker.failed):
            signal.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self.single_thread = thread
        thread.start()

    def _single_analysis_finished(self, item: ImageItem) -> None:
        SimilarityService(self.settings.similarity_sensitivity).apply_similarity_groups(self.items)
        CategoryService().assign_dynamic_categories(self.items, self.mode)
        CollisionResolver().assign_preview_filenames(self.items, self.mode)
        self.preview_view.set_items(self.items, self.mode)
        self.stack.setCurrentWidget(self.preview_view)

    def _view_original(self, item: ImageItem) -> None:
        dialog = ImageViewerDialog(item.source_path, self)
        dialog.exec()

    def _cancel_current_operation(self) -> None:
        if self.analysis_worker:
            self.analysis_worker.cancel()
        if self.export_worker:
            self.export_worker.cancel()
        self.analysis_view.set_message("Cancellation requested. Waiting for the current file.")

    def _operation_failed(self, message: str) -> None:
        QMessageBox.critical(self, "Operation Failed", message)
        self.stack.setCurrentWidget(self.import_view if not self.items else self.preview_view)

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec():
            self.settings = dialog.updated_settings()


def apply_app_style(app: QApplication) -> None:
    app.setStyleSheet(
        """
        QMainWindow, QWidget {
            background: #f7f7f4;
            color: #1f2528;
            font-family: Segoe UI, Arial, sans-serif;
            font-size: 13px;
        }
        QPushButton {
            background: #ffffff;
            border: 1px solid #c7d0d6;
            border-radius: 6px;
            padding: 8px 14px;
        }
        QPushButton:hover {
            background: #eef5f2;
            border-color: #7ea59a;
        }
        QPushButton#PrimaryButton {
            background: #176b5f;
            color: white;
            border: 1px solid #176b5f;
            font-weight: 600;
            padding: 10px 18px;
        }
        QLabel#AppTitle {
            font-size: 28px;
            font-weight: 700;
            letter-spacing: 0;
        }
        QLabel#PageTitle {
            font-size: 22px;
            font-weight: 650;
            letter-spacing: 0;
        }
        QLabel#SectionLabel {
            font-weight: 650;
        }
        QLabel#Muted, QLabel#SmallMuted {
            color: #647174;
        }
        QLabel#SmallMuted {
            font-size: 11px;
        }
        QFrame#DropZone {
            background: #ffffff;
            border: 2px dashed #a9b8b8;
            border-radius: 8px;
            min-height: 360px;
        }
        QLabel#DropTitle {
            font-size: 22px;
            font-weight: 650;
        }
        QLabel#DropCount {
            color: #176b5f;
            font-size: 16px;
            font-weight: 600;
        }
        QFrame#ImageCard {
            background: #ffffff;
            border: 1px solid #d8dedf;
            border-radius: 8px;
        }
        QLabel#Thumbnail {
            background: #eef0ef;
            border-radius: 6px;
            color: #647174;
        }
        QLineEdit#FilenameEdit {
            border: 1px solid #cfd7d8;
            border-radius: 5px;
            padding: 5px;
            background: #fbfbfa;
        }
        QLabel#StatusBadge {
            color: #176b5f;
            font-size: 11px;
            font-weight: 650;
        }
        QListWidget#FolderList {
            background: #ffffff;
            border: 1px solid #d8dedf;
            border-radius: 8px;
            padding: 6px;
        }
        QLabel#DetailsPanel {
            background: #ffffff;
            border: 1px solid #d8dedf;
            border-radius: 8px;
            padding: 12px;
        }
        QProgressBar {
            border: 1px solid #c7d0d6;
            border-radius: 6px;
            background: #ffffff;
            height: 24px;
            text-align: center;
        }
        QProgressBar::chunk {
            background: #176b5f;
            border-radius: 5px;
        }
        """
    )


def run_app() -> int:
    app = QApplication(sys.argv)
    apply_app_style(app)
    window = MainWindow()
    window.show()
    return app.exec()
