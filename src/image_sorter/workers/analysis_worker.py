from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from image_sorter.config.settings import AppSettings
from image_sorter.models.image_item import AnalysisMode, ImageItem
from image_sorter.services.analysis_pipeline import AnalysisPipeline
from image_sorter.services.vision_model import ModelUnavailableError


class AnalysisWorker(QObject):
    progress = Signal(int, int, object)
    finished = Signal(list)
    cancelled = Signal(list)
    model_required = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        paths: list[Path],
        mode: AnalysisMode,
        settings: AppSettings,
        *,
        allow_download: bool = False,
    ) -> None:
        super().__init__()
        self.paths = paths
        self.mode = mode
        self.settings = settings
        self.allow_download = allow_download
        self._cancel_requested = False

    def cancel(self) -> None:
        self._cancel_requested = True

    @Slot()
    def run(self) -> None:
        try:
            pipeline = AnalysisPipeline(self.settings)
            items = pipeline.process_paths(
                self.paths,
                self.mode,
                allow_download=self.allow_download,
                progress_callback=self.progress.emit,
                cancel_requested=lambda: self._cancel_requested,
            )
            if self._cancel_requested:
                self.cancelled.emit(items)
            else:
                self.finished.emit(items)
        except ModelUnavailableError as exc:
            self.model_required.emit(str(exc))
        except Exception as exc:
            self.failed.emit(str(exc))


class SingleImageAnalysisWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)
    model_required = Signal(str)

    def __init__(
        self,
        item: ImageItem,
        mode: AnalysisMode,
        settings: AppSettings,
        *,
        allow_download: bool = False,
    ) -> None:
        super().__init__()
        self.item = item
        self.mode = mode
        self.settings = settings
        self.allow_download = allow_download

    @Slot()
    def run(self) -> None:
        try:
            pipeline = AnalysisPipeline(self.settings)
            analyzed = pipeline.process_one(
                self.item.source_path,
                self.mode,
                allow_download=self.allow_download,
            )
            self.item.thumbnail_path = analyzed.thumbnail_path
            self.item.perceptual_hash = analyzed.perceptual_hash
            self.item.set_ai_suggestion(
                base_name=analyzed.ai_base_name,
                filename=analyzed.proposed_filename,
                category=analyzed.proposed_category,
                status=analyzed.status,
                caption=analyzed.ai_caption,
                concepts=analyzed.concepts,
            )
            self.finished.emit(self.item)
        except ModelUnavailableError as exc:
            self.model_required.emit(str(exc))
        except Exception as exc:
            self.failed.emit(str(exc))

