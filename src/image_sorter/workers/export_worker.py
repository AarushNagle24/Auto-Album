from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from image_sorter.models.image_item import AnalysisMode, ImageItem
from image_sorter.services.export import ExportService


class ExportWorker(QObject):
    progress = Signal(int, int, object, object)
    finished = Signal(object)
    cancelled = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        items: list[ImageItem],
        destination: Path,
        mode: AnalysisMode,
    ) -> None:
        super().__init__()
        self.items = items
        self.destination = destination
        self.mode = mode
        self._cancel_requested = False

    def cancel(self) -> None:
        self._cancel_requested = True

    @Slot()
    def run(self) -> None:
        try:
            service = ExportService()
            summary = service.export_copies(
                self.items,
                self.destination,
                self.mode,
                progress_callback=self.progress.emit,
                cancel_requested=lambda: self._cancel_requested,
            )
            if self._cancel_requested:
                self.cancelled.emit(summary)
            else:
                self.finished.emit(summary)
        except Exception as exc:
            self.failed.emit(str(exc))

