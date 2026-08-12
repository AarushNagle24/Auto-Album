from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import shutil

from image_sorter.models.image_item import AnalysisMode, ImageItem
from image_sorter.services.collision_resolver import CollisionResolver


@dataclass
class ExportFailure:
    item: ImageItem
    error: str


@dataclass
class ExportSummary:
    processed: int = 0
    exported: int = 0
    unsorted: int = 0
    failures: list[ExportFailure] = field(default_factory=list)

    @property
    def failed(self) -> int:
        return len(self.failures)


class ExportService:
    """Copy original bytes into the output plan without mutating sources."""

    def __init__(self, collision_resolver: CollisionResolver | None = None) -> None:
        self.collision_resolver = collision_resolver or CollisionResolver()

    def build_destination_plan(
        self,
        items: list[ImageItem],
        destination_root: Path,
        mode: AnalysisMode,
    ) -> list[tuple[ImageItem, Path]]:
        destination_root = Path(destination_root)
        reserved: set[str] = set()
        plan: list[tuple[ImageItem, Path]] = []
        for item in items:
            relative_path = item.export_relative_path(mode)
            plan.append(
                (
                    item,
                    self.collision_resolver.destination_for(
                        destination_root,
                        relative_path,
                        reserved,
                    ),
                )
            )
        return plan

    def export_copies(
        self,
        items: list[ImageItem],
        destination_root: Path,
        mode: AnalysisMode,
        progress_callback=None,
        cancel_requested=None,
    ) -> ExportSummary:
        destination_root = Path(destination_root)
        summary = ExportSummary()
        self.collision_resolver.assign_preview_filenames(items, mode)
        plan = self.build_destination_plan(items, destination_root, mode)

        for index, (item, target) in enumerate(plan, start=1):
            if cancel_requested and cancel_requested():
                break

            summary.processed += 1
            if item.status.export_as_unsorted:
                summary.unsorted += 1

            try:
                if not item.source_path.exists():
                    raise FileNotFoundError(f"Missing source file: {item.source_path}")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item.source_path, target)
                summary.exported += 1
                if progress_callback:
                    progress_callback(index, len(items), item, target)
            except Exception as exc:
                summary.failures.append(ExportFailure(item=item, error=str(exc)))
                if progress_callback:
                    progress_callback(index, len(items), item, target)

        return summary
