from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class AnalysisMode(str, Enum):
    RENAME_SORT = "rename_sort"
    RENAME_ONLY = "rename_only"

    @property
    def label(self) -> str:
        if self is AnalysisMode.RENAME_SORT:
            return "Rename + Sort"
        return "Rename Only"


class AnalysisStatus(str, Enum):
    PENDING = "Pending"
    RECOGNIZED = "Recognized"
    LOW_CONFIDENCE = "Low Confidence"
    UNSORTED = "Unsorted"
    FAILED = "Failed"
    UNSUPPORTED = "Unsupported"

    @property
    def export_as_unsorted(self) -> bool:
        return self in {
            AnalysisStatus.UNSORTED,
            AnalysisStatus.FAILED,
            AnalysisStatus.UNSUPPORTED,
        }


@dataclass
class ImageItem:
    source_path: Path
    original_filename: str = ""
    thumbnail_path: Path | None = None
    ai_caption: str | None = None
    concepts: list[str] = field(default_factory=list)
    ai_base_name: str | None = None
    ai_category: str | None = None
    proposed_base_name: str | None = None
    proposed_filename: str = ""
    proposed_category: str | None = None
    status: AnalysisStatus = AnalysisStatus.PENDING
    perceptual_hash: str | None = None
    manually_renamed: bool = False
    manually_moved: bool = False
    unsupported_reason: str | None = None
    analysis_error: str | None = None

    def __post_init__(self) -> None:
        self.source_path = Path(self.source_path)
        if not self.original_filename:
            self.original_filename = self.source_path.name
        if not self.proposed_filename:
            self.proposed_filename = self.original_filename

    @property
    def source_suffix(self) -> str:
        return self.source_path.suffix or Path(self.original_filename).suffix

    def export_relative_path(self, mode: AnalysisMode) -> Path:
        if mode is AnalysisMode.RENAME_SORT and self.proposed_category:
            return Path(self.proposed_category) / self.proposed_filename
        return Path(self.proposed_filename)

    def set_ai_suggestion(
        self,
        *,
        base_name: str | None,
        filename: str,
        category: str | None,
        status: AnalysisStatus,
        caption: str | None = None,
        concepts: list[str] | None = None,
    ) -> None:
        self.ai_base_name = base_name
        self.ai_category = category
        self.proposed_base_name = base_name
        self.proposed_filename = filename
        self.proposed_category = category
        self.status = status
        self.ai_caption = caption
        self.concepts = concepts or []
        self.manually_renamed = False
        self.manually_moved = False

    def set_manual_filename(self, filename: str) -> None:
        self.proposed_filename = filename
        self.proposed_base_name = Path(filename).stem
        self.manually_renamed = True

    def move_to_category(self, category: str | None) -> None:
        self.proposed_category = category
        self.manually_moved = True
        if category == "Unsorted":
            self.status = AnalysisStatus.UNSORTED

    def mark_unsorted(self, mode: AnalysisMode) -> None:
        self.status = AnalysisStatus.UNSORTED
        self.proposed_base_name = None
        self.proposed_filename = self.original_filename
        self.proposed_category = "Unsorted" if mode is AnalysisMode.RENAME_SORT else None
        self.manually_moved = True
        self.manually_renamed = False

    def reset_ai_suggestion(self, mode: AnalysisMode) -> None:
        self.proposed_base_name = self.ai_base_name
        self.proposed_category = self.ai_category if mode is AnalysisMode.RENAME_SORT else None
        if self.ai_base_name:
            self.proposed_filename = f"{self.ai_base_name}{self.source_suffix}"
        else:
            self.proposed_filename = self.original_filename
            if mode is AnalysisMode.RENAME_SORT:
                self.proposed_category = "Unsorted"
        self.manually_renamed = False
        self.manually_moved = False

