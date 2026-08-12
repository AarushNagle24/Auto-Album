from __future__ import annotations

from pathlib import Path

from image_sorter.models.image_item import AnalysisMode, AnalysisStatus, ImageItem
from image_sorter.services.collision_resolver import CollisionResolver


def test_unsorted_sort_mode_keeps_original_name_in_unsorted_folder(tmp_path: Path) -> None:
    item = ImageItem(source_path=tmp_path / "IMG_4932.jpg")
    item.status = AnalysisStatus.UNSORTED

    CollisionResolver().assign_preview_filenames([item], AnalysisMode.RENAME_SORT)

    assert item.proposed_filename == "IMG_4932.jpg"
    assert item.proposed_category == "Unsorted"
    assert item.export_relative_path(AnalysisMode.RENAME_SORT) == Path("Unsorted/IMG_4932.jpg")


def test_unsorted_rename_only_keeps_original_name_at_root(tmp_path: Path) -> None:
    item = ImageItem(source_path=tmp_path / "IMG_4932.jpg")
    item.status = AnalysisStatus.UNSORTED

    CollisionResolver().assign_preview_filenames([item], AnalysisMode.RENAME_ONLY)

    assert item.proposed_filename == "IMG_4932.jpg"
    assert item.proposed_category is None
    assert item.export_relative_path(AnalysisMode.RENAME_ONLY) == Path("IMG_4932.jpg")

