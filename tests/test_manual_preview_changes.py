from __future__ import annotations

from pathlib import Path

from image_sorter.models.image_item import AnalysisMode, AnalysisStatus, ImageItem
from image_sorter.services.collision_resolver import CollisionResolver


def test_manual_move_mark_unsorted_and_reset(tmp_path: Path) -> None:
    item = ImageItem(source_path=tmp_path / "IMG_3001.jpg")
    item.set_ai_suggestion(
        base_name="eiffel_tower_night",
        filename="eiffel_tower_night.jpg",
        category="Travel",
        status=AnalysisStatus.RECOGNIZED,
        caption="Eiffel Tower at night",
        concepts=["eiffel tower", "night"],
    )

    item.set_manual_filename("paris_landmark.jpg")
    item.move_to_category("Buildings")
    CollisionResolver().assign_preview_filenames([item], AnalysisMode.RENAME_SORT)
    assert item.proposed_filename == "paris_landmark.jpg"
    assert item.proposed_category == "Buildings"

    item.mark_unsorted(AnalysisMode.RENAME_SORT)
    assert item.proposed_filename == "IMG_3001.jpg"
    assert item.proposed_category == "Unsorted"
    assert item.status == AnalysisStatus.UNSORTED

    item.reset_ai_suggestion(AnalysisMode.RENAME_SORT)
    assert item.proposed_filename == "eiffel_tower_night.jpg"
    assert item.proposed_category == "Travel"
    assert not item.manually_renamed
    assert not item.manually_moved

