from __future__ import annotations

from pathlib import Path

from image_sorter.models.image_item import AnalysisMode, AnalysisStatus, ImageItem
from image_sorter.services.collision_resolver import CollisionResolver


def recognized(path: Path, base: str, category: str = "Animals") -> ImageItem:
    item = ImageItem(source_path=path)
    item.status = AnalysisStatus.RECOGNIZED
    item.proposed_base_name = base
    item.proposed_category = category
    return item


def test_similar_auto_names_are_numbered_from_one(tmp_path: Path) -> None:
    items = [
        recognized(tmp_path / "IMG_1.jpg", "dog_beach"),
        recognized(tmp_path / "IMG_2.jpg", "dog_beach"),
        recognized(tmp_path / "IMG_3.jpg", "dog_beach"),
    ]

    CollisionResolver().assign_preview_filenames(items, AnalysisMode.RENAME_SORT)

    assert [item.proposed_filename for item in items] == [
        "dog_beach_1.jpg",
        "dog_beach_2.jpg",
        "dog_beach_3.jpg",
    ]


def test_manual_duplicate_names_are_resolved(tmp_path: Path) -> None:
    first = recognized(tmp_path / "one.jpg", "dog_beach")
    second = recognized(tmp_path / "two.jpg", "cat_chair")
    first.set_manual_filename("pet.jpg")
    second.set_manual_filename("pet.jpg")

    CollisionResolver().assign_preview_filenames([first, second], AnalysisMode.RENAME_SORT)

    assert first.proposed_filename == "pet.jpg"
    assert second.proposed_filename == "pet_2.jpg"


def test_rename_only_uses_root_level_paths(tmp_path: Path) -> None:
    item = recognized(tmp_path / "IMG_1.jpg", "dog_beach")

    CollisionResolver().assign_preview_filenames([item], AnalysisMode.RENAME_ONLY)

    assert item.proposed_category is None
    assert item.export_relative_path(AnalysisMode.RENAME_ONLY) == Path("dog_beach.jpg")

