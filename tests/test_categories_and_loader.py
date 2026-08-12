from __future__ import annotations

from pathlib import Path

from image_sorter.config.settings import CATEGORY_NAMES
from image_sorter.models.image_item import AnalysisMode, AnalysisStatus
from image_sorter.services.categories import CategoryService
from image_sorter.services.image_loader import ImageLoader


def test_category_assignment_uses_stable_top_level_categories() -> None:
    service = CategoryService()

    assert (
        service.assign_category(
            caption="Pepperoni pizza on a table",
            concepts=["pizza", "table"],
            original_filename="IMG_1.jpg",
            status=AnalysisStatus.RECOGNIZED,
            mode=AnalysisMode.RENAME_SORT,
        )
        == "Food"
    )
    assert (
        service.assign_category(
            caption="Amazon order page",
            concepts=["website", "order"],
            original_filename="Screenshot_2026.png",
            status=AnalysisStatus.RECOGNIZED,
            mode=AnalysisMode.RENAME_SORT,
        )
        == "Documents"
    )


def test_category_assignment_scores_strong_evidence() -> None:
    service = CategoryService()

    cases = {
        "Golden retriever running on a beach": "Animals",
        "Eiffel Tower at night": "Travel",
        "Red sports car parked on a street": "Vehicles",
        "Laptop computer on a desk": "Objects",
        "A wooden table in a room": "Objects",
        "Mountain sunset over the ocean": "Nature",
        "A fire with smoke and burning paper": "Nature",
        "A photo of flames in a fireplace": "Nature",
        "An invoice document with totals and text": "Documents",
        "A screenshot of an Amazon order page": "Documents",
        "A birthday cake with candles": "Food",
        "A blue sofa in a living room": "Objects",
        "Clouds over a grassy field": "Nature",
        "A guitar leaning against a wall": "Objects",
        "A red geometric background pattern": "Art",
        "Aurora lights over a dark sky": "Nature",
    }

    for caption, expected in cases.items():
        assert (
            service.assign_category(
                caption=caption,
                concepts=[],
                original_filename="IMG_1.jpg",
                status=AnalysisStatus.RECOGNIZED,
                mode=AnalysisMode.RENAME_SORT,
            )
            == expected
        )


def test_screenshots_are_not_a_top_level_category() -> None:
    assert "Screenshots" not in CATEGORY_NAMES


def test_fire_images_do_not_go_to_documents() -> None:
    service = CategoryService()

    assert (
        service.assign_category(
            caption="A fire with flames and smoke burning a piece of paper",
            concepts=["fire", "paper", "smoke"],
            original_filename="IMG_9999.jpg",
            status=AnalysisStatus.RECOGNIZED,
            mode=AnalysisMode.RENAME_SORT,
        )
        == "Nature"
    )


def test_vague_recognized_content_does_not_fallback_to_objects() -> None:
    service = CategoryService()

    assert (
        service.assign_category(
            caption="Blurry dark image",
            concepts=[],
            original_filename="IMG_0001.jpg",
            status=AnalysisStatus.RECOGNIZED,
            mode=AnalysisMode.RENAME_SORT,
        )
        == "Other"
    )


def test_loader_discovers_supported_images_recursively(tmp_path: Path, make_image) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    image = make_image(nested / "photo.jpg")
    unsupported = nested / "notes.txt"
    unsupported.write_text("not an image")

    result = ImageLoader().discover([tmp_path])

    assert image.resolve() in result.supported
    assert unsupported.resolve() in result.unsupported
