from __future__ import annotations

from pathlib import Path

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
        == "Screenshots"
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

