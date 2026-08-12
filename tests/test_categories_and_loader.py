from __future__ import annotations

from pathlib import Path

from image_sorter.models.image_item import AnalysisMode, AnalysisStatus, ImageItem
from image_sorter.services.categories import CategoryService, UNSORTED_CATEGORY
from image_sorter.services.image_loader import ImageLoader


def assign(caption: str, concepts: list[str] | None = None) -> str | None:
    return CategoryService().assign_category(
        caption=caption,
        concepts=concepts or [],
        original_filename="IMG_1.jpg",
        status=AnalysisStatus.RECOGNIZED,
        mode=AnalysisMode.RENAME_SORT,
    )


def test_category_assignment_creates_specific_dynamic_folders() -> None:
    cases = {
        "Pepperoni pizza on a table": "Pepperoni Pizza",
        "Golden retriever running on a beach": "Golden Retrievers",
        "Eiffel Tower at night": "Eiffel Tower",
        "Red sports car parked on a street": "Sports Cars",
        "Laptop computer on a desk": "Laptops",
        "A wooden table in a room": "Tables",
        "Mountain sunset over the ocean": "Mountain Sunsets",
        "A fire with smoke and burning paper": "Fire",
        "A photo of flames in a fireplace": "Fire",
        "An invoice document with totals and text": "Invoices",
        "A screenshot of an Amazon order page": "Amazon Orders",
        "A Google Play gift card lying on a wooden table": "Gift Cards",
        "A birthday cake with candles": "Birthday Cakes",
        "A blue sofa in a living room": "Sofas",
        "Clouds over a grassy field": "Clouds",
        "A guitar leaning against a wall": "Guitars",
        "A red geometric background pattern": "Geometric Patterns",
        "Aurora lights over a dark sky": "Aurora",
    }

    for caption, expected in cases.items():
        assert assign(caption) == expected


def test_screenshots_are_not_a_top_level_category() -> None:
    assert assign("A screenshot of an Amazon order page") != "Screenshots"


def test_fire_images_do_not_go_to_documents() -> None:
    assert (
        CategoryService().assign_category(
            caption="A fire with flames and smoke burning a piece of paper",
            concepts=["fire", "paper", "smoke"],
            original_filename="IMG_9999.jpg",
            status=AnalysisStatus.RECOGNIZED,
            mode=AnalysisMode.RENAME_SORT,
        )
        == "Fire"
    )


def test_vague_recognized_content_becomes_unsorted() -> None:
    assert assign("Blurry dark image") == UNSORTED_CATEGORY


def test_dynamic_categories_are_assigned_after_batch_analysis(tmp_path: Path) -> None:
    items = [
        ImageItem(source_path=tmp_path / "dog1.jpg", ai_caption="Golden retriever on beach"),
        ImageItem(source_path=tmp_path / "dog2.jpg", ai_caption="Golden retriever running"),
        ImageItem(source_path=tmp_path / "pizza.jpg", ai_caption="Pepperoni pizza on table"),
        ImageItem(source_path=tmp_path / "fire.jpg", ai_caption="Fire and smoke outside"),
    ]
    for item in items:
        item.status = AnalysisStatus.RECOGNIZED
        item.proposed_base_name = item.ai_caption.lower().replace(" ", "_")

    CategoryService().assign_dynamic_categories(items, AnalysisMode.RENAME_SORT)

    assert [item.proposed_category for item in items] == [
        "Golden Retrievers",
        "Golden Retrievers",
        "Pepperoni Pizza",
        "Fire",
    ]


def test_related_space_images_merge_into_space_folder(tmp_path: Path) -> None:
    items = [
        ImageItem(source_path=tmp_path / "galaxy.jpg", ai_caption="A spiral galaxy with bright stars"),
        ImageItem(source_path=tmp_path / "cluster1.jpg", ai_caption="A globular star cluster in deep space"),
        ImageItem(source_path=tmp_path / "cluster2.jpg", ai_caption="A colorful cluster in the night sky"),
    ]
    for item in items:
        item.status = AnalysisStatus.RECOGNIZED
        item.proposed_base_name = item.ai_caption.lower().replace(" ", "_")

    CategoryService().assign_dynamic_categories(items, AnalysisMode.RENAME_SORT)

    assert [item.proposed_category for item in items] == ["Space", "Space", "Space"]


def test_single_space_image_can_stay_specific(tmp_path: Path) -> None:
    item = ImageItem(source_path=tmp_path / "galaxy.jpg", ai_caption="A spiral galaxy with bright stars")
    item.status = AnalysisStatus.RECOGNIZED
    item.proposed_base_name = "spiral_galaxy_bright_stars"

    CategoryService().assign_dynamic_categories([item], AnalysisMode.RENAME_SORT)

    assert item.proposed_category == "Spiral Galaxies"


def test_gift_card_filename_is_not_sorted_as_table(tmp_path: Path) -> None:
    item = ImageItem(
        source_path=tmp_path / "table_google_play_gift.jpg",
        ai_caption=None,
        concepts=[],
    )
    item.status = AnalysisStatus.RECOGNIZED
    item.proposed_base_name = "table_google_play_gift"

    CategoryService().assign_dynamic_categories([item], AnalysisMode.RENAME_SORT)

    assert item.proposed_category == "Gift Cards"


def test_loader_discovers_supported_images_recursively(tmp_path: Path, make_image) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    image = make_image(nested / "photo.jpg")
    unsupported = nested / "notes.txt"
    unsupported.write_text("not an image")

    result = ImageLoader().discover([tmp_path])

    assert image.resolve() in result.supported
    assert unsupported.resolve() in result.unsupported
