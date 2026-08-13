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


def test_diagrams_are_not_split_by_described_subject(tmp_path: Path) -> None:
    items = [
        ImageItem(source_path=tmp_path / "diagram.jpg", ai_caption="A diagram of a computer system"),
        ImageItem(source_path=tmp_path / "computer_diagram.jpg", ai_caption="A computer diagram with labeled parts"),
        ImageItem(source_path=tmp_path / "network.jpg", ai_caption="A network flowchart with arrows"),
    ]
    for item in items:
        item.status = AnalysisStatus.RECOGNIZED
        item.proposed_base_name = item.ai_caption.lower().replace(" ", "_")

    CategoryService().assign_dynamic_categories(items, AnalysisMode.RENAME_SORT)

    assert [item.proposed_category for item in items] == ["Diagrams", "Diagrams", "Diagrams"]


def test_charts_are_not_sorted_as_documents_or_averages(tmp_path: Path) -> None:
    items = [
        ImageItem(source_path=tmp_path / "bar.jpg", ai_caption="A bar chart showing average values"),
        ImageItem(source_path=tmp_path / "doc_chart.jpg", ai_caption="A document with a bar chart of sales averages"),
        ImageItem(source_path=tmp_path / "graph.jpg", ai_caption="A line graph with labeled data points"),
        ImageItem(source_path=tmp_path / "savings.jpg", ai_caption="Savings by month with blue bars"),
        ImageItem(source_path=tmp_path / "revenue.jpg", ai_caption="Revenue over time with a rising line"),
        ImageItem(source_path=tmp_path / "expenses.jpg", ai_caption="Pie of monthly expenses and budget categories"),
        ImageItem(source_path=tmp_path / "annual.jpg", ai_caption="Annual revenue with orange bars"),
    ]
    for item in items:
        item.status = AnalysisStatus.RECOGNIZED
        item.proposed_base_name = item.ai_caption.lower().replace(" ", "_")

    CategoryService().assign_dynamic_categories(items, AnalysisMode.RENAME_SORT)

    assert [item.proposed_category for item in items] == [
        "Charts",
        "Charts",
        "Charts",
        "Charts",
        "Charts",
        "Charts",
        "Charts",
    ]


def test_short_chart_title_fragments_do_not_become_folders(tmp_path: Path) -> None:
    chart = ImageItem(source_path=tmp_path / "pers.jpg", ai_caption="Pers with blue bars")
    chart.status = AnalysisStatus.LOW_CONFIDENCE
    chart.proposed_base_name = "bar_chart"

    title_only = ImageItem(source_path=tmp_path / "pers_title.jpg", ai_caption="Pers")
    title_only.status = AnalysisStatus.RECOGNIZED
    title_only.proposed_base_name = "pers"

    CategoryService().assign_dynamic_categories([chart, title_only], AnalysisMode.RENAME_SORT)

    assert chart.proposed_category == "Charts"
    assert title_only.proposed_category == UNSORTED_CATEGORY


def test_repeated_unknown_subjects_can_still_form_dynamic_folder(tmp_path: Path) -> None:
    items = [
        ImageItem(source_path=tmp_path / "kayak1.jpg", ai_caption="Kayak on lake"),
        ImageItem(source_path=tmp_path / "kayak2.jpg", ai_caption="Blue kayak in water"),
    ]
    for item in items:
        item.status = AnalysisStatus.RECOGNIZED
        item.proposed_base_name = item.ai_caption.lower().replace(" ", "_")

    CategoryService().assign_dynamic_categories(items, AnalysisMode.RENAME_SORT)

    assert [item.proposed_category for item in items] == ["Kayaks", "Kayaks"]


def test_weak_statistical_words_do_not_become_categories(tmp_path: Path) -> None:
    item = ImageItem(source_path=tmp_path / "average_values.jpg", ai_caption="Average values and data labels")
    item.status = AnalysisStatus.RECOGNIZED
    item.proposed_base_name = "average_values"

    CategoryService().assign_dynamic_categories([item], AnalysisMode.RENAME_SORT)

    assert item.proposed_category == UNSORTED_CATEGORY

    savings = ImageItem(source_path=tmp_path / "savings_by_month.jpg", ai_caption="Savings by month")
    savings.status = AnalysisStatus.RECOGNIZED
    savings.proposed_base_name = "savings_by_month"

    CategoryService().assign_dynamic_categories([savings], AnalysisMode.RENAME_SORT)

    assert savings.proposed_category == UNSORTED_CATEGORY


def test_loader_discovers_supported_images_recursively(tmp_path: Path, make_image) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    image = make_image(nested / "photo.jpg")
    unsupported = nested / "notes.txt"
    unsupported.write_text("not an image")

    result = ImageLoader().discover([tmp_path])

    assert image.resolve() in result.supported
    assert unsupported.resolve() in result.unsupported
