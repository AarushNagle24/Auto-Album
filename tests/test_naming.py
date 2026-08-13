from __future__ import annotations

from image_sorter.services.naming import NamingService, sanitize_filename, sanitize_stem


def test_filename_generation_removes_filler_and_preserves_extension() -> None:
    service = NamingService()

    base = service.base_name_from_analysis(
        "An image appears to show a golden retriever running on a beach",
        [],
    )

    assert base == "golden_retriever_running_beach"
    assert service.filename_from_base(base, "IMG_4832.JPG") == "golden_retriever_running_beach.JPG"


def test_realistic_caption_names_prioritize_subjects() -> None:
    service = NamingService()

    assert service.base_name_from_analysis("Pepperoni pizza on a table", []) == "pepperoni_pizza"
    assert service.base_name_from_analysis("Eiffel Tower at night", []) == "eiffel_tower_night"
    assert (
        service.base_name_from_analysis("Red sports car parked on a street", [])
        == "red_sports_car_street"
    )
    assert service.base_name_from_analysis("Laptop computer on a desk", []) == "laptop_desk"
    assert service.base_name_from_analysis("Amazon order page screenshot", []) == "amazon_order_page"


def test_visual_information_names_keep_content_type() -> None:
    service = NamingService()

    assert service.base_name_from_analysis("Pers with blue bars", []) == "bar_chart"
    assert service.base_name_from_analysis("Savings by month with blue bars", []) == "bar_chart_saving_month"
    assert (
        service.base_name_from_analysis("A document with a bar chart of sales averages", [])
        == "bar_chart_sale_average"
    )
    assert (
        service.base_name_from_analysis("A computer diagram with labeled parts", [])
        == "diagram_computer"
    )


def test_filename_sanitization_handles_reserved_and_illegal_names() -> None:
    assert sanitize_stem('CON<>:"/\\|?*.') == "con_file"
    assert sanitize_filename("Pizza: on table", extension=".png") == "pizza_on_table.png"
    assert sanitize_filename("  .  ", extension=".jpg") == "image.jpg"
