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


def test_filename_sanitization_handles_reserved_and_illegal_names() -> None:
    assert sanitize_stem('CON<>:"/\\|?*.') == "con_file"
    assert sanitize_filename("Pizza: on table", extension=".png") == "pizza_on_table.png"
    assert sanitize_filename("  .  ", extension=".jpg") == "image.jpg"

