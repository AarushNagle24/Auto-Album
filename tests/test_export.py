from __future__ import annotations

from pathlib import Path

from image_sorter.models.image_item import AnalysisMode, AnalysisStatus, ImageItem
from image_sorter.services.collision_resolver import CollisionResolver
from image_sorter.services.export import ExportService


def item_for(source: Path, base: str = "dog_beach") -> ImageItem:
    item = ImageItem(source_path=source)
    item.status = AnalysisStatus.RECOGNIZED
    item.proposed_base_name = base
    item.proposed_category = "Animals"
    CollisionResolver().assign_preview_filenames([item], AnalysisMode.RENAME_SORT)
    return item


def test_export_copies_without_modifying_original(tmp_path: Path, make_image, read_bytes) -> None:
    source = make_image(tmp_path / "IMG_1001.jpg")
    before = read_bytes(source)
    item = item_for(source)

    item.set_manual_filename("golden retriever: beach.jpg")
    item.move_to_category("Animals")
    after_preview_edits = read_bytes(source)

    destination = tmp_path / "export"
    summary = ExportService().export_copies([item], destination, AnalysisMode.RENAME_SORT)

    assert after_preview_edits == before
    assert read_bytes(source) == before
    assert source.exists()
    assert source.name == "IMG_1001.jpg"
    assert summary.exported == 1
    exported = destination / "Animals" / "golden retriever: beach.jpg"
    assert not exported.exists()
    safe_exported = destination / "Animals" / "golden_retriever_beach.jpg"
    assert safe_exported.exists()
    assert read_bytes(safe_exported) == before


def test_export_never_overwrites_existing_destination(tmp_path: Path, make_image, read_bytes) -> None:
    source = make_image(tmp_path / "IMG_1001.jpg", (10, 20, 30))
    existing_dir = tmp_path / "export" / "Animals"
    existing_dir.mkdir(parents=True)
    existing = existing_dir / "dog_beach.jpg"
    existing.write_bytes(b"existing file")
    item = item_for(source)

    summary = ExportService().export_copies([item], tmp_path / "export", AnalysisMode.RENAME_SORT)

    assert summary.exported == 1
    assert existing.read_bytes() == b"existing file"
    assert (existing_dir / "dog_beach_2.jpg").exists()
    assert read_bytes(source) == read_bytes(existing_dir / "dog_beach_2.jpg")


def test_export_reports_missing_original(tmp_path: Path) -> None:
    item = item_for(tmp_path / "missing.jpg")

    summary = ExportService().export_copies([item], tmp_path / "export", AnalysisMode.RENAME_SORT)

    assert summary.exported == 0
    assert summary.failed == 1


def test_export_cancellation_stops_after_current_file(tmp_path: Path, make_image) -> None:
    first = item_for(make_image(tmp_path / "one.jpg", (1, 2, 3)), "one")
    second = item_for(make_image(tmp_path / "two.jpg", (4, 5, 6)), "two")
    cancelled = {"value": False}

    def progress(*args) -> None:
        cancelled["value"] = True

    summary = ExportService().export_copies(
        [first, second],
        tmp_path / "export",
        AnalysisMode.RENAME_SORT,
        progress_callback=progress,
        cancel_requested=lambda: cancelled["value"],
    )

    assert summary.processed == 1
    assert summary.exported == 1

