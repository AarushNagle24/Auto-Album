from io import BytesIO
from zipfile import ZipFile

from services.exporter import create_zip_bytes, export_to_local_folder
from services.records import ProcessedImage
from utils.constants import MODE_RENAME_AND_SORT, UNSORTED_FOLDER


def _item(name: str, final_name: str, folder: str, data: bytes) -> ProcessedImage:
    return ProcessedImage(
        id=name,
        original_name=name,
        original_bytes=data,
        extension=".jpg",
        category=folder,
        final_name=final_name,
        status="recognized",
    )


def test_zip_export_preserves_folder_structure_and_original_bytes() -> None:
    dog_bytes = b"original dog bytes"
    unknown_bytes = b"unknown bytes"
    items = [
        _item("IMG_1.jpg", "dog.jpg", "Animals", dog_bytes),
        _item("IMG_2.jpg", "IMG_2.jpg", UNSORTED_FOLDER, unknown_bytes),
    ]

    zip_bytes = create_zip_bytes(items, MODE_RENAME_AND_SORT)

    with ZipFile(BytesIO(zip_bytes)) as archive:
        assert sorted(archive.namelist()) == ["Animals/dog.jpg", "unsorted/IMG_2.jpg"]
        assert archive.read("Animals/dog.jpg") == dog_bytes
        assert archive.read("unsorted/IMG_2.jpg") == unknown_bytes


def test_local_export_never_overwrites_existing_files(tmp_path) -> None:
    target_folder = tmp_path / "Animals"
    target_folder.mkdir()
    (target_folder / "dog.jpg").write_bytes(b"existing")
    item = _item("IMG_1.jpg", "dog.jpg", "Animals", b"new copy")

    written = export_to_local_folder([item], tmp_path, MODE_RENAME_AND_SORT)

    assert (target_folder / "dog.jpg").read_bytes() == b"existing"
    assert written[0].name == "dog_1.jpg"
    assert written[0].read_bytes() == b"new copy"


def test_export_sanitizes_traversal_like_names_inside_destination(tmp_path) -> None:
    item = _item("IMG_1.jpg", "../evil.jpg", "../outside", b"safe")

    written = export_to_local_folder([item], tmp_path, MODE_RENAME_AND_SORT)

    assert written[0].is_relative_to(tmp_path.resolve())
    assert written[0].read_bytes() == b"safe"

