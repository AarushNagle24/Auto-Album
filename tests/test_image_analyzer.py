from io import BytesIO

import numpy as np
from PIL import Image

from services.image_analyzer import ImageAnalyzer, build_output_plan, compute_statistics
from services.records import ManualEdit, ProcessedImage
from utils.constants import MODE_RENAME_AND_SORT, STATUS_ERROR, STATUS_RECOGNIZED, UNSORTED_FOLDER


class FakeCaptionModel:
    def __init__(self, caption: str) -> None:
        self.caption_text = caption

    def caption(self, _image: object) -> str:
        return self.caption_text


class FakeEmbeddingModel:
    def __init__(self, embedding: np.ndarray | None = None) -> None:
        self.embedding = embedding if embedding is not None else np.array([1.0, 0.0])

    def embed_image(self, _image: object) -> np.ndarray:
        return self.embedding


def _png_bytes() -> bytes:
    image = Image.new("RGB", (8, 8), color=(255, 0, 0))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_analyzer_preserves_bytes_and_generates_name() -> None:
    data = _png_bytes()
    analyzer = ImageAnalyzer(FakeCaptionModel("a picture of a red sports car"), FakeEmbeddingModel())

    item = analyzer.analyze_upload("IMG_123.PNG", data)

    assert item.original_bytes == data
    assert item.original_name == "IMG_123.PNG"
    assert item.final_name == "red_sports_car.PNG"
    assert item.status == STATUS_RECOGNIZED


def test_invalid_image_is_error_and_keeps_original_name() -> None:
    data = b"not an image"
    analyzer = ImageAnalyzer(FakeCaptionModel("black cat"), FakeEmbeddingModel())

    item = analyzer.analyze_upload("IMG_9999.jpg", data)

    assert item.status == STATUS_ERROR
    assert item.final_name == "IMG_9999.jpg"
    assert item.original_bytes == data


def test_uncertain_caption_goes_unsorted_with_original_name() -> None:
    data = _png_bytes()
    analyzer = ImageAnalyzer(FakeCaptionModel("an image"), FakeEmbeddingModel())

    item = analyzer.analyze_upload("IMG_5729.PNG", data)

    assert item.category == UNSORTED_FOLDER
    assert item.final_name == "IMG_5729.PNG"


def test_output_plan_uses_caption_derived_folder_for_heat_map() -> None:
    data = _png_bytes()
    analyzer = ImageAnalyzer(
        FakeCaptionModel("a heat map showing temperature air"),
        FakeEmbeddingModel(),
    )

    item = analyzer.analyze_upload("IMG_124.PNG", data)
    planned = build_output_plan([item], MODE_RENAME_AND_SORT)

    assert item.category == ""
    assert planned[0].category == "Heat Map"


def test_output_plan_never_uses_color_only_folder() -> None:
    item = ProcessedImage(
        id="one",
        original_name="IMG_1.jpg",
        original_bytes=b"1",
        extension=".jpg",
        clean_caption="yellow",
        embedding=np.array([1.0, 0.0]),
        status=STATUS_RECOGNIZED,
    )

    planned = build_output_plan([item], MODE_RENAME_AND_SORT)

    assert planned[0].category == UNSORTED_FOLDER
    assert planned[0].final_name == "IMG_1.jpg"


def test_similar_images_get_shared_numbered_base_name() -> None:
    items = [
        ProcessedImage(
            id="one",
            original_name="IMG_1.jpg",
            original_bytes=b"1",
            extension=".jpg",
            clean_caption="dog running on beach",
            embedding=np.array([1.0, 0.0]),
            status=STATUS_RECOGNIZED,
        ),
        ProcessedImage(
            id="two",
            original_name="IMG_2.jpg",
            original_bytes=b"2",
            extension=".jpg",
            clean_caption="golden retriever on beach",
            embedding=np.array([0.99, 0.01]),
            status=STATUS_RECOGNIZED,
        ),
    ]

    planned = build_output_plan(items, MODE_RENAME_AND_SORT, specificity=45, similarity_threshold=0.95)

    assert [item.final_name for item in planned] == ["dog_running_on_beach_1.jpg", "dog_running_on_beach_2.jpg"]
    assert {item.group_size for item in planned} == {2}


def test_manual_correction_can_move_uncertain_image_out_of_unsorted() -> None:
    item = ProcessedImage(
        id="one",
        original_name="IMG_1.jpg",
        original_bytes=b"1",
        extension=".jpg",
        clean_caption="",
        status="unsorted",
        category=UNSORTED_FOLDER,
        final_name="IMG_1.jpg",
    )

    planned = build_output_plan(
        [item],
        MODE_RENAME_AND_SORT,
        manual_edits={"one": ManualEdit(filename="receipt.jpg", folder="Documents")},
    )

    assert planned[0].category == "Documents"
    assert planned[0].final_name == "receipt.jpg"
    assert planned[0].status == STATUS_RECOGNIZED


def test_compute_statistics_returns_metric_mapping() -> None:
    items = [
        ProcessedImage(
            id="one",
            original_name="IMG_1.jpg",
            original_bytes=b"1",
            extension=".jpg",
            category="Animals",
            final_name="dog.jpg",
            status=STATUS_RECOGNIZED,
        ),
        ProcessedImage(
            id="two",
            original_name="IMG_2.jpg",
            original_bytes=b"2",
            extension=".jpg",
            category=UNSORTED_FOLDER,
            final_name="IMG_2.jpg",
            status="unsorted",
        ),
    ]

    stats = compute_statistics(items, MODE_RENAME_AND_SORT)

    assert stats["images_analyzed"] == 2
    assert stats["images_renamed"] == 1
    assert stats["images_sorted"] == 1
    assert stats["unsorted"] == 1
