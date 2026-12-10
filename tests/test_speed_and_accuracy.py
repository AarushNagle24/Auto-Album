from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image

from services.image_analyzer import AnalysisCache, ImageAnalyzer, Upload
from services.naming import clean_caption
from services.records import ProcessedImage
from services.semantic_categorizer import LabelEmbedder, clustering_vector, derive_semantic_categories
from utils.constants import STATUS_ERROR, STATUS_RECOGNIZED, UNSORTED_FOLDER
from utils.images import decode_for_inference


def _jpeg(color: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color=color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _unit(angle_degrees: float) -> np.ndarray:
    radians = np.deg2rad(angle_degrees)
    return np.array([np.cos(radians), np.sin(radians), 0.0], dtype=np.float32)


class BatchCaptioner:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def caption_batch(self, images: list[Image.Image]) -> list[str]:
        self.calls.append(len(images))
        return ["red sports car" if image.getpixel((0, 0))[0] > 128 else "blue ocean waves" for image in images]


class BatchEmbedder:
    """Red images embed near 0 degrees, everything else near 90 degrees."""

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        return np.stack([_unit(0) if image.getpixel((0, 0))[0] > 128 else _unit(90) for image in images])

    def embed_texts(self, texts: list[str], use_cache: bool = True) -> np.ndarray:
        return np.stack([_unit(10) for _text in texts])


def test_batched_pipeline_captions_in_batches_and_reuses_duplicate_captions() -> None:
    captioner = BatchCaptioner()
    analyzer = ImageAnalyzer(captioner, BatchEmbedder(), batch_size=8)
    uploads = [Upload(f"red_{i}.jpg", _jpeg((250, 0, 0)), i) for i in range(3)]
    uploads += [Upload("blue.jpg", _jpeg((0, 0, 250)), 3), Upload("broken.jpg", b"not an image", 4)]

    records = analyzer.analyze_many(uploads)

    assert [record.original_name for record in records] == ["red_0.jpg", "red_1.jpg", "red_2.jpg", "blue.jpg", "broken.jpg"]
    assert captioner.calls == [2]  # one red representative + the blue image, in a single batch
    assert analyzer.stats["captions_reused"] == 2
    assert all(record.clean_caption == "red sports car" for record in records[:3])
    assert records[3].clean_caption == "blue ocean waves"
    assert records[4].status == STATUS_ERROR
    assert records[0].caption_embedding is not None
    assert records[0].thumbnail_bytes is not None


def test_analysis_cache_skips_models_for_known_files() -> None:
    captioner = BatchCaptioner()
    cache = AnalysisCache()
    data = _jpeg((250, 0, 0))
    ImageAnalyzer(captioner, BatchEmbedder(), cache=cache).analyze_upload("a.jpg", data)

    again = ImageAnalyzer(captioner, BatchEmbedder(), cache=cache)
    record = again.analyze_upload("renamed.jpg", data, 1)

    assert captioner.calls == [1]
    assert again.stats["cache_hits"] == 1
    assert record.status == STATUS_RECOGNIZED
    assert record.original_name == "renamed.jpg"


def test_single_image_path_matches_batched_path() -> None:
    data = _jpeg((250, 0, 0))
    single = ImageAnalyzer(BatchCaptioner(), BatchEmbedder()).analyze_upload("x.jpg", data)
    batched = ImageAnalyzer(BatchCaptioner(), BatchEmbedder()).analyze_many([Upload("x.jpg", data)])[0]
    assert single.final_name == batched.final_name == "red_sports_car.jpg"


def test_draft_decoding_shrinks_large_jpegs() -> None:
    image = decode_for_inference(_jpeg((10, 20, 30), size=(4000, 3000)), max_side=768)
    assert max(image.size) <= 768
    assert image.mode == "RGB"


def test_clean_caption_collapses_repeated_words() -> None:
    assert clean_caption("a purple and blue dot dot dot dots") == "purple and blue dot"


def test_label_embedder_averages_several_phrasings() -> None:
    seen: list[str] = []

    def fake_embed(prompts: list[str]) -> np.ndarray:
        seen.extend(prompts)
        return np.stack([_unit(0) if "photo" in prompt else _unit(90) for prompt in prompts])

    vector = LabelEmbedder(fake_embed, templates=("a photo of {}", "a drawing of {}"))(["Dogs"])[0]
    assert seen == ["a photo of dogs", "a drawing of dogs"]
    assert np.allclose(vector, _unit(45), atol=1e-5)


def test_caption_blending_moves_vector_toward_caption() -> None:
    image = ProcessedImage(
        id="a", original_name="a.jpg", original_bytes=b"", extension=".jpg",
        embedding=_unit(0), caption_embedding=_unit(90),
    )
    assert np.allclose(clustering_vector(image, 0.0), _unit(0))
    blended = clustering_vector(image, 0.5)
    assert np.allclose(blended, _unit(45), atol=1e-5)


def test_ambiguous_images_go_unsorted_when_enabled() -> None:
    def image(image_id: str, angle: float, caption: str) -> ProcessedImage:
        return ProcessedImage(
            id=image_id, original_name=f"{image_id}.jpg", original_bytes=b"", extension=".jpg",
            clean_caption=caption, embedding=_unit(angle), status=STATUS_RECOGNIZED,
        )

    images = [
        image("d1", 0, "dog on grass"), image("d2", 4, "dog on grass"), image("edge", 40, "dog on grass"),
        image("c1", 90, "cat on sofa"), image("c2", 86, "cat on sofa"),
    ]
    normal = derive_semantic_categories(images, folder_threshold=0.75, caption_weight=0.0)
    strict = derive_semantic_categories(images, folder_threshold=0.75, caption_weight=0.0, ambiguity_margin=0.5)

    assert normal["edge"] != UNSORTED_FOLDER
    assert strict["edge"] == UNSORTED_FOLDER
    assert strict["d1"] != UNSORTED_FOLDER
