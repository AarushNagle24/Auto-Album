from __future__ import annotations

from pathlib import Path

from image_sorter.models.image_item import AnalysisStatus, ImageItem
from image_sorter.services.similarity import SimilarityService


def make_item(path: Path, base: str, caption: str, concepts: list[str]) -> ImageItem:
    item = ImageItem(source_path=path)
    item.status = AnalysisStatus.RECOGNIZED
    item.proposed_base_name = base
    item.ai_caption = caption
    item.concepts = concepts
    return item


def test_semantically_similar_images_share_group_base(tmp_path: Path) -> None:
    items = [
        make_item(
            tmp_path / "IMG_1001.jpg",
            "golden_retriever_running_beach",
            "Golden retriever running on beach",
            ["dog", "beach"],
        ),
        make_item(
            tmp_path / "IMG_1002.jpg",
            "dog_running_beach",
            "Dog running along beach",
            ["dog", "beach"],
        ),
        make_item(
            tmp_path / "IMG_1003.jpg",
            "golden_retriever_standing_beach",
            "Golden retriever standing on beach",
            ["dog", "beach"],
        ),
    ]

    SimilarityService("High").apply_similarity_groups(items)

    assert {item.proposed_base_name for item in items} == {"golden_retriever_beach"}


def test_perceptual_hash_distance_for_identical_images_is_zero(tmp_path: Path, make_image) -> None:
    first = make_image(tmp_path / "first.jpg", (120, 10, 10))
    second = make_image(tmp_path / "second.jpg", (120, 10, 10))
    service = SimilarityService()
    first_hash = service.compute_perceptual_hash(first)
    second_hash = service.compute_perceptual_hash(second)

    assert first_hash is not None
    assert second_hash is not None
    assert service.hash_distance(first_hash, second_hash) == 0
