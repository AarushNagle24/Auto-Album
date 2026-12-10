from __future__ import annotations

import numpy as np

from evaluation.metrics import adjusted_rand_index, average_precision, normalized_mutual_info, precision_at_k, purity
from services.clustering import agglomerative_cluster
from services.feedback import FolderMemory
from services.image_analyzer import build_output_plan
from services.records import ProcessedImage
from services.search import ImageIndex
from services.semantic_categorizer import LabelEmbedder, derive_semantic_categories
from services.similarity import group_by_similarity
from utils.constants import FOLDER_STRATEGY_SEMANTIC, MODE_RENAME_AND_SORT, STATUS_RECOGNIZED, UNSORTED_FOLDER


def _unit(angle_degrees: float) -> np.ndarray:
    radians = np.deg2rad(angle_degrees)
    return np.array([np.cos(radians), np.sin(radians), 0.0], dtype=np.float32)


def _image(image_id: str, caption: str, embedding: np.ndarray) -> ProcessedImage:
    return ProcessedImage(
        id=image_id,
        original_name=f"{image_id}.jpg",
        original_bytes=image_id.encode(),
        extension=".jpg",
        clean_caption=caption,
        embedding=embedding,
        status=STATUS_RECOGNIZED,
    )


def test_average_linkage_does_not_chain_unrelated_images() -> None:
    # Each neighbour is ~0.97 similar, but the two ends are only ~0.77 similar.
    chain = np.stack([_unit(angle) for angle in (0, 14, 28, 42)])
    labels = agglomerative_cluster(chain, threshold=0.95)
    assert len(set(labels)) > 1


def test_agglomerative_cluster_groups_tight_clusters() -> None:
    points = np.stack([_unit(0), _unit(3), _unit(90), _unit(93)])
    assert agglomerative_cluster(points, threshold=0.9) == [0, 0, 1, 1]


def test_group_by_similarity_no_longer_chains() -> None:
    items = [(str(index), _unit(angle)) for index, angle in enumerate((0, 14, 28, 42))]
    groups = group_by_similarity(items, threshold=0.95)
    assert groups["0"] != groups["3"]


def test_semantic_folders_group_by_embedding_not_caption_words() -> None:
    images = [
        _image("a", "golden retriever on grass", _unit(0)),
        _image("b", "puppy playing with ball", _unit(2)),
        _image("c", "plate of pasta", _unit(90)),
    ]
    folders = derive_semantic_categories(images, folder_threshold=0.9)
    assert folders["a"] == folders["b"]
    assert folders["c"] != folders["a"]


def test_semantic_folders_use_clip_to_name_clusters() -> None:
    vocabulary = {"a photo of dogs": _unit(0), "a photo of food": _unit(90)}

    def fake_embed(prompts: list[str]) -> np.ndarray:
        return np.stack([vocabulary.get(prompt, _unit(200)) for prompt in prompts])

    images = [_image("a", "golden retriever on grass", _unit(1)), _image("b", "plate of pasta", _unit(89))]
    folders = derive_semantic_categories(
        images,
        label_embedder=LabelEmbedder(fake_embed),
        folder_threshold=0.9,
        general_labels=["Dogs", "Food"],
    )
    assert folders == {"a": "Dogs", "b": "Food"}


def test_folder_memory_learns_and_persists(tmp_path) -> None:
    path = tmp_path / "memory.npz"
    memory = FolderMemory(path=path)
    memory.add("k1", "Family", _unit(0))
    memory.add("k2", "Work", _unit(90))
    memory.save()

    reloaded = FolderMemory.load(path)
    assert len(reloaded) == 2
    assert reloaded.predict(_unit(5)).folder == "Family"
    assert reloaded.predict(_unit(45)) is None  # equally close to both: unsure

    reloaded.clear()
    assert not path.exists()


def test_output_plan_uses_learned_folder() -> None:
    memory = FolderMemory(path=None)
    memory.add("old", "Grandma Visit", _unit(0))
    images = [_image("new", "woman sitting on couch", _unit(3))]

    planned = build_output_plan(images, MODE_RENAME_AND_SORT, folder_strategy=FOLDER_STRATEGY_SEMANTIC, folder_memory=memory)
    assert planned[0].category == "Grandma Visit"


def test_semantic_plan_keeps_uncaptionable_cluster_unsorted() -> None:
    planned = build_output_plan([_image("x", "yellow", _unit(0))], MODE_RENAME_AND_SORT)
    assert planned[0].category == UNSORTED_FOLDER


def test_search_ranks_by_text_similarity() -> None:
    images = [_image("dog", "dog", _unit(0)), _image("cat", "cat", _unit(60)), _image("car", "car", _unit(120))]
    index = ImageIndex(images)

    def fake_embed(prompts: list[str]) -> np.ndarray:
        return np.stack([_unit(55) for _prompt in prompts])

    hits = index.search("cat", fake_embed, min_score=0.0, relative_window=None)
    assert [hit.image.id for hit in hits] == ["cat", "dog", "car"]
    assert index.search("   ", fake_embed) == []


def test_metrics_on_known_cases() -> None:
    truth = ["a", "a", "b", "b"]
    assert adjusted_rand_index(truth, ["x", "x", "y", "y"]) == 1.0
    assert normalized_mutual_info(truth, ["x", "x", "y", "y"]) == 1.0
    assert purity(truth, ["x", "x", "x", "x"]) == 0.5
    assert adjusted_rand_index(truth, ["x", "y", "x", "y"]) < 0
    assert average_precision([True, False, True]) == (1 + 2 / 3) / 2
    assert precision_at_k([True, False, True, False], 2) == 0.5
