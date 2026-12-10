from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from services.clustering import cluster_ids


def similarity_threshold_from_ui(value: int) -> float:
    value = max(0, min(100, int(value)))
    separate = 0.96
    grouped = 0.80
    return separate - ((separate - grouped) * (value / 100.0))


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        return vector
    return vector / norm


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = normalize_embedding(left)
    right_norm = normalize_embedding(right)
    if left_norm.size == 0 or right_norm.size == 0:
        return 0.0
    return float(np.dot(left_norm, right_norm))


def group_by_similarity(
    items: Iterable[tuple[str, np.ndarray | None]],
    threshold: float,
) -> dict[str, str]:
    """Group near-duplicate images; return each id's group id (the group's smallest id).

    Uses average-linkage clustering so a chain of loosely related images is not
    merged into one group.
    """
    keyed = [(key, normalize_embedding(embedding)) for key, embedding in items if embedding is not None]
    group_ids: dict[str, str] = {}
    for stable_id, members in cluster_ids(keyed, threshold).items():
        for member in members:
            group_ids[member] = stable_id
    return group_ids
