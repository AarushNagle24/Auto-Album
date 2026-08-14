from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

import numpy as np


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
    keyed = [(key, normalize_embedding(embedding)) for key, embedding in items if embedding is not None]
    parent = {key: key for key, _embedding in keyed}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left_index, (left_key, left_embedding) in enumerate(keyed):
        for right_key, right_embedding in keyed[left_index + 1 :]:
            if cosine_similarity(left_embedding, right_embedding) >= threshold:
                union(left_key, right_key)

    groups: dict[str, list[str]] = defaultdict(list)
    for key, _embedding in keyed:
        groups[find(key)].append(key)

    group_ids: dict[str, str] = {}
    for members in groups.values():
        stable_id = sorted(members)[0]
        for member in members:
            group_ids[member] = stable_id
    return group_ids
