"""Average-linkage agglomerative clustering on normalized embeddings.

Single-link grouping ("A is like B, B is like C, so A, B and C are one group")
chains unrelated images together. Average linkage only merges two clusters when
their members are similar *on average*, which keeps clusters coherent. Written in
numpy so the app needs no extra dependency.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def agglomerative_cluster(embeddings: np.ndarray, threshold: float) -> list[int]:
    """Cluster rows of ``embeddings``; return a cluster index per row.

    Two clusters are merged while their average pairwise cosine similarity is at
    least ``threshold``. Labels are numbered in order of first appearance, so the
    result is deterministic for a given input order.
    """
    vectors = normalize_rows(embeddings)
    count = vectors.shape[0]
    if count == 0:
        return []
    if count == 1:
        return [0]

    similarity = (vectors @ vectors.T).astype(np.float64)
    np.fill_diagonal(similarity, -np.inf)
    sizes = np.ones(count, dtype=np.float64)
    active = np.ones(count, dtype=bool)
    owner = np.arange(count)

    while True:
        best = int(np.argmax(similarity))
        left, right = divmod(best, count)
        if similarity[left, right] < threshold:
            break
        if left > right:
            left, right = right, left

        # Lance-Williams update for average linkage: merge ``right`` into ``left``.
        merged = (sizes[left] * similarity[left] + sizes[right] * similarity[right]) / (sizes[left] + sizes[right])
        merged[~active] = -np.inf
        merged[left] = -np.inf
        merged[right] = -np.inf
        similarity[left, :] = merged
        similarity[:, left] = merged
        similarity[right, :] = -np.inf
        similarity[:, right] = -np.inf
        sizes[left] += sizes[right]
        active[right] = False
        owner[owner == right] = left

    labels: dict[int, int] = {}
    return [labels.setdefault(int(root), len(labels)) for root in owner]


def cluster_ids(
    items: Sequence[tuple[str, np.ndarray]],
    threshold: float,
) -> dict[str, list[str]]:
    """Cluster ``(id, embedding)`` pairs; return clusters keyed by their smallest id."""
    if not items:
        return {}
    keys = [key for key, _embedding in items]
    matrix = np.stack([np.asarray(embedding, dtype=np.float32).reshape(-1) for _key, embedding in items])
    labels = agglomerative_cluster(matrix, threshold)

    members: dict[int, list[str]] = {}
    for key, label in zip(keys, labels, strict=True):
        members.setdefault(label, []).append(key)
    return {sorted(group)[0]: group for group in members.values()}


def centroid(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    matrix = normalize_rows(np.stack([np.asarray(item, dtype=np.float32).reshape(-1) for item in embeddings]))
    return normalize_rows(matrix.mean(axis=0))[0]
