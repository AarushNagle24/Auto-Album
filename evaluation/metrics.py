"""Scores for comparing predicted folders with hand-labeled ones (numpy only)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence

import numpy as np


def _contingency(truth: Sequence[Hashable], predicted: Sequence[Hashable]) -> np.ndarray:
    if len(truth) != len(predicted):
        raise ValueError("truth and predicted must have the same length")
    true_index = {label: index for index, label in enumerate(dict.fromkeys(truth))}
    pred_index = {label: index for index, label in enumerate(dict.fromkeys(predicted))}
    table = np.zeros((len(true_index), len(pred_index)), dtype=np.int64)
    for true_label, pred_label in zip(truth, predicted, strict=True):
        table[true_index[true_label], pred_index[pred_label]] += 1
    return table


def _pairs(values: np.ndarray) -> float:
    values = values.astype(np.float64)
    return float((values * (values - 1) / 2).sum())


def adjusted_rand_index(truth: Sequence[Hashable], predicted: Sequence[Hashable]) -> float:
    """1.0 = same grouping as the labels, about 0.0 = no better than random."""
    n = len(truth)
    if n < 2:
        return 1.0
    table = _contingency(truth, predicted)
    index = _pairs(table)
    rows = _pairs(table.sum(axis=1))
    cols = _pairs(table.sum(axis=0))
    total = n * (n - 1) / 2
    expected = rows * cols / total
    maximum = (rows + cols) / 2
    if maximum == expected:
        return 1.0
    return (index - expected) / (maximum - expected)


def _entropy(counts: np.ndarray) -> float:
    probabilities = counts[counts > 0] / counts.sum()
    return float(-(probabilities * np.log(probabilities)).sum())


def normalized_mutual_info(truth: Sequence[Hashable], predicted: Sequence[Hashable]) -> float:
    """Shared information between the two groupings, from 0.0 to 1.0 (arithmetic mean normalization)."""
    table = _contingency(truth, predicted).astype(np.float64)
    n = table.sum()
    if n == 0:
        return 1.0
    true_entropy = _entropy(table.sum(axis=1))
    pred_entropy = _entropy(table.sum(axis=0))
    if true_entropy == 0 and pred_entropy == 0:
        return 1.0
    outer = np.outer(table.sum(axis=1), table.sum(axis=0))
    nonzero = table > 0
    mutual = float((table[nonzero] / n * np.log(table[nonzero] * n / outer[nonzero])).sum())
    denominator = (true_entropy + pred_entropy) / 2
    return mutual / denominator if denominator else 0.0


def purity(truth: Sequence[Hashable], predicted: Sequence[Hashable]) -> float:
    """Share of images whose predicted folder's majority label matches their own label."""
    table = _contingency(truth, predicted)
    return float(table.max(axis=0).sum() / max(1, len(truth)))


def average_precision(relevant_in_rank_order: Sequence[bool]) -> float:
    hits = 0
    total = 0.0
    for rank, relevant in enumerate(relevant_in_rank_order, start=1):
        if relevant:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


def precision_at_k(relevant_in_rank_order: Sequence[bool], k: int) -> float:
    top = list(relevant_in_rank_order)[:k]
    return sum(top) / k if k else 0.0


def label_distribution(labels: Sequence[Hashable]) -> Counter:
    return Counter(labels)
