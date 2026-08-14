import numpy as np

from services.similarity import group_by_similarity, similarity_threshold_from_ui


def test_similarity_slider_maps_to_expected_threshold_range() -> None:
    assert similarity_threshold_from_ui(0) > similarity_threshold_from_ui(50)
    assert similarity_threshold_from_ui(100) < similarity_threshold_from_ui(50)


def test_group_by_similarity_uses_cosine_threshold() -> None:
    groups = group_by_similarity(
        [
            ("a", np.array([1.0, 0.0])),
            ("b", np.array([0.99, 0.01])),
            ("c", np.array([0.0, 1.0])),
        ],
        threshold=0.95,
    )

    assert groups["a"] == groups["b"]
    assert groups["c"] != groups["a"]

