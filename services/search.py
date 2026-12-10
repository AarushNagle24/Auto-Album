"""Find photos by typing a description, using CLIP text-to-image similarity."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from services.clustering import normalize_rows
from services.records import ProcessedImage

TextEmbedFn = Callable[[list[str]], np.ndarray]

# CLIP text-image cosine scores are small (about 0.15 to 0.35); results scoring
# far below the best match are dropped so a search does not just list everything.
MIN_SCORE = 0.18
RELATIVE_WINDOW = 0.04


@dataclass(slots=True)
class SearchHit:
    image: ProcessedImage
    score: float


class ImageIndex:
    """An in-memory matrix of normalized image embeddings, searched by dot product."""

    def __init__(self, images: Sequence[ProcessedImage]) -> None:
        self.images = [image for image in images if image.embedding is not None]
        if self.images:
            self.matrix = normalize_rows(np.stack([np.asarray(image.embedding).reshape(-1) for image in self.images]))
        else:
            self.matrix = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.images)

    def scores(self, query_vector: np.ndarray) -> np.ndarray:
        if not self.images:
            return np.zeros(0, dtype=np.float32)
        return self.matrix @ normalize_rows(query_vector)[0]

    def search(
        self,
        query: str,
        embed_texts: TextEmbedFn,
        top_k: int = 24,
        min_score: float = MIN_SCORE,
        relative_window: float | None = RELATIVE_WINDOW,
    ) -> list[SearchHit]:
        query = query.strip()
        if not query or not self.images:
            return []
        query_vector = np.asarray(embed_texts([f"a photo of {query}"]), dtype=np.float32)[0]
        scores = self.scores(query_vector)
        order = np.argsort(-scores)[:top_k]
        best = float(scores[order[0]])
        floor = min_score if relative_window is None else max(min_score, best - relative_window)
        return [SearchHit(self.images[int(index)], float(scores[index])) for index in order if scores[index] >= floor]
