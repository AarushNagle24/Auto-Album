from __future__ import annotations

from collections.abc import Iterable

from image_sorter.config.settings import UNSORTED_CAUTION, UNSORTED_LENIENT
from image_sorter.models.image_item import AnalysisStatus
from image_sorter.services.naming import VAGUE_TOKENS, tokenize_text


class RecognitionQualityService:
    def __init__(self, unsorted_sensitivity: str = "Normal") -> None:
        self.unsorted_sensitivity = unsorted_sensitivity

    def assess(
        self,
        *,
        caption: str | None,
        concepts: Iterable[str],
        inference_error: str | None = None,
    ) -> AnalysisStatus:
        if inference_error:
            return AnalysisStatus.FAILED

        tokens = tokenize_text(caption)
        for concept in concepts:
            tokens.extend(tokenize_text(concept))

        concrete = [token for token in set(tokens) if token not in VAGUE_TOKENS]
        if not concrete:
            return AnalysisStatus.UNSORTED

        if len(concrete) == 1 and self.unsorted_sensitivity == UNSORTED_CAUTION:
            return AnalysisStatus.UNSORTED

        if len(concrete) <= 2 and self.unsorted_sensitivity != UNSORTED_LENIENT:
            return AnalysisStatus.LOW_CONFIDENCE

        return AnalysisStatus.RECOGNIZED

