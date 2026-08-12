from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from image_sorter.config.settings import similarity_thresholds
from image_sorter.models.image_item import AnalysisStatus, ImageItem
from image_sorter.services.image_loader import register_heif_support
from image_sorter.services.naming import ACTION_TOKENS, sanitize_stem, tokenize_text, unique_preserving_order

try:
    from PIL import Image, ImageOps
except Exception:  # pragma: no cover
    Image = None
    ImageOps = None


@dataclass(frozen=True)
class SimilarityConfig:
    perceptual_hash_threshold: int
    semantic_threshold: float
    concept_overlap_threshold: float


class SimilarityService:
    def __init__(self, sensitivity: str = "Normal") -> None:
        self.config = SimilarityConfig(*similarity_thresholds(sensitivity))

    def compute_perceptual_hash(self, path: Path) -> str | None:
        if Image is None or ImageOps is None:
            return None
        try:
            import imagehash

            register_heif_support()
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image)
                return str(imagehash.phash(image))
        except Exception:
            return self._fallback_dhash(path)

    def apply_similarity_groups(self, items: list[ImageItem]) -> None:
        candidates = [
            item
            for item in items
            if item.status in {AnalysisStatus.RECOGNIZED, AnalysisStatus.LOW_CONFIDENCE}
            and item.proposed_base_name
            and not item.manually_renamed
        ]
        if len(candidates) < 2:
            return

        parent = {id(item): id(item) for item in candidates}

        def find(node: int) -> int:
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        def union(left: ImageItem, right: ImageItem) -> None:
            left_root = find(id(left))
            right_root = find(id(right))
            if left_root != right_root:
                parent[right_root] = left_root

        for index, left in enumerate(candidates):
            for right in candidates[index + 1 :]:
                if self.are_similar(left, right):
                    union(left, right)

        groups: dict[int, list[ImageItem]] = {}
        for item in candidates:
            groups.setdefault(find(id(item)), []).append(item)

        for group in groups.values():
            if len(group) < 2:
                continue
            base = self._best_group_base(group)
            for item in group:
                item.proposed_base_name = base

    def are_similar(self, left: ImageItem, right: ImageItem) -> bool:
        if left.perceptual_hash and right.perceptual_hash:
            distance = self.hash_distance(left.perceptual_hash, right.perceptual_hash)
            if distance is not None and distance <= self.config.perceptual_hash_threshold:
                return True

        left_tokens = self._semantic_tokens(left)
        right_tokens = self._semantic_tokens(right)
        semantic = self._jaccard(left_tokens, right_tokens)

        left_concepts = set(self._tokens_from_iterable(left.concepts))
        right_concepts = set(self._tokens_from_iterable(right.concepts))
        concept_overlap = self._jaccard(left_concepts, right_concepts)

        if semantic >= self.config.semantic_threshold:
            return True
        return (
            semantic >= self.config.semantic_threshold * 0.75
            and concept_overlap >= self.config.concept_overlap_threshold
        )

    def hash_distance(self, left_hash: str, right_hash: str) -> int | None:
        try:
            import imagehash

            return int(imagehash.hex_to_hash(left_hash) - imagehash.hex_to_hash(right_hash))
        except Exception:
            try:
                left_bits = bin(int(left_hash, 16))[2:].zfill(len(left_hash) * 4)
                right_bits = bin(int(right_hash, 16))[2:].zfill(len(right_hash) * 4)
                return sum(a != b for a, b in zip(left_bits, right_bits))
            except Exception:
                return None

    def _fallback_dhash(self, path: Path) -> str | None:
        if Image is None or ImageOps is None:
            return None
        try:
            register_heif_support()
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("L").resize((9, 8))
                if hasattr(image, "get_flattened_data"):
                    pixels = list(image.get_flattened_data())
                else:
                    pixels = list(image.getdata())
            bits = []
            for row in range(8):
                offset = row * 9
                for col in range(8):
                    bits.append(pixels[offset + col] > pixels[offset + col + 1])
            value = 0
            for bit in bits:
                value = (value << 1) | int(bit)
            return f"{value:016x}"
        except Exception:
            return None

    def _best_group_base(self, group: list[ImageItem]) -> str:
        common_tokens = self._common_base_tokens(group)
        if common_tokens:
            return sanitize_stem("_".join(common_tokens))

        scored: list[tuple[int, int, str]] = []
        group_tokens = [self._semantic_tokens(item) for item in group]
        for item in group:
            base = item.proposed_base_name or "image"
            base_tokens = tokenize_text(base)
            shared = sum(1 for tokens in group_tokens if set(base_tokens) & tokens)
            score = shared + min(len(base_tokens), 4)
            scored.append((score, -len(base), base))
        scored.sort(reverse=True)
        return scored[0][2]

    def _common_base_tokens(self, group: list[ImageItem]) -> list[str]:
        required = max(2, (len(group) + 1) // 2)
        counts: dict[str, int] = {}
        ordered: list[str] = []
        for item in group:
            item_tokens = unique_preserving_order(tokenize_text(item.proposed_base_name or ""))
            for token in item_tokens:
                counts[token] = counts.get(token, 0) + 1
                if token not in ordered:
                    ordered.append(token)

        common = [token for token in ordered if counts.get(token, 0) >= required]
        non_action = [token for token in common if token not in ACTION_TOKENS]
        if len(non_action) >= 2:
            return non_action[:4]
        return common[:4] if len(common) >= 2 else []

    def _semantic_tokens(self, item: ImageItem) -> set[str]:
        tokens = [
            *(tokenize_text(item.proposed_base_name or "")),
            *(tokenize_text(item.ai_caption or "")),
            *self._tokens_from_iterable(item.concepts),
        ]
        return set(unique_preserving_order(tokens))

    def _tokens_from_iterable(self, values: Iterable[str]) -> list[str]:
        tokens: list[str] = []
        for value in values:
            tokens.extend(tokenize_text(value))
        return tokens

    def _jaccard(self, left: set[str], right: set[str]) -> float:
        if not left or not right:
            return 0.0
        return len(left & right) / len(left | right)
