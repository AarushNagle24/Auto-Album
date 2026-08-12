from __future__ import annotations

from collections.abc import Iterable
from collections import defaultdict

from image_sorter.config.settings import CATEGORY_NAMES
from image_sorter.models.image_item import AnalysisMode, AnalysisStatus
from image_sorter.services.naming import tokenize_text

CATEGORY_WEIGHTS: dict[str, dict[str, int]] = {
    "Screenshots": {
        "screenshot": 6,
        "screen": 4,
        "website": 4,
        "browser": 4,
        "checkout": 4,
        "order": 3,
        "ui": 3,
        "app": 2,
        "window": 2,
    },
    "People": {
        "person": 5,
        "people": 5,
        "man": 4,
        "woman": 4,
        "child": 4,
        "children": 4,
        "baby": 4,
        "family": 5,
        "portrait": 4,
        "face": 3,
        "wedding": 4,
        "selfie": 5,
        "group": 2,
    },
    "Animals": {
        "animal": 5,
        "dog": 5,
        "cat": 5,
        "bird": 4,
        "horse": 4,
        "lion": 5,
        "tiger": 5,
        "bear": 5,
        "fish": 4,
        "retriever": 5,
        "puppy": 5,
        "kitten": 5,
        "cow": 4,
        "sheep": 4,
    },
    "Food": {
        "food": 5,
        "pizza": 6,
        "burger": 6,
        "fries": 5,
        "meal": 4,
        "dinner": 4,
        "lunch": 4,
        "breakfast": 4,
        "cake": 5,
        "sushi": 6,
        "salad": 5,
        "pasta": 5,
        "coffee": 4,
        "drink": 3,
        "pepperoni": 4,
        "sandwich": 5,
    },
    "Travel": {
        "travel": 5,
        "vacation": 5,
        "tourist": 4,
        "landmark": 5,
        "eiffel": 8,
        "monument": 5,
        "temple": 4,
        "museum": 4,
        "airport": 4,
        "hotel": 3,
    },
    "Nature": {
        "nature": 5,
        "mountain": 5,
        "sunset": 5,
        "ocean": 5,
        "beach": 4,
        "forest": 5,
        "river": 5,
        "lake": 5,
        "flower": 4,
        "tree": 3,
        "sky": 3,
        "snow": 3,
        "waterfall": 5,
        "landscape": 5,
        "desert": 5,
        "garden": 3,
    },
    "Buildings": {
        "building": 5,
        "house": 5,
        "home": 4,
        "architecture": 5,
        "room": 3,
        "kitchen": 3,
        "office": 3,
        "skyscraper": 5,
        "church": 4,
        "castle": 5,
        "interior": 3,
        "tower": 2,
        "bridge": 3,
    },
    "Vehicles": {
        "car": 6,
        "truck": 6,
        "bus": 5,
        "train": 5,
        "airplane": 6,
        "plane": 5,
        "boat": 5,
        "motorcycle": 6,
        "bicycle": 5,
        "vehicle": 4,
    },
    "Documents": {
        "document": 6,
        "receipt": 6,
        "invoice": 6,
        "paper": 4,
        "page": 2,
        "text": 3,
        "letter": 4,
        "form": 5,
        "spreadsheet": 5,
        "chart": 3,
        "book": 4,
    },
    "Art": {
        "art": 5,
        "painting": 6,
        "drawing": 6,
        "illustration": 6,
        "sculpture": 5,
        "poster": 4,
        "sketch": 5,
    },
    "Products": {
        "product": 5,
        "box": 3,
        "package": 4,
        "bottle": 4,
        "shoe": 5,
        "clothing": 4,
        "watch": 5,
        "bag": 4,
    },
    "Objects": {
        "phone": 5,
        "laptop": 6,
        "computer": 6,
        "desk": 3,
        "chair": 3,
        "lamp": 4,
        "tool": 4,
        "camera": 5,
        "keyboard": 5,
        "table": 2,
    },
}

STRONG_CATEGORY_THRESHOLD = 4


class CategoryService:
    def assign_category(
        self,
        *,
        caption: str | None,
        concepts: Iterable[str],
        original_filename: str,
        status: AnalysisStatus,
        mode: AnalysisMode,
    ) -> str | None:
        if mode is AnalysisMode.RENAME_ONLY:
            return None
        if status.export_as_unsorted:
            return "Unsorted"

        tokens = set(tokenize_text(caption))
        for concept in concepts:
            tokens.update(tokenize_text(concept))

        lowered_name = original_filename.lower()
        if "screenshot" in lowered_name:
            return "Screenshots"

        scores: dict[str, int] = defaultdict(int)
        for category, weights in CATEGORY_WEIGHTS.items():
            for token in tokens:
                scores[category] += weights.get(token, 0)

        filename_tokens = set(tokenize_text(original_filename))
        if {"screen", "screenshot"} & filename_tokens:
            scores["Screenshots"] += 4
        if {"eiffel", "landmark", "vacation"} & filename_tokens:
            scores["Travel"] += 2

        if {"eiffel", "tower"} <= tokens:
            scores["Travel"] += 6
        if {"amazon", "order"} <= tokens or {"checkout", "page"} <= tokens:
            scores["Screenshots"] += 4
        if {"sports", "car"} <= tokens:
            scores["Vehicles"] += 3
        if {"laptop", "desk"} <= tokens or {"laptop", "table"} <= tokens:
            scores["Objects"] += 3

        if not scores:
            return "Other" if "Other" in CATEGORY_NAMES else None

        category, score = max(scores.items(), key=lambda row: (row[1], self._category_priority(row[0])))
        if score < STRONG_CATEGORY_THRESHOLD:
            return "Other" if "Other" in CATEGORY_NAMES else None
        return category

    def _category_priority(self, category: str) -> int:
        priority = {
            "Screenshots": 12,
            "People": 11,
            "Animals": 10,
            "Food": 9,
            "Vehicles": 8,
            "Travel": 7,
            "Nature": 6,
            "Buildings": 5,
            "Documents": 4,
            "Art": 3,
            "Products": 2,
            "Objects": 1,
        }
        return priority.get(category, 0)
