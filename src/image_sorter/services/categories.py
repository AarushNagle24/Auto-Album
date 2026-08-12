from __future__ import annotations

from collections.abc import Iterable
from collections import defaultdict

from image_sorter.config.settings import CATEGORY_NAMES
from image_sorter.models.image_item import AnalysisMode, AnalysisStatus
from image_sorter.services.naming import VAGUE_TOKENS, tokenize_text

CATEGORY_WEIGHTS: dict[str, dict[str, int]] = {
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
        "crowd": 4,
        "team": 3,
        "friend": 4,
        "boy": 4,
        "girl": 4,
        "bride": 4,
        "groom": 4,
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
        "deer": 4,
        "elephant": 5,
        "giraffe": 5,
        "zebra": 5,
        "rabbit": 4,
        "hamster": 4,
        "pet": 4,
        "wildlife": 5,
        "insect": 3,
        "butterfly": 4,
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
        "bread": 4,
        "steak": 5,
        "chicken": 5,
        "rice": 4,
        "taco": 5,
        "noodle": 4,
        "dessert": 5,
        "cookie": 4,
        "fruit": 4,
        "vegetable": 4,
        "restaurant": 3,
        "dish": 4,
        "plate": 2,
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
        "city": 3,
        "street": 2,
        "bridge": 3,
        "statue": 4,
        "palace": 4,
        "cathedral": 4,
        "beach": 1,
        "passport": 4,
        "map": 3,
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
        "fire": 7,
        "flame": 7,
        "flames": 7,
        "smoke": 5,
        "campfire": 7,
        "bonfire": 7,
        "wildfire": 8,
        "volcano": 7,
        "lava": 7,
        "aurora": 6,
        "rainbow": 5,
        "lightning": 5,
        "storm": 5,
        "rain": 4,
        "wave": 4,
        "waves": 4,
        "sea": 5,
        "sand": 3,
        "sun": 4,
        "cloud": 4,
        "clouds": 4,
        "grass": 4,
        "leaf": 4,
        "leaves": 4,
        "plant": 4,
        "water": 4,
        "rock": 4,
        "stone": 3,
        "trail": 3,
        "path": 2,
        "field": 4,
        "moon": 4,
        "star": 3,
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
        "apartment": 4,
        "store": 3,
        "shop": 3,
        "restaurant": 2,
        "wall": 2,
        "door": 2,
        "roof": 3,
        "street": 2,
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
        "suv": 6,
        "van": 5,
        "taxi": 5,
        "ship": 5,
        "scooter": 5,
        "wheel": 3,
        "traffic": 3,
    },
    "Documents": {
        "document": 8,
        "receipt": 8,
        "invoice": 8,
        "form": 7,
        "spreadsheet": 7,
        "certificate": 7,
        "contract": 7,
        "letter": 6,
        "paper": 3,
        "page": 2,
        "text": 2,
        "chart": 3,
        "book": 4,
        "screenshot": 5,
        "screen": 3,
        "website": 4,
        "browser": 4,
        "checkout": 5,
        "order": 4,
        "ui": 3,
        "window": 2,
        "email": 5,
        "menu": 3,
    },
    "Art": {
        "art": 5,
        "painting": 6,
        "drawing": 6,
        "illustration": 6,
        "sculpture": 5,
        "poster": 4,
        "sketch": 5,
        "graphic": 4,
        "logo": 4,
        "cartoon": 4,
        "anime": 4,
        "mural": 4,
        "canvas": 4,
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
        "label": 3,
        "can": 3,
        "jar": 3,
        "cosmetic": 4,
        "toy": 4,
        "jewelry": 4,
        "display": 2,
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
        "table": 4,
        "furniture": 4,
        "sofa": 4,
        "couch": 4,
        "bed": 4,
        "cup": 3,
        "glass": 3,
        "bottle": 3,
        "book": 2,
        "monitor": 5,
        "television": 5,
        "tv": 5,
        "remote": 4,
        "clock": 4,
        "mirror": 4,
        "wallet": 4,
        "backpack": 4,
        "guitar": 5,
        "piano": 5,
        "instrument": 4,
        "ball": 4,
        "candle": 4,
        "fireplace": 4,
        "vase": 4,
        "statue": 3,
    },
}

STRONG_CATEGORY_THRESHOLD = 4
DOCUMENT_STRONG_TOKENS = {
    "document",
    "receipt",
    "invoice",
    "form",
    "spreadsheet",
    "certificate",
    "contract",
    "letter",
    "email",
}
DOCUMENT_UI_TOKENS = {"screenshot", "screen", "website", "browser", "checkout", "order", "ui"}
NATURE_OVERRIDE_TOKENS = {
    "fire",
    "flame",
    "flames",
    "smoke",
    "campfire",
    "bonfire",
    "wildfire",
    "volcano",
    "lava",
}
ABSTRACT_OR_ART_TOKENS = {
    "background",
    "pattern",
    "texture",
    "color",
    "gradient",
    "abstract",
    "wallpaper",
    "design",
    "graphic",
}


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

        scores: dict[str, int] = defaultdict(int)
        for category, weights in CATEGORY_WEIGHTS.items():
            for token in tokens:
                scores[category] += weights.get(token, 0)

        filename_tokens = set(tokenize_text(original_filename))
        if {"screen", "screenshot"} & filename_tokens:
            scores["Documents"] += 3
        if {"eiffel", "landmark", "vacation"} & filename_tokens:
            scores["Travel"] += 2

        if tokens & NATURE_OVERRIDE_TOKENS:
            scores["Nature"] += 8
            scores["Documents"] = min(scores["Documents"], 3)
        if {"eiffel", "tower"} <= tokens:
            scores["Travel"] += 6
        if {"amazon", "order"} <= tokens or {"checkout", "page"} <= tokens:
            scores["Documents"] += 4
        if {"sports", "car"} <= tokens:
            scores["Vehicles"] += 3
        if {"laptop", "desk"} <= tokens or {"laptop", "table"} <= tokens:
            scores["Objects"] += 3
        if {"painting", "wall"} <= tokens:
            scores["Art"] += 3
        if {"person", "food"} <= tokens or {"people", "food"} <= tokens:
            scores["People"] += 2

        if not self._has_document_evidence(tokens, filename_tokens):
            scores["Documents"] = 0

        if not scores:
            return "Other" if "Other" in CATEGORY_NAMES else None

        category, score = max(scores.items(), key=lambda row: (row[1], self._category_priority(row[0])))
        if score < STRONG_CATEGORY_THRESHOLD:
            return self._fallback_category(tokens, status)
        return category

    def _category_priority(self, category: str) -> int:
        priority = {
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

    def _has_document_evidence(self, tokens: set[str], filename_tokens: set[str]) -> bool:
        if tokens & DOCUMENT_STRONG_TOKENS:
            return True
        if filename_tokens & {"screenshot", "screen"}:
            return True
        if (tokens & DOCUMENT_UI_TOKENS) and (tokens & {"page", "order", "checkout", "browser", "website"}):
            return True
        if {"paper", "text"} <= tokens and not (tokens & NATURE_OVERRIDE_TOKENS):
            return True
        return False

    def _fallback_category(self, tokens: set[str], status: AnalysisStatus) -> str | None:
        if not tokens or tokens <= VAGUE_TOKENS or status is AnalysisStatus.LOW_CONFIDENCE:
            return "Other" if "Other" in CATEGORY_NAMES else None
        if tokens & ABSTRACT_OR_ART_TOKENS:
            return "Art" if "Art" in CATEGORY_NAMES else "Other"
        return "Objects" if "Objects" in CATEGORY_NAMES else "Other"
