from __future__ import annotations

from collections.abc import Iterable

from image_sorter.config.settings import CATEGORY_NAMES
from image_sorter.models.image_item import AnalysisMode, AnalysisStatus
from image_sorter.services.naming import tokenize_text

CATEGORY_KEYWORDS: dict[str, set[str]] = {
    "Screenshots": {
        "screenshot",
        "screen",
        "website",
        "browser",
        "app",
        "window",
        "checkout",
        "order",
        "ui",
    },
    "People": {
        "person",
        "people",
        "man",
        "woman",
        "child",
        "children",
        "baby",
        "family",
        "portrait",
        "face",
        "wedding",
        "group",
        "selfie",
    },
    "Animals": {
        "animal",
        "dog",
        "cat",
        "bird",
        "horse",
        "lion",
        "tiger",
        "bear",
        "fish",
        "retriever",
        "puppy",
        "kitten",
        "cow",
        "sheep",
    },
    "Food": {
        "food",
        "pizza",
        "burger",
        "fries",
        "meal",
        "dinner",
        "lunch",
        "breakfast",
        "cake",
        "sushi",
        "salad",
        "pasta",
        "coffee",
        "drink",
        "table",
    },
    "Travel": {
        "travel",
        "vacation",
        "tourist",
        "landmark",
        "eiffel",
        "tower",
        "hotel",
        "airport",
        "city",
        "street",
        "bridge",
        "monument",
        "temple",
        "museum",
    },
    "Nature": {
        "nature",
        "mountain",
        "sunset",
        "ocean",
        "beach",
        "forest",
        "river",
        "lake",
        "flower",
        "tree",
        "sky",
        "snow",
        "waterfall",
        "landscape",
        "desert",
        "garden",
    },
    "Buildings": {
        "building",
        "house",
        "home",
        "architecture",
        "room",
        "kitchen",
        "office",
        "skyscraper",
        "church",
        "castle",
        "interior",
    },
    "Vehicles": {
        "car",
        "truck",
        "bus",
        "train",
        "airplane",
        "plane",
        "boat",
        "motorcycle",
        "bicycle",
        "vehicle",
        "sports",
    },
    "Documents": {
        "document",
        "receipt",
        "invoice",
        "paper",
        "page",
        "text",
        "letter",
        "form",
        "spreadsheet",
        "chart",
        "book",
    },
    "Art": {
        "art",
        "painting",
        "drawing",
        "illustration",
        "sculpture",
        "poster",
        "sketch",
        "design",
    },
    "Products": {
        "product",
        "box",
        "package",
        "bottle",
        "shoe",
        "clothing",
        "watch",
        "bag",
    },
    "Objects": {
        "object",
        "phone",
        "laptop",
        "computer",
        "desk",
        "chair",
        "lamp",
        "tool",
        "camera",
        "keyboard",
    },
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
        tokens.update(tokenize_text(original_filename))

        lowered_name = original_filename.lower()
        if "screenshot" in lowered_name:
            return "Screenshots"

        for category, keywords in CATEGORY_KEYWORDS.items():
            if tokens & keywords:
                return category

        return "Other" if "Other" in CATEGORY_NAMES else None

