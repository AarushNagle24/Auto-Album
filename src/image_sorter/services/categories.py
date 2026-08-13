from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from image_sorter.models.image_item import AnalysisMode, AnalysisStatus, ImageItem
from image_sorter.services.naming import (
    ACTION_TOKENS,
    COLOR_TOKENS,
    CONTEXT_TOKENS,
    GENERIC_NAME_TOKENS,
    VAGUE_TOKENS,
    tokenize_text,
    unique_preserving_order,
)

UNSORTED_CATEGORY = "Unsorted"

DOCUMENT_TOKENS = {
    "book",
    "certificate",
    "contract",
    "document",
    "email",
    "form",
    "invoice",
    "letter",
    "receipt",
    "spreadsheet",
}
PAGE_TOKENS = {"browser", "checkout", "order", "page", "screen", "screenshot", "ui", "website"}
DIAGRAM_TOKENS = {
    "blueprint",
    "diagram",
    "flowchart",
    "infographic",
    "mindmap",
    "schema",
    "schematic",
    "wireframe",
}
CHART_TOKENS = {
    "chart",
    "graph",
    "histogram",
    "plot",
}
CHART_STYLE_TOKENS = {"area", "bar", "bubble", "candlestick", "line", "pie", "scatter"}
DATA_CONTEXT_TOKENS = {
    "average",
    "annual",
    "axis",
    "budget",
    "category",
    "comparison",
    "cost",
    "count",
    "data",
    "dataset",
    "day",
    "distribution",
    "expense",
    "figure",
    "grade",
    "growth",
    "income",
    "label",
    "legend",
    "metric",
    "month",
    "monthly",
    "number",
    "percent",
    "percentage",
    "population",
    "price",
    "profit",
    "quarterly",
    "rate",
    "revenue",
    "saving",
    "sales",
    "score",
    "series",
    "statistic",
    "time",
    "trend",
    "total",
    "value",
    "week",
    "year",
    "yearly",
}
PHYSICAL_BAR_CONTEXT_TOKENS = {
    "barbell",
    "cage",
    "chocolate",
    "counter",
    "door",
    "gold",
    "granola",
    "handle",
    "jail",
    "metal",
    "pub",
    "restaurant",
    "rod",
    "soap",
    "stool",
    "window",
    "wood",
}
FIRE_TOKENS = {"bonfire", "campfire", "fire", "flame", "smoke", "wildfire"}
FIRE_OBJECT_HEADS = {"alarm", "engine", "extinguisher", "hydrant", "truck"}
ABSTRACT_TOKENS = {"abstract", "background", "design", "geometric", "gradient", "pattern", "texture", "wallpaper"}
GIFT_CARD_BRAND_TOKENS = {
    "amazon",
    "apple",
    "google",
    "itunes",
    "netflix",
    "play",
    "playstation",
    "roblox",
    "spotify",
    "steam",
    "visa",
    "xbox",
}
GIFT_CARD_TOKENS = {"card", "code", "voucher"}
SPACE_THEME_TOKENS = {
    "asteroid",
    "astronomy",
    "comet",
    "constellation",
    "cosmic",
    "cosmos",
    "earth",
    "galaxy",
    "jupiter",
    "lunar",
    "mars",
    "moon",
    "nebula",
    "orbit",
    "planet",
    "saturn",
    "solar",
    "space",
    "star",
    "supernova",
    "telescope",
    "universe",
    "venus",
}
SPACE_THEME_PHRASES = {
    ("black", "hole"),
    ("galaxy", "cluster"),
    ("globular", "cluster"),
    ("milky", "way"),
    ("night", "sky"),
    ("open", "cluster"),
    ("solar", "system"),
    ("spiral", "galaxy"),
    ("star", "cluster"),
}
FILENAME_NOISE_TOKENS = {
    "dcim",
    "dsc",
    "dscf",
    "heic",
    "heif",
    "img",
    "jpeg",
    "jpg",
    "mov",
    "mp4",
    "png",
    "sample",
    "screenshot",
    "wa",
}
LOW_VALUE_DESCRIPTORS = (
    COLOR_TOKENS
    | ACTION_TOKENS
    | GENERIC_NAME_TOKENS
    | VAGUE_TOKENS
    | {
        "bright",
        "close",
        "closeup",
        "dark",
        "front",
        "large",
        "light",
        "new",
        "old",
        "side",
        "small",
        "wood",
        "wooden",
    }
)
NON_SUBJECT_TOKENS = (
    LOW_VALUE_DESCRIPTORS
    | {
        "area",
        "annual",
        "average",
        "axis",
        "background",
        "border",
        "budget",
        "category",
        "center",
        "comparison",
        "cost",
        "count",
        "data",
        "dataset",
        "day",
        "desk",
        "distribution",
        "expense",
        "figure",
        "grade",
        "growth",
        "income",
        "label",
        "legend",
        "metric",
        "month",
        "monthly",
        "number",
        "percent",
        "piece",
        "plate",
        "percentage",
        "population",
        "price",
        "profit",
        "quarterly",
        "rate",
        "revenue",
        "room",
        "saving",
        "sales",
        "score",
        "series",
        "side",
        "statistic",
        "street",
        "surface",
        "table",
        "time",
        "total",
        "trend",
        "value",
        "wall",
        "week",
        "year",
        "yearly",
    }
)

# This is not the output folder list. It only marks words that are likely to be
# the main subject so the folder name can be built from the analyzed text.
SUBJECT_HEAD_TOKENS = {
    "airplane",
    "airport",
    "animal",
    "apartment",
    "architecture",
    "aurora",
    "asteroid",
    "baby",
    "backpack",
    "bag",
    "ball",
    "beach",
    "bed",
    "bicycle",
    "bird",
    "boat",
    "book",
    "bottle",
    "bread",
    "bridge",
    "burger",
    "bus",
    "butterfly",
    "cake",
    "camera",
    "candle",
    "card",
    "car",
    "castle",
    "cat",
    "cathedral",
    "chair",
    "chicken",
    "child",
    "church",
    "city",
    "clock",
    "cloud",
    "cluster",
    "coffee",
    "comet",
    "computer",
    "constellation",
    "cookie",
    "cosmos",
    "couch",
    "cow",
    "cup",
    "deer",
    "desert",
    "dessert",
    "dish",
    "dog",
    "drawing",
    "elephant",
    "field",
    "fish",
    "flower",
    "forest",
    "fries",
    "fruit",
    "furniture",
    "garden",
    "galaxy",
    "gift",
    "giraffe",
    "glass",
    "guitar",
    "hamster",
    "home",
    "horse",
    "hotel",
    "house",
    "illustration",
    "jewelry",
    "keyboard",
    "lake",
    "lamp",
    "landmark",
    "landscape",
    "laptop",
    "lion",
    "logo",
    "mirror",
    "monitor",
    "monument",
    "moon",
    "motorcycle",
    "mountain",
    "mural",
    "museum",
    "noodle",
    "nebula",
    "ocean",
    "painting",
    "palace",
    "pasta",
    "person",
    "phone",
    "piano",
    "pizza",
    "planet",
    "plane",
    "portrait",
    "poster",
    "rabbit",
    "rainbow",
    "receipt",
    "remote",
    "restaurant",
    "retriever",
    "rice",
    "river",
    "salad",
    "sandwich",
    "scooter",
    "sculpture",
    "sea",
    "selfie",
    "sheep",
    "ship",
    "shoe",
    "sketch",
    "skyscraper",
    "snow",
    "sofa",
    "statue",
    "steak",
    "storm",
    "star",
    "sunset",
    "sushi",
    "table",
    "taco",
    "taxi",
    "television",
    "temple",
    "telescope",
    "tiger",
    "tower",
    "toy",
    "train",
    "tree",
    "truck",
    "universe",
    "van",
    "vase",
    "wallet",
    "watch",
    "waterfall",
    "wildlife",
    "zebra",
}
EVENT_HEADS = {"aurora", "cloud", "rainbow", "snow", "storm", "sunset"}
CONTEXT_ONLY_HEADS = CONTEXT_TOKENS - EVENT_HEADS
SINGULAR_LABEL_HEADS = {
    "architecture",
    "aurora",
    "cosmos",
    "bread",
    "chicken",
    "coffee",
    "furniture",
    "jewelry",
    "pasta",
    "pizza",
    "rice",
    "snow",
    "steak",
    "sushi",
    "wildlife",
}
PLURAL_OVERRIDES = {
    "baby": "Babies",
    "butterfly": "Butterflies",
    "child": "Children",
    "deer": "Deer",
    "fish": "Fish",
    "nebula": "Nebulae",
    "glass": "Glassware",
    "man": "People",
    "person": "People",
    "sheep": "Sheep",
    "woman": "People",
}
SUBJECT_PHRASES = {
    ("black", "hole"),
    ("galaxy", "cluster"),
    ("gift", "card"),
    ("globular", "cluster"),
    ("open", "cluster"),
    ("solar", "system"),
    ("spiral", "galaxy"),
    ("star", "cluster"),
}
PROPER_ENTITY_PHRASES = {("eiffel", "tower"), ("milky", "way")}


@dataclass(frozen=True)
class CategoryCandidate:
    label: str
    head: str
    strong: bool = True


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
            return UNSORTED_CATEGORY

        tokens = self._tokens(caption=caption, concepts=concepts, extra=[original_filename])
        candidate = self._candidate_from_tokens(tokens, status)
        return candidate.label if candidate.strong else UNSORTED_CATEGORY

    def assign_dynamic_categories(self, items: list[ImageItem], mode: AnalysisMode) -> None:
        if mode is AnalysisMode.RENAME_ONLY:
            for item in items:
                if not item.manually_moved:
                    item.proposed_category = None
                    item.ai_category = None
            return

        candidates: dict[int, CategoryCandidate] = {}
        theme_categories: dict[int, str] = {}
        for item in items:
            if item.status.export_as_unsorted:
                candidates[id(item)] = CategoryCandidate(UNSORTED_CATEGORY, "")
                continue
            tokens = self._tokens(
                caption=item.ai_caption,
                concepts=item.concepts,
                extra=[item.proposed_base_name or "", item.original_filename],
            )
            candidates[id(item)] = self._candidate_from_tokens(tokens, item.status)
            theme = self._theme_from_tokens(tokens)
            if theme:
                theme_categories[id(item)] = theme

        label_counts = Counter(candidate.label for candidate in candidates.values())
        theme_counts = Counter(theme_categories.values())

        for item in items:
            if item.manually_moved:
                continue
            candidate = candidates[id(item)]
            category = candidate.label
            if not candidate.strong and label_counts[category] < 2:
                category = UNSORTED_CATEGORY
            theme = theme_categories.get(id(item))
            if theme and theme_counts[theme] >= 2:
                category = theme
            item.proposed_category = category
            item.ai_category = category

    def available_categories(self, items: Iterable[ImageItem]) -> list[str]:
        categories = {
            item.proposed_category
            for item in items
            if item.proposed_category and item.proposed_category != UNSORTED_CATEGORY
        }
        return [*sorted(categories), UNSORTED_CATEGORY]

    def _tokens(
        self,
        *,
        caption: str | None,
        concepts: Iterable[str],
        extra: Iterable[str] = (),
    ) -> list[str]:
        tokens: list[str] = []
        tokens.extend(tokenize_text(caption))
        for concept in concepts:
            tokens.extend(tokenize_text(concept))
        for value in extra:
            tokens.extend(tokenize_text(value))
        return unique_preserving_order(
            token
            for token in tokens
            if token not in FILENAME_NOISE_TOKENS and not token.isdigit()
        )

    def _candidate_from_tokens(self, tokens: list[str], status: AnalysisStatus) -> CategoryCandidate:
        token_set = set(tokens)
        if not token_set:
            return CategoryCandidate(UNSORTED_CATEGORY, "")

        if token_set & ABSTRACT_TOKENS:
            return self._abstract_candidate(tokens)
        if self._is_fire_scene(token_set):
            return CategoryCandidate("Fire", "fire")
        gift_card = self._gift_card_candidate(token_set)
        if gift_card:
            return gift_card
        visual_info = self._visual_information_candidate(token_set)
        if visual_info:
            return visual_info
        if self._is_page_or_document(token_set):
            return self._document_candidate(token_set)
        if token_set <= VAGUE_TOKENS or status is AnalysisStatus.LOW_CONFIDENCE:
            return CategoryCandidate(UNSORTED_CATEGORY, "")

        phrase = self._subject_phrase(tokens)
        if phrase:
            head = phrase[-1]
            return CategoryCandidate(self._label_for_phrase(phrase), head)

        return self._fallback_candidate(tokens)

    def _theme_from_tokens(self, tokens: list[str]) -> str | None:
        token_set = set(tokens)
        if self._is_space_theme(token_set):
            return "Space"
        return None

    def _is_space_theme(self, tokens: set[str]) -> bool:
        if tokens & SPACE_THEME_TOKENS:
            return True
        if "cluster" in tokens and {"night", "sky"} <= tokens:
            return True
        return any(set(phrase) <= tokens for phrase in SPACE_THEME_PHRASES)

    def _gift_card_candidate(self, tokens: set[str]) -> CategoryCandidate | None:
        if "gift" in tokens and (tokens & GIFT_CARD_TOKENS or tokens & GIFT_CARD_BRAND_TOKENS):
            return CategoryCandidate("Gift Cards", "card")
        if "voucher" in tokens and tokens & {"gift", "redeem", "store"}:
            return CategoryCandidate("Gift Cards", "card")
        return None

    def _visual_information_candidate(self, tokens: set[str]) -> CategoryCandidate | None:
        if tokens & DIAGRAM_TOKENS:
            return CategoryCandidate("Diagrams", "diagram")
        if tokens & CHART_TOKENS:
            return CategoryCandidate("Charts", "chart")
        if (tokens & CHART_STYLE_TOKENS) and (tokens & DATA_CONTEXT_TOKENS):
            return CategoryCandidate("Charts", "chart")
        if self._looks_like_chart_bars(tokens):
            return CategoryCandidate("Charts", "chart")
        return None

    def _looks_like_chart_bars(self, tokens: set[str]) -> bool:
        return "bar" in tokens and not bool(tokens & PHYSICAL_BAR_CONTEXT_TOKENS)

    def _abstract_candidate(self, tokens: list[str]) -> CategoryCandidate:
        token_set = set(tokens)
        if "geometric" in token_set and "pattern" in token_set:
            return CategoryCandidate("Geometric Patterns", "pattern")
        if "pattern" in token_set:
            return CategoryCandidate("Patterns", "pattern")
        if "texture" in token_set:
            return CategoryCandidate("Textures", "texture")
        if "wallpaper" in token_set:
            return CategoryCandidate("Wallpapers", "wallpaper")
        return CategoryCandidate("Abstract Art", "art")

    def _document_candidate(self, tokens: set[str]) -> CategoryCandidate:
        if "amazon" in tokens and "order" in tokens:
            return CategoryCandidate("Amazon Orders", "order")
        for token in (
            "invoice",
            "receipt",
            "spreadsheet",
            "certificate",
            "contract",
            "email",
            "form",
            "book",
        ):
            if token in tokens:
                return CategoryCandidate(self._label_for_phrase([token]), token)
        if "checkout" in tokens:
            return CategoryCandidate("Checkout Pages", "page")
        if "order" in tokens:
            return CategoryCandidate("Order Pages", "page")
        if tokens & {"browser", "page", "screen", "screenshot", "ui", "website"}:
            return CategoryCandidate("Web Pages", "page")
        return CategoryCandidate("Documents", "document")

    def _is_page_or_document(self, tokens: set[str]) -> bool:
        if tokens & DOCUMENT_TOKENS:
            return True
        return bool((tokens & PAGE_TOKENS) and (tokens & {"browser", "checkout", "order", "page", "website"}))

    def _is_fire_scene(self, tokens: set[str]) -> bool:
        return bool(tokens & FIRE_TOKENS) and not bool(tokens & FIRE_OBJECT_HEADS)

    def _fallback_candidate(self, tokens: list[str]) -> CategoryCandidate:
        for token in tokens:
            if self._safe_unknown_subject(token):
                return CategoryCandidate(self._label_for_phrase([token]), token, strong=False)
        return CategoryCandidate(UNSORTED_CATEGORY, "")

    def _safe_unknown_subject(self, token: str) -> bool:
        if token in NON_SUBJECT_TOKENS:
            return False
        if len(token) < 5:
            return False
        return token.isalpha()

    def _subject_phrase(self, tokens: list[str]) -> list[str]:
        token_set = set(tokens)
        for phrase in (*PROPER_ENTITY_PHRASES, *SUBJECT_PHRASES):
            if set(phrase) <= token_set:
                return list(phrase)

        head_index = self._head_index(tokens)
        if head_index is None:
            return []

        head = tokens[head_index]
        phrase = [head]
        for token in reversed(tokens[:head_index]):
            if len(phrase) >= 3:
                break
            if token in LOW_VALUE_DESCRIPTORS:
                continue
            if token in CONTEXT_ONLY_HEADS and head not in EVENT_HEADS:
                continue
            phrase.insert(0, token)
            if len(phrase) >= 2:
                break
        return phrase

    def _head_index(self, tokens: list[str]) -> int | None:
        for index, token in enumerate(tokens):
            if token in EVENT_HEADS:
                return index
        for index, token in enumerate(tokens):
            if token in SUBJECT_HEAD_TOKENS and token not in CONTEXT_ONLY_HEADS:
                return index
        if any(self._safe_unknown_subject(token) for token in tokens):
            return None
        for index, token in enumerate(tokens):
            if token in SUBJECT_HEAD_TOKENS:
                return index
        return None

    def _label_for_phrase(self, phrase: Iterable[str]) -> str:
        parts = list(phrase)
        if not parts:
            return UNSORTED_CATEGORY
        if tuple(parts) in PROPER_ENTITY_PHRASES:
            return self._title_label(parts)

        head = parts[-1]
        label_parts = parts[:-1]
        if head in SINGULAR_LABEL_HEADS:
            label_parts.append(head)
        else:
            label_parts.append(self._plural_token(head))
        return self._title_label(label_parts)

    def _plural_token(self, token: str) -> str:
        if token in PLURAL_OVERRIDES:
            return PLURAL_OVERRIDES[token].lower()
        if token.endswith("y") and len(token) > 2:
            return f"{token[:-1]}ies"
        if token.endswith(("s", "x", "ch", "sh")):
            return f"{token}es"
        return f"{token}s"

    def _title_label(self, tokens: Iterable[str]) -> str:
        return " ".join(token.capitalize() for token in tokens)
