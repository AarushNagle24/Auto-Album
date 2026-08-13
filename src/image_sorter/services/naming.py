from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import re
import unicodedata

from image_sorter.config.settings import (
    MAX_FILENAME_STEM_LENGTH,
    NAMING_DETAILED,
    NAMING_SIMPLE,
)

ILLEGAL_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
WORD_RE = re.compile(r"[a-z0-9]+")

WINDOWS_RESERVED_NAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}

FILLER_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "it",
    "near",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "with",
    "image",
    "picture",
    "photo",
    "photograph",
    "appears",
    "appear",
    "seems",
    "seem",
    "shows",
    "show",
    "showing",
    "contains",
    "containing",
    "depicts",
    "depicting",
    "view",
    "scene",
    "object",
    "objects",
    "thing",
    "things",
    "something",
    "unknown",
    "unclear",
    "possibly",
    "maybe",
    "beautiful",
    "nice",
    "various",
    "several",
    "multiple",
    "along",
    "over",
    "creating",
    "make",
    "making",
    "overall",
    "present",
    "visible",
    "stand",
    "stands",
    "out",
    "against",
    "some",
    "other",
    "area",
    "areas",
    "per",
}

SYNONYM_MAP = {
    "puppy": "dog",
    "puppies": "dog",
    "canine": "dog",
    "kitten": "cat",
    "kittens": "cat",
    "automobile": "car",
    "vehicle": "car",
    "vehicles": "car",
    "bike": "bicycle",
    "cycle": "bicycle",
    "cellphone": "phone",
    "smartphone": "phone",
    "mobile": "phone",
    "desktop": "computer",
    "notebook": "laptop",
    "pc": "computer",
    "webpage": "website",
    "web": "website",
    "sport": "sports",
}

VAGUE_TOKENS = {
    "blurry",
    "dark",
    "abstract",
    "unclear",
    "unknown",
    "unidentified",
    "noise",
    "blank",
}

ACTION_TOKENS = {
    "running",
    "standing",
    "sitting",
    "walking",
    "playing",
    "holding",
    "looking",
    "lying",
    "eating",
    "wearing",
}

USEFUL_ACTION_TOKENS = {
    "running",
    "walking",
    "playing",
    "eating",
    "flying",
    "driving",
    "swimming",
    "jumping",
}

GENERIC_NAME_TOKENS = {
    "background",
    "border",
    "color",
    "scheme",
    "texture",
    "surface",
    "design",
    "contrast",
    "focal",
    "point",
    "element",
    "minimalistic",
    "simple",
    "smooth",
    "uniform",
    "deep",
    "rich",
    "shade",
    "vibrant",
    "eye",
    "catching",
    "close",
    "closeup",
    "front",
    "side",
    "back",
    "large",
    "small",
}

COLOR_TOKENS = {
    "black",
    "blue",
    "brown",
    "gray",
    "green",
    "grey",
    "orange",
    "pink",
    "purple",
    "red",
    "silver",
    "white",
    "yellow",
}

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

CHART_CONTEXT_TOKENS = {
    "annual",
    "average",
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
    "sale",
    "saving",
    "score",
    "series",
    "statistic",
    "time",
    "total",
    "trend",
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

VISUAL_INFO_LOW_VALUE_TOKENS = {
    "axis",
    "blue",
    "data",
    "document",
    "figure",
    "gray",
    "green",
    "grey",
    "label",
    "legend",
    "metric",
    "number",
    "orange",
    "percent",
    "percentage",
    "point",
    "red",
    "series",
    "statistic",
    "value",
    "white",
}

DIAGRAM_LOW_VALUE_TOKENS = {
    "arrow",
    "component",
    "label",
    "labeled",
    "part",
    "system",
}

FOOD_TOKENS = {
    "pizza",
    "burger",
    "fries",
    "sandwich",
    "sushi",
    "salad",
    "pasta",
    "cake",
    "coffee",
    "meal",
    "dinner",
    "lunch",
    "breakfast",
    "pepperoni",
}

SUBJECT_TOKENS = {
    "animal",
    "bird",
    "cat",
    "dog",
    "retriever",
    "horse",
    "fish",
    "person",
    "people",
    "man",
    "woman",
    "child",
    "family",
    "pizza",
    "burger",
    "sandwich",
    "sushi",
    "salad",
    "pasta",
    "cake",
    "coffee",
    "car",
    "truck",
    "bus",
    "train",
    "airplane",
    "plane",
    "boat",
    "motorcycle",
    "bicycle",
    "laptop",
    "computer",
    "phone",
    "camera",
    "keyboard",
    "watch",
    "shoe",
    "building",
    "house",
    "tower",
    "bridge",
    "mountain",
    "sunset",
    "ocean",
    "beach",
    "forest",
    "flower",
    "tree",
    "document",
    "receipt",
    "invoice",
    "page",
    "website",
    "screen",
    "screenshot",
    "painting",
    "drawing",
}

CONTEXT_TOKENS = {
    "beach",
    "snow",
    "mountain",
    "ocean",
    "forest",
    "river",
    "lake",
    "street",
    "road",
    "city",
    "night",
    "sunset",
    "desk",
    "table",
    "plate",
    "kitchen",
    "office",
    "room",
    "park",
    "garden",
    "order",
    "checkout",
}


def ascii_normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return normalized.encode("ascii", "ignore").decode("ascii")


def normalize_token(token: str) -> str:
    token = token.lower()
    if len(token) > 3 and token.endswith("ies"):
        token = f"{token[:-3]}y"
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return SYNONYM_MAP.get(token, token)


def tokenize_text(text: str | None) -> list[str]:
    if not text:
        return []
    text = ascii_normalize(text).lower()
    tokens = []
    for raw in WORD_RE.findall(text):
        token = normalize_token(raw)
        if len(token) < 2 or token in FILLER_WORDS:
            continue
        tokens.append(token)
    return tokens


def unique_preserving_order(tokens: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.add(token)
            result.append(token)
    return result


def sanitize_stem(stem: str, fallback: str = "image") -> str:
    stem = ascii_normalize(stem).lower()
    stem = ILLEGAL_FILENAME_CHARS.sub("_", stem)
    stem = re.sub(r"[^a-z0-9._ -]+", "_", stem)
    stem = re.sub(r"[\s-]+", "_", stem)
    stem = re.sub(r"_+", "_", stem)
    stem = stem.strip(" ._")
    if not stem:
        stem = fallback
    if stem in WINDOWS_RESERVED_NAMES:
        stem = f"{stem}_file"
    return stem[:MAX_FILENAME_STEM_LENGTH].rstrip(" ._") or fallback


def sanitize_filename(filename: str, *, extension: str, fallback_stem: str = "image") -> str:
    stem = Path(filename).stem or filename
    safe_stem = sanitize_stem(stem, fallback=fallback_stem)
    safe_extension = extension if extension.startswith(".") else f".{extension}"
    safe_extension = ILLEGAL_FILENAME_CHARS.sub("", safe_extension.strip()) or ".jpg"
    return f"{safe_stem}{safe_extension}"


class NamingService:
    def __init__(self, detail: str = "Balanced") -> None:
        self.detail = detail

    def base_name_from_analysis(self, caption: str | None, concepts: Iterable[str]) -> str | None:
        tokens = self._ranked_name_tokens(caption, concepts)
        if not tokens:
            return None

        if self.detail == NAMING_SIMPLE:
            limit = 2
        elif self.detail == NAMING_DETAILED:
            limit = 6
        else:
            limit = 4

        return sanitize_stem("_".join(tokens[:limit]))

    def filename_from_base(self, base_name: str | None, original_filename: str) -> str:
        extension = Path(original_filename).suffix or ".jpg"
        if not base_name:
            return original_filename
        return sanitize_filename(base_name, extension=extension)

    def _ranked_name_tokens(self, caption: str | None, concepts: Iterable[str]) -> list[str]:
        concept_tokens: list[str] = []
        for concept in concepts:
            concept_tokens.extend(tokenize_text(concept))
        tokens = unique_preserving_order([*tokenize_text(caption), *concept_tokens])

        if not tokens:
            return []

        concrete = [token for token in tokens if token not in VAGUE_TOKENS]
        visual_tokens = self._visual_information_name_tokens(concrete)
        if visual_tokens:
            return visual_tokens

        has_subject = any(token in SUBJECT_TOKENS for token in concrete)
        food_present = bool(set(concrete) & FOOD_TOKENS)
        people_present = bool({"people", "person", "man", "woman", "child", "family"} & set(concrete))

        filtered: list[str] = []
        for token in concrete:
            if token in GENERIC_NAME_TOKENS and has_subject:
                continue
            if token == "computer" and "laptop" in concrete:
                continue
            if token == "screenshot" and {"order", "page"} & set(concrete):
                continue
            if token == "group" and people_present:
                continue
            if token in ACTION_TOKENS and token not in USEFUL_ACTION_TOKENS and self.detail != NAMING_DETAILED:
                continue
            if food_present and token in {"table", "plate"} and self.detail != NAMING_DETAILED:
                continue
            if token in COLOR_TOKENS and not has_subject:
                filtered.append(token)
                continue
            if token in GENERIC_NAME_TOKENS and not has_subject:
                if token in {"background", "border", "texture"}:
                    filtered.append(token)
                continue
            filtered.append(token)

        filtered = self._prefer_subject_context_order(unique_preserving_order(filtered))
        return filtered or unique_preserving_order(concrete)

    def _visual_information_name_tokens(self, tokens: list[str]) -> list[str]:
        token_set = set(tokens)
        if token_set & DIAGRAM_TOKENS:
            return self._diagram_name_tokens(tokens)
        if (
            token_set & CHART_TOKENS
            or ((token_set & CHART_STYLE_TOKENS) and (token_set & CHART_CONTEXT_TOKENS))
            or self._looks_like_chart_bars(token_set)
        ):
            return self._chart_name_tokens(tokens)
        return []

    def _diagram_name_tokens(self, tokens: list[str]) -> list[str]:
        result = ["diagram"]
        for token in tokens:
            if token in DIAGRAM_TOKENS | DIAGRAM_LOW_VALUE_TOKENS | COLOR_TOKENS | GENERIC_NAME_TOKENS:
                continue
            if token in ACTION_TOKENS:
                continue
            if len(token) <= 3:
                continue
            if token not in result:
                result.append(token)
            if len(result) >= 4:
                break
        return result

    def _chart_name_tokens(self, tokens: list[str]) -> list[str]:
        token_set = set(tokens)
        result: list[str] = []
        for style in ("bar", "line", "pie", "scatter", "area", "bubble", "histogram"):
            if style in token_set:
                result.append(style)
                break
        result.append("chart")

        for token in tokens:
            if token in CHART_TOKENS | CHART_STYLE_TOKENS | VISUAL_INFO_LOW_VALUE_TOKENS:
                continue
            if token in COLOR_TOKENS | GENERIC_NAME_TOKENS | ACTION_TOKENS:
                continue
            if len(token) <= 3:
                continue
            if token not in result:
                result.append(token)
            if len(result) >= 4:
                break
        return result

    def _looks_like_chart_bars(self, tokens: set[str]) -> bool:
        return "bar" in tokens and not bool(tokens & PHYSICAL_BAR_CONTEXT_TOKENS)

    def _prefer_subject_context_order(self, tokens: list[str]) -> list[str]:
        if not tokens:
            return []

        token_set = set(tokens)
        result: list[str] = []

        def add(token: str) -> None:
            if token in token_set and token not in result:
                result.append(token)

        if {"sports", "car"} <= token_set:
            for token in tokens:
                if token in COLOR_TOKENS:
                    add(token)
            add("sports")
            add("car")

        # Preserve recognizable phrases that make filenames read naturally.
        for phrase in (
            ("golden", "retriever"),
            ("pepperoni", "pizza"),
            ("eiffel", "tower"),
            ("sports", "car"),
            ("laptop", "desk"),
            ("amazon", "order", "page"),
        ):
            if all(token in token_set for token in phrase):
                for token in phrase:
                    add(token)

        for token in tokens:
            if token in COLOR_TOKENS:
                add(token)
        for token in tokens:
            if token in SUBJECT_TOKENS and token not in CONTEXT_TOKENS:
                add(token)
        for token in tokens:
            if token in USEFUL_ACTION_TOKENS:
                add(token)
        for token in tokens:
            if token in CONTEXT_TOKENS:
                add(token)
        for token in tokens:
            add(token)

        return result
