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
        concept_tokens = []
        for concept in concepts:
            concept_tokens.extend(tokenize_text(concept))
        caption_tokens = tokenize_text(caption)
        tokens = unique_preserving_order([*caption_tokens, *concept_tokens])

        concrete = [token for token in tokens if token not in VAGUE_TOKENS]
        if not concrete:
            return None

        if self.detail == NAMING_SIMPLE:
            limit = 2
        elif self.detail == NAMING_DETAILED:
            limit = 6
        else:
            limit = 4

        return sanitize_stem("_".join(concrete[:limit]))

    def filename_from_base(self, base_name: str | None, original_filename: str) -> str:
        extension = Path(original_filename).suffix or ".jpg"
        if not base_name:
            return original_filename
        return sanitize_filename(base_name, extension=extension)
