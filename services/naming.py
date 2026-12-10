from __future__ import annotations

import re

from utils.filenames import sanitize_stem

LEADING_PHRASES = [
    "a picture of",
    "an image of",
    "a photo of",
    "a photograph of",
    "picture of",
    "image of",
    "photo of",
    "there is",
    "there are",
    "this is",
    "it is",
]

GENERIC_WORDS = {
    "image",
    "picture",
    "photo",
    "photograph",
    "scene",
    "thing",
    "object",
    "something",
    "unknown",
    "misc",
    "miscellaneous",
    "view",
}

STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "with",
    "to",
    "from",
    "by",
    "for",
    "near",
    "next",
    "front",
    "back",
    "close",
    "up",
    "standing",
    "sitting",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def clean_caption(caption: str) -> str:
    value = str(caption or "").lower().strip()
    value = re.sub(r"[_\-/]+", " ", value)
    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()

    changed = True
    while changed:
        changed = False
        for phrase in LEADING_PHRASES:
            if value.startswith(phrase):
                value = value[len(phrase) :].strip()
                changed = True

    value = re.sub(r"^(a|an|the)\s+", "", value)
    value = re.sub(r"\s+", " ", value).strip()
    return _collapse_repeated_words(value)


def _collapse_repeated_words(value: str) -> str:
    """Turn captioning loops like "dot dot dot dots" into "dot"."""
    words: list[str] = []
    for word in value.split():
        if words and (word == words[-1] or word == f"{words[-1]}s" or words[-1] == f"{word}s"):
            continue
        words.append(word)
    return " ".join(words)


def is_uncertain_caption(caption: str) -> bool:
    cleaned = clean_caption(caption)
    if not cleaned:
        return True
    if any(
        phrase in cleaned
        for phrase in [
            "cannot identify",
            "can not identify",
            "not sure",
            "unclear",
            "blurry image",
            "low quality image",
        ]
    ):
        return True
    tokens = TOKEN_RE.findall(cleaned)
    if not tokens:
        return True
    useful_tokens = [token for token in tokens if token not in GENERIC_WORDS]
    if not useful_tokens:
        return True
    if len(useful_tokens) == 1 and len(useful_tokens[0]) <= 2:
        return True
    if len(tokens) <= 2 and all(token in GENERIC_WORDS for token in tokens):
        return True
    return False


def filename_stem_from_caption(caption: str, max_words: int = 6) -> str:
    cleaned = clean_caption(caption)
    if is_uncertain_caption(cleaned):
        return ""

    tokens = TOKEN_RE.findall(cleaned)
    meaningful = [token for token in tokens if token not in STOPWORDS and token not in GENERIC_WORDS]
    if not meaningful:
        meaningful = [token for token in tokens if token not in GENERIC_WORDS]
    if not meaningful:
        return ""
    return sanitize_stem("_".join(meaningful[:max_words]), max_words=max_words)

