from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable

from services.naming import clean_caption, is_uncertain_caption
from services.records import ProcessedImage
from utils.constants import UNSORTED_FOLDER
from utils.filenames import sanitize_folder_name

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a",
    "about",
    "above",
    "after",
    "an",
    "and",
    "are",
    "as",
    "at",
    "before",
    "behind",
    "below",
    "between",
    "by",
    "down",
    "for",
    "from",
    "in",
    "inside",
    "into",
    "is",
    "near",
    "next",
    "of",
    "off",
    "on",
    "onto",
    "or",
    "out",
    "over",
    "than",
    "that",
    "the",
    "this",
    "to",
    "through",
    "under",
    "up",
    "with",
}

LOW_VALUE_TOKENS = {
    "background",
    "close",
    "front",
    "image",
    "images",
    "photo",
    "photograph",
    "picture",
    "scene",
    "shot",
    "view",
}

DESCRIPTOR_TOKENS = {
    "3d",
    "aerial",
    "ancient",
    "black",
    "blue",
    "blurry",
    "brown",
    "bright",
    "circular",
    "colored",
    "colorful",
    "colourful",
    "dark",
    "deep",
    "default",
    "different",
    "digital",
    "distant",
    "famous",
    "few",
    "final",
    "gold",
    "gray",
    "green",
    "grey",
    "large",
    "latest",
    "little",
    "many",
    "modern",
    "multiple",
    "new",
    "old",
    "orange",
    "pink",
    "purple",
    "red",
    "round",
    "several",
    "silver",
    "single",
    "small",
    "spiral",
    "square",
    "tall",
    "tiny",
    "various",
    "vertical",
    "wide",
    "white",
    "yellow",
    "young",
}

WEAK_FALLBACK_TOKENS = {
    "ai",
    "app",
    "application",
    "area",
    "background",
    "button",
    "close",
    "code",
    "data",
    "file",
    "folder",
    "icon",
    "information",
    "interface",
    "label",
    "letter",
    "line",
    "menu",
    "message",
    "object",
    "objects",
    "option",
    "page",
    "panel",
    "part",
    "program",
    "screen",
    "setting",
    "settings",
    "software",
    "surface",
    "table",
    "tab",
    "text",
    "thing",
    "things",
    "title",
    "version",
    "website",
    "webpage",
    "window",
    "word",
    "view",
}

ACTION_TOKENS = {
    "displayed",
    "displaying",
    "parked",
    "glowing",
    "laying",
    "looking",
    "playing",
    "riding",
    "running",
    "shining",
    "show",
    "shown",
    "showing",
    "sitting",
    "standing",
    "walking",
    "wearing",
}

PLURAL_EXCEPTIONS = {
    "glass": "glass",
    "news": "news",
    "series": "series",
    "species": "species",
    "sports": "sports",
}

COMPOUND_START_TOKENS = {
    "bar",
    "birthday",
    "city",
    "computer",
    "family",
    "golden",
    "heat",
    "home",
    "laptop",
    "mountain",
    "night",
    "pie",
    "phone",
    "product",
    "sports",
    "star",
    "wedding",
}

COMPOUND_ALLOWED_WEAK_TOKENS = {
    "screen",
}

COMPOUND_PAIRS = {
    ("computer", "screen"),
    ("laptop", "screen"),
    ("phone", "screen"),
}

PREFERRED_SINGLE_TOKENS = {
    "chart",
    "diagram",
    "drawing",
    "graph",
    "receipt",
    "screenshot",
    "spectrogram",
}

NOISE_TOKENS = {
    "copy",
    "drawio",
    "img",
    "jpeg",
    "jpg",
    "png",
    "thumbnail",
    "thumb",
    "untitled",
    "webp",
}


def categorize_caption(caption: str, specificity: int = 45) -> str:
    """Create a folder label from the caption itself, not from a fixed taxonomy."""
    candidates = candidate_folder_labels(caption)
    if not candidates:
        return UNSORTED_FOLDER
    return candidates[0]


def derive_dynamic_categories(
    images: Iterable[ProcessedImage],
    similarity_groups: dict[str, str] | None = None,
) -> dict[str, str]:
    """Assign batch-derived folders.

    Labels come from the captions in the uploaded batch. Similar-image groups are
    given the same folder, and repeated labels across the batch are preferred so
    the output avoids an overly fragmented folder list.
    """
    similarity_groups = similarity_groups or {}
    recognized = [image for image in images if not is_uncertain_caption(image.clean_caption)]
    if not recognized:
        return {}

    candidates_by_id = {image.id: candidate_folder_labels(image.clean_caption) for image in recognized}
    global_counts = Counter(
        candidate
        for candidates in candidates_by_id.values()
        for candidate in candidates[:3]
    )

    grouped: dict[str, list[ProcessedImage]] = defaultdict(list)
    for image in recognized:
        grouped[similarity_groups.get(image.id, image.id)].append(image)

    assignments: dict[str, str] = {}
    for group_id, members in grouped.items():
        label = _best_group_label(members, candidates_by_id, global_counts)
        if not label:
            label = UNSORTED_FOLDER
        for member in members:
            assignments[member.id] = label
    return assignments


def candidate_folder_labels(caption: str) -> list[str]:
    cleaned = clean_caption(caption)
    if is_uncertain_caption(cleaned):
        return []

    tokens = _meaningful_tokens(cleaned)
    if not tokens:
        return []
    if not any(_is_usable_folder_token(token) for token in tokens):
        return []

    labels: list[str] = []
    for compound in _compound_label_candidates(tokens):
        labels.append(_format_label(compound))

    primary = _primary_label_tokens(tokens)
    if primary:
        labels.append(_format_label(primary))

    for token in tokens:
        if token in PREFERRED_SINGLE_TOKENS and _is_usable_folder_token(token):
            labels.append(_format_label([token]))

    for token in tokens:
        if _is_usable_folder_token(token):
            labels.append(_format_label([token]))

    if not labels:
        labels.append(_format_label(tokens[:1]))

    return _dedupe_labels(labels)


def build_category_options(captions: Iterable[str], specificity: int = 45) -> list[str]:
    categories = {categorize_caption(caption, specificity) for caption in captions}
    categories.discard(UNSORTED_FOLDER)
    options = sorted(categories) if categories else []
    options.append(UNSORTED_FOLDER)
    return options


def sanitize_category(category: str) -> str:
    if str(category or "").strip().lower() == UNSORTED_FOLDER:
        return UNSORTED_FOLDER
    return sanitize_folder_name(category, fallback="Images")


def _best_group_label(
    members: list[ProcessedImage],
    candidates_by_id: dict[str, list[str]],
    global_counts: Counter[str],
) -> str:
    scores: Counter[str] = Counter()
    for member in members:
        candidates = candidates_by_id.get(member.id, [])
        for rank, candidate in enumerate(candidates[:4]):
            scores[candidate] += max(1, 5 - rank)
            if global_counts[candidate] > 1:
                scores[candidate] += global_counts[candidate] * 2

    if not scores:
        return ""
    return max(scores.items(), key=lambda item: (item[1], global_counts[item[0]], -len(item[0])))[0]


def _meaningful_tokens(caption: str) -> list[str]:
    tokens = [_normalize_token(token) for token in TOKEN_RE.findall(caption.lower())]
    filtered = [
        token
        for token in tokens
        if token not in STOPWORDS and token not in LOW_VALUE_TOKENS
    ]
    while filtered and filtered[0] in {"up", "close"}:
        filtered.pop(0)
    return filtered


def _normalize_token(token: str) -> str:
    if token in PLURAL_EXCEPTIONS:
        return PLURAL_EXCEPTIONS[token]
    if len(token) > 5 and token.endswith(("ades", "edes", "ides", "odes")):
        return token
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 4 and token.endswith(("ches", "shes", "sses", "xes", "zes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _primary_label_tokens(tokens: list[str]) -> list[str]:
    useful = [token for token in tokens if token not in ACTION_TOKENS]
    if not useful:
        useful = tokens

    while len(useful) > 1 and (
        useful[0] in DESCRIPTOR_TOKENS or useful[0] in WEAK_FALLBACK_TOKENS or _looks_like_noise_token(useful[0])
    ):
        useful = useful[1:]

    compounds = _compound_label_candidates(useful)
    if compounds:
        return compounds[0]

    preferred = [
        token
        for token in useful
        if token in PREFERRED_SINGLE_TOKENS and _is_usable_folder_token(token)
    ]
    if preferred:
        return [preferred[0]]

    strong = [token for token in useful if _is_usable_folder_token(token)]
    if not strong:
        return []
    return strong[:1]


def _compound_label_candidates(tokens: list[str]) -> list[list[str]]:
    compact = [token for token in tokens if _is_usable_folder_token(token) or token in COMPOUND_ALLOWED_WEAK_TOKENS]
    candidates: list[list[str]] = []
    for index in range(len(compact) - 1):
        first = compact[index]
        second = compact[index + 1]
        if (first, second) in COMPOUND_PAIRS:
            candidates.append([first, second])
        elif first in COMPOUND_START_TOKENS and _is_usable_folder_token(second):
            candidates.append([first, second])
    return candidates


def _is_usable_folder_token(token: str) -> bool:
    return (
        len(token) >= 3
        and token not in DESCRIPTOR_TOKENS
        and token not in WEAK_FALLBACK_TOKENS
        and token not in ACTION_TOKENS
        and not _looks_like_noise_token(token)
    )


def _looks_like_noise_token(token: str) -> bool:
    has_alpha = any(character.isalpha() for character in token)
    has_digit = any(character.isdigit() for character in token)
    return (
        token in NOISE_TOKENS
        or token.isdigit()
        or (has_alpha and has_digit)
        or len(token) > 24
        or token.endswith(("iae", "iade"))
    )


def _format_label(tokens: list[str]) -> str:
    raw = " ".join(tokens[:3])
    return sanitize_folder_name(raw, fallback="Images")


def _dedupe_labels(labels: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for label in labels:
        key = label.casefold()
        if key not in seen and label != UNSORTED_FOLDER:
            result.append(label)
            seen.add(key)
    return result
