from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import PurePosixPath

from utils.constants import UNSORTED_FOLDER

INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
TOKEN_RE = re.compile(r"[a-z0-9]+")

WINDOWS_RESERVED_NAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def strip_path_segments(name: str) -> str:
    normalized = str(name or "").replace("\\", "/").strip()
    basename = PurePosixPath(normalized).name.strip()
    return basename or "image"


def split_name(filename: str) -> tuple[str, str]:
    basename = strip_path_segments(filename)
    if basename in {".", ".."}:
        return "image", ""
    path = PurePosixPath(basename)
    suffix = path.suffix
    stem = basename[: -len(suffix)] if suffix else basename
    return stem or "image", suffix


def _ascii(value: str) -> str:
    return (
        unicodedata.normalize("NFKD", value)
        .encode("ascii", "ignore")
        .decode("ascii")
    )


def sanitize_stem(value: str, fallback: str = "image", max_words: int = 6) -> str:
    value = _ascii(str(value or "")).lower()
    value = INVALID_FILENAME_CHARS.sub(" ", value)
    value = re.sub(r"[\s\-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._ ")
    tokens = TOKEN_RE.findall(value)
    if max_words > 0:
        tokens = tokens[:max_words]
    stem = "_".join(tokens).strip("_")
    if not stem:
        stem = fallback
    if stem.lower() in WINDOWS_RESERVED_NAMES:
        stem = f"{stem}_file"
    return stem


def sanitize_extension(extension: str) -> str:
    extension = str(extension or "").strip()
    if not extension:
        return ""
    if not extension.startswith("."):
        extension = f".{extension}"
    extension = INVALID_FILENAME_CHARS.sub("", extension)
    extension = re.sub(r"[^A-Za-z0-9.]", "", extension)
    if extension.count(".") > 1:
        extension = f".{extension.split('.')[-1]}"
    return extension[:12]


def is_safe_filename(filename: str) -> bool:
    basename = strip_path_segments(filename)
    if basename != str(filename or "").strip():
        return False
    if basename in {"", ".", ".."}:
        return False
    if INVALID_FILENAME_CHARS.search(basename):
        return False
    stem, _ = split_name(basename)
    if stem.lower().rstrip(". ") in WINDOWS_RESERVED_NAMES:
        return False
    return not (basename.endswith(".") or basename.endswith(" "))


def safe_original_filename(filename: str) -> str:
    basename = strip_path_segments(filename)
    if is_safe_filename(basename):
        return basename
    stem, extension = split_name(basename)
    return f"{sanitize_stem(stem)}{sanitize_extension(extension)}"


def ensure_extension(filename: str, extension: str) -> str:
    stem, _typed_extension = split_name(filename)
    safe_stem = sanitize_stem(stem)
    safe_extension = sanitize_extension(extension)
    return f"{safe_stem}{safe_extension}"


def sanitize_folder_name(folder: str, fallback: str = "Other") -> str:
    raw = strip_path_segments(folder)
    if raw.lower() == UNSORTED_FOLDER:
        return UNSORTED_FOLDER
    raw = _ascii(raw)
    raw = INVALID_FILENAME_CHARS.sub(" ", raw)
    words = TOKEN_RE.findall(raw.lower())
    if not words:
        return fallback
    cleaned = " ".join(words[:4]).title()
    if cleaned.lower() in WINDOWS_RESERVED_NAMES:
        cleaned = f"{cleaned} Folder"
    return cleaned


def make_unique_names(filenames: list[str]) -> list[str]:
    """Return safe filenames unique under case-insensitive filesystems.

    If a duplicate base name is requested, all members of that duplicate set are
    numbered: dog.jpg, dog.jpg -> dog_1.jpg, dog_2.jpg.
    """
    safe_names = [safe_original_filename(filename) for filename in filenames]

    counts = Counter(name.lower() for name in safe_names)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, name in enumerate(safe_names):
        groups[name.lower()].append(index)

    result: list[str | None] = [None] * len(safe_names)
    used: set[str] = set()

    for lowered_name, positions in groups.items():
        sample = safe_names[positions[0]]
        stem, extension = split_name(sample)

        if counts[lowered_name] == 1:
            candidate = sample
            if candidate.lower() in used:
                candidate = _next_available(stem, extension, used, start=1)
            result[positions[0]] = candidate
            used.add(candidate.lower())
            continue

        suffix = 1
        for position in positions:
            candidate = _next_available(stem, extension, used, start=suffix)
            suffix = _suffix_after(candidate, stem) + 1
            result[position] = candidate
            used.add(candidate.lower())

    return [name or "image" for name in result]


def _next_available(stem: str, extension: str, used: set[str], start: int) -> str:
    suffix = start
    while True:
        candidate = f"{stem}_{suffix}{extension}"
        if candidate.lower() not in used:
            return candidate
        suffix += 1


def _suffix_after(filename: str, stem: str) -> int:
    filename_stem, _extension = split_name(filename)
    prefix = f"{stem}_"
    if not filename_stem.startswith(prefix):
        return 1
    try:
        return int(filename_stem[len(prefix) :])
    except ValueError:
        return 1


def casefold_path_key(folder: str, filename: str) -> tuple[str, str]:
    return sanitize_folder_name(folder).casefold(), safe_original_filename(filename).casefold()
