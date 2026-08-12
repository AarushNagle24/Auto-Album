from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

DEFAULT_MODEL = "microsoft/Florence-2-base"

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
}

CATEGORY_NAMES = [
    "People",
    "Animals",
    "Food",
    "Nature",
    "Travel",
    "Buildings",
    "Vehicles",
    "Documents",
    "Screenshots",
    "Art",
    "Products",
    "Objects",
    "Other",
    "Unsorted",
]

THUMBNAIL_SIZE = (220, 160)
MAX_FILENAME_STEM_LENGTH = 80

DEVICE_AUTOMATIC = "automatic"
DEVICE_CPU = "cpu"
DEVICE_CUDA = "cuda"

NAMING_SIMPLE = "Simple"
NAMING_BALANCED = "Balanced"
NAMING_DETAILED = "Detailed"

SIMILARITY_LOW = "Low"
SIMILARITY_NORMAL = "Normal"
SIMILARITY_HIGH = "High"

UNSORTED_LENIENT = "Lenient"
UNSORTED_NORMAL = "Normal"
UNSORTED_CAUTION = "Cautious"


@dataclass(slots=True)
class AppSettings:
    model_name: str = DEFAULT_MODEL
    device_mode: str = DEVICE_AUTOMATIC
    naming_detail: str = NAMING_BALANCED
    similarity_sensitivity: str = SIMILARITY_NORMAL
    unsorted_sensitivity: str = UNSORTED_NORMAL


def app_cache_dir() -> Path:
    path = Path(tempfile.gettempdir()) / "image-sorter"
    path.mkdir(parents=True, exist_ok=True)
    return path


def similarity_thresholds(level: str) -> tuple[int, float, float]:
    """Return perceptual hash, semantic, and concept-overlap thresholds."""
    if level == SIMILARITY_LOW:
        return 4, 0.72, 0.65
    if level == SIMILARITY_HIGH:
        return 12, 0.42, 0.35
    return 8, 0.55, 0.45


def torch_device_label(device_mode: str = DEVICE_AUTOMATIC) -> str:
    try:
        import torch
    except Exception:
        return "CPU"

    if device_mode == DEVICE_CPU:
        return "CPU"
    if device_mode == DEVICE_CUDA:
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable"
    if torch.cuda.is_available():
        return f"{torch.cuda.get_device_name(0)} (CUDA)"
    return "CPU"

