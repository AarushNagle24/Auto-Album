from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class ProcessedImage:
    id: str
    original_name: str
    original_bytes: bytes
    extension: str
    caption: str = ""
    clean_caption: str = ""
    embedding: np.ndarray | None = None
    caption_embedding: np.ndarray | None = None
    category: str = ""
    proposed_name: str = ""
    final_name: str = ""
    status: str = "recognized"
    status_detail: str = ""
    thumbnail_bytes: bytes | None = None
    group_id: str | None = None
    group_size: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ManualEdit:
    filename: str | None = None
    folder: str | None = None
    unsorted: bool = False
    use_original: bool = False

