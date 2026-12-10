"""Learn folder choices from the user's own corrections.

When the user moves images into a folder, the image's CLIP embedding is stored
with that folder name. Each folder becomes a *prototype*: the average embedding
of its examples. A new image (or cluster) is sent to the closest prototype when
it is similar enough and clearly closer to that folder than to any other one.
This is few-shot prototype classification: it works from a handful of examples
and needs no retraining step. Only embeddings and folder names are stored, never
the images themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from services.clustering import normalize_rows

DEFAULT_MEMORY_PATH = Path.home() / ".auto_album" / "folder_memory.npz"

# Minimum cosine similarity between an image and a learned folder prototype.
DEFAULT_MIN_SIMILARITY = 0.78
# How much closer the best folder must be than the runner-up.
DEFAULT_MIN_MARGIN = 0.02


@dataclass(slots=True)
class FolderPrediction:
    folder: str
    similarity: float
    margin: float


@dataclass
class FolderMemory:
    path: Path | None = None
    min_similarity: float = DEFAULT_MIN_SIMILARITY
    min_margin: float = DEFAULT_MIN_MARGIN
    _examples: dict[str, tuple[str, np.ndarray]] = field(default_factory=dict)
    _prototype_cache: tuple[list[str], np.ndarray] | None = field(default=None, repr=False)

    @classmethod
    def load(cls, path: Path | str | None = DEFAULT_MEMORY_PATH) -> "FolderMemory":
        memory = cls(path=Path(path) if path else None)
        if memory.path and memory.path.exists():
            try:
                with np.load(memory.path, allow_pickle=False) as data:
                    keys = [str(key) for key in data["keys"]]
                    folders = [str(folder) for folder in data["folders"]]
                    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            except (OSError, KeyError, ValueError):
                return memory
            for key, folder, embedding in zip(keys, folders, embeddings, strict=False):
                memory._examples[key] = (folder, embedding)
        return memory

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self._examples)
        folders = [self._examples[key][0] for key in keys]
        if keys:
            embeddings = np.stack([self._examples[key][1] for key in keys]).astype(np.float32)
        else:
            embeddings = np.zeros((0, 0), dtype=np.float32)
        with self.path.open("wb") as handle:
            np.savez(handle, keys=np.array(keys, dtype=str), folders=np.array(folders, dtype=str), embeddings=embeddings)

    def add(self, key: str, folder: str, embedding: np.ndarray) -> None:
        """Remember that the image identified by ``key`` belongs in ``folder``."""
        vector = normalize_rows(np.asarray(embedding, dtype=np.float32).reshape(-1))[0]
        self._examples[str(key)] = (str(folder), vector)
        self._prototype_cache = None

    def clear(self) -> None:
        self._examples.clear()
        self._prototype_cache = None
        if self.path and self.path.exists():
            self.path.unlink()

    def __len__(self) -> int:
        return len(self._examples)

    @property
    def folders(self) -> list[str]:
        return sorted({folder for folder, _embedding in self._examples.values()})

    def prototypes(self) -> tuple[list[str], np.ndarray]:
        if self._prototype_cache is None:
            grouped: dict[str, list[np.ndarray]] = {}
            for folder, embedding in self._examples.values():
                grouped.setdefault(folder, []).append(embedding)
            names = sorted(grouped)
            if names:
                matrix = normalize_rows(np.stack([np.mean(grouped[name], axis=0) for name in names]))
            else:
                matrix = np.zeros((0, 0), dtype=np.float32)
            self._prototype_cache = (names, matrix)
        return self._prototype_cache

    def predict(self, embedding: np.ndarray | None) -> FolderPrediction | None:
        """Return the learned folder for ``embedding``, or ``None`` when unsure."""
        if embedding is None:
            return None
        names, matrix = self.prototypes()
        if not names:
            return None
        vector = normalize_rows(np.asarray(embedding, dtype=np.float32).reshape(-1))[0]
        if matrix.shape[1] != vector.shape[0]:
            return None
        scores = matrix @ vector
        order = np.argsort(-scores)
        best = float(scores[order[0]])
        runner_up = float(scores[order[1]]) if len(order) > 1 else -1.0
        margin = best - runner_up
        if best < self.min_similarity or margin < self.min_margin:
            return None
        return FolderPrediction(folder=names[int(order[0])], similarity=best, margin=margin)
