from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from image_sorter.config.settings import SUPPORTED_IMAGE_EXTENSIONS

try:
    from PIL import Image, ImageOps
except Exception:  # pragma: no cover - handled at runtime by the UI
    Image = None
    ImageOps = None


@dataclass(frozen=True)
class ImportResult:
    supported: list[Path]
    unsupported: list[Path]


def register_heif_support() -> None:
    try:
        from pillow_heif import register_heif_opener

        register_heif_opener()
    except Exception:
        pass


def is_supported_image(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


class ImageLoader:
    def discover(self, paths: Iterable[Path]) -> ImportResult:
        supported: list[Path] = []
        unsupported: list[Path] = []
        seen: set[Path] = set()

        for raw_path in paths:
            path = Path(raw_path).expanduser()
            if not path.exists():
                unsupported.append(path)
                continue
            if path.is_file():
                self._add_file(path, supported, unsupported, seen)
            elif path.is_dir():
                for child in path.rglob("*"):
                    if child.is_file():
                        self._add_file(child, supported, unsupported, seen)
            else:
                unsupported.append(path)

        return ImportResult(supported=supported, unsupported=unsupported)

    def open_for_model(self, path: Path):
        if Image is None or ImageOps is None:
            raise RuntimeError("Pillow is required to open images")
        register_heif_support()
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            return image.convert("RGB")

    def _add_file(
        self,
        path: Path,
        supported: list[Path],
        unsupported: list[Path],
        seen: set[Path],
    ) -> None:
        resolved = path.resolve()
        if resolved in seen:
            return
        seen.add(resolved)
        if is_supported_image(path):
            supported.append(resolved)
        else:
            unsupported.append(resolved)

