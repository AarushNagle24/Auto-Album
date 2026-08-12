from __future__ import annotations

from pathlib import Path
import hashlib
import shutil

from image_sorter.config.settings import THUMBNAIL_SIZE, app_cache_dir
from image_sorter.services.image_loader import register_heif_support

try:
    from PIL import Image, ImageOps
except Exception:  # pragma: no cover
    Image = None
    ImageOps = None


class ThumbnailCache:
    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or (app_cache_dir() / "thumbnails")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def thumbnail_for(self, source_path: Path) -> Path | None:
        if Image is None or ImageOps is None:
            return None
        source_path = Path(source_path)
        try:
            stat = source_path.stat()
            key = f"{source_path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}"
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
            thumb_path = self.cache_dir / f"{digest}.jpg"
            if thumb_path.exists():
                return thumb_path

            register_heif_support()
            with Image.open(source_path) as image:
                image = ImageOps.exif_transpose(image)
                image.thumbnail(THUMBNAIL_SIZE)
                rgb = image.convert("RGB")
                rgb.save(thumb_path, format="JPEG", quality=82, optimize=True)
            return thumb_path
        except Exception:
            return None

    def clear(self) -> None:
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir, ignore_errors=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

