from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest


@pytest.fixture
def make_image():
    def _make_image(path: Path, color: tuple[int, int, int] = (40, 120, 200)) -> Path:
        image = Image.new("RGB", (64, 48), color)
        image.save(path)
        return path

    return _make_image


@pytest.fixture
def read_bytes():
    def _read_bytes(path: Path) -> bytes:
        return path.read_bytes()

    return _read_bytes
