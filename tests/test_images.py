from io import BytesIO

from PIL import Image

from utils.images import create_thumbnail_bytes


def test_thumbnail_bytes_are_fixed_preview_size() -> None:
    image = Image.new("RGB", (50, 200), color=(255, 255, 0))
    source = BytesIO()
    image.save(source, format="PNG")

    thumbnail_bytes = create_thumbnail_bytes(source.getvalue())
    assert thumbnail_bytes is not None

    thumbnail = Image.open(BytesIO(thumbnail_bytes))
    assert thumbnail.size == (360, 270)
