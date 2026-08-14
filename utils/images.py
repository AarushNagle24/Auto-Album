from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError


def open_image_from_bytes(data: bytes) -> Image.Image:
    try:
        image = Image.open(BytesIO(data))
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise ValueError("Image could not be decoded by Pillow.") from exc


def prepare_inference_image(image: Image.Image, max_side: int = 768) -> Image.Image:
    inference_image = image.copy()
    inference_image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return inference_image.convert("RGB")


def create_thumbnail_bytes(data: bytes, max_size: tuple[int, int] = (360, 270)) -> bytes | None:
    try:
        image = open_image_from_bytes(data)
    except ValueError:
        return None
    image.thumbnail(max_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", max_size, color=(248, 250, 252))
    offset = ((max_size[0] - image.width) // 2, (max_size[1] - image.height) // 2)
    canvas.paste(image, offset)
    output = BytesIO()
    canvas.save(output, format="JPEG", quality=84, optimize=True)
    return output.getvalue()


def format_bytes(size: int) -> str:
    size_float = float(size)
    for unit in ["B", "KB", "MB", "GB"]:
        if size_float < 1024 or unit == "GB":
            return f"{size_float:.1f} {unit}" if unit != "B" else f"{int(size_float)} B"
        size_float /= 1024
    return f"{size_float:.1f} GB"
