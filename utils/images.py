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


def decode_for_inference(data: bytes, max_side: int = 768) -> Image.Image:
    """Decode straight to a small RGB image for the models.

    For JPEGs, Pillow's draft mode decodes at a reduced scale (1/2, 1/4 or 1/8),
    which is much faster for 12-megapixel phone photos. The models only look at
    384x384 (BLIP) and 224x224 (CLIP) anyway.
    """
    try:
        image = Image.open(BytesIO(data))
        image.draft("RGB", (max_side, max_side))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise ValueError("Image could not be decoded by Pillow.") from exc
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image


def thumbnail_bytes_from_image(image: Image.Image, max_size: tuple[int, int] = (360, 270)) -> bytes:
    preview = image.copy()
    preview.thumbnail(max_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", max_size, color=(248, 250, 252))
    offset = ((max_size[0] - preview.width) // 2, (max_size[1] - preview.height) // 2)
    canvas.paste(preview.convert("RGB"), offset)
    output = BytesIO()
    canvas.save(output, format="JPEG", quality=84, optimize=True)
    return output.getvalue()


def square_thumbnail_bytes(image: Image.Image, size: int = 400) -> bytes:
    """A center-cropped square JPEG for the photo grid."""
    square = ImageOps.fit(image.convert("RGB"), (size, size), Image.Resampling.LANCZOS)
    output = BytesIO()
    square.save(output, format="JPEG", quality=82, optimize=True)
    return output.getvalue()


def create_thumbnail_bytes(data: bytes, max_size: tuple[int, int] = (360, 270)) -> bytes | None:
    try:
        image = decode_for_inference(data, max_side=max(max_size) * 2)
    except ValueError:
        return None
    return thumbnail_bytes_from_image(image, max_size)


def format_bytes(size: int) -> str:
    size_float = float(size)
    for unit in ["B", "KB", "MB", "GB"]:
        if size_float < 1024 or unit == "GB":
            return f"{size_float:.1f} {unit}" if unit != "B" else f"{int(size_float)} B"
        size_float /= 1024
    return f"{size_float:.1f} GB"
