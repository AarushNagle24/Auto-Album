"""HTML for the photo grid and result headline (pure functions, no Streamlit calls)."""

from __future__ import annotations

import base64
import colorsys
from html import escape
from io import BytesIO

import numpy as np
from PIL import Image

from services.records import ProcessedImage
from utils.constants import STATUS_ERROR, UNSORTED_FOLDER

# Tiles after this many share the last delay, so a long grid does not take ages to appear.
MAX_STAGGERED_TILES = 16
STAGGER_MS = 28


def photo_grid_html(items: list[ProcessedImage], show_album: bool = False) -> str:
    """A responsive grid of square photo tiles with the new name under each.

    Tiles fade and rise into place one after another (see ``.aa-tile`` in the
    theme); the ``--i`` variable staggers them.
    """
    tiles = []
    for index, item in enumerate(items):
        delay = min(index, MAX_STAGGERED_TILES) * STAGGER_MS
        tiles.append(_tile_html(item, delay, show_album))
    return f'<div class="aa-grid">{"".join(tiles)}</div>'


def _tile_html(item: ProcessedImage, delay_ms: int, show_album: bool) -> str:
    if item.thumbnail_bytes:
        encoded = base64.b64encode(item.thumbnail_bytes).decode("ascii")
        media = f'<img src="data:image/jpeg;base64,{encoded}" alt="{escape(item.clean_caption or item.original_name)}" loading="lazy">'
    else:
        media = '<div class="aa-tile-missing">No preview</div>'

    renamed = item.final_name != item.original_name
    details = []
    if renamed:
        details.append(f'<span class="aa-tile-was">{escape(item.original_name)}</span>')
    elif item.status == STATUS_ERROR:
        details.append('<span class="aa-tile-was">Could not be read</span>')
    else:
        details.append('<span class="aa-tile-was">Name unchanged</span>')
    if show_album and item.category:
        album = "Unsorted" if item.category == UNSORTED_FOLDER else item.category
        details.append(f'<span class="aa-tile-album">{escape(album)}</span>')

    return (
        f'<figure class="aa-tile" style="--delay:{delay_ms}ms" data-photo-id="{escape(item.id)}" tabindex="0" role="button" '
        f'aria-label="Open {escape(item.final_name)}" title="{escape(item.clean_caption or item.original_name)}">'
        f'<div class="aa-tile-media">{media}</div>'
        f'<figcaption><span class="aa-tile-name">{escape(item.final_name)}</span>{"".join(details)}</figcaption>'
        "</figure>"
    )


def album_label(name: str) -> str:
    return "Unsorted" if name == UNSORTED_FOLDER else name


def result_headline(photo_count: int, album_count: int, renamed_count: int, sorting: bool) -> str:
    photos = f"{photo_count} photo{'s' if photo_count != 1 else ''}"
    if sorting:
        albums = f"{album_count} album{'s' if album_count != 1 else ''}"
        return f"{photos}, sorted into {albums}"
    renamed = f"{renamed_count} renamed" if renamed_count != photo_count else "all renamed"
    return f"{photos}, {renamed}"


def result_details(unsorted: int, errors: int, last_analysis: dict | None) -> list[str]:
    """Short plain sentences shown under the headline."""
    lines: list[str] = []
    if unsorted:
        lines.append(
            f"{unsorted} photo{'s' if unsorted != 1 else ''} couldn't be placed and stay in Unsorted with their original names."
        )
    if errors:
        lines.append(f"{errors} file{'s' if errors != 1 else ''} couldn't be read.")
    if last_analysis and last_analysis.get("images"):
        seconds = last_analysis["seconds"]
        sentence = f"Analyzed in {seconds:.1f} seconds"
        extras = []
        if last_analysis.get("captions_reused"):
            extras.append(f"{last_analysis['captions_reused']} near-duplicates shared a description")
        if last_analysis.get("cache_hits"):
            extras.append(f"{last_analysis['cache_hits']} were already analyzed")
        lines.append(sentence + (f"; {', '.join(extras)}" if extras else ""))
    return lines


def ambient_palette(items: list[ProcessedImage], count: int = 4) -> list[str]:
    """Pastel colors for the backdrop, one from each of ``count`` photos spread through the set.

    From each sampled photo, the most colorful spot is used rather than the
    average (an average of a photo is usually a muddy brown), then lightened so
    text on top stays readable.
    """
    thumbnails = [item.thumbnail_bytes for item in items if item.thumbnail_bytes]
    if not thumbnails:
        return []
    step = max(1, len(thumbnails) // count)
    colors: list[str] = []
    for data in thumbnails[::step][:count]:
        try:
            with Image.open(BytesIO(data)) as image:
                small = image.convert("RGB").resize((10, 10), Image.Resampling.BOX)
                pixels = [tuple(int(value) for value in row) for row in np.asarray(small).reshape(-1, 3)]
        except OSError:
            continue

        def vividness(rgb: tuple[int, int, int]) -> float:
            hue, light, sat = colorsys.rgb_to_hls(*(channel / 255 for channel in rgb))
            return sat * (1 - abs(light - 0.5) * 2)

        hue, _light, sat = colorsys.rgb_to_hls(*(channel / 255 for channel in max(pixels, key=vividness)))
        red, green, blue = colorsys.hls_to_rgb(hue, 0.74, min(0.9, max(0.5, sat * 1.3)))
        colors.append(f"#{round(red * 255):02x}{round(green * 255):02x}{round(blue * 255):02x}")
    return colors
