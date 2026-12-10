"""Click a photo in the grid to open it full size in a dialog.

The grid is plain HTML (see ``ui.gallery``), which can't talk to Python by
itself. A small script-only component listens for clicks (and Enter or Space)
on any tile with a ``data-photo-id`` and reports the id back, which then opens
a native Streamlit dialog.
"""

from __future__ import annotations

from html import escape

import streamlit as st

from services.records import ProcessedImage
from ui.gallery import album_label
from utils.images import decode_for_inference

# Large enough for a sharp view on a big screen, small enough to send quickly.
VIEWER_MAX_SIDE = 1800

_CLICK_JS = """
export default function (component) {
    const { setTriggerValue } = component;
    const open = (tile) => setTriggerValue("opened", tile.dataset.photoId);
    const onClick = (event) => {
        const tile = event.target.closest(".aa-tile[data-photo-id]");
        if (tile) open(tile);
    };
    const onKey = (event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        const tile = event.target.closest && event.target.closest(".aa-tile[data-photo-id]");
        if (!tile) return;
        event.preventDefault();
        open(tile);
    };
    document.addEventListener("click", onClick);
    document.addEventListener("keydown", onKey);
    return () => {
        document.removeEventListener("click", onClick);
        document.removeEventListener("keydown", onKey);
    };
}
"""

_photo_clicks = st.components.v2.component("aa_photo_clicks", js=_CLICK_JS)


def clicked_photo_id() -> str | None:
    """Mount the click listener once per run; returns the id of a tile clicked since the last run."""
    result = _photo_clicks(key="aa_photo_clicks", on_opened_change=lambda: None)
    return getattr(result, "opened", None) or None


def show_photo(item: ProcessedImage, album: str | None) -> None:
    @st.dialog(item.final_name, width="large")
    def _viewer() -> None:
        try:
            image = decode_for_inference(item.original_bytes, max_side=VIEWER_MAX_SIDE)
        except Exception:
            image = None
        if image is not None:
            st.image(image, width="stretch")
        elif item.thumbnail_bytes:
            st.image(item.thumbnail_bytes, width="stretch")
        else:
            st.markdown('<p class="aa-empty">This photo could not be opened.</p>', unsafe_allow_html=True)

        rows = [("New name", item.final_name), ("Original name", item.original_name)]
        if album:
            rows.append(("Album", album_label(album)))
        st.markdown(
            '<dl class="aa-viewer-facts">'
            + "".join(f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>" for label, value in rows)
            + "</dl>",
            unsafe_allow_html=True,
        )

    _viewer()
