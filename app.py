from __future__ import annotations

import base64
import hashlib
from html import escape
import time
from collections.abc import Iterable
from pathlib import Path

import streamlit as st

from models.caption_model import BlipCaptionModel, default_device
from models import preload
from models.embedding_model import ClipEmbeddingModel
from services.exporter import create_zip_bytes, export_to_local_folder
from services.feedback import FolderMemory
from services.categorizer import sanitize_category
from services.image_analyzer import AnalysisCache, ImageAnalyzer, Upload, build_output_plan, compute_statistics
from services.preview import group_items_by_folder
from services.records import ProcessedImage
from services.search import ImageIndex
from services.semantic_categorizer import GENERAL_LABELS, LabelEmbedder
from services.similarity import similarity_threshold_from_ui
from utils.constants import (
    APP_TITLE,
    DEFAULT_SIMILARITY,
    DEFAULT_SORTING_SPECIFICITY,
    MODE_RENAME_AND_SORT,
    MODE_RENAME_ONLY,
    STATUS_ERROR,
    STATUS_RECOGNIZED,
    SUPPORTED_UPLOAD_TYPES,
    UNSORTED_FOLDER,
)
from utils.images import create_thumbnail_bytes, format_bytes
from ui.gallery import album_label, ambient_palette, photo_grid_html, result_details, result_headline
from ui.theme import APP_ICON, LOCK_ICON, apply_ambient, apply_theme
from ui.viewer import clicked_photo_id, show_photo


FIXED_SORTING_SPECIFICITY = DEFAULT_SORTING_SPECIFICITY
ALL_PHOTOS = "All photos"
GRID_PAGE = 60
FIXED_SIMILARITY_THRESHOLD = similarity_threshold_from_ui(DEFAULT_SIMILARITY)


def _warm_image(size: int = 384):
    from PIL import Image

    return Image.new("RGB", (size, size), (128, 128, 128))


def _build_caption_model(fast: bool) -> BlipCaptionModel:
    model = BlipCaptionModel(device=default_device(), quantize=fast)
    model.caption_batch([_warm_image(), _warm_image()])  # first run is slow; do it now
    return model


def _build_embedding_model() -> ClipEmbeddingModel:
    model = ClipEmbeddingModel(device=default_device())
    model.embed_images([_warm_image(), _warm_image()])
    model.embed_texts(["a photo"], use_cache=False)
    return model


def _build_label_embedder() -> LabelEmbedder:
    embedder = LabelEmbedder(load_embedding_model().embed_texts)
    embedder(GENERAL_LABELS)  # embed the fallback album names once, up front
    return embedder


def load_caption_model(fast: bool = False) -> BlipCaptionModel:
    return preload.get(("caption", fast), lambda: _build_caption_model(fast))


def load_embedding_model() -> ClipEmbeddingModel:
    return preload.get("embedding", _build_embedding_model)


def load_label_embedder() -> LabelEmbedder:
    return preload.get("labels", _build_label_embedder)


def _start_preloading() -> None:
    """Get the models loaded and warmed up while the user is still choosing photos."""
    fast = bool(st.session_state.get("fast_mode", False))
    preload.preload(("caption", fast), lambda: _build_caption_model(fast))
    preload.preload("labels", _build_label_embedder)  # also loads the CLIP model


@st.cache_resource(show_spinner=False)
def analysis_cache(fast: bool = False) -> AnalysisCache:
    """Model results by file content, kept while the app runs (separately for Fast mode)."""
    return AnalysisCache()


def _text_tools() -> tuple[LabelEmbedder | None, object | None]:
    """CLIP text helpers for naming folders and search; ``(None, None)`` if the model cannot load."""
    try:
        return load_label_embedder(), load_embedding_model().embed_texts
    except Exception:
        return None, None


def _plan(sort_mode: str, manual_edits: dict) -> list[ProcessedImage]:
    label_embedder, _embed_texts = _text_tools()
    return build_output_plan(
        st.session_state.analysis_results,
        sort_mode=sort_mode,
        specificity=FIXED_SORTING_SPECIFICITY,
        similarity_threshold=FIXED_SIMILARITY_THRESHOLD,
        manual_edits=manual_edits,
        label_embedder=label_embedder,
        folder_memory=st.session_state.folder_memory,
    )


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    apply_theme()
    _ensure_state()
    _sync_analyzed_file_keys()
    _start_preloading()

    has_results = bool(st.session_state.analysis_results)
    running = bool(st.session_state.analysis_running)
    if not has_results:
        st.session_state.show_upload_box = True

    if has_results and not running:
        _render_compact_masthead()
    else:
        _render_masthead()

    if st.session_state.show_upload_box or running:
        _render_upload_panel(has_results, running)

    if running:
        if st.session_state.stop_requested:
            st.session_state.analysis_running = False
            st.session_state.pending_uploads = None
            st.session_state.pending_append = False
            st.info("Stopped. The photos sorted so far are kept.")
        elif st.session_state.pending_uploads:
            _run_analysis(st.session_state.pending_uploads, append=bool(st.session_state.pending_append))
            st.rerun()
        else:
            st.session_state.analysis_running = False

    if st.session_state.analysis_results and not st.session_state.analysis_running:
        _render_results()


def _render_masthead() -> None:
    with st.container(key="masthead"):
        st.markdown(
            f'<div class="aa-app-icon">{APP_ICON}</div>'
            f'<h1 class="aa-wordmark">{APP_TITLE}</h1>'
            '<p class="aa-lead">Each photo gets a clear name, and similar photos land in the same album.</p>'
            f'<p class="aa-privacy">{LOCK_ICON}Everything runs on this computer. Your originals are never changed.</p>',
            unsafe_allow_html=True,
        )


def _render_compact_masthead() -> None:
    with st.container(key="masthead_compact"):
        cols = st.columns([6, 1.3, 1.3], vertical_alignment="center")
        cols[0].markdown(f'<p class="aa-wordmark-small aa-nav-brand">{APP_ICON}{APP_TITLE}</p>', unsafe_allow_html=True)
        if cols[1].button("Add photos", use_container_width=True):
            st.session_state.show_upload_box = not st.session_state.show_upload_box
            st.rerun()
        if cols[2].button("Start over", use_container_width=True):
            _reset_analysis_state()
            st.rerun()


def _render_upload_panel(has_results: bool, running: bool) -> None:
    with st.container(key="upload_panel"):
        uploaded_files = []
        if not running:
            uploaded_files = st.file_uploader(
                "Photos",
                type=SUPPORTED_UPLOAD_TYPES,
                accept_multiple_files=True,
                label_visibility="collapsed",
                help="JPG, PNG, WEBP, BMP and TIFF are supported.",
                key=f"image_upload_{st.session_state.upload_widget_version}",
            )
            if uploaded_files:
                _apply_uploader_thumbnail_style(uploaded_files)

        if running:
            if st.button("Stop", use_container_width=True):
                st.session_state.stop_requested = True
                st.rerun()
            return

        upload_payload = _uploaded_payload(uploaded_files) if uploaded_files else []
        new_payload = _new_upload_payloads(upload_payload) if has_results else upload_payload
        count = len(new_payload)

        cols = st.columns([3, 2], vertical_alignment="center")
        with cols[0]:
            st.toggle(
                "Fast mode",
                key="fast_mode",
                help="Uses a compressed caption model: a little faster, with slightly vaguer descriptions "
                "and slightly less accurate albums.",
            )
            if uploaded_files:
                total_size = sum(getattr(file, "size", 0) for file in uploaded_files)
                st.caption(f"{len(uploaded_files)} selected, {format_bytes(total_size)}")
        if has_results and uploaded_files and not new_payload:
            cols[0].caption("These photos are already in this set.")

        noun = f"{count} photo{'s' if count != 1 else ''}" if count else "photos"
        label = f"Add {noun}" if has_results else f"Sort {noun}"
        if cols[1].button(label, disabled=count == 0, type="primary", use_container_width=True):
            st.session_state.pending_uploads = new_payload
            st.session_state.pending_append = has_results
            st.session_state.analysis_running = True
            st.session_state.stop_requested = False
            st.rerun()


def _render_results() -> None:
    headline_area = st.container(key="results_head")
    with st.container(key="toolbar"):
        controls = st.columns([3.2, 1.4], vertical_alignment="center")
    with controls[1]:
        output = st.segmented_control(
            "Output",
            ["Albums", "Rename only"],
            default="Albums",
            key="output_mode",
            label_visibility="collapsed",
        )
    sort_mode = MODE_RENAME_ONLY if output == "Rename only" else MODE_RENAME_AND_SORT
    with controls[0], st.container(key="search_box"):
        query = st.text_input(
            "Search",
            placeholder="Search photos, like dog on the beach",
            key="photo_search",
            label_visibility="collapsed",
        )

    gallery_area = st.container()

    baseline_plan = _plan(sort_mode, {})
    current_plan = _plan(sort_mode, st.session_state.manual_edits)
    st.markdown('<div style="height:2.5rem"></div>', unsafe_allow_html=True)
    with st.expander("Edit names and albums"):
        edited_rows = _render_manual_editor(current_plan, baseline_plan, sort_mode)
        st.session_state.manual_edits = _rows_to_manual_edits(edited_rows, baseline_plan, sort_mode)
        if sort_mode == MODE_RENAME_AND_SORT:
            _render_folder_learning(st.session_state.manual_edits)

    final_plan = _plan(sort_mode, st.session_state.manual_edits)
    stats = compute_statistics(final_plan, sort_mode)
    apply_ambient(_ambient_colors())

    with headline_area:
        albums = {item.category for item in final_plan if item.category and item.category != UNSORTED_FOLDER}
        headline = result_headline(len(final_plan), len(albums), stats["images_renamed"], sort_mode == MODE_RENAME_AND_SORT)
        details = result_details(
            stats["unsorted"] if sort_mode == MODE_RENAME_AND_SORT else 0,
            stats["errors"],
            st.session_state.get("last_analysis_stats"),
        )
        detail_html = "".join(f"<p>{escape(line)}</p>" for line in details)
        st.markdown(
            f'<h2 class="aa-headline">{escape(headline)}</h2><div class="aa-details">{detail_html}</div>',
            unsafe_allow_html=True,
        )

    with gallery_area:
        if query.strip():
            _render_search_results(final_plan, query)
        elif sort_mode == MODE_RENAME_AND_SORT:
            _render_albums(final_plan)
        else:
            _render_grid(final_plan, view_key="all", show_album=False)

    _render_export_bar(final_plan, sort_mode)
    _open_clicked_photo(final_plan, sort_mode)


def _open_clicked_photo(items: list[ProcessedImage], sort_mode: str) -> None:
    photo_id = clicked_photo_id()
    if not photo_id:
        return
    item = next((item for item in items if item.id == photo_id), None)
    if item is not None:
        show_photo(item, item.category if sort_mode == MODE_RENAME_AND_SORT else None)


def _ambient_colors() -> list[str]:
    """Backdrop colors from the sorted photos, worked out once per set of photos."""
    results = st.session_state.analysis_results
    signature = (len(results), results[0].id if results else "", results[-1].id if results else "")
    cached = st.session_state.get("ambient_cache")
    if not cached or cached[0] != signature:
        cached = (signature, ambient_palette(results))
        st.session_state.ambient_cache = cached
    return cached[1]


def _render_albums(items: list[ProcessedImage]) -> None:
    grouped = group_items_by_folder(items, MODE_RENAME_AND_SORT)
    names = sorted((name for name in grouped if name and name != UNSORTED_FOLDER), key=str.lower)
    if UNSORTED_FOLDER in grouped:
        names.append(UNSORTED_FOLDER)
    options = [ALL_PHOTOS, *names]
    counts = {ALL_PHOTOS: len(items), **{name: len(grouped[name]) for name in names}}

    remembered = st.session_state.get("album_choice", ALL_PHOTOS)
    selected = st.pills(
        "Albums",
        options,
        default=remembered if remembered in options else ALL_PHOTOS,
        format_func=lambda name: f"{album_label(name) if name != ALL_PHOTOS else name}  {counts[name]}",
        key=f"album_filter_{len(options)}",
        label_visibility="collapsed",
    )
    # Remember the choice: Streamlit forgets a widget's value while it is hidden (during a search).
    st.session_state.album_choice = selected or ALL_PHOTOS
    if not selected or selected == ALL_PHOTOS:
        remaining = st.session_state.get("grid_limit_albums", GRID_PAGE)
        for name in names:
            if remaining <= 0:
                break
            members = grouped[name]
            st.markdown(
                f'<h3 class="aa-section-title">{escape(album_label(name))}</h3>'
                f'<p class="aa-section-count">{len(members)} photo{"s" if len(members) != 1 else ""}</p>',
                unsafe_allow_html=True,
            )
            st.markdown(photo_grid_html(members[:remaining]), unsafe_allow_html=True)
            remaining -= len(members)
        if remaining < 0:
            _show_more_button("grid_limit_albums")
    else:
        _render_grid(grouped[selected], view_key=f"album_{selected}", show_album=False)


def _render_grid(items: list[ProcessedImage], view_key: str, show_album: bool) -> None:
    limit_key = f"grid_limit_{view_key}"
    limit = st.session_state.get(limit_key, GRID_PAGE)
    if not items:
        st.markdown('<p class="aa-empty">No photos here.</p>', unsafe_allow_html=True)
        return
    st.markdown(photo_grid_html(items[:limit], show_album=show_album), unsafe_allow_html=True)
    if len(items) > limit:
        _show_more_button(limit_key)


def _show_more_button(limit_key: str) -> None:
    if st.button("Show more photos", key=f"more_{limit_key}"):
        st.session_state[limit_key] = st.session_state.get(limit_key, GRID_PAGE) + GRID_PAGE
        st.rerun()


def _render_search_results(items: list[ProcessedImage], query: str) -> None:
    _label_embedder, embed_texts = _text_tools()
    if embed_texts is None:
        st.markdown('<p class="aa-empty">Search needs the local AI model, which could not be loaded.</p>', unsafe_allow_html=True)
        return
    hits = ImageIndex(items).search(query, embed_texts)
    if not hits:
        st.markdown(f'<p class="aa-empty">No photos match \u201c{escape(query.strip())}\u201d.</p>', unsafe_allow_html=True)
        return
    st.markdown(
        f'<h3 class="aa-section-title">{len(hits)} match{"es" if len(hits) != 1 else ""} '
        f"for \u201c{escape(query.strip())}\u201d</h3><p class=\"aa-section-count\">Best match first</p>",
        unsafe_allow_html=True,
    )
    st.markdown(photo_grid_html([hit.image for hit in hits], show_album=True), unsafe_allow_html=True)


def _render_export_bar(items: list[ProcessedImage], sort_mode: str) -> None:
    with st.container(key="export_bar"):
        cols = st.columns([3.4, 1.5, 1.5], vertical_alignment="center")
        count = len(items)
        layout = "Copies in album folders" if sort_mode == MODE_RENAME_AND_SORT else "Renamed copies"
        cols[0].markdown(
            f'<p class="aa-export-count">{count} photo{"s" if count != 1 else ""} ready</p>'
            f'<p class="aa-export-hint">{layout}. Your originals stay put.</p>',
            unsafe_allow_html=True,
        )
        with cols[1].popover("Save to folder", use_container_width=True):
            st.caption("Writes copies into a folder on this computer. Existing files are never overwritten.")
            destination = st.text_input(
                "Folder",
                placeholder=str(Path.home() / "Pictures" / "Auto Album"),
                key="export_destination",
            )
            if st.button("Save copies", type="primary", disabled=not destination, use_container_width=True):
                try:
                    written = export_to_local_folder(items, destination, sort_mode)
                except Exception as exc:
                    st.error(f"Couldn't save: {exc}")
                else:
                    st.toast(f"Saved {len(written)} copies to {Path(destination).expanduser()}")
        cols[2].download_button(
            "Download ZIP",
            data=create_zip_bytes(items, sort_mode),
            file_name="auto_album.zip",
            mime="application/zip",
            type="primary",
            use_container_width=True,
        )


def _ensure_state() -> None:
    st.session_state.setdefault("analysis_results", [])
    st.session_state.setdefault("manual_edits", {})
    st.session_state.setdefault("analysis_running", False)
    st.session_state.setdefault("stop_requested", False)
    st.session_state.setdefault("pending_uploads", None)
    st.session_state.setdefault("pending_append", False)
    st.session_state.setdefault("analyzed_file_keys", set())
    st.session_state.setdefault("upload_widget_version", 0)
    st.session_state.setdefault("show_upload_box", True)
    if "folder_memory" not in st.session_state:
        st.session_state.folder_memory = FolderMemory.load()


def _reset_analysis_state() -> None:
    st.session_state.analysis_results = []
    st.session_state.manual_edits = {}
    st.session_state.analysis_running = False
    st.session_state.stop_requested = False
    st.session_state.pending_uploads = None
    st.session_state.pending_append = False
    st.session_state.analyzed_file_keys = set()
    st.session_state.upload_widget_version += 1
    st.session_state.show_upload_box = True
    st.session_state.pop("last_analysis_stats", None)


def _sync_analyzed_file_keys() -> None:
    keys = set(st.session_state.analyzed_file_keys)
    for item in st.session_state.analysis_results:
        key = item.metadata.get("file_key") or _file_key_from_values(item.original_name, item.original_bytes)
        item.metadata["file_key"] = key
        keys.add(key)
    st.session_state.analyzed_file_keys = keys


def _apply_uploader_thumbnail_style(uploaded_files: Iterable[object]) -> None:
    rules: list[str] = []
    for uploaded_file in uploaded_files:
        name = str(getattr(uploaded_file, "name", "image"))
        data = uploaded_file.getvalue()
        thumbnail = create_thumbnail_bytes(data, max_size=(64, 64))
        if not thumbnail:
            continue

        encoded = base64.b64encode(thumbnail).decode("ascii")
        selector = f'[data-testid="stFileChip"][aria-label^="{_css_attr_value(name)},"] > div:first-child'
        rules.append(
            f"""
            {selector} {{
                background-image: url("data:image/jpeg;base64,{encoded}") !important;
                background-position: center !important;
                background-size: cover !important;
                color: transparent !important;
            }}
            {selector} svg {{
                opacity: 0 !important;
            }}
            """
        )

    if not rules:
        return

    st.markdown(f"<style>{''.join(rules)}</style>", unsafe_allow_html=True)


def _css_attr_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\A ")


def _uploaded_payload(uploaded_files: Iterable[object]) -> list[dict[str, object]]:
    payload: list[dict[str, object]] = []
    for uploaded_file in uploaded_files:
        data = uploaded_file.getvalue()
        name = str(getattr(uploaded_file, "name", "image"))
        payload.append(
            {
                "name": name,
                "size": int(getattr(uploaded_file, "size", len(data))),
                "data": data,
                "key": _file_key_from_values(name, data),
            }
        )
    return payload


def _new_upload_payloads(uploaded_files: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    analyzed_keys = set(st.session_state.analyzed_file_keys)
    staged_keys: set[str] = set()
    new_payloads: list[dict[str, object]] = []
    for uploaded_file in uploaded_files:
        key = str(uploaded_file.get("key") or "")
        if not key or key in analyzed_keys or key in staged_keys:
            continue
        staged_keys.add(key)
        new_payloads.append(uploaded_file)
    return new_payloads


def _file_key_from_values(name: str, data: bytes) -> str:
    digest = hashlib.sha1()
    digest.update(name.encode("utf-8", errors="replace"))
    digest.update(b"\0")
    digest.update(str(len(data)).encode("ascii"))
    digest.update(b"\0")
    digest.update(data)
    return digest.hexdigest()


def _run_analysis(uploaded_files: Iterable[dict[str, object]], append: bool = False) -> None:
    files = list(uploaded_files)
    existing_results = list(st.session_state.analysis_results) if append else []
    if not append:
        st.session_state.analysis_results = []
        st.session_state.manual_edits = {}
        st.session_state.analyzed_file_keys = set()

    progress = st.progress(0, text="Getting the AI models ready…")
    status_box = st.empty()

    fast = bool(st.session_state.get("fast_mode", False))
    try:
        caption_model = load_caption_model(fast)
        embedding_model = load_embedding_model()
    except Exception as exc:
        progress.empty()
        st.error(
            "The local AI models could not be loaded. Install the dependencies from requirements.txt "
            f"and make sure Hugging Face model downloads are allowed. Details: {exc}"
        )
        st.session_state.analysis_running = False
        st.session_state.pending_uploads = None
        st.session_state.pending_append = False
        return

    device = default_device()
    analyzer = ImageAnalyzer(caption_model, embedding_model, cache=analysis_cache(fast))
    new_results: list[ProcessedImage] = []
    total = len(files)
    keys: list[str] = []
    uploads: list[Upload] = []
    for index, uploaded_file in enumerate(files):
        filename = str(uploaded_file.get("name") or f"image_{index + 1}")
        data = bytes(uploaded_file.get("data") or b"")
        keys.append(str(uploaded_file.get("key") or _file_key_from_values(filename, data)))
        uploads.append(Upload(filename, data, len(existing_results) + index))

    started = time.perf_counter()
    for chunk in analyzer.iter_analyze(uploads):
        if st.session_state.stop_requested:
            break
        for analyzed in chunk:
            analyzed.metadata["file_key"] = keys[len(new_results)]
            new_results.append(analyzed)
        analyzed_keys = set(st.session_state.analyzed_file_keys)
        analyzed_keys.update(keys[: len(new_results)])
        st.session_state.analyzed_file_keys = analyzed_keys
        st.session_state.analysis_results = existing_results + new_results
        done = len(new_results)
        rate = (time.perf_counter() - started) / done
        remaining = rate * (total - done)
        eta = f"about {remaining:.0f} seconds left" if remaining >= 1 else "almost done"
        progress.progress(done / total, text=f"Sorting photos… {done} of {total}, {eta}")

    st.session_state.last_analysis_stats = {
        "images": len(new_results),
        "seconds": time.perf_counter() - started,
        "captions_reused": analyzer.stats["captions_reused"],
        "cache_hits": analyzer.stats["cache_hits"],
    }
    status_box.empty()
    progress.empty()
    st.session_state.analysis_results = existing_results + new_results
    st.session_state.analysis_running = False
    st.session_state.pending_uploads = None
    st.session_state.pending_append = False
    st.session_state.stop_requested = False
    st.session_state.show_upload_box = False


def _render_manual_editor(
    current_plan: list[ProcessedImage],
    baseline_plan: list[ProcessedImage],
    sort_mode: str,
) -> list[dict[str, object]]:
    baseline_by_id = {item.id: item for item in baseline_plan}
    rows: list[dict[str, object]] = []
    for item in current_plan:
        baseline = baseline_by_id[item.id]
        existing_edit = st.session_state.manual_edits.get(item.id, {})
        rows.append(
            {
                "id": item.id,
                "Original": item.original_name,
                "Filename": item.final_name,
                "Folder": item.category if sort_mode == MODE_RENAME_AND_SORT else "",
                "Unsorted": item.category == UNSORTED_FOLDER,
                "Use Original": bool(existing_edit.get("use_original", False)),
                "AI Description": item.clean_caption or item.status_detail or "Unsorted",
                "Status": _status_label(item, baseline),
            }
        )

    height = min(520, max(180, 76 + (len(rows) * 35)))
    column_config = {
        "id": None,
        "Original": st.column_config.TextColumn("Original", disabled=True),
        "Filename": st.column_config.TextColumn("New filename"),
        "Folder": st.column_config.TextColumn("Album", disabled=sort_mode == MODE_RENAME_ONLY),
        "Unsorted": st.column_config.CheckboxColumn("Unsorted"),
        "Use Original": st.column_config.CheckboxColumn("Restore original filename"),
        "AI Description": st.column_config.TextColumn("AI description", disabled=True),
        "Status": st.column_config.TextColumn("Status", disabled=True),
    }
    return st.data_editor(
        rows,
        hide_index=True,
        use_container_width=True,
        num_rows="fixed",
        height=height,
        column_config=column_config,
        key="manual_corrections_editor",
    )


def _rows_to_manual_edits(
    rows: list[dict[str, object]],
    baseline_plan: list[ProcessedImage],
    sort_mode: str,
) -> dict[str, dict[str, object]]:
    if hasattr(rows, "to_dict"):
        rows = rows.to_dict("records")
    baseline_by_id = {item.id: item for item in baseline_plan}
    edits: dict[str, dict[str, object]] = {}
    for row in rows:
        image_id = str(row["id"])
        baseline = baseline_by_id[image_id]
        edit: dict[str, object] = {}

        filename = str(row.get("Filename") or "").strip()
        folder = str(row.get("Folder") or "").strip()
        unsorted = bool(row.get("Unsorted", False))
        use_original = bool(row.get("Use Original", False))

        if use_original:
            edit["use_original"] = True
        elif filename and filename != baseline.final_name:
            edit["filename"] = filename

        if sort_mode == MODE_RENAME_AND_SORT and folder and folder != baseline.category:
            edit["folder"] = folder

        baseline_unsorted = baseline.category == UNSORTED_FOLDER
        if unsorted:
            edit["unsorted"] = True
        elif baseline_unsorted and (folder and folder != UNSORTED_FOLDER):
            edit["unsorted"] = False

        if edit:
            edits[image_id] = edit
    return edits


def _render_folder_learning(manual_edits: dict[str, dict[str, object]]) -> None:
    memory: FolderMemory = st.session_state.folder_memory
    by_id = {item.id: item for item in st.session_state.analysis_results}
    lessons = [
        (by_id[image_id], str(edit["folder"]))
        for image_id, edit in manual_edits.items()
        if edit.get("folder")
        and not edit.get("unsorted")
        and image_id in by_id
        and by_id[image_id].embedding is not None
    ]

    cols = st.columns([3, 2])
    if lessons:
        label = f"Remember these album choices ({len(lessons)} photo{'s' if len(lessons) != 1 else ''})"
        if cols[0].button(label, use_container_width=True):
            for item, folder in lessons:
                key = item.metadata.get("file_key") or item.id
                memory.add(str(key), sanitize_category(folder), item.embedding)
            memory.save()
            st.toast(f"Remembered {len(lessons)} choice{'s' if len(lessons) != 1 else ''}. Similar photos will go to those albums next time.")
            st.rerun()
    else:
        cols[0].caption("Change a photo's album above, and Auto Album can learn from it for next time.")

    if len(memory):
        cols[1].caption(f"Remembering {len(memory.folders)} album{'s' if len(memory.folders) != 1 else ''} from {len(memory)} choice{'s' if len(memory) != 1 else ''}.")
        if cols[1].button("Forget album choices", use_container_width=True):
            memory.clear()
            st.rerun()


def _status_label(item: ProcessedImage, baseline: ProcessedImage) -> str:
    if item.status == STATUS_ERROR:
        return "Error"
    if item.category == UNSORTED_FOLDER:
        return "Unsorted"
    if baseline.status != STATUS_RECOGNIZED and item.status == STATUS_RECOGNIZED:
        return "Manually corrected"
    if item.group_size > 1:
        return f"{item.group_size} similar images"
    return "Sorted"


if __name__ == "__main__":
    main()
