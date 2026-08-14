from __future__ import annotations

import base64
import hashlib
from collections.abc import Iterable
from pathlib import Path

import streamlit as st

from models.caption_model import BlipCaptionModel, default_device
from models.embedding_model import ClipEmbeddingModel
from services.exporter import create_zip_bytes, export_to_local_folder
from services.image_analyzer import ImageAnalyzer, build_output_plan, compute_statistics
from services.preview import group_items_by_folder
from services.records import ProcessedImage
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


FIXED_SORTING_SPECIFICITY = DEFAULT_SORTING_SPECIFICITY
FIXED_SIMILARITY_THRESHOLD = similarity_threshold_from_ui(DEFAULT_SIMILARITY)


@st.cache_resource(show_spinner=False)
def load_models() -> tuple[BlipCaptionModel, ClipEmbeddingModel, str]:
    device = default_device()
    return BlipCaptionModel(device=device), ClipEmbeddingModel(device=device), device


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    _apply_light_style()
    _ensure_state()
    _sync_analyzed_file_keys()

    st.title(APP_TITLE)
    st.caption("Upload images, preview the new names, then export copies.")
    st.markdown(
        '<div class="privacy-note">Your images are analyzed locally. Original files are never modified.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        has_results = bool(st.session_state.analysis_results)
        if has_results and not st.session_state.analysis_running:
            action_cols = st.columns(2)
            if action_cols[0].button("Add More Images", type="secondary", use_container_width=True):
                st.session_state.show_upload_box = True
            if action_cols[1].button("Start New Analysis", type="secondary", use_container_width=True):
                _reset_analysis_state()
                st.rerun()
        elif not has_results:
            st.session_state.show_upload_box = True

        uploaded_files = []
        if st.session_state.show_upload_box:
            uploaded_files = st.file_uploader(
                "Add more images" if has_results else "Add images",
                type=SUPPORTED_UPLOAD_TYPES,
                accept_multiple_files=True,
                help="JPG, JPEG, PNG, WEBP, BMP, TIF, and TIFF files are supported.",
                key=f"image_upload_{st.session_state.upload_widget_version}",
            )

            if uploaded_files:
                total_size = sum(getattr(file, "size", 0) for file in uploaded_files)
                st.caption(f"{len(uploaded_files)} images selected · {format_bytes(total_size)}")
                _apply_uploader_thumbnail_style(uploaded_files)

        if st.session_state.analysis_running:
            if st.button("Stop Analyze", type="secondary", use_container_width=True):
                st.session_state.stop_requested = True
                st.warning("Stopping analysis after the current image finishes.")
        else:
            upload_payload = _uploaded_payload(uploaded_files) if uploaded_files else []
            new_upload_payload = _new_upload_payloads(upload_payload)

            if has_results:
                if st.session_state.show_upload_box and uploaded_files and not new_upload_payload:
                    st.info("Those selected images are already in this analysis. Add different images or start a new analysis.")
                new_count = len(new_upload_payload)
                analyze_new_label = f"Analyze {new_count} New Image{'s' if new_count != 1 else ''}"
                if st.session_state.show_upload_box and st.button(
                    analyze_new_label,
                    disabled=new_count == 0,
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state.pending_uploads = new_upload_payload
                    st.session_state.pending_append = True
                    st.session_state.analysis_running = True
                    st.session_state.stop_requested = False
                    st.rerun()
            elif st.button("Analyze Images", disabled=not upload_payload, type="primary", use_container_width=True):
                st.session_state.pending_uploads = upload_payload
                st.session_state.pending_append = False
                st.session_state.analysis_running = True
                st.session_state.stop_requested = False
                st.rerun()

    if st.session_state.analysis_running:
        if st.session_state.stop_requested:
            st.session_state.analysis_running = False
            st.session_state.pending_uploads = None
            st.session_state.pending_append = False
            st.info("Analysis stopped.")
        elif st.session_state.pending_uploads:
            _run_analysis(
                st.session_state.pending_uploads,
                append=bool(st.session_state.pending_append),
            )
            st.rerun()
        else:
            st.session_state.analysis_running = False

    if not st.session_state.analysis_results:
        return

    st.divider()
    st.subheader("Ready to Preview")

    sort_label = st.radio(
        "Output",
        ["Rename + folders", "Rename only"],
        horizontal=True,
        index=0,
        key="output_mode",
    )
    sort_mode = MODE_RENAME_AND_SORT if sort_label == "Rename + folders" else MODE_RENAME_ONLY

    baseline_plan = build_output_plan(
        st.session_state.analysis_results,
        sort_mode=sort_mode,
        specificity=FIXED_SORTING_SPECIFICITY,
        similarity_threshold=FIXED_SIMILARITY_THRESHOLD,
        manual_edits={},
    )
    current_plan = build_output_plan(
        st.session_state.analysis_results,
        sort_mode=sort_mode,
        specificity=FIXED_SORTING_SPECIFICITY,
        similarity_threshold=FIXED_SIMILARITY_THRESHOLD,
        manual_edits=st.session_state.manual_edits,
    )

    stats = compute_statistics(current_plan, sort_mode)
    metric_cols = st.columns(4)
    metric_cols[0].metric("Images analyzed", stats["images_analyzed"])
    metric_cols[1].metric("Images renamed", stats["images_renamed"])
    metric_cols[2].metric("Images sorted", stats["images_sorted"])
    metric_cols[3].metric("Unsorted", stats["unsorted"])

    if stats["errors"]:
        with st.expander(f"{stats['errors']} image(s) could not be analyzed"):
            for item in current_plan:
                if item.status == STATUS_ERROR:
                    st.write(f"{item.original_name}: {item.status_detail}")

    with st.expander("Edit names or folders"):
        edited_rows = _render_manual_editor(current_plan, baseline_plan, sort_mode)
        st.session_state.manual_edits = _rows_to_manual_edits(edited_rows, baseline_plan, sort_mode)

    final_plan = build_output_plan(
        st.session_state.analysis_results,
        sort_mode=sort_mode,
        specificity=FIXED_SORTING_SPECIFICITY,
        similarity_threshold=FIXED_SIMILARITY_THRESHOLD,
        manual_edits=st.session_state.manual_edits,
    )

    st.divider()
    st.header("Preview")
    _render_preview(final_plan, sort_mode)
    _render_export(final_plan, sort_mode)

def _apply_light_style() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: light;
            --app-bg: #f5f5f7;
            --surface: #ffffff;
            --surface-soft: #fbfbfd;
            --text-main: #1d1d1f;
            --text-muted: #6e6e73;
            --border-soft: #d8dce3;
            --border-hairline: rgba(60, 60, 67, 0.18);
            --accent: #007aff;
            --accent-hover: #0069d9;
            --shadow-soft: 0 12px 30px rgba(15, 23, 42, 0.08);
            --shadow-hairline: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
                "Segoe UI", sans-serif;
        }
        .stApp {
            background:
                linear-gradient(180deg, #ffffff 0%, var(--app-bg) 280px, var(--app-bg) 100%);
            color: var(--text-main);
        }
        [data-testid="stHeader"] {
            background: rgba(245, 245, 247, 0.84);
            backdrop-filter: blur(18px);
        }
        .block-container {
            max-width: 1180px;
            padding-top: 2.25rem;
            padding-bottom: 4rem;
        }
        p, li, span, label {
            color: var(--text-main);
        }
        h1, h2, h3 {
            letter-spacing: 0;
            color: var(--text-main);
        }
        h1 {
            margin-bottom: 0.1rem;
            font-size: clamp(2.15rem, 5vw, 3.35rem);
            line-height: 1.04;
            font-weight: 720;
        }
        h2, h3 {
            font-weight: 650;
        }
        div[data-testid="stCaptionContainer"] p {
            color: var(--text-muted);
            font-size: 0.98rem;
            line-height: 1.45;
        }
        [data-testid="stFileUploader"] {
            padding: 0.15rem 0 0.5rem;
        }
        [data-testid="stFileUploaderDropzone"] {
            background: var(--surface-soft) !important;
            border: 1px dashed #c9d0dc !important;
            border-radius: 8px !important;
            min-height: 5.75rem !important;
            transition: border-color 120ms ease, background 120ms ease, box-shadow 120ms ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--accent) !important;
            background: #ffffff !important;
            box-shadow: 0 0 0 4px rgba(0, 122, 255, 0.08);
        }
        [data-testid="stFileChip"] {
            background: var(--surface) !important;
            border: 1px solid var(--border-hairline);
            border-radius: 8px !important;
            box-shadow: var(--shadow-hairline);
        }
        [data-testid="stFileChip"] > div:first-child {
            border: 1px solid var(--border-soft);
            border-radius: 6px !important;
            background-color: var(--surface-soft) !important;
        }
        [data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid var(--border-hairline);
            border-radius: 8px;
            padding: 0.85rem 1rem;
            box-shadow: var(--shadow-hairline);
        }
        [data-testid="stMetricLabel"] p {
            color: var(--text-muted);
            font-size: 0.83rem;
        }
        [data-testid="stMetricValue"] {
            color: var(--text-main);
            font-weight: 650;
        }
        .privacy-note {
            display: inline-block;
            margin: 0.55rem 0 1.15rem;
            padding: 0.42rem 0.65rem;
            background: rgba(0, 122, 255, 0.08);
            border: 1px solid rgba(0, 122, 255, 0.16);
            border-radius: 8px;
            color: #1f5f9f;
            font-size: 0.9rem;
            line-height: 1.25;
        }
        [data-testid="stImage"] img {
            border: 1px solid var(--border-hairline);
            border-radius: 6px;
            background: var(--surface-soft);
            object-fit: cover;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(255, 255, 255, 0.86);
            border: 1px solid var(--border-hairline);
            border-radius: 8px;
            box-shadow: var(--shadow-hairline);
        }
        [data-testid="stExpander"] {
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid var(--border-hairline);
            border-radius: 8px;
            box-shadow: var(--shadow-hairline);
            overflow: hidden;
        }
        [data-testid="stExpander"] details {
            border: 0;
        }
        [data-testid="stButton"] > button,
        [data-testid="stDownloadButton"] > button {
            border-radius: 8px;
            border: 1px solid var(--border-hairline);
            background: #ffffff;
            color: var(--text-main);
            font-weight: 600;
            min-height: 2.65rem;
            box-shadow: var(--shadow-hairline);
            transition: transform 120ms ease, background 120ms ease, border-color 120ms ease;
        }
        [data-testid="stButton"] > button:hover,
        [data-testid="stDownloadButton"] > button:hover {
            border-color: rgba(0, 122, 255, 0.38);
            background: #fbfdff;
            transform: translateY(-1px);
        }
        [data-testid="stButton"] > button[kind="primary"],
        [data-testid="stDownloadButton"] > button[kind="primary"] {
            border-color: var(--accent);
            background: var(--accent);
            color: #ffffff;
        }
        [data-testid="stButton"] > button[kind="primary"]:hover,
        [data-testid="stDownloadButton"] > button[kind="primary"]:hover {
            background: var(--accent-hover);
            border-color: var(--accent-hover);
        }
        [data-testid="stRadio"] {
            background: rgba(118, 118, 128, 0.10);
            border: 1px solid var(--border-hairline);
            border-radius: 8px;
            padding: 0.35rem 0.45rem;
            width: fit-content;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--border-hairline);
            border-radius: 8px;
            overflow: hidden;
            box-shadow: var(--shadow-hairline);
        }
        input, textarea {
            border-radius: 8px !important;
            border-color: var(--border-hairline) !important;
        }
        hr {
            border-color: rgba(60, 60, 67, 0.12);
            margin: 1.65rem 0;
        }
        .element-container:has([data-testid="stImage"]) + .element-container div[data-testid="stMarkdownContainer"] p {
            margin-bottom: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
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

    progress = st.progress(0, text="Loading local AI models...")
    status_box = st.empty()

    try:
        caption_model, embedding_model, device = load_models()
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

    analyzer = ImageAnalyzer(caption_model, embedding_model)
    new_results: list[ProcessedImage] = []
    total = len(files)

    for index, uploaded_file in enumerate(files, start=1):
        if st.session_state.stop_requested:
            break
        filename = str(uploaded_file.get("name") or f"image_{index}")
        status_box.write(f"Currently analyzing: {filename}")
        data = bytes(uploaded_file.get("data") or b"")
        file_key = str(uploaded_file.get("key") or _file_key_from_values(filename, data))
        analyzed = analyzer.analyze_upload(filename, data, len(existing_results) + index - 1)
        analyzed.metadata["file_key"] = file_key
        new_results.append(analyzed)
        analyzed_keys = set(st.session_state.analyzed_file_keys)
        analyzed_keys.add(file_key)
        st.session_state.analyzed_file_keys = analyzed_keys
        st.session_state.analysis_results = existing_results + new_results
        progress.progress(index / total, text=f"Analyzing images... {index} / {total} on {device}")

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
        "Folder": st.column_config.TextColumn("Folder", disabled=sort_mode == MODE_RENAME_ONLY),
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


def _render_preview(items: list[ProcessedImage], sort_mode: str) -> None:
    grouped = group_items_by_folder(items, sort_mode)
    if sort_mode == MODE_RENAME_ONLY:
        with st.expander(f"Output · {len(items)} image(s)", expanded=True):
            _render_thumbnail_grid(items, "all_images")
        return

    for index, (folder, folder_items) in enumerate(grouped.items()):
        label = folder or "Output"
        with st.expander(f"{label} · {len(folder_items)} image(s)", expanded=index == 0):
            _render_thumbnail_grid(folder_items, f"folder_{folder or 'root'}", page_size=12)


def _render_thumbnail_grid(items: list[ProcessedImage], page_key: str, page_size: int = 24) -> None:
    if not items:
        st.write("No images to preview.")
        return

    page_count = max(1, (len(items) + page_size - 1) // page_size)
    page = 1
    if page_count > 1:
        page = st.number_input(
            "Page",
            min_value=1,
            max_value=page_count,
            value=1,
            key=f"page_{page_key}",
        )

    start = (page - 1) * page_size
    visible = items[start : start + page_size]
    columns = st.columns(4)
    for index, item in enumerate(visible):
        with columns[index % 4]:
            _render_preview_card(item)


def _render_preview_card(item: ProcessedImage) -> None:
    folder = "Unsorted"
    if item.category != UNSORTED_FOLDER and item.status == STATUS_RECOGNIZED and item.category:
        folder = item.category

    with st.container(border=True):
        if item.thumbnail_bytes:
            st.image(item.thumbnail_bytes, use_container_width=True)
        else:
            st.write("Preview unavailable")
        st.caption("Previous name")
        st.write(_shorten_middle(item.original_name))
        st.caption("New name")
        st.write(_shorten_middle(item.final_name))
        st.caption(f"Folder · {folder}")


def _shorten_middle(value: str, limit: int = 42) -> str:
    if len(value) <= limit:
        return value
    keep = max(8, (limit - 3) // 2)
    return f"{value[:keep]}...{value[-keep:]}"


def _render_export(items: list[ProcessedImage], sort_mode: str) -> None:
    st.divider()
    st.subheader("Export Images")
    zip_bytes = create_zip_bytes(items, sort_mode)
    st.download_button(
        "Export Images (ZIP)",
        data=zip_bytes,
        file_name="image_sorter_output.zip",
        mime="application/zip",
        type="primary",
    )

    with st.expander("Export to Local Folder"):
        st.write(
            "Direct folder export is intended for locally hosted Image Sorter. "
            "Hosted Streamlit deployments may not be able to write to your computer."
        )
        destination = st.text_input("Destination folder", placeholder=str(Path.home() / "Pictures" / "Sorted Photos"))
        if st.button("Export Images to Local Folder", disabled=not destination):
            try:
                written = export_to_local_folder(items, destination, sort_mode)
            except Exception as exc:
                st.error(f"Export failed: {exc}")
            else:
                st.success(f"Exported {len(written)} image copy/copies to {Path(destination).expanduser()}.")


if __name__ == "__main__":
    main()
