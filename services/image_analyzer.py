from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any

import numpy as np

from services.categorizer import derive_dynamic_categories, sanitize_category
from services.naming import clean_caption, filename_stem_from_caption, is_uncertain_caption
from services.records import ManualEdit, ProcessedImage
from services.similarity import group_by_similarity
from utils.constants import (
    MODE_RENAME_AND_SORT,
    MODE_RENAME_ONLY,
    STATUS_ERROR,
    STATUS_RECOGNIZED,
    STATUS_UNSORTED,
    SUPPORTED_EXTENSIONS,
    UNSORTED_FOLDER,
)
from utils.filenames import (
    ensure_extension,
    make_unique_names,
    safe_original_filename,
    sanitize_extension,
    sanitize_stem,
    split_name,
)
from utils.images import create_thumbnail_bytes, open_image_from_bytes, prepare_inference_image


class ImageAnalyzer:
    def __init__(self, caption_model: Any, embedding_model: Any) -> None:
        self.caption_model = caption_model
        self.embedding_model = embedding_model

    def analyze_upload(self, filename: str, data: bytes, index: int = 0) -> ProcessedImage:
        original_name = safe_original_filename(filename)
        original_stem, original_extension = split_name(original_name)
        extension = sanitize_extension(original_extension)
        image_id = make_image_id(index, original_name, data)
        thumbnail = create_thumbnail_bytes(data)

        base_record = ProcessedImage(
            id=image_id,
            original_name=original_name,
            original_bytes=bytes(data),
            extension=extension,
            category=UNSORTED_FOLDER,
            proposed_name=original_name,
            final_name=original_name,
            status=STATUS_UNSORTED,
            thumbnail_bytes=thumbnail,
        )

        if extension.lower() not in SUPPORTED_EXTENSIONS:
            return replace(
                base_record,
                status=STATUS_ERROR,
                status_detail="Unsupported image extension; original bytes were preserved.",
            )

        try:
            image = open_image_from_bytes(data)
        except ValueError as exc:
            return replace(
                base_record,
                status=STATUS_ERROR,
                status_detail=str(exc),
            )

        inference_image = prepare_inference_image(image)

        try:
            caption = _call_caption_model(self.caption_model, inference_image)
        except Exception as exc:  # pragma: no cover - real model failures are environment-specific.
            return replace(
                base_record,
                status=STATUS_ERROR,
                status_detail=f"Caption model failed: {exc}",
            )

        cleaned = clean_caption(caption)
        if is_uncertain_caption(cleaned):
            return replace(
                base_record,
                caption=caption,
                clean_caption=cleaned,
                status=STATUS_UNSORTED,
                status_detail="Caption was too generic to rename confidently.",
            )

        embedding: np.ndarray | None = None
        embedding_detail = ""
        try:
            embedding = _call_embedding_model(self.embedding_model, inference_image)
        except Exception as exc:  # pragma: no cover - real model failures are environment-specific.
            embedding_detail = f" Embedding unavailable: {exc}"

        stem = filename_stem_from_caption(cleaned) or sanitize_stem(original_stem)
        proposed_name = ensure_extension(stem, extension)
        return replace(
            base_record,
            caption=caption,
            clean_caption=cleaned,
            embedding=embedding,
            category="",
            proposed_name=proposed_name,
            final_name=proposed_name,
            status=STATUS_RECOGNIZED,
            status_detail=f"Recognized from local BLIP caption.{embedding_detail}",
            metadata={"category_source": "batch_dynamic"},
        )


def make_image_id(index: int, filename: str, data: bytes) -> str:
    digest = hashlib.sha1()
    digest.update(str(index).encode("utf-8"))
    digest.update(b"\0")
    digest.update(filename.encode("utf-8", errors="replace"))
    digest.update(b"\0")
    digest.update(data)
    return digest.hexdigest()[:16]


def build_output_plan(
    images: list[ProcessedImage],
    sort_mode: str = MODE_RENAME_AND_SORT,
    specificity: int = 45,
    similarity_threshold: float = 0.88,
    manual_edits: dict[str, ManualEdit | dict[str, Any]] | None = None,
) -> list[ProcessedImage]:
    manual_edits = manual_edits or {}
    recognized = [image for image in images if image.status == STATUS_RECOGNIZED]

    base_stems = {
        image.id: filename_stem_from_caption(image.clean_caption)
        or sanitize_stem(split_name(image.original_name)[0])
        for image in recognized
    }

    similarity_groups = group_by_similarity(
        [(image.id, image.embedding) for image in recognized],
        threshold=similarity_threshold,
    )

    groups: dict[str, list[ProcessedImage]] = defaultdict(list)
    for image in recognized:
        groups[similarity_groups.get(image.id, image.id)].append(image)

    dynamic_categories = derive_dynamic_categories(recognized, similarity_groups)

    canonical_stem: dict[str, str] = {}
    group_position: dict[str, int] = {}
    for group_id, members in groups.items():
        stems = [base_stems[member.id] for member in members]
        counts = Counter(stems)
        canonical_stem[group_id] = counts.most_common(1)[0][0]
        for position, member in enumerate(members, start=1):
            group_position[member.id] = position

    planned: list[ProcessedImage] = []
    for image in images:
        folder = ""
        status = image.status
        group_id = image.id
        group_size = 1

        if image.status == STATUS_RECOGNIZED:
            group_id = similarity_groups.get(image.id, image.id)
            group_size = len(groups[group_id])
            stem = canonical_stem[group_id]
            if group_size > 1:
                stem = f"{stem}_{group_position[image.id]}"
            desired_name = ensure_extension(stem, image.extension)
            folder = "" if sort_mode == MODE_RENAME_ONLY else dynamic_categories.get(image.id, UNSORTED_FOLDER)
            if folder == UNSORTED_FOLDER:
                desired_name = image.original_name
                status = STATUS_UNSORTED
        else:
            desired_name = image.original_name
            folder = "" if sort_mode == MODE_RENAME_ONLY else UNSORTED_FOLDER

        edit = _coerce_manual_edit(manual_edits.get(image.id))
        if edit:
            if sort_mode == MODE_RENAME_AND_SORT and edit.folder:
                folder = sanitize_category(edit.folder)
            if edit.use_original:
                desired_name = image.original_name
            elif edit.filename:
                desired_name = ensure_extension(edit.filename, image.extension)
            if edit.unsorted or folder == UNSORTED_FOLDER:
                folder = "" if sort_mode == MODE_RENAME_ONLY else UNSORTED_FOLDER
                desired_name = image.original_name
                status = STATUS_UNSORTED if image.status == STATUS_RECOGNIZED else image.status
            elif image.status == STATUS_UNSORTED and (edit.folder or edit.filename or edit.use_original):
                status = STATUS_RECOGNIZED

        planned.append(
            replace(
                image,
                category=folder,
                proposed_name=image.proposed_name or desired_name,
                final_name=desired_name,
                status=status,
                group_id=group_id,
                group_size=group_size,
            )
        )

    return _resolve_plan_collisions(planned)


def compute_statistics(items: list[ProcessedImage], sort_mode: str) -> dict[str, int]:
    unsorted = [item for item in items if item.status != STATUS_RECOGNIZED or item.category == UNSORTED_FOLDER]
    folders = {
        item.category
        for item in items
        if sort_mode == MODE_RENAME_AND_SORT and item.category and item.category != UNSORTED_FOLDER
    }
    return {
        "images_analyzed": len(items),
        "images_renamed": sum(1 for item in items if item.final_name != item.original_name),
        "images_sorted": sum(
            1
            for item in items
            if sort_mode == MODE_RENAME_AND_SORT and item.category and item.category != UNSORTED_FOLDER
        ),
        "unsorted": len(unsorted),
        "folders_created": len(folders) + (1 if any(item.category == UNSORTED_FOLDER for item in items) else 0),
        "errors": sum(1 for item in items if item.status == STATUS_ERROR),
    }

def _resolve_plan_collisions(items: list[ProcessedImage]) -> list[ProcessedImage]:
    by_folder: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        by_folder[item.category.casefold()].append(index)

    resolved = list(items)
    for positions in by_folder.values():
        names = [resolved[position].final_name for position in positions]
        unique_names = make_unique_names(names)
        for position, unique_name in zip(positions, unique_names, strict=True):
            resolved[position] = replace(resolved[position], final_name=unique_name)
    return resolved


def _coerce_manual_edit(value: ManualEdit | dict[str, Any] | None) -> ManualEdit | None:
    if value is None:
        return None
    if isinstance(value, ManualEdit):
        return value
    return ManualEdit(
        filename=str(value.get("filename") or "") or None,
        folder=str(value.get("folder") or "") or None,
        unsorted=bool(value.get("unsorted", False)),
        use_original=bool(value.get("use_original", False)),
    )


def _call_caption_model(model: Any, image: Any) -> str:
    if hasattr(model, "caption"):
        return str(model.caption(image))
    if hasattr(model, "generate_caption"):
        return str(model.generate_caption(image))
    raise TypeError("Caption model must expose caption(image) or generate_caption(image).")


def _call_embedding_model(model: Any, image: Any) -> np.ndarray:
    if hasattr(model, "embed_image"):
        return np.asarray(model.embed_image(image), dtype=np.float32)
    if hasattr(model, "embed"):
        return np.asarray(model.embed(image), dtype=np.float32)
    raise TypeError("Embedding model must expose embed_image(image) or embed(image).")
