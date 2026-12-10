from __future__ import annotations

import hashlib
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from services.categorizer import derive_dynamic_categories, sanitize_category
from services.clustering import cluster_ids
from services.feedback import FolderMemory
from services.naming import clean_caption, filename_stem_from_caption, is_uncertain_caption
from services.records import ManualEdit, ProcessedImage
from services.semantic_categorizer import (
    DEFAULT_CAPTION_WEIGHT,
    DEFAULT_FOLDER_THRESHOLD,
    derive_semantic_categories,
)
from services.similarity import group_by_similarity
from utils.constants import (
    FOLDER_STRATEGY_KEYWORD,
    FOLDER_STRATEGY_SEMANTIC,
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
from utils.images import decode_for_inference, square_thumbnail_bytes


# Images at least this similar (CLIP cosine) are treated as near-duplicates
# (burst shots, re-saves, small edits): only one of them is captioned and the
# others reuse its caption. BLIP is the slow model, so this skips most of the work
# for burst-heavy uploads.
DUPLICATE_CAPTION_THRESHOLD = 0.97
DEFAULT_BATCH_SIZE = 8


@dataclass(slots=True)
class Upload:
    filename: str
    data: bytes
    index: int = 0


@dataclass(slots=True)
class _Prepared:
    record: ProcessedImage
    image: Any | None = None
    digest: str = ""


class AnalysisCache:
    """Remember model results by file content, so re-analyzing a photo is free."""

    def __init__(self, max_entries: int = 5000) -> None:
        self.max_entries = max_entries
        self._entries: OrderedDict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = OrderedDict()

    def get(self, digest: str) -> tuple[str, np.ndarray | None, np.ndarray | None] | None:
        entry = self._entries.get(digest)
        if entry is not None:
            self._entries.move_to_end(digest)
        return entry

    def put(self, digest: str, caption: str, embedding: np.ndarray | None, caption_embedding: np.ndarray | None) -> None:
        self._entries[digest] = (caption, embedding, caption_embedding)
        self._entries.move_to_end(digest)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)


class ImageAnalyzer:
    def __init__(
        self,
        caption_model: Any,
        embedding_model: Any,
        cache: AnalysisCache | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        reuse_duplicate_captions: bool = True,
        decode_workers: int = 4,
    ) -> None:
        self.caption_model = caption_model
        self.embedding_model = embedding_model
        self.cache = cache
        self.batch_size = max(1, batch_size)
        self.reuse_duplicate_captions = reuse_duplicate_captions
        self.decode_workers = max(1, decode_workers)
        self.stats: Counter[str] = Counter()

    def analyze_upload(self, filename: str, data: bytes, index: int = 0) -> ProcessedImage:
        return self.analyze_many([Upload(filename, data, index)])[0]

    def analyze_many(self, uploads: Iterable[Upload]) -> list[ProcessedImage]:
        results: list[ProcessedImage] = []
        for chunk in self.iter_analyze(uploads):
            results.extend(chunk)
        return results

    def iter_analyze(self, uploads: Iterable[Upload], chunk_size: int | None = None) -> Iterator[list[ProcessedImage]]:
        """Analyze uploads in chunks, yielding each chunk's records as soon as it is done.

        Per chunk: decode photos in parallel threads (straight to a small size),
        embed them with CLIP in one batch, caption only one image per
        near-duplicate group with BLIP in batches, then embed the captions.
        """
        uploads = list(uploads)
        chunk_size = chunk_size or max(self.batch_size * 2, 16)
        with ThreadPoolExecutor(max_workers=self.decode_workers) as pool:
            for start in range(0, len(uploads), chunk_size):
                chunk = uploads[start : start + chunk_size]
                prepared = list(pool.map(_prepare_upload, chunk))
                yield self._analyze_prepared(prepared)

    def _analyze_prepared(self, prepared: list[_Prepared]) -> list[ProcessedImage]:
        pending: list[tuple[int, _Prepared]] = []
        finished: dict[int, ProcessedImage] = {}
        for position, item in enumerate(prepared):
            if item.image is None:
                finished[position] = item.record
                continue
            cached = self.cache.get(item.digest) if self.cache else None
            if cached is not None:
                self.stats["cache_hits"] += 1
                finished[position] = _finish_record(item.record, *cached)
            else:
                pending.append((position, item))

        if pending:
            images = [item.image for _position, item in pending]
            embeddings = self._embed_images(images)
            representatives = self._caption_representatives(embeddings, len(pending))
            unique_positions = sorted(set(representatives))
            captions_by_position: dict[int, str | Exception] = dict(
                zip(unique_positions, self._caption_images([images[i] for i in unique_positions]), strict=True)
            )
            self.stats["captioned"] += len(unique_positions)
            self.stats["captions_reused"] += len(pending) - len(unique_positions)

            captions = [captions_by_position[representatives[i]] for i in range(len(pending))]
            caption_embeddings = self._embed_captions(captions)
            for (position, item), embedding, caption, caption_embedding in zip(
                pending, embeddings, captions, caption_embeddings, strict=True
            ):
                if isinstance(caption, Exception):
                    record = replace(item.record, status=STATUS_ERROR, status_detail=f"Caption model failed: {caption}")
                else:
                    record = _finish_record(item.record, caption, embedding, caption_embedding)
                    if self.cache is not None:
                        self.cache.put(item.digest, caption, embedding, caption_embedding)
                finished[position] = record

        return [finished[position] for position in range(len(prepared))]

    def _embed_images(self, images: list[Any]) -> list[np.ndarray | None]:
        if hasattr(self.embedding_model, "embed_images"):
            try:
                matrix = np.asarray(self.embedding_model.embed_images(images), dtype=np.float32)
                return [row for row in matrix]
            except Exception:  # pragma: no cover - fall back to one at a time below.
                pass
        results: list[np.ndarray | None] = []
        for image in images:
            try:
                results.append(_call_embedding_model(self.embedding_model, image))
            except Exception:  # pragma: no cover - real model failures are environment-specific.
                results.append(None)
        return results

    def _caption_representatives(self, embeddings: list[np.ndarray | None], count: int) -> list[int]:
        """Map each position to the position whose caption it uses."""
        representatives = list(range(count))
        if not self.reuse_duplicate_captions:
            return representatives
        keyed = [(str(position), embedding) for position, embedding in enumerate(embeddings) if embedding is not None]
        for members in cluster_ids(keyed, DUPLICATE_CAPTION_THRESHOLD).values():
            first = min(int(member) for member in members)
            for member in members:
                representatives[int(member)] = first
        return representatives

    def _caption_images(self, images: list[Any]) -> list[str | Exception]:
        results: list[str | Exception] = []
        for start in range(0, len(images), self.batch_size):
            batch = images[start : start + self.batch_size]
            if hasattr(self.caption_model, "caption_batch"):
                try:
                    results.extend(str(caption) for caption in self.caption_model.caption_batch(batch))
                    continue
                except Exception:  # pragma: no cover - fall back to one at a time below.
                    pass
            for image in batch:
                try:
                    results.append(_call_caption_model(self.caption_model, image))
                except Exception as exc:  # pragma: no cover - real model failures are environment-specific.
                    results.append(exc)
        return results

    def _embed_captions(self, captions: list[str | Exception]) -> list[np.ndarray | None]:
        """CLIP text embeddings of the cleaned captions, used to sharpen folder clustering."""
        texts = {
            position: clean_caption(caption)
            for position, caption in enumerate(captions)
            if isinstance(caption, str) and not is_uncertain_caption(clean_caption(caption))
        }
        results: list[np.ndarray | None] = [None] * len(captions)
        if not texts or not hasattr(self.embedding_model, "embed_texts"):
            return results
        unique_texts = list(dict.fromkeys(texts.values()))
        try:
            try:
                matrix = self.embedding_model.embed_texts(unique_texts, use_cache=False)
            except TypeError:
                matrix = self.embedding_model.embed_texts(unique_texts)
        except Exception:  # pragma: no cover - real model failures are environment-specific.
            return results
        by_text = {text: np.asarray(row, dtype=np.float32) for text, row in zip(unique_texts, matrix, strict=True)}
        for position, text in texts.items():
            results[position] = by_text[text]
        return results


def _prepare_upload(upload: Upload) -> _Prepared:
    original_name = safe_original_filename(upload.filename)
    original_stem, original_extension = split_name(original_name)
    extension = sanitize_extension(original_extension)
    data = bytes(upload.data)

    base_record = ProcessedImage(
        id=make_image_id(upload.index, original_name, data),
        original_name=original_name,
        original_bytes=data,
        extension=extension,
        category=UNSORTED_FOLDER,
        proposed_name=original_name,
        final_name=original_name,
        status=STATUS_UNSORTED,
    )

    try:
        image = decode_for_inference(data)
    except ValueError as exc:
        image = None
        decode_error = str(exc)
    else:
        decode_error = ""
    if image is not None:
        base_record.thumbnail_bytes = square_thumbnail_bytes(image)

    if extension.lower() not in SUPPORTED_EXTENSIONS:
        return _Prepared(
            replace(base_record, status=STATUS_ERROR, status_detail="Unsupported image extension; original bytes were preserved.")
        )
    if image is None:
        return _Prepared(replace(base_record, status=STATUS_ERROR, status_detail=decode_error))
    return _Prepared(base_record, image, hashlib.sha1(data).hexdigest())


def _finish_record(
    base_record: ProcessedImage,
    caption: str,
    embedding: np.ndarray | None,
    caption_embedding: np.ndarray | None,
) -> ProcessedImage:
    cleaned = clean_caption(caption)
    if is_uncertain_caption(cleaned):
        return replace(
            base_record,
            caption=caption,
            clean_caption=cleaned,
            embedding=embedding,
            status=STATUS_UNSORTED,
            status_detail="Caption was too generic to rename confidently.",
        )

    embedding_detail = "" if embedding is not None else " Embedding unavailable."
    original_stem = split_name(base_record.original_name)[0]
    stem = filename_stem_from_caption(cleaned) or sanitize_stem(original_stem)
    proposed_name = ensure_extension(stem, base_record.extension)
    return replace(
        base_record,
        caption=caption,
        clean_caption=cleaned,
        embedding=embedding,
        caption_embedding=caption_embedding,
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
    folder_strategy: str = FOLDER_STRATEGY_SEMANTIC,
    label_embedder: Any | None = None,
    folder_memory: FolderMemory | None = None,
    folder_threshold: float = DEFAULT_FOLDER_THRESHOLD,
    caption_weight: float = DEFAULT_CAPTION_WEIGHT,
    ambiguity_margin: float | None = None,
) -> list[ProcessedImage]:
    """Plan the output name and folder of every image.

    ``folder_strategy`` picks the folder sorter: ``"semantic"`` clusters CLIP
    embeddings and names clusters with CLIP (using ``label_embedder`` and the
    user's ``folder_memory`` when given); ``"keyword"`` is the original
    caption-keyword sorter, kept as the evaluation baseline.
    """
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

    if folder_strategy == FOLDER_STRATEGY_KEYWORD:
        dynamic_categories = derive_dynamic_categories(recognized, similarity_groups)
    else:
        dynamic_categories = derive_semantic_categories(
            recognized,
            label_embedder=label_embedder,
            folder_memory=folder_memory,
            folder_threshold=folder_threshold,
            caption_weight=caption_weight,
            ambiguity_margin=ambiguity_margin,
        )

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
