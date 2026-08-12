from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from image_sorter.models.image_item import AnalysisMode, ImageItem
from image_sorter.services.naming import sanitize_filename, sanitize_stem


class CollisionResolver:
    def assign_preview_filenames(self, items: list[ImageItem], mode: AnalysisMode) -> None:
        auto_groups: dict[tuple[str, str, str], list[ImageItem]] = defaultdict(list)

        for item in items:
            extension = item.source_suffix or Path(item.original_filename).suffix or ".jpg"
            if item.status.export_as_unsorted or not item.proposed_base_name:
                item.proposed_filename = item.original_filename
                item.proposed_category = "Unsorted" if mode is AnalysisMode.RENAME_SORT else None
                continue

            if mode is AnalysisMode.RENAME_ONLY:
                item.proposed_category = None

            if item.manually_renamed:
                item.proposed_filename = sanitize_filename(
                    item.proposed_filename,
                    extension=extension,
                    fallback_stem=item.proposed_base_name or "image",
                )
                continue

            stem = sanitize_stem(item.proposed_base_name)
            auto_groups[(item.proposed_category or "", stem, extension.lower())].append(item)

        for (_, stem, _), group in auto_groups.items():
            group.sort(key=lambda image: str(image.source_path).lower())
            for index, item in enumerate(group, start=1):
                suffix = f"_{index}" if len(group) > 1 else ""
                item.proposed_filename = sanitize_filename(
                    f"{stem}{suffix}",
                    extension=item.source_suffix or ".jpg",
                    fallback_stem="image",
                )

        self._resolve_preview_duplicates(items, mode)

    def destination_for(
        self,
        destination_root: Path,
        relative_path: Path,
        reserved: set[str] | None = None,
    ) -> Path:
        reserved = reserved if reserved is not None else set()
        candidate = destination_root / relative_path
        parent = candidate.parent
        stem = candidate.stem
        suffix = candidate.suffix
        counter = 2

        while str(candidate).lower() in reserved or candidate.exists():
            candidate = parent / f"{stem}_{counter}{suffix}"
            counter += 1
        reserved.add(str(candidate).lower())
        return candidate

    def _resolve_preview_duplicates(self, items: list[ImageItem], mode: AnalysisMode) -> None:
        used: set[str] = set()
        for item in sorted(items, key=lambda image: str(image.source_path).lower()):
            relative = item.export_relative_path(mode)
            key = str(relative).lower()
            if key not in used:
                used.add(key)
                continue

            original = Path(item.proposed_filename)
            stem = original.stem
            suffix = original.suffix or item.source_suffix or ".jpg"
            counter = 2
            while True:
                item.proposed_filename = f"{stem}_{counter}{suffix}"
                key = str(item.export_relative_path(mode)).lower()
                if key not in used:
                    used.add(key)
                    break
                counter += 1

