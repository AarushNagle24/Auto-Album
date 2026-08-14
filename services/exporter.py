from __future__ import annotations

from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from services.records import ProcessedImage
from utils.constants import MODE_RENAME_AND_SORT, ROOT_FOLDER_NAME, UNSORTED_FOLDER
from utils.filenames import make_unique_names, safe_original_filename, sanitize_folder_name, split_name


def create_zip_bytes(items: list[ProcessedImage], sort_mode: str) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for item in items:
            arcname = output_relative_path(item, sort_mode).as_posix()
            archive.writestr(arcname, item.original_bytes)
    return buffer.getvalue()


def export_to_local_folder(items: list[ProcessedImage], destination: str | Path, sort_mode: str) -> list[Path]:
    root = Path(destination).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    resolved_root = root.resolve()
    written: list[Path] = []

    planned_by_directory: dict[Path, list[tuple[ProcessedImage, str]]] = defaultdict(list)
    for item in items:
        relative = output_relative_path(item, sort_mode)
        directory = resolved_root / relative.parent
        planned_by_directory[directory].append((item, relative.name))

    for directory, planned_items in planned_by_directory.items():
        directory.mkdir(parents=True, exist_ok=True)
        _assert_inside(resolved_root, directory.resolve())

        existing = {path.name.casefold() for path in directory.iterdir() if path.is_file()}
        requested = [filename for _item, filename in planned_items]
        unique_for_batch = make_unique_names(requested)
        unique_names = _avoid_existing_names(unique_for_batch, existing)

        for (item, _requested_name), filename in zip(planned_items, unique_names, strict=True):
            target = (directory / filename).resolve()
            _assert_inside(resolved_root, target)
            target.write_bytes(item.original_bytes)
            written.append(target)
    return written


def output_relative_path(item: ProcessedImage, sort_mode: str) -> Path:
    filename = safe_original_filename(item.final_name)
    if sort_mode == MODE_RENAME_AND_SORT and item.category:
        folder = sanitize_folder_name(item.category, fallback=UNSORTED_FOLDER)
        return Path(folder) / filename
    return Path(filename)


def _avoid_existing_names(filenames: list[str], existing_casefolded: set[str]) -> list[str]:
    result: list[str] = []
    used = set(existing_casefolded)
    for filename in filenames:
        candidate = filename
        if candidate.casefold() in used:
            stem, extension = split_name(candidate)
            suffix = 1
            while True:
                candidate = f"{stem}_{suffix}{extension}"
                if candidate.casefold() not in used:
                    break
                suffix += 1
        used.add(candidate.casefold())
        result.append(candidate)
    return result


def _assert_inside(root: Path, candidate: Path) -> None:
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Refusing to write outside {ROOT_FOLDER_NAME} export directory.") from exc

