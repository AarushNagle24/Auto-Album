from __future__ import annotations

from collections import defaultdict

from services.records import ProcessedImage
from utils.constants import MODE_RENAME_AND_SORT, ROOT_FOLDER_NAME


def group_items_by_folder(items: list[ProcessedImage], sort_mode: str) -> dict[str, list[ProcessedImage]]:
    grouped: dict[str, list[ProcessedImage]] = defaultdict(list)
    for item in items:
        folder = item.category if sort_mode == MODE_RENAME_AND_SORT and item.category else ""
        grouped[folder].append(item)
    return dict(sorted(grouped.items(), key=lambda pair: (pair[0] == "", pair[0].lower())))


def build_folder_tree(items: list[ProcessedImage], sort_mode: str, root_name: str = ROOT_FOLDER_NAME) -> str:
    grouped = group_items_by_folder(items, sort_mode)
    lines = [root_name]

    folders = list(grouped.items())
    for folder_index, (folder, folder_items) in enumerate(folders):
        folder_label = folder or "(root)"
        folder_last = folder_index == len(folders) - 1
        folder_prefix = "`-- " if folder_last else "|-- "
        child_prefix = "    " if folder_last else "|   "

        if sort_mode == MODE_RENAME_AND_SORT or folder:
            lines.append(f"{folder_prefix}{folder_label}")
            for item_index, item in enumerate(folder_items):
                item_last = item_index == len(folder_items) - 1
                item_prefix = "`-- " if item_last else "|-- "
                lines.append(f"{child_prefix}{item_prefix}{item.final_name}")
        else:
            for item_index, item in enumerate(folder_items):
                item_last = item_index == len(folder_items) - 1
                item_prefix = "`-- " if item_last else "|-- "
                lines.append(f"{item_prefix}{item.final_name}")
    return "\n".join(lines)
