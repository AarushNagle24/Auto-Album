from __future__ import annotations

import sys


def main() -> int:
    try:
        from image_sorter.ui.main_window import run_app
    except Exception as exc:
        print(f"Image Sorter could not start: {exc}", file=sys.stderr)
        return 1
    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())

