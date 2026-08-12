from __future__ import annotations

import importlib.util


def test_florence_runtime_dependencies_are_declared() -> None:
    missing = [
        package
        for package in ("einops", "timm", "torchvision")
        if importlib.util.find_spec(package) is None
    ]

    assert missing == []

