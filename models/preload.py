"""Load and warm up the AI models in the background as soon as the app opens.

The first run through a PyTorch model is much slower than later ones (kernels
get picked and memory gets set up on first use). Doing that work while the
user is still choosing photos means the first sort runs at full speed.

Each model is built once per process. ``get`` waits if a background load of
the same model is still in progress, so nothing is ever loaded twice.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Hashable
from typing import Any

_registry_lock = threading.Lock()
_key_locks: dict[Hashable, threading.Lock] = {}
_ready: dict[Hashable, Any] = {}
_started: set[Hashable] = set()


def get(key: Hashable, factory: Callable[[], Any]) -> Any:
    """Return the object for ``key``, building it with ``factory`` the first time."""
    with _registry_lock:
        lock = _key_locks.setdefault(key, threading.Lock())
    with lock:
        if key not in _ready:
            _ready[key] = factory()
        return _ready[key]


def preload(key: Hashable, factory: Callable[[], Any]) -> None:
    """Start building ``key`` on a background thread, unless that was already started."""
    with _registry_lock:
        if key in _started or key in _ready:
            return
        _started.add(key)

    def _run() -> None:
        try:
            get(key, factory)
        except Exception:
            # The foreground call to ``get`` will try again and show the error.
            with _registry_lock:
                _started.discard(key)

    threading.Thread(target=_run, name=f"preload-{key}", daemon=True).start()


def is_ready(key: Hashable) -> bool:
    return key in _ready
