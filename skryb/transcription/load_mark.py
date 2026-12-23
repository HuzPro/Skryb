"""A file that is there while a model loads, so the next start can tell when that took Skryb down.

A graphics driver that crashes ends the whole process: nothing is left to catch it or to remember it with.
Skryb.exe keeps the same file around the load it begins before Python runs (native/host/skryb_host.c).
"""

import contextlib
import os
from collections.abc import Iterator
from pathlib import Path


def _file() -> Path:
    return Path(os.environ["APPDATA"], "Skryb", "model-loading")


@contextlib.contextmanager
def loading() -> Iterator[None]:
    with contextlib.suppress(KeyError, OSError), _file().open("a", encoding="ascii") as starts:
        starts.write(f"{os.getpid()}\n")
    try:
        yield
    finally:
        clear()


def clear() -> None:
    with contextlib.suppress(KeyError, OSError):
        _file().unlink()


def starts_ended_by_loading() -> int:
    """How many starts in a row, before this one, never got past loading their model."""
    with contextlib.suppress(KeyError, OSError):
        return len({*_file().read_text(encoding="ascii").split()} - {str(os.getpid())})
    return 0
