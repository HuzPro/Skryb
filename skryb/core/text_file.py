"""Small files somebody would miss: the settings, the words and the names. Standard library only."""

import contextlib
import functools
import logging
import os
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import IO, Any, TypeVar

_logger = logging.getLogger(__name__)
_Result = TypeVar("_Result")

_ATTEMPTS = 20
_RETRY_SECONDS = 0.05


def write_whole(path: Path, text: str) -> None:
    """Write *text* to *path*, which holds all of it or what it had before, even if the power goes halfway."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f"{path.name}.tmp")
    try:
        _write_to_the_disk_itself(staged, text)
        replace_patiently(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _write_to_the_disk_itself(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8") as stream:
        stream.write(text)
        put_on_disk(stream)


def put_on_disk(file: IO[Any]) -> None:
    """Wait until the disk itself has *file*. Otherwise a power cut can leave its name with only zeros under it."""
    file.flush()
    with contextlib.suppress(OSError):  # a drive that can't promise it still has the text
        os.fsync(file.fileno())


def replace_patiently(source: Path, target: Path) -> None:
    _patiently(functools.partial(os.replace, source, target))


def rename_patiently(source: Path, target: Path) -> None:
    """*source* can be a folder, which Windows renames only while no program has a file in it open."""
    _patiently(functools.partial(source.rename, target))


def delete_patiently(path: Path) -> None:
    _patiently(functools.partial(path.unlink, missing_ok=True))


def delete_folder_patiently(folder: Path) -> None:
    """Delete *folder* and all that is in it, but for a file another program keeps open for longer than that."""
    import shutil

    with contextlib.suppress(OSError):
        _patiently(functools.partial(shutil.rmtree, folder))
    shutil.rmtree(folder, ignore_errors=True)


def read_patiently(path: Path) -> bytes:
    return _patiently(path.read_bytes)


def open_patiently(path: Path, mode: str, **options: Any) -> IO[Any]:
    return _patiently(functools.partial(path.open, mode, **options))


def _patiently(step: Callable[[], _Result]) -> _Result:
    """Try *step* for a second: Windows refuses a file while a virus scanner, or the history window loading it, has it open."""
    for _ in range(_ATTEMPTS - 1):
        try:
            return step()
        except PermissionError:
            time.sleep(_RETRY_SECONDS)
    return step()


def read_before_saving(path: Path, read: Callable[[Path], _Result], empty: _Result) -> _Result:
    """What *read* finds in *path*, where something is about to be saved, or *empty* without such a file.

    A file it can't make sense of (``ValueError``) is put aside, so that it isn't overwritten. ``OSError`` means the file
    can't be opened just now: it may be fine, so nothing may be saved over it.
    """
    try:
        return read(path)
    except FileNotFoundError:
        return empty
    except ValueError as exc:
        _logger.warning("%s can't be read, so it is kept as %s: %s", path.name, put_aside(path).name, exc)
        return empty


def put_aside(path: Path) -> Path:
    """Rename a file that can't be read, so that nothing overwrites it. Returns what it is called now."""
    aside = path.with_name(f"{path.stem}-{datetime.now():%Y-%m-%d-%H%M%S}{path.suffix}")
    replace_patiently(path, aside)
    return aside
