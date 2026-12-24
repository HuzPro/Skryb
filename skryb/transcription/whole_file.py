"""The model files of up to 4 GB that Skryb writes itself: there whole, or not at all."""

import functools
import os
import shutil
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

_SECONDS_BETWEEN_WRITES = 0.3


@contextmanager
def written_whole(target: Path) -> Iterator[Path]:
    """Where to write *target* and what goes with it, a graph's ``.bin``. It is in place once all of it is on the disk.

    If that fails, as on a full disk, nothing stays behind. Two Skryb processes at once write one each.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    _delete_what_a_killed_skryb_left(target)
    folder = target.parent / f".partial-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    folder.mkdir()
    try:
        with _going_to_the_disk(folder):
            yield folder / target.name
        for written in sorted(folder.iterdir()):  # a graph's .bin before its .xml, which says that the graph is there
            _put_in_place(written, target.with_name(written.name))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@contextmanager
def _going_to_the_disk(folder: Path) -> Iterator[None]:
    """What is in *folder* so far goes to the disk while the rest is being made, so that little is left to wait for."""
    is_all_there = threading.Event()
    writer = threading.Thread(target=_write_now_and_then, args=(folder, is_all_there), daemon=True)
    writer.start()
    try:
        yield
    finally:
        is_all_there.set()
        writer.join()


def _write_now_and_then(folder: Path, is_all_there: threading.Event) -> None:
    while not is_all_there.wait(_SECONDS_BETWEEN_WRITES):
        for made_so_far in folder.iterdir():
            with suppress(OSError):  # if it is more than a moment's trouble, the last write fails too
                _write_to_the_disk(made_so_far)


def _write_to_the_disk(file: Path) -> None:
    with file.open("rb+") as opened:
        os.fsync(opened.fileno())


def _put_in_place(written: Path, target: Path) -> None:
    _write_to_the_disk(written)  # else a power cut can leave the right length with nothing in it
    from skryb.downloads.chunked_file_downloader import STILL_IN_USE, renamed_in_time

    if not renamed_in_time(functools.partial(_take_the_name, written, target), stop_if_asked=lambda: None):
        raise PermissionError(STILL_IN_USE)


def _take_the_name(written: Path, target: Path) -> None:
    try:
        written.replace(target)
    except PermissionError:  # another Skryb was quicker and has its own open, which holds the same
        if not target.exists():
            raise


def _delete_what_a_killed_skryb_left(target: Path) -> None:
    for file in target.parent.glob(f"{target.stem}*.partial*"):  # Skryb 0.33 and older
        with suppress(OSError):
            file.unlink()
    with suppress(ImportError):  # psutil ships on Windows only
        import psutil

        for folder in target.parent.glob(".partial-*-*"):
            if not psutil.pid_exists(int(folder.name.split("-")[1])):
                shutil.rmtree(folder, ignore_errors=True)
