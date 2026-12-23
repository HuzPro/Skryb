"""The model files of up to 4 GB that Skryb writes itself: there whole, or not at all."""

import functools
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path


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
        yield folder / target.name
        for written in sorted(folder.iterdir()):  # a graph's .bin before its .xml, which says that the graph is there
            _put_in_place(written, target.with_name(written.name))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _put_in_place(written: Path, target: Path) -> None:
    with written.open("rb+") as file:
        os.fsync(file.fileno())  # else a power cut can leave the right length with nothing in it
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
