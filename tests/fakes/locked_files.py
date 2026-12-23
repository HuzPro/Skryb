import math
import os
from pathlib import Path

import pytest

from skryb.core import text_file


def lock(monkeypatch: pytest.MonkeyPatch, *names: str, times: float = math.inf) -> None:
    """Files of these names can't be opened the first *times* times, as on Windows while another program keeps them to itself."""
    read, refused = Path.read_bytes, []

    def refuse_or_read(path: Path) -> bytes:
        if path.name in names and len(refused) < times:
            refused.append(path)
            raise PermissionError(13, "The process cannot access the file", str(path))
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", refuse_or_read)
    monkeypatch.setattr(text_file, "_RETRY_SECONDS", 0)


def scan_new_files(monkeypatch: pytest.MonkeyPatch, *files: Path, looks: int = 3) -> None:
    """A virus scanner opens every file somebody has just written to or moved, and *files* before that. As on Windows
    nobody else can write to it, move it, delete it or rename its folder meanwhile: the next *looks* times, here."""
    open_, replace, unlink, rename = Path.open, os.replace, os.unlink, os.rename
    looking = {path.name: looks for path in files}

    def refuse_while_it_looks(path: Path | str) -> None:
        name = Path(path).name
        if looking.get(name, 0):
            looking[name] -= 1
            raise PermissionError(13, "The process cannot access the file", str(path))

    def open_and_be_seen(path: Path, mode: str = "r", *args: object, **options: object) -> object:
        if mode in ("r", "rb"):
            return open_(path, mode, *args, **options)
        refuse_while_it_looks(path)
        file = open_(path, mode, *args, **options)
        looking[path.name] = looks
        return file

    def replace_and_be_seen(source: Path, target: Path) -> None:
        refuse_while_it_looks(source)
        refuse_while_it_looks(target)
        replace(source, target)
        looking[Path(target).name] = looks

    def unlink_once_free(path: Path | str, **options: object) -> None:
        refuse_while_it_looks(path)
        unlink(path, **options)

    def rename_once_free(source: Path, target: Path) -> None:
        for name in looking:
            refuse_while_it_looks(name)
        rename(source, target)

    monkeypatch.setattr(Path, "open", open_and_be_seen)
    monkeypatch.setattr(os, "replace", replace_and_be_seen)
    monkeypatch.setattr(os, "unlink", unlink_once_free)
    monkeypatch.setattr(os, "rename", rename_once_free)
    monkeypatch.setattr(text_file, "_RETRY_SECONDS", 0)
