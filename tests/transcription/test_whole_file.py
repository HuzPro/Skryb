"""The large files Skryb makes from a download: whole or not there, whatever happens while one is written."""

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from skryb.downloads import chunked_file_downloader
from skryb.transcription import whole_file
from skryb.transcription.whole_file import written_whole


def _names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def _write_graph(target: Path) -> None:
    with written_whole(target) as staged:
        staged.write_text("graph")
        staged.with_suffix(".bin").write_text("weights")


def test_each_file_gets_its_name_once_it_is_on_the_disk_and_a_graphs_weights_come_before_it(tmp_path, monkeypatch) -> None:
    folder, there = tmp_path / "model" / ".openvino", []
    monkeypatch.setattr(whole_file, "_SECONDS_BETWEEN_WRITES", 60)
    monkeypatch.setattr(whole_file.os, "fsync", lambda _file: there.append(sorted(path.name for path in folder.glob("graph.*"))))

    _write_graph(folder / "graph.xml")

    assert there == [[], ["graph.bin"]]
    assert _names(folder) == ["graph.bin", "graph.xml"]


def test_what_is_there_so_far_goes_to_the_disk_while_the_rest_is_made_and_a_busy_disk_is_asked_again(tmp_path, monkeypatch) -> None:
    asked, to_the_disk = threading.Event(), os.fsync

    def refuse_once(file: int) -> None:
        if not asked.is_set():
            asked.set()
            raise OSError("The disk is busy")
        to_the_disk(file)

    monkeypatch.setattr(whole_file, "_SECONDS_BETWEEN_WRITES", 0.001)
    monkeypatch.setattr(whole_file.os, "fsync", refuse_once)
    with written_whole(tmp_path / "graph.xml") as staged:
        staged.write_text("gra")
        assert asked.wait(10)
        with staged.open("a") as file:
            file.write("ph")

    assert (tmp_path / "graph.xml").read_text() == "graph"
    assert _names(tmp_path) == ["graph.xml"]


def test_a_disk_that_fills_up_half_way_keeps_nothing_of_it(tmp_path) -> None:
    with pytest.raises(OSError, match="No space left"), written_whole(tmp_path / "graph.xml") as staged:
        staged.with_suffix(".bin").write_bytes(bytes(5000))
        raise OSError("No space left on device")

    assert _names(tmp_path) == []


def test_a_new_file_replaces_an_older_one(tmp_path) -> None:
    (tmp_path / "graph.xml").write_text("from another version")

    _write_graph(tmp_path / "graph.xml")

    assert (tmp_path / "graph.xml").read_text() == "graph"


def test_what_a_killed_skryb_left_is_deleted_and_what_a_running_one_writes_is_not(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(pid_exists=lambda pid: pid == 4711))
    for name in (".partial-4711-1a", ".partial-4712-2b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "qwen3-asr.bin").write_bytes(b"half")
    for name in ("graph.partial.bin", "graph.partial.xml", "graph.xml.partial", "a download.partial"):
        (tmp_path / name).write_bytes(b"half")

    _write_graph(tmp_path / "graph.xml")

    assert _names(tmp_path) == [".partial-4711-1a", "a download.partial", "graph.bin", "graph.xml"]


def test_the_second_of_two_skrybs_goes_on_with_the_file_the_first_one_has_open(tmp_path, monkeypatch) -> None:
    def refuse(_path: Path, _target: Path) -> None:
        raise PermissionError("Windows doesn't replace a file in use")

    monkeypatch.setattr(chunked_file_downloader, "_SECONDS_BETWEEN_RENAMES", 0)
    monkeypatch.setattr(Path, "replace", refuse)
    with pytest.raises(PermissionError):
        _write_graph(tmp_path / "graph.xml")
    assert _names(tmp_path) == []

    for name in ("graph.xml", "graph.bin"):
        (tmp_path / name).write_text("the first one's")
    _write_graph(tmp_path / "graph.xml")

    assert _names(tmp_path) == ["graph.bin", "graph.xml"]


def test_a_file_that_a_virus_scanner_is_still_looking_at_gets_its_name_a_moment_later(tmp_path, monkeypatch) -> None:
    looks, replace = iter([True, True, False]), Path.replace

    def replace_when_nobody_looks(path: Path, target: Path) -> None:
        if path.name == "graph.xml" and next(looks):
            raise PermissionError("Windows doesn't rename a file in use")
        replace(path, target)

    monkeypatch.setattr(chunked_file_downloader, "_SECONDS_BETWEEN_RENAMES", 0)
    monkeypatch.setattr(Path, "replace", replace_when_nobody_looks)
    _write_graph(tmp_path / "graph.xml")

    assert _names(tmp_path) == ["graph.bin", "graph.xml"]
