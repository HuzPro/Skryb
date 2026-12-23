"""Show English arrives as one download: the program that runs its model, and the model."""

import contextlib
import dataclasses
import hashlib
import io
import math
import threading
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

from skryb.downloads.chunked_file_downloader import FileDownloadError, FileDownloadPlan
from skryb.translation import install
from skryb.translation.models import CPU, Archive
from tests.fakes.locked_files import scan_new_files

MODEL = b"GGUF" * 1000


def _program() -> bytes:
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as bundle:
        bundle.writestr("llama-server.exe", b"MZ")
        bundle.writestr("ggml-cpu.dll", b"MZ" * 50)
        bundle.writestr("llama.dll", b"MZ" * 70)
    return packed.getvalue()


PROGRAM = _program()
ARCHIVE = Archive("https://example.com/llama-cpu.zip", len(PROGRAM), hashlib.sha256(PROGRAM).hexdigest())
SMALL = dataclasses.replace(CPU, runtime=(ARCHIVE,), model=dataclasses.replace(CPU.model, size=len(MODEL)))


class Downloader:
    """Brings each file at once. One named in *cancelled_at* gets halfway before somebody presses Cancel."""

    def __init__(self, cancelled_at: str = "") -> None:
        self.cancelled_at = cancelled_at
        self.brought: list[str] = []

    def download(
        self, plan: FileDownloadPlan, on_progress: Callable[[int], None], cancel_event: threading.Event, pause_event: threading.Event,
    ) -> None:
        data = PROGRAM if plan.url == ARCHIVE.url else MODEL
        plan.target.parent.mkdir(parents=True, exist_ok=True)
        if plan.target.name == self.cancelled_at:
            plan.target.with_name(plan.target.name + ".part").write_bytes(data[:100])
            cancel_event.set()
            raise FileDownloadError("Cancelled")
        plan.target.write_bytes(data)
        self.brought.append(plan.target.name)
        on_progress(len(data))


def _run(job: install.InstallJob) -> list[tuple[int, int]]:
    progress: list[tuple[int, int]] = []
    job.run(lambda done, total: progress.append((done, total)), threading.Event(), threading.Event())
    return progress


def _cancelled(models_dir: Path, at: str) -> install.InstallJob:
    """A download that somebody stops halfway through the file called *at*."""
    job = install.InstallJob(models_dir, SMALL, Downloader(at))
    with pytest.raises(Exception, match="Cancelled"):
        _run(job)
    assert _files(models_dir)
    return job


def _files(models_dir: Path) -> list[Path]:
    return [path for path in models_dir.rglob("*") if path.is_file()]


def test_the_program_and_the_model_arrive_as_one_download(tmp_path: Path) -> None:
    total = len(PROGRAM) + len(MODEL)
    assert _run(install.InstallJob(tmp_path, SMALL, Downloader()))[-1] == (total, total)

    assert install.installed(tmp_path, SMALL)
    assert not list(tmp_path.rglob("*.zip"))


def test_the_program_of_an_earlier_skryb_goes_as_soon_as_this_ones_is_here(tmp_path: Path) -> None:
    older = tmp_path / "llama.cpp" / "llama-b12144-rocm"
    older.mkdir(parents=True)
    (older / "llama-server.exe").write_bytes(b"MZ")

    _run(install.InstallJob(tmp_path, SMALL, Downloader()))

    assert [build.name for build in older.parent.iterdir()] == [SMALL.runtime_name]


@pytest.mark.parametrize("cancelled_at", [ARCHIVE.file_name, SMALL.model.file_name])
def test_cancelling_it_leaves_neither_half_a_model_nor_the_program_that_needs_one(tmp_path: Path, cancelled_at: str) -> None:
    _cancelled(tmp_path, cancelled_at).discard()

    assert _files(tmp_path) == []


@pytest.mark.parametrize("looked_at", ["llama-server.exe", "ggml-cpu.dll", f"{SMALL.model.file_name}.part"])
def test_a_virus_scanner_that_still_looks_at_a_file_when_somebody_cancels_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, looked_at: str,
) -> None:
    job = _cancelled(tmp_path, SMALL.model.file_name)
    scan_new_files(monkeypatch, Path(looked_at))

    job.discard()

    assert _files(tmp_path) == []


@pytest.mark.parametrize("in_use", ["llama-server.exe", "ggml-cpu.dll"])
def test_a_program_of_which_a_file_stays_in_use_when_somebody_cancels_is_here_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_use: str,
) -> None:
    job = _cancelled(tmp_path, SMALL.model.file_name)
    scan_new_files(monkeypatch, Path(in_use), looks=math.inf)

    with contextlib.suppress(PermissionError):
        job.discard()

    left = {path.name for path in _files(tmp_path)}
    whole = {"llama-server.exe", "ggml-cpu.dll", "llama.dll"}
    assert left == (whole if install.runtime_exe(tmp_path, SMALL).is_file() else {in_use})


def test_cancelling_a_download_that_found_everything_here_keeps_it(tmp_path: Path) -> None:
    _run(install.InstallJob(tmp_path, SMALL, Downloader()))
    downloader = Downloader()
    again = install.InstallJob(tmp_path, SMALL, downloader)
    _run(again)

    again.discard()

    assert install.installed(tmp_path, SMALL) and downloader.brought == []
