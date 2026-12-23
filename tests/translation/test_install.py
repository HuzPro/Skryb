"""Show English arrives as one download: the program that runs its model, and the model."""

import dataclasses
import hashlib
import io
import threading
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

from skryb.downloads.chunked_file_downloader import FileDownloadError, FileDownloadPlan
from skryb.translation import install
from skryb.translation.models import CPU, Archive

MODEL = b"GGUF" * 1000


def _program() -> bytes:
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as bundle:
        bundle.writestr("llama-server.exe", b"MZ")
        bundle.writestr("ggml-cpu.dll", b"MZ" * 50)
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
    job = install.InstallJob(tmp_path, SMALL, Downloader(cancelled_at))
    with pytest.raises(Exception, match="Cancelled"):
        _run(job)
    assert _files(tmp_path)

    job.discard()

    assert _files(tmp_path) == []


def test_cancelling_a_download_that_found_everything_here_keeps_it(tmp_path: Path) -> None:
    _run(install.InstallJob(tmp_path, SMALL, Downloader()))
    downloader = Downloader()
    again = install.InstallJob(tmp_path, SMALL, downloader)
    _run(again)

    again.discard()

    assert install.installed(tmp_path, SMALL) and downloader.brought == []
