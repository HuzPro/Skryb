import errno
import hashlib
import io
import threading
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

from skryb.downloads.archives import Archive, ArchivesJob, InstallError, JobsInOrder
from skryb.downloads.chunked_file_downloader import FileDownloadPlan


def zipped(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, content in files.items():
            bundle.writestr(name, content)
    return buffer.getvalue()


SERVER = zipped({"llama-server.exe": b"MZ" * 40_000, "ggml-base.dll": b"\x00\xff" * 9_000})
LIBRARIES = zipped({"ggml-vulkan.dll": bytes(range(256)) * 700, "licences/größe.txt": "ß".encode()})


class Web:
    """Serves the bytes of each file in three pieces, and stops where a test asks it to."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.fetched: list[str] = []
        self.before_piece: Callable[[str, int], None] = lambda _name, _piece: None

    def archive(self, name: str, sha256: str | None = None) -> Archive:
        content = self.files[name]
        return Archive(f"https://example.org/v1/{name}", len(content), sha256 or hashlib.sha256(content).hexdigest())

    def download(
        self, plan: FileDownloadPlan, on_progress: Callable[[int], None], cancel_event: threading.Event, pause_event: threading.Event,
    ) -> None:
        name = plan.url.rsplit("/", 1)[1]
        content = self.files[name]
        third = len(content) // 3
        for piece, part in enumerate((content[:third], content[third : 2 * third], content[2 * third :])):
            self.before_piece(name, piece)
            if pause_event.is_set() or cancel_event.is_set():
                raise OSError("stopped")
            on_progress(len(part))
        plan.target.parent.mkdir(parents=True, exist_ok=True)
        plan.target.write_bytes(content)
        self.fetched.append(name)


@pytest.fixture
def web() -> Web:
    return Web({"server.zip": SERVER, "libraries.zip": LIBRARIES})


def job(web: Web, target: Path, **changes: object) -> ArchivesJob:
    archives_of_it = tuple(web.archive(name) for name in web.files)
    return ArchivesJob("translation", archives_of_it, target, "llama-server.exe", web, **changes)  # type: ignore[arg-type]


def run(job: ArchivesJob | JobsInOrder, pause: threading.Event | None = None) -> list[tuple[int, int]]:
    seen: list[tuple[int, int]] = []
    job.run(lambda done, total: seen.append((done, total)), threading.Event(), pause or threading.Event())
    return seen


def test_every_archive_ends_up_in_one_folder_and_only_the_folder_stays(web: Web, tmp_path: Path) -> None:
    seen = run(job(web, tmp_path / "llama.cpp" / "build"))

    assert (tmp_path / "llama.cpp" / "build" / "llama-server.exe").read_bytes() == b"MZ" * 40_000
    assert (tmp_path / "llama.cpp" / "build" / "licences" / "größe.txt").read_text(encoding="utf-8") == "ß"
    assert [path.name for path in (tmp_path / "llama.cpp").iterdir()] == ["build"]
    total = len(SERVER) + len(LIBRARIES)
    assert seen == sorted(seen) and seen[-1] == (total, total) and {of for _, of in seen} == {total}


def test_a_folder_that_is_whole_is_not_fetched_again(web: Web, tmp_path: Path) -> None:
    run(job(web, tmp_path / "build"))
    web.fetched.clear()

    assert run(job(web, tmp_path / "build")) == [(len(SERVER) + len(LIBRARIES),) * 2]
    assert web.fetched == []


def test_a_damaged_archive_is_thrown_away_and_the_next_try_keeps_the_good_one(web: Web, tmp_path: Path) -> None:
    good, damaged = web.archive("server.zip"), web.archive("libraries.zip", sha256="0" * 64)
    with pytest.raises(InstallError, match="damaged"):
        run(ArchivesJob("translation", (good, damaged), tmp_path / "build", "llama-server.exe", web))
    assert not (tmp_path / "build").exists()

    run(job(web, tmp_path / "build"))

    assert web.fetched == ["server.zip", "libraries.zip", "libraries.zip"]
    assert (tmp_path / "build" / "ggml-vulkan.dll").is_file()


def test_archives_without_the_file_that_matters_leave_nothing_behind_that_looks_installed(web: Web, tmp_path: Path) -> None:
    with pytest.raises(InstallError, match="incomplete"):
        run(ArchivesJob("translation", (web.archive("libraries.zip"),), tmp_path / "build", "llama-server.exe", web))
    assert not (tmp_path / "build").exists() and not (tmp_path / "downloads" / "unpacked").exists()


def test_a_folder_from_a_try_that_was_cut_off_is_replaced(web: Web, tmp_path: Path) -> None:
    (tmp_path / "downloads" / "unpacked").mkdir(parents=True)
    (tmp_path / "downloads" / "unpacked" / "leftover.dll").write_bytes(b"half")
    (tmp_path / "build").mkdir()

    run(job(web, tmp_path / "build"))

    assert sorted(path.name for path in (tmp_path / "build").iterdir()) == ["ggml-base.dll", "ggml-vulkan.dll", "licences", "llama-server.exe"]


def test_a_download_cancelled_while_it_unpacks_leaves_nothing_on_the_disk(web: Web, tmp_path: Path) -> None:
    cancelled = threading.Event()
    unpacking = job(web, tmp_path / "build")
    with pytest.raises(InstallError, match="stopped"):
        unpacking.run(lambda done, total: cancelled.set() if done == total else None, cancelled, threading.Event())
    assert web.fetched == ["server.zip", "libraries.zip"]

    unpacking.discard()

    assert list(tmp_path.iterdir()) == []


def test_a_disk_that_runs_full_while_it_unpacks_gets_that_room_back_and_the_next_try_fetches_nothing_again(
    web: Web, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run_full(_bundle: zipfile.ZipFile, folder: Path) -> None:
        folder.mkdir(parents=True)
        (folder / "llama-server.exe").write_bytes(b"MZ")
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patched, pytest.raises(OSError, match="No space left"):
        patched.setattr(zipfile.ZipFile, "extractall", run_full)
        run(job(web, tmp_path / "build"))
    assert sorted(path.name for path in tmp_path.rglob("*")) == ["downloads", "libraries.zip", "server.zip"]

    run(job(web, tmp_path / "build"))

    assert web.fetched == ["server.zip", "libraries.zip"] and (tmp_path / "build" / "llama-server.exe").stat().st_size == 80_000


def test_two_downloads_share_one_bar_that_goes_on_where_a_pause_stopped_it(web: Web, tmp_path: Path) -> None:
    paused = threading.Event()
    first = ArchivesJob("live", (web.archive("server.zip"),), tmp_path / "program", "llama-server.exe", web)
    second = ArchivesJob("live", (web.archive("libraries.zip"),), tmp_path / "model", "ggml-vulkan.dll", web)
    both = JobsInOrder("live", (first, second))
    web.before_piece = lambda name, piece: paused.set() if (name, piece) == ("libraries.zip", 2) else None
    before: list[int] = []
    with pytest.raises(OSError, match="stopped"):
        both.run(lambda done, _total: before.append(done), threading.Event(), paused)
    web.before_piece = lambda _name, _piece: None

    after = run(both)

    assert both.total_bytes == len(SERVER) + len(LIBRARIES)
    assert after[0] == (len(SERVER), both.total_bytes)
    assert after[-1] == (both.total_bytes, both.total_bytes) and before[-1] < both.total_bytes
    assert web.fetched == ["server.zip", "libraries.zip"]
