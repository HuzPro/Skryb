import errno
import functools
import hashlib
import io
import math
import shutil
import tarfile
import threading
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

from skryb.downloads import archives, chunked_file_downloader
from skryb.downloads.archives import Archive, ArchivesJob, InstallError, JobsInOrder, unpack
from skryb.downloads.chunked_file_downloader import FileDownloadPlan


def zipped(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, content in files.items():
            bundle.writestr(name, content)
    return buffer.getvalue()


def source_archive(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            bundle.addfile(member, io.BytesIO(content))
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


def test_it_needs_room_for_the_archives_and_for_what_comes_out_of_them_until_it_is_here(web: Web, tmp_path: Path) -> None:
    fetching, total = job(web, tmp_path / "build"), len(SERVER) + len(LIBRARIES)
    assert fetching.room_needed() == 3 * total
    (tmp_path / "downloads").mkdir()
    (tmp_path / "downloads" / "server.zip").write_bytes(SERVER)
    assert fetching.room_needed() == 3 * total - len(SERVER)

    run(fetching)

    assert fetching.room_needed() == 0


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
    def run_full(_bundle: zipfile.ZipFile, folder: Path, *_members: object) -> None:
        folder.mkdir(parents=True)
        (folder / "llama-server.exe").write_bytes(b"MZ")
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patched, pytest.raises(OSError, match="No space left"):
        patched.setattr(zipfile.ZipFile, "extractall", run_full)
        run(job(web, tmp_path / "build"))
    assert sorted(path.name for path in tmp_path.rglob("*")) == ["downloads", "libraries.zip", "server.zip"]

    run(job(web, tmp_path / "build"))

    assert web.fetched == ["server.zip", "libraries.zip"] and (tmp_path / "build" / "llama-server.exe").stat().st_size == 80_000


def scanned(monkeypatch: pytest.MonkeyPatch, times: float, meanwhile: Callable[[], None] = lambda: None) -> None:
    """The first *times* times the new folder can't be renamed, as on Windows while a virus scanner reads a file in it."""
    rename, refused = Path.rename, []

    def refuse_or_rename(path: Path, target: Path) -> Path:
        if path.name == "unpacked" and len(refused) < times:
            refused.append(path)
            meanwhile()
            raise PermissionError(13, "Access is denied", str(path))
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", refuse_or_rename)
    monkeypatch.setattr(chunked_file_downloader, "_SECONDS_BETWEEN_RENAMES", 0)


def test_a_virus_scanner_that_reads_the_new_files_only_delays_the_end(web: Web, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scanned(monkeypatch, times=7)

    run(job(web, tmp_path / "build"))

    assert (tmp_path / "build" / "ggml-vulkan.dll").read_bytes() == bytes(range(256)) * 700
    assert [path.name for path in tmp_path.iterdir()] == ["build"]


def test_a_broken_copy_with_a_file_in_use_only_delays_the_end(web: Web, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broken, delete, rename = tmp_path / "build", shutil.rmtree, Path.rename
    broken.mkdir()
    (broken / "ggml-base.dll").write_bytes(b"MZ")
    tries: list[Path] = []

    def delete_what_is_free(folder: Path, ignore_errors: bool = False) -> None:
        if folder == broken and len(tries) < 7:
            tries.append(folder)
        else:
            delete(folder, ignore_errors=ignore_errors)

    def rename_as_windows_does(path: Path, target: Path) -> Path:
        if target.exists():
            raise FileExistsError(17, "Cannot create a file when that file already exists", str(path))
        return rename(path, target)

    monkeypatch.setattr(shutil, "rmtree", delete_what_is_free)
    monkeypatch.setattr(Path, "rename", rename_as_windows_does)
    monkeypatch.setattr(chunked_file_downloader, "_SECONDS_BETWEEN_RENAMES", 0)

    run(job(web, tmp_path / "build"))

    assert len(tries) == 7
    assert sorted(path.name for path in broken.iterdir()) == ["ggml-base.dll", "ggml-vulkan.dll", "licences", "llama-server.exe"]


def test_new_files_that_stay_in_use_end_the_download_with_a_sentence_and_the_next_try_fetches_nothing_again(
    web: Web, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as patched, pytest.raises(InstallError, match="virus scanner or another program"):
        scanned(patched, times=math.inf)
        run(job(web, tmp_path / "build"))
    assert not (tmp_path / "build").exists()

    run(job(web, tmp_path / "build"))

    assert web.fetched == ["server.zip", "libraries.zip"] and (tmp_path / "build" / "llama-server.exe").is_file()


def test_a_download_that_waits_for_a_virus_scanner_can_be_paused(web: Web, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paused = threading.Event()
    scanned(monkeypatch, times=math.inf, meanwhile=paused.set)

    with pytest.raises(InstallError, match="stopped"):
        run(job(web, tmp_path / "build"), paused)

    assert sorted(path.name for path in tmp_path.rglob("*")) == ["downloads", "libraries.zip", "server.zip"]


def test_python_packages_land_beside_each_other_whether_built_or_as_source_and_without_the_parts_left_out(tmp_path: Path) -> None:
    web = Web({
        "torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl": zipped({"torch/__init__.py": b"", "torch/lib/torch_hip.dll": b"MZ"}),
        "rocm_sdk_core-7.2.1-py3-none-win_amd64.whl": zipped({
            "_rocm_sdk_core/bin/amdhip64_7.dll": b"MZ", "_rocm_sdk_core/lib/llvm/bin/clang.exe": b"MZ", "_rocm_sdk_core/lib/hiprtc.lib": b"!",
        }),
        "rocm-7.2.1.tar.gz": source_archive({"rocm-7.2.1/PKG-INFO": b"", "rocm-7.2.1/src/rocm_sdk/__init__.py": b"x = 1"}),
    })
    archives_of_it = tuple(web.archive(name) for name in web.files)
    run(ArchivesJob("live", archives_of_it, tmp_path / "amd", "torch/__init__.py", web, functools.partial(unpack, leave_out=("_rocm_sdk_core/lib/llvm/",))))

    assert sorted(path.name for path in (tmp_path / "amd").iterdir()) == ["_rocm_sdk_core", "rocm_sdk", "torch"]
    assert (tmp_path / "amd" / "rocm_sdk" / "__init__.py").read_bytes() == b"x = 1"
    assert (tmp_path / "amd" / "_rocm_sdk_core" / "lib" / "hiprtc.lib").is_file()
    assert not (tmp_path / "amd" / "_rocm_sdk_core" / "lib" / "llvm").exists()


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


def test_two_models_that_bring_the_same_part_at_the_same_time_fetch_it_once(web: Web, tmp_path: Path) -> None:
    ready: list[str] = []
    first, second = (job(web, tmp_path / "build", then=lambda name=name: ready.append(name)) for name in ("live text", "Urdu"))
    other = threading.Thread(target=run, args=(second,))

    def the_other_one_starts(name: str, piece: int) -> None:
        if (name, piece) == ("server.zip", 1) and other.ident is None:
            other.start()
            other.join(timeout=0.3)

    web.before_piece = the_other_one_starts
    run(first)
    other.join(timeout=10)

    assert web.fetched == ["server.zip", "libraries.zip"]
    assert sorted(ready) == ["Urdu", "live text"]


def test_a_download_that_waits_for_the_same_files_can_be_cancelled(web: Web, tmp_path: Path) -> None:
    cancelled = threading.Event()
    cancelled.set()
    waiting = job(web, tmp_path / "build")

    with archives._TURNS[waiting.target], pytest.raises(InstallError, match="stopped"):
        waiting.run(lambda _done, _total: None, cancelled, threading.Event())

    assert web.fetched == []


def test_cancelling_one_of_two_downloads_of_the_same_files_keeps_what_the_other_has_fetched(web: Web, tmp_path: Path) -> None:
    cancelled = job(web, tmp_path / "build")
    (tmp_path / "downloads").mkdir()
    (tmp_path / "downloads" / "server.zip").write_bytes(SERVER)

    with archives._TURNS[cancelled.target]:
        cancelled.discard()
    assert (tmp_path / "downloads" / "server.zip").is_file()

    cancelled.discard()
    assert list(tmp_path.iterdir()) == []


def test_large_zip_unpacks_in_parallel_with_nested_folders_leave_out_and_safe_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = {
        "pkg/bin/part1.dll": b"A" * 1_500_000 + b"END1",
        "pkg/bin/part2.dll": b"B" * 1_500_000 + b"END2",
        "pkg/data/sub/part3.bin": b"C" * 1_500_000 + b"END3",
        "pkg/licences/größe.txt": "ß".encode(),
        "skip/me/ignored.bin": b"X" * 100_000,
        "../../outside.txt": b"escaped?",
        "/abs/root.txt": b"rooted?",
        "C:\\drive\\letter.txt": b"driven?",
    }
    archive_path = tmp_path / "big.whl"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("pkg/empty_dir/", b"")
        for name, content in payloads.items():
            bundle.writestr(name, content)

    def forbid_extractall(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("expected parallel extraction for >= 4 MiB zip")

    monkeypatch.setattr(zipfile.ZipFile, "extractall", forbid_extractall)

    dest = tmp_path / "dest"
    unpack(archive_path, dest, leave_out=("skip/me/",))

    assert (dest / "pkg" / "bin" / "part1.dll").read_bytes() == payloads["pkg/bin/part1.dll"]
    assert (dest / "pkg" / "bin" / "part2.dll").read_bytes() == payloads["pkg/bin/part2.dll"]
    assert (dest / "pkg" / "data" / "sub" / "part3.bin").read_bytes() == payloads["pkg/data/sub/part3.bin"]
    assert (dest / "pkg" / "licences" / "größe.txt").read_text(encoding="utf-8") == "ß"
    assert (dest / "pkg" / "empty_dir").is_dir()
    assert not (dest / "skip").exists()
    assert not (tmp_path / "outside.txt").exists()
    assert not (tmp_path.parent / "outside.txt").exists()
    assert (dest / "outside.txt").read_bytes() == b"escaped?"
    assert (dest / "abs" / "root.txt").read_bytes() == b"rooted?"
    assert (dest / "drive" / "letter.txt").read_bytes() == b"driven?"


def test_pipelined_unpack_overlaps_with_subsequent_archive_download(web: Web, tmp_path: Path) -> None:
    unpack_started = threading.Event()
    second_download_started = threading.Event()

    def overlapping_unpack(archive: Path, folder: Path) -> None:
        if archive.name == "server.zip":
            unpack_started.set()
            assert second_download_started.wait(5), "second archive did not download while first unpacked"
        unpack(archive, folder)

    def on_piece(name: str, piece: int) -> None:
        if (name, piece) == ("libraries.zip", 0):
            second_download_started.set()
            assert unpack_started.wait(5), "first archive did not start unpacking while second downloaded"

    web.before_piece = on_piece
    run(job(web, tmp_path / "build", unpack=overlapping_unpack))

    assert (tmp_path / "build" / "llama-server.exe").is_file()
    assert (tmp_path / "build" / "ggml-vulkan.dll").is_file()


def test_three_or_more_small_archives_fetch_concurrently(tmp_path: Path) -> None:
    files = {
        "a.zip": zipped({"llama-server.exe": b"A" * 3_000}),
        "b.zip": zipped({"lib1.dll": b"B" * 3_000}),
        "c.zip": zipped({"lib2.dll": b"C" * 3_000}),
    }
    web = Web(files)
    barrier = threading.Barrier(len(files), timeout=5)
    web.before_piece = lambda _name, piece: barrier.wait() if piece == 0 else None

    seen = run(job(web, tmp_path / "build"))

    assert set(web.fetched) == set(files)
    assert seen == sorted(seen)
    total = sum(len(data) for data in files.values())
    assert seen[-1] == (total, total)
    assert sorted(path.name for path in (tmp_path / "build").iterdir()) == ["lib1.dll", "lib2.dll", "llama-server.exe"]
