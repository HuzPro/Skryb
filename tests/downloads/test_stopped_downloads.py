"""Cancel gives the room back; whatever else stops a download leaves its pieces, and the next try goes on from them.
One that the disk has no room for stops at once and says so.

The real downloader, job and manager against a stand-in for the server, which slows to a drip partway through.
"""

import errno
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import DownloadFailedEvent
from skryb.downloads import chunked_file_downloader
from skryb.downloads.chunked_file_downloader import ChunkedFileDownloader, HeadResult
from skryb.downloads.download_manager import DownloadHandle, DownloadManager
from skryb.downloads.hf_repo_resolver import ResolvedFile, ResolvedRepo
from skryb.downloads.model_download_job import ModelDownloadJob
from skryb.downloads.state import DownloadState
from skryb.transcription.hf_model_manager import HuggingFaceModelManager
from skryb.transcription.model_info import ModelInfo
from tests.fakes.licensing import AllowAllLicensePolicy
from tests.fakes.links import move_behind_a_link
from tests.fakes.locked_files import scan_new_files

FILES = {
    "config.json": b'{"model_type": "example"}',
    "model-00001-of-00002.safetensors": bytes(range(256)) * 4096,
    "model-00002-of-00002.safetensors": bytes(reversed(range(256))) * 4096,
}
TOTAL = sum(map(len, FILES.values()))
FIRST_SHARD_AND_SOME = len(FILES["config.json"]) + len(FILES["model-00001-of-00002.safetensors"]) + 300_000


class Server:
    def __init__(self) -> None:
        self.sent = 0
        self.drips_after: int | None = FIRST_SHARD_AND_SOME
        self.hangs_up = False
        self.fills_the_disk = False

    def head(self, url: str) -> HeadResult:
        return HeadResult(content_length=len(FILES[url]), etag="v1", accept_ranges="bytes")

    def stream_range(self, url: str, start: int, end: int) -> Iterator[bytes]:
        while start <= end:
            dripping = self.drips_after is not None and self.sent >= self.drips_after
            if dripping:
                time.sleep(0.002)
                if self.hangs_up:
                    raise requests.exceptions.ChunkedEncodingError("The connection was closed.")
                if self.fills_the_disk:  # as writing the piece would
                    raise OSError(errno.ENOSPC, "No space left on device")
            piece = FILES[url][start:min(end + 1, start + (1 if dripping else 16_384))]
            start += len(piece)
            self.sent += len(piece)
            yield piece

    def get_full(self, url: str) -> bytes:
        raise AssertionError("it can send ranges")


class Desk:
    """One run of the app: its download manager, and the models folder every run shares."""

    def __init__(self, models_dir: Path, server: Server) -> None:
        self.models_dir = models_dir
        self.server = server
        self.failures: list[str] = []
        self.retry_delays: tuple[float, ...] = ()
        bus = SimpleEventBus()
        bus.subscribe(DownloadFailedEvent, lambda event: self.failures.append(event.error))  # type: ignore[attr-defined]
        self.manager = DownloadManager(event_bus=bus)

    def download(
        self, post_install: Callable[[Path], None] = lambda _snapshot: None, model: str = "asr",
    ) -> DownloadHandle:
        return self.manager.enqueue(ModelDownloadJob(
            job_id=f"example-{model}", repo_id=f"example/{model}", commit_sha="c0mm1t",
            files=[ResolvedFile(name, len(data), name) for name, data in FILES.items()], models_dir=self.models_dir,
            file_downloader=ChunkedFileDownloader(http=self.server, retry_delays=self.retry_delays),
            post_install=post_install, others_to_come=lambda: self.manager.others_to_come(f"example-{model}"),
        ))

    def halfway(self) -> DownloadHandle:
        """A download with its first shard finished and the second begun."""
        handle = self.download()
        until(lambda: handle.stats().bytes_done >= FIRST_SHARD_AND_SOME)
        assert self.on_disk() > 0
        return handle

    def on_disk(self) -> int:
        return sum(1 for path in self.models_dir.rglob("*"))


def until(happened: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not happened():
        assert time.monotonic() < deadline, "it never happened"
        time.sleep(0.005)


@pytest.fixture
def desk(tmp_path: Path) -> Iterator[Desk]:
    built = Desk(tmp_path / "models", Server())
    yield built
    built.manager.shutdown()


@pytest.fixture(params=[False, True], ids=["undisturbed", "while a virus scanner looks at every file"])
def others_look(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, desk: Desk) -> Callable[[], None]:
    """From when a test calls it, another program does or doesn't have each file of the download open for a moment."""
    return lambda: scan_new_files(monkeypatch, *desk.models_dir.rglob("*")) if request.param else None


def _pause(desk: Desk, handle: DownloadHandle) -> DownloadState:
    handle.pause()
    return DownloadState.PAUSED


def _lose_the_connection(desk: Desk, handle: DownloadHandle) -> DownloadState:
    desk.server.hangs_up = True
    return DownloadState.FAILED


def _fill_the_disk(desk: Desk, handle: DownloadHandle) -> DownloadState:
    desk.server.fills_the_disk = True
    return DownloadState.FAILED


def _quit(desk: Desk, handle: DownloadHandle) -> DownloadState:
    desk.manager.shutdown()
    return DownloadState.PAUSED


@pytest.mark.parametrize("stop_first", [None, _pause, _lose_the_connection])
def test_cancelling_a_download_running_paused_or_failed_leaves_nothing_of_it_on_the_disk(
    desk: Desk, others_look: Callable[[], None], stop_first: Callable[[Desk, DownloadHandle], DownloadState] | None,
) -> None:
    handle = desk.halfway()
    if stop_first is not None:
        stopped = stop_first(desk, handle)
        until(lambda: handle.state() is stopped)
        assert desk.on_disk() > 0
    others_look()

    handle.cancel()

    until(lambda: handle.state() is DownloadState.CANCELLED)
    assert desk.on_disk() == 0


@pytest.mark.parametrize("stop", [_pause, _lose_the_connection, _fill_the_disk, _quit])
def test_a_download_stopped_any_other_way_goes_on_from_where_it_was_even_after_a_restart(
    desk: Desk, stop: Callable[[Desk, DownloadHandle], DownloadState],
) -> None:
    handle = desk.halfway()
    stopped = stop(desk, handle)
    until(lambda: handle.state() is stopped)
    brought = handle.stats().bytes_done

    server = Server()
    server.drips_after = None
    restarted = Desk(desk.models_dir, server)
    again = restarted.download()

    until(lambda: again.state() is DownloadState.COMPLETED)
    restarted.manager.shutdown()
    assert server.sent == TOTAL - brought
    snapshot = desk.models_dir / "models--example--asr" / "snapshots" / "c0mm1t"
    assert {path.name: path.read_bytes() for path in snapshot.iterdir()} == FILES


def test_nothing_more_is_fetched_after_a_click_on_pause_while_the_disk_is_still_busy_with_what_has_come(
    desk: Desk, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(chunked_file_downloader, "_CHECKPOINT_SECONDS", 0.01)
    handle = desk.halfway()
    busy, free, to_disk = threading.Event(), threading.Event(), os.fsync
    monkeypatch.setattr(os, "fsync", lambda file: (busy.set(), free.wait(10), to_disk(file)))
    assert busy.wait(10)

    handle.pause()
    desk.server.drips_after = None  # the rest would come in an instant
    time.sleep(0.3)
    sent = desk.server.sent
    free.set()

    until(lambda: handle.state() is DownloadState.PAUSED)
    assert sent < TOTAL - 500_000


def test_a_cancelled_download_can_be_started_again_from_the_beginning(desk: Desk) -> None:
    handle = desk.halfway()
    handle.cancel()
    until(lambda: handle.state() is DownloadState.CANCELLED)

    desk.server.sent, desk.server.drips_after = 0, None
    again = desk.download()

    until(lambda: again.state() is DownloadState.COMPLETED)
    assert desk.server.sent == TOTAL


def test_a_download_cancelled_while_the_model_is_being_prepared_leaves_nothing_either(
    desk: Desk, others_look: Callable[[], None],
) -> None:
    desk.server.drips_after = None
    preparing, cancelled = threading.Event(), threading.Event()

    def prepare(snapshot: Path) -> None:
        (snapshot / "packed.bin").write_bytes(b"packed")
        preparing.set()
        cancelled.wait(10)

    handle = desk.download(post_install=prepare)
    assert preparing.wait(10)
    others_look()
    handle.cancel()
    cancelled.set()

    until(lambda: handle.state() is DownloadState.CANCELLED)
    assert desk.on_disk() == 0


@pytest.mark.parametrize("on_another_drive", [False, True])
def test_cancelling_a_newer_version_keeps_the_one_already_here(desk: Desk, tmp_path: Path, on_another_drive: bool) -> None:
    repo = desk.models_dir / "models--example--asr"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("0lder")
    (repo / "snapshots" / "0lder").mkdir(parents=True)
    (repo / "snapshots" / "0lder" / "model.safetensors").write_bytes(b"older")
    if on_another_drive:
        move_behind_a_link(repo, tmp_path / "other drive")

    handle = desk.halfway()
    handle.cancel()

    until(lambda: handle.state() is DownloadState.CANCELLED)
    assert sorted(path.relative_to(repo).as_posix() for path in repo.rglob("*") if path.is_file()) == [
        "refs/main", "snapshots/0lder/model.safetensors",
    ]


def test_cancelling_the_large_form_of_a_model_keeps_the_small_one_that_is_complete_in_the_same_folder(
    desk: Desk, others_look: Callable[[], None],
) -> None:
    large = ModelInfo(name="large", size_mb=2, description="Example", repo_id="example/asr", compatible_engines=("asr",))
    small = replace(large, name="small", weights="small.gguf")
    snapshot = desk.models_dir / "models--example--asr" / "snapshots" / "c0mm1t"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_bytes(FILES["config.json"])
    (snapshot / small.weights).write_bytes(b"small")
    (snapshot.parents[1] / "refs").mkdir()
    (snapshot.parents[1] / "refs" / "main").write_text("c0mm1t")
    files = [ResolvedFile(name, len(data), name) for name, data in FILES.items()]
    models = HuggingFaceModelManager(
        desk.models_dir, desk.manager, models={info.name: info for info in (large, small)},
        resolver=SimpleNamespace(resolve=lambda *_asked: ResolvedRepo("", "c0mm1t", files)),  # type: ignore[arg-type]
        file_downloader=ChunkedFileDownloader(http=desk.server), license_policy=AllowAllLicensePolicy(),
    )

    handle = models.download(large.name)
    until(lambda: handle.stats().bytes_done >= FIRST_SHARD_AND_SOME)
    others_look()
    handle.cancel()

    until(lambda: handle.state() is DownloadState.CANCELLED)
    assert {path.name for path in snapshot.iterdir()} == {"config.json", small.weights}
    assert models.is_installed(small.name)


def test_cancelling_a_download_of_a_model_that_was_here_all_along_keeps_it(desk: Desk) -> None:
    desk.server.drips_after = None
    first = desk.download()
    until(lambda: first.state() is DownloadState.COMPLETED)
    checking, cancelled = threading.Event(), threading.Event()

    again = desk.download(post_install=lambda _snapshot: (checking.set(), cancelled.wait(10)))  # type: ignore[arg-type,return-value]
    assert checking.wait(10)
    again.cancel()
    cancelled.set()

    until(lambda: again.state() is DownloadState.CANCELLED)
    snapshot = desk.models_dir / "models--example--asr" / "snapshots" / "c0mm1t"
    assert {path.name for path in snapshot.iterdir()} == set(FILES)


def _leave_free(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda _folder: SimpleNamespace(free=free))


def test_a_disk_that_fills_up_stops_the_download_at_once_and_says_what_to_do(desk: Desk) -> None:
    desk.retry_delays = (60.0,)
    handle = desk.halfway()

    desk.server.fills_the_disk = True

    until(lambda: desk.failures != [])
    assert handle.state() is DownloadState.FAILED
    assert desk.failures == ["The disk is full. Free up some space, then try again."]


def test_a_download_that_loses_its_connection_says_so_in_plain_words(desk: Desk) -> None:
    handle = desk.halfway()

    _lose_the_connection(desk, handle)

    until(lambda: desk.failures != [])
    assert desk.failures == ["Skryb couldn't reach the internet. Check your connection, then try again."]


def test_a_second_download_that_fits_only_without_the_first_is_refused_until_the_first_is_out_of_its_way(
    desk: Desk, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = desk.halfway()
    _leave_free(monkeypatch, TOTAL + 100_000)

    second = desk.download(model="diarizer")

    until(lambda: desk.failures != [])
    assert second.state() is DownloadState.FAILED and first.state() is DownloadState.DOWNLOADING
    assert desk.failures[0].endswith(
        f"at {desk.models_dir} once the other downloads are in. Free up some space, then try again."
    )
    first.pause()
    until(lambda: first.state() is DownloadState.PAUSED)
    desk.server.drips_after = None
    again = desk.download(model="diarizer")
    until(lambda: again.state() is DownloadState.COMPLETED)


@pytest.mark.parametrize(("missing_room", "ends"), [(0, DownloadState.COMPLETED), (1, DownloadState.FAILED)])
def test_a_download_going_on_needs_room_only_for_what_has_not_come_yet(
    desk: Desk, monkeypatch: pytest.MonkeyPatch, missing_room: int, ends: DownloadState,
) -> None:
    handle = desk.halfway()
    handle.pause()
    until(lambda: handle.state() is DownloadState.PAUSED)
    _leave_free(monkeypatch, TOTAL - handle.stats().bytes_done - missing_room)
    desk.server.drips_after = None

    again = desk.download()

    until(lambda: again.state() is ends)
    assert desk.on_disk() > 0
