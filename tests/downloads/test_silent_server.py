"""When a model's server sends nothing for about fifteen seconds, the window is told, and again once something comes.
Meanwhile the download keeps trying. Neither a slow line nor Skryb's own work passes for a silent server.

The real downloader, job, manager and hub against a stand-in for the server.
"""

import os
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import DownloadProgressEvent
from skryb.downloads import chunked_file_downloader
from skryb.downloads.chunked_file_downloader import ChunkedFileDownloader, HeadResult
from skryb.downloads.download_manager import DownloadHandle, DownloadManager
from skryb.downloads.hf_repo_resolver import ResolvedFile
from skryb.downloads.model_download_job import ModelDownloadJob
from skryb.downloads.state import DownloadState
from skryb.ui.event_hub import EventHub

FILES = {"config.json": b'{"model_type": "example"}', "model.safetensors": bytes(range(256)) * 8192}
TOTAL = sum(map(len, FILES.values()))
MODEL = "phonon-2.5-english"


class Server:
    """Answers and sends at once, except while it is silent."""

    def __init__(self) -> None:
        self.speaks = threading.Event()
        self.speaks.set()
        self.goes_silent_after: int | None = None
        self.sent = 0
        self._turn = threading.Lock()

    def head(self, url: str) -> HeadResult:
        self._wait_until_it_speaks()
        return HeadResult(content_length=len(FILES[url]), etag="v1", accept_ranges="bytes")

    def stream_range(self, url: str, start: int, end: int) -> Iterator[bytes]:
        for at in range(start, end + 1, 16_384):
            with self._turn:
                if self.goes_silent_after is not None and self.sent >= self.goes_silent_after:
                    self.goes_silent_after = None
                    self.speaks.clear()
            self._wait_until_it_speaks()
            piece = FILES[url][at:min(at + 16_384, end + 1)]
            with self._turn:
                self.sent += len(piece)
            yield piece

    def get_full(self, url: str) -> bytes:
        raise AssertionError("it can send ranges")

    def _wait_until_it_speaks(self) -> None:
        assert self.speaks.wait(20), "nobody made it speak again"


class Desk:
    """The app's download manager and what its window knows of the download."""

    def __init__(self, models_dir: Path) -> None:
        self.server = Server()
        self.models_dir = models_dir
        bus = SimpleEventBus()
        self._hub = EventHub(bus)
        self.manager = DownloadManager(event_bus=bus)

    def download(self, *names: str) -> DownloadHandle:
        return self.manager.enqueue(ModelDownloadJob(
            job_id=MODEL, repo_id="example/phonon", commit_sha="c0mm1t", models_dir=self.models_dir,
            files=[ResolvedFile(name, len(FILES[name]), name) for name in names or FILES],
            file_downloader=ChunkedFileDownloader(http=self.server),
        ))

    def shown(self) -> dict[str, object]:
        return self._hub.download_of(MODEL) or {}


def until(happened: Callable[[], object]) -> None:
    deadline = time.monotonic() + 15
    while not happened():
        assert time.monotonic() < deadline, "it never happened"
        time.sleep(0.005)


@pytest.fixture
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Desk]:
    monkeypatch.setattr(chunked_file_downloader, "_CHECKPOINT_SECONDS", 0.03)  # so that fifteen seconds take a fifth of one
    built = Desk(tmp_path / "models")
    yield built
    built.server.speaks.set()
    built.manager.shutdown()


@pytest.mark.parametrize("sent_before", [0, 1_000_000], ids=["before its first answer", "in the middle of a file"])
def test_the_window_knows_when_the_server_stops_sending_and_when_it_goes_on(
    desk: Desk, monkeypatch: pytest.MonkeyPatch, sent_before: int,
) -> None:
    if sent_before:
        desk.server.goes_silent_after = sent_before
    else:
        desk.server.speaks.clear()

    handle = desk.download()
    until(lambda: desk.shown().get("silent"))
    waiting = desk.shown()
    monkeypatch.setattr(chunked_file_downloader, "_CHECKPOINT_SECONDS", 1.0)  # leaves time to look before it is silent again
    desk.server.goes_silent_after = desk.server.sent + 500_000
    desk.server.speaks.set()
    until(lambda: desk.shown()["silent"] is False)
    went_on = desk.shown()
    until(lambda: desk.server.goes_silent_after is None)
    desk.server.speaks.set()
    until(lambda: handle.state() is DownloadState.COMPLETED)

    came = waiting.pop("bytes_done")
    assert waiting == {"state": "downloading", "bytes_total": TOTAL, "minutes_left": None, "silent": True, "error": ""}
    assert sent_before <= came < went_on["bytes_done"] <= TOTAL
    snapshot = desk.models_dir / "models--example--phonon" / "snapshots" / "c0mm1t"
    assert {path.name: path.read_bytes() for path in snapshot.iterdir()} == FILES


def test_a_download_that_goes_on_after_a_pause_keeps_what_it_has_on_show_while_the_server_is_silent(desk: Desk) -> None:
    desk.server.goes_silent_after = 1_000_000
    handle = desk.download("model.safetensors")
    until(lambda: desk.shown().get("silent"))
    handle.pause()
    desk.server.speaks.set()
    until(lambda: handle.state() is DownloadState.PAUSED)
    before = desk.shown()

    desk.server.speaks.clear()
    handle.resume()
    until(lambda: desk.shown().get("silent"))
    waiting = desk.shown()
    desk.server.speaks.set()
    until(lambda: handle.state() is DownloadState.COMPLETED)

    assert (before["state"], before["silent"]) == ("paused", False)
    assert waiting["bytes_done"] == before["bytes_done"]


def test_the_server_is_not_blamed_while_a_virus_scanner_holds_up_a_finished_file(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    replace, looks = os.replace, iter([True, True])

    def refuse_twice(source: Path, target: Path) -> None:
        if Path(source).name == "config.json.part" and next(looks, False):
            raise PermissionError(13, "The process cannot access the file", str(source))
        replace(source, target)

    monkeypatch.setattr(os, "replace", refuse_twice)
    shown: list[object] = []

    handle = desk.download()
    until(lambda: shown.append(desk.shown().get("silent")) or handle.state() is DownloadState.COMPLETED)

    assert len(shown) > 50 and True not in shown


class _Told:
    """A download that tells the manager these numbers and nothing else."""

    job_id = MODEL
    total_bytes = 1_000

    def __init__(self, *numbers: int) -> None:
        self._numbers = numbers

    def run(self, on_progress: Callable[[int, int], None], cancel_event: threading.Event, pause_event: threading.Event) -> None:
        for number in self._numbers:
            on_progress(number, self.total_bytes)

    def discard(self) -> None:
        raise AssertionError("nobody cancelled it")


@pytest.mark.parametrize(("numbers", "told"), [
    # Six times nothing new is twelve seconds, and the seventh makes fourteen. However long it lasts, it is told once.
    ([300] + [300] * 6 + [400] + [400] * 500 + [500], [(300, False), (400, False), (400, True), (500, False)]),
    ([0] * 7 + [10], [(0, True), (10, False)]),
    ([at for at in range(100, 1_000, 100) for _ in range(4)], [(at, False) for at in range(100, 1_000, 100)]),
], ids=["in the middle", "before the first byte", "it never waits long"])
def test_seven_reports_without_a_byte_are_a_silent_server(numbers: list[int], told: list[tuple[int, bool]]) -> None:
    bus, heard = SimpleEventBus(), []
    bus.subscribe(DownloadProgressEvent, lambda event: heard.append((event.bytes_done, event.silent)))
    manager = DownloadManager(event_bus=bus)

    handle = manager.enqueue(_Told(*numbers))
    until(lambda: handle.state() is DownloadState.COMPLETED)
    manager.shutdown()

    assert heard == told
