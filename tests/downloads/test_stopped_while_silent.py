"""Pause, Cancel and closing Skryb don't wait for a server that has gone silent, however long it stays so.

The real downloader, its real connections, job and manager, against a server on this PC that stops speaking.
"""

import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests

from skryb.core.event_bus import SimpleEventBus
from skryb.downloads.chunked_file_downloader import ChunkedFileDownloader
from skryb.downloads.download_manager import DownloadHandle, DownloadManager
from skryb.downloads.hf_repo_resolver import ResolvedFile
from skryb.downloads.model_download_job import ModelDownloadJob
from skryb.downloads.requests_http_client import RequestsHttpClient
from skryb.downloads.state import DownloadState

MODEL = bytes(range(256)) * 16_384
A_NEWER_MODEL = MODEL[::-1]
CONNECTIONS = 8
# In seconds. It takes a tenth of one, but a busy machine can stall. The server stays silent for a minute.
AT_ONCE = 5


class Server(ThreadingHTTPServer):
    """Goes silent at one place in what it says, and keeps the connection open."""

    daemon_threads, block_on_close = True, False

    def __init__(self, silent_at: str) -> None:
        super().__init__(("127.0.0.1", 0), _Answers)
        self.model = MODEL
        self.asked_for: list[int] = []
        self.speaks = threading.Event()
        self.silent_at = silent_at
        self._waiting: list[None] = []

    def goes_silent(self, here: str) -> bool:
        if here != self.silent_at or self.speaks.is_set():
            return False
        self._waiting.append(None)
        return True

    def is_silent(self) -> bool:
        return len(self._waiting) == (1 if self.silent_at == "before its first answer" else CONNECTIONS)

    def handle_error(self, request: object, client_address: object) -> None:
        """Nobody listens any more to what it goes on with."""


class _Answers(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: Server

    def do_HEAD(self) -> None:
        self._maybe_wait("before its first answer")
        self._begin(200, len(self.server.model))

    def do_GET(self) -> None:
        start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
        piece = self.server.model[start : end + 1]
        self.server.asked_for.append(len(piece))
        if self.server.goes_silent("until the next try"):
            self.close_connection = True
            return
        self._maybe_wait("before a piece")
        self._begin(206, len(piece))
        self.wfile.write(piece[: len(piece) // 2])
        self._maybe_wait("in the middle of a piece")
        self.wfile.write(piece[len(piece) // 2 :])

    def _maybe_wait(self, here: str) -> None:
        if self.server.goes_silent(here):
            self.server.speaks.wait(60)

    def _begin(self, status: int, length: int) -> None:
        self.send_response(status)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass


class Desk:
    """One run of the app. The models folder is every run's."""

    def __init__(self, models_dir: Path, server: Server) -> None:
        self.manager = DownloadManager(event_bus=SimpleEventBus())
        self._job = ModelDownloadJob(
            job_id="example", repo_id="example/asr", commit_sha="c0mm1t", models_dir=models_dir,
            files=[ResolvedFile("model.safetensors", len(MODEL), f"http://127.0.0.1:{server.server_port}/model")],
            file_downloader=ChunkedFileDownloader(RequestsHttpClient(requests.Session()), CONNECTIONS, retry_delays=(60.0,)),
        )

    def download(self) -> DownloadHandle:
        return self.manager.enqueue(self._job)


def until(happened: Callable[[], bool]) -> float:
    """How many seconds it took."""
    began = time.monotonic()
    while not happened():
        assert time.monotonic() < began + 20, "it never happened"
        time.sleep(0.005)
    return time.monotonic() - began


@pytest.fixture(params=["before its first answer", "before a piece", "in the middle of a piece", "until the next try"])
def server(request: pytest.FixtureRequest) -> Iterator[Server]:
    with Server(request.param) as built:
        threading.Thread(target=built.serve_forever, daemon=True).start()
        yield built
        built.speaks.set()
        built.shutdown()


@pytest.fixture
def download(tmp_path: Path, server: Server) -> tuple[Desk, DownloadHandle, int]:
    """A download whose server has gone silent, and how much it has brought until then."""
    desk = Desk(tmp_path, server)
    handle = desk.download()
    brought = len(MODEL) // 2 if server.silent_at == "in the middle of a piece" else 0
    until(lambda: server.is_silent() and handle.stats().bytes_done == brought)
    return desk, handle, brought


@pytest.mark.parametrize("by", ["a click on Pause", "closing Skryb"])
def test_a_download_stops_at_once_while_its_server_is_silent_and_later_goes_on_from_there(
    tmp_path: Path, server: Server, download: tuple[Desk, DownloadHandle, int], by: str,
) -> None:
    desk, handle, brought = download

    (handle.pause if by == "a click on Pause" else desk.manager.shutdown)()
    seconds = until(lambda: handle.state() is DownloadState.PAUSED)

    server.asked_for.clear()
    server.speaks.set()  # to the connections of before as well, which nobody waits for any more
    if by == "a click on Pause":
        handle.resume()
    else:
        handle = Desk(tmp_path, server).download()
    until(lambda: handle.state() is DownloadState.COMPLETED)
    assert seconds < AT_ONCE
    assert sum(server.asked_for) == len(MODEL) - brought
    assert handle.stats().bytes_done == len(MODEL)
    assert [path.read_bytes() for path in tmp_path.rglob("model*") if path.is_file()] == [MODEL]


def test_a_download_is_cancelled_at_once_while_its_server_is_silent_and_nothing_of_it_stays_or_comes_back(
    tmp_path: Path, server: Server, download: tuple[Desk, DownloadHandle, int],
) -> None:
    desk, handle, _brought = download

    handle.cancel()
    seconds = until(lambda: handle.state() is DownloadState.CANCELLED)
    left = list(tmp_path.iterdir())

    server.model = A_NEWER_MODEL
    server.speaks.set()  # what the connections of before still get is of the older one
    again = desk.download()
    until(lambda: again.state() is DownloadState.COMPLETED)
    assert seconds < AT_ONCE
    assert left == []
    assert [path.read_bytes() for path in tmp_path.rglob("model*") if path.is_file()] == [A_NEWER_MODEL]
