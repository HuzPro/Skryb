import math
import os
import stat
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from skryb.downloads import chunked_file_downloader
from skryb.downloads.chunked_file_downloader import (
    ChunkedFileDownloader,
    FileDownloadError,
    FileDownloadPlan,
)
from skryb.downloads.sidecar import Sidecar
from skryb.downloads.state import ChunkState


@dataclass
class _HeadResult:
    content_length: int
    etag: str | None
    accept_ranges: str | None


class _FakeHttpClient:
    """Stub for the HTTP client - we don't exercise requests directly here."""

    def __init__(self, head: _HeadResult, bodies: dict[tuple[int, int], bytes]) -> None:
        self.head_response = head
        self._bodies = bodies
        self.range_calls: list[tuple[int, int]] = []
        self.full_calls: list[str] = []

    def head(self, url: str) -> _HeadResult:
        return self.head_response

    def get_range(self, url: str, start: int, end: int) -> bytes:
        self.range_calls.append((start, end))
        return self._bodies[(start, end)]

    def stream_range(self, url: str, start: int, end: int):
        self.range_calls.append((start, end))
        # Yield in two pieces so tests exercise the streaming path
        data = self._bodies[(start, end)]
        mid = max(len(data) // 2, 1)
        yield data[:mid]
        yield data[mid:]

    def get_full(self, url: str) -> bytes:
        self.full_calls.append(url)
        # Assemble full body from ranges if possible, else sum of all body slices.
        # For tests we pass a single (0, total-1) key.
        total = self.head_response.content_length
        return self._bodies[(0, total - 1)]


def _make_plan(tmp_path: Path, size: int = 4000) -> FileDownloadPlan:
    return FileDownloadPlan(
        url="https://example.com/file.bin",
        target=tmp_path / "file.bin",
        expected_size=size,
    )


@pytest.fixture(autouse=True)
def _synthetic_small_multi_chunk(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the existing 1 KB-4 KB synthetic tests exercising multi-chunk logic."""
    if request.cls is not TestSmallFileFastPathAndScaling:
        monkeypatch.setattr(chunked_file_downloader, "_MIN_CHUNK_BYTES", 0)


class TestChunkedFileDownloaderHappyPath:
    def test_should_write_full_file_with_multi_chunk(self, tmp_path):
        size = 4000
        body = bytes(range(256)) * (size // 256) + b"Z" * (size % 256)
        assert len(body) == size
        chunk_size = size // 4
        bodies = {
            (0, chunk_size - 1): body[0:chunk_size],
            (chunk_size, 2 * chunk_size - 1): body[chunk_size : 2 * chunk_size],
            (2 * chunk_size, 3 * chunk_size - 1): body[2 * chunk_size : 3 * chunk_size],
            (3 * chunk_size, size - 1): body[3 * chunk_size : size],
        }
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag='"abc"', accept_ranges="bytes"),
            bodies=bodies,
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4)

        downloader.download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        target = tmp_path / "file.bin"
        assert target.exists()
        assert target.read_bytes() == body
        assert len(http.range_calls) == 4
        # Sidecar removed after successful completion
        assert not (tmp_path / "file.bin.part").exists()
        assert not (tmp_path / "file.bin.part.meta").exists()

    def test_should_aggregate_progress_across_chunks(self, tmp_path):
        size = 1000
        body = b"A" * size
        bodies = {
            (0, 249): body[0:250],
            (250, 499): body[250:500],
            (500, 749): body[500:750],
            (750, 999): body[750:1000],
        }
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag=None, accept_ranges="bytes"),
            bodies=bodies,
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4)
        received: list[int] = []

        downloader.download(
            plan=_make_plan(tmp_path, size),
            on_progress=received.append,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert sum(received) == size


class TestChunkedFileDownloaderSingleConnectionFallback:
    def test_should_fall_back_to_full_get_when_accept_ranges_missing(self, tmp_path):
        size = 1000
        body = b"X" * size
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag=None, accept_ranges=None),
            bodies={(0, size - 1): body},
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4)

        downloader.download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert (tmp_path / "file.bin").read_bytes() == body
        assert http.full_calls == ["https://example.com/file.bin"]
        assert http.range_calls == []


class TestChunkedFileDownloaderResume:
    def test_should_resume_from_sidecar_and_not_refetch_completed_chunks(self, tmp_path):
        size = 1000
        body = b"R" * size
        # Seed the .part file with the first half already downloaded
        part = tmp_path / "file.bin.part"
        part.write_bytes(body[:500] + b"\x00" * 500)
        meta = tmp_path / "file.bin.part.meta"
        Sidecar(
            url="https://example.com/file.bin",
            etag='"same"',
            content_length=size,
            chunks=[
                ChunkState(index=0, start=0, end=249, bytes_done=250),
                ChunkState(index=1, start=250, end=499, bytes_done=250),
                ChunkState(index=2, start=500, end=749, bytes_done=0),
                ChunkState(index=3, start=750, end=999, bytes_done=0),
            ],
        ).save(meta)

        bodies = {
            (500, 749): body[500:750],
            (750, 999): body[750:1000],
        }
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag='"same"', accept_ranges="bytes"),
            bodies=bodies,
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4)

        downloader.download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        # Only the two incomplete chunks were fetched
        assert set(http.range_calls) == {(500, 749), (750, 999)}
        assert (tmp_path / "file.bin").read_bytes() == body

    def test_a_download_picked_up_again_goes_on_from_where_it_was_and_ends_at_the_whole_file(self, tmp_path):
        size = 1000
        body = b"R" * size
        (tmp_path / "file.bin.part").write_bytes(body[:600] + b"\x00" * 400)
        Sidecar(
            url="https://example.com/file.bin",
            etag='"same"',
            content_length=size,
            chunks=[
                ChunkState(index=0, start=0, end=499, bytes_done=500),
                ChunkState(index=1, start=500, end=999, bytes_done=100),
            ],
        ).save(tmp_path / "file.bin.part.meta")
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag='"same"', accept_ranges="bytes"),
            bodies={(600, 999): body[600:]},
        )
        reports: list[int] = []

        ChunkedFileDownloader(http=http, n_chunks=2).download(
            plan=_make_plan(tmp_path, size),
            on_progress=reports.append,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert reports[0] == 600
        assert sum(reports) == size

    def test_should_restart_when_etag_changed(self, tmp_path):
        size = 1000
        part = tmp_path / "file.bin.part"
        part.write_bytes(b"O" * 500 + b"\x00" * 500)
        meta = tmp_path / "file.bin.part.meta"
        Sidecar(
            url="https://example.com/file.bin",
            etag='"old"',
            content_length=size,
            chunks=[
                ChunkState(index=0, start=0, end=499, bytes_done=500),
                ChunkState(index=1, start=500, end=999, bytes_done=0),
            ],
        ).save(meta)

        body = b"N" * size
        bodies = {
            (0, 249): body[0:250],
            (250, 499): body[250:500],
            (500, 749): body[500:750],
            (750, 999): body[750:1000],
        }
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag='"new"', accept_ranges="bytes"),
            bodies=bodies,
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4)

        downloader.download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        # ETag drift → full refetch of all four chunks
        assert len(http.range_calls) == 4
        assert (tmp_path / "file.bin").read_bytes() == body


class TestChunkedFileDownloaderPause:
    def test_should_leave_sidecar_intact_when_paused(self, tmp_path):
        size = 1000
        body = b"P" * size
        bodies = {
            (0, 249): body[0:250],
            (250, 499): body[250:500],
            (500, 749): body[500:750],
            (750, 999): body[750:1000],
        }
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag=None, accept_ranges="bytes"),
            bodies=bodies,
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4)
        pause = threading.Event()
        pause.set()

        with pytest.raises(FileDownloadError):
            downloader.download(
                plan=_make_plan(tmp_path, size),
                on_progress=lambda n: None,
                cancel_event=threading.Event(),
                pause_event=pause,
            )

        assert (tmp_path / "file.bin.part.meta").exists()
        assert not (tmp_path / "file.bin").exists()

    def test_nothing_is_written_to_the_disk_before_it_has_arrived(self, tmp_path):
        http = _FakeHttpClient(
            head=_HeadResult(content_length=1000, etag=None, accept_ranges="bytes"), bodies={},
        )
        pause = threading.Event()
        pause.set()

        with pytest.raises(FileDownloadError, match="Paused"):
            ChunkedFileDownloader(http=http, n_chunks=4).download(
                plan=_make_plan(tmp_path, 1000),
                on_progress=lambda n: None,
                cancel_event=threading.Event(),
                pause_event=pause,
            )

        part = (tmp_path / "file.bin.part").stat()
        assert part.st_size == 0
        if os.name == "nt":  # or Windows fills the gap before each range with zeros
            assert part.st_file_attributes & stat.FILE_ATTRIBUTE_SPARSE_FILE

    def test_a_disk_without_room_for_the_file_is_noticed_before_anything_is_downloaded(self, tmp_path, monkeypatch):
        monkeypatch.setattr(chunked_file_downloader.shutil, "disk_usage", lambda _folder: SimpleNamespace(free=999))
        http = _FakeHttpClient(
            head=_HeadResult(content_length=1000, etag=None, accept_ranges="bytes"), bodies={},
        )

        with pytest.raises(OSError, match="No space left on device"):
            ChunkedFileDownloader(http=http, n_chunks=4).download(
                plan=_make_plan(tmp_path, 1000),
                on_progress=lambda n: None,
                cancel_event=threading.Event(),
                pause_event=threading.Event(),
            )

        assert http.range_calls == []


class TestChunkedFileDownloaderSizeMismatch:
    def test_should_raise_when_final_size_does_not_match(self, tmp_path):
        size = 1000
        body = b"M" * (size - 100)  # deliberately short
        bodies = {
            (0, 249): body[0:250],
            (250, 499): body[250:500],
            (500, 749): body[500:750],
            (750, 999): body[750:900],
        }
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag=None, accept_ranges="bytes"),
            bodies=bodies,
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4, retry_delays=())

        with pytest.raises(FileDownloadError):
            downloader.download(
                plan=_make_plan(tmp_path, size),
                on_progress=lambda n: None,
                cancel_event=threading.Event(),
                pause_event=threading.Event(),
            )


class _MidStreamFailingHttpClient:
    """First call to a specific chunk yields one piece, then raises. Then a healthy fallback."""

    def __init__(
        self,
        head: _HeadResult,
        bodies: dict[tuple[int, int], bytes],
        failing_range: tuple[int, int],
    ) -> None:
        self.head_response = head
        self._bodies = bodies
        self._failing_range = failing_range
        self._failed_once = False
        self.range_calls: list[tuple[int, int]] = []

    def head(self, url):
        return self.head_response

    def stream_range(self, url, start, end):
        self.range_calls.append((start, end))
        data = self._bodies[(start, end)]
        mid = max(len(data) // 2, 1)
        if (start, end) == self._failing_range and not self._failed_once:
            self._failed_once = True

            def _broken_generator():
                yield data[:mid]
                raise RuntimeError("connection reset mid-stream")

            return _broken_generator()
        # Healthy stream (used after failure for resume; also used for other chunks)
        return iter([data[:mid], data[mid:]])

    def get_full(self, url):
        raise AssertionError("not used in this test")


class TestChunkedFileDownloaderMidStreamError:
    def test_should_resume_after_stream_raises_mid_piece_without_byte_loss(self, tmp_path):
        size = 4000
        body = bytes(range(256)) * (size // 256) + b"Z" * (size % 256)
        assert len(body) == size
        chunk_size = size // 4
        bodies = {
            (0, chunk_size - 1): body[0:chunk_size],
            (chunk_size, 2 * chunk_size - 1): body[chunk_size : 2 * chunk_size],
            (2 * chunk_size, 3 * chunk_size - 1): body[2 * chunk_size : 3 * chunk_size],
            (3 * chunk_size, size - 1): body[3 * chunk_size : size],
        }
        failing_range = (chunk_size, 2 * chunk_size - 1)
        http = _MidStreamFailingHttpClient(
            head=_HeadResult(content_length=size, etag='"abc"', accept_ranges="bytes"),
            bodies=bodies,
            failing_range=failing_range,
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4, retry_delays=())
        plan = _make_plan(tmp_path, size)

        with pytest.raises(FileDownloadError):
            downloader.download(
                plan=plan,
                on_progress=lambda n: None,
                cancel_event=threading.Event(),
                pause_event=threading.Event(),
            )

        # The failure may stop any of the other three halfway too, so every tail can be asked for.
        for start, end in list(bodies):
            bodies[(start + chunk_size // 2, end)] = body[start + chunk_size // 2 : end + 1]
        resumed_start, resumed_end = chunk_size + chunk_size // 2, 2 * chunk_size - 1

        downloader.download(
            plan=plan,
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        target = tmp_path / "file.bin"
        assert target.exists()
        assert target.read_bytes() == body
        # Verify the failed chunk only re-requested its missing tail on resume
        assert (resumed_start, resumed_end) in http.range_calls

    def test_a_dropped_connection_resumes_that_chunk_in_the_same_download(self, tmp_path):
        size = 4000
        body = bytes(range(256)) * (size // 256) + b"Z" * (size % 256)
        chunk_size = size // 4
        bodies = {
            (i * chunk_size, (i + 1) * chunk_size - 1): body[i * chunk_size : (i + 1) * chunk_size]
            for i in range(4)
        }
        failing_range = (chunk_size, 2 * chunk_size - 1)
        resumed_start = chunk_size + chunk_size // 2
        bodies[(resumed_start, 2 * chunk_size - 1)] = body[resumed_start : 2 * chunk_size]
        http = _MidStreamFailingHttpClient(
            head=_HeadResult(content_length=size, etag='"abc"', accept_ranges="bytes"),
            bodies=bodies,
            failing_range=failing_range,
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4, retry_delays=(0.0,))
        received: list[int] = []

        downloader.download(
            plan=_make_plan(tmp_path, size),
            on_progress=received.append,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert (tmp_path / "file.bin").read_bytes() == body
        assert (resumed_start, 2 * chunk_size - 1) in http.range_calls
        assert sum(received) == size

    def test_a_connection_that_keeps_dropping_without_progress_fails_after_the_retries(self, tmp_path):
        class _AlwaysReset(_FakeHttpClient):
            def stream_range(self, url, start, end):
                self.range_calls.append((start, end))
                raise ConnectionResetError(10054, "An existing connection was forcibly closed")

        http = _AlwaysReset(
            head=_HeadResult(content_length=1000, etag=None, accept_ranges="bytes"), bodies={},
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4, retry_delays=(0.0, 0.0))

        with pytest.raises(FileDownloadError, match="forcibly closed"):
            downloader.download(
                plan=_make_plan(tmp_path, 1000),
                on_progress=lambda n: None,
                cancel_event=threading.Event(),
                pause_event=threading.Event(),
            )

        assert max(Counter(http.range_calls).values()) == 3, "the first of the four to give up stops the others"

    def test_a_chunk_that_keeps_making_progress_is_never_given_up_on(self, tmp_path):
        size = 1000
        body = bytes(i % 251 for i in range(size))

        class _TenBytesAtATime(_FakeHttpClient):
            def stream_range(self, url, start, end):
                self.range_calls.append((start, end))
                yield body[start : min(start + 10, end + 1)]
                if start + 10 <= end:
                    raise ConnectionResetError("dropped")

        http = _TenBytesAtATime(
            head=_HeadResult(content_length=size, etag=None, accept_ranges="bytes"), bodies={},
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4, retry_delays=(0.0,))

        downloader.download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert (tmp_path / "file.bin").read_bytes() == body
        assert len(http.range_calls) == 100

    def test_a_failed_first_request_for_the_file_size_is_retried(self, tmp_path):
        size = 1000
        body = b"H" * size

        class _HeadFailsOnce(_FakeHttpClient):
            heads = 0

            def head(self, url):
                self.heads += 1
                if self.heads == 1:
                    raise ConnectionResetError("dropped")
                return self.head_response

        http = _HeadFailsOnce(
            head=_HeadResult(content_length=size, etag=None, accept_ranges=None),
            bodies={(0, size - 1): body},
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4, retry_delays=(0.0,))

        downloader.download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert (tmp_path / "file.bin").read_bytes() == body
        assert http.heads == 2

    def test_cancelling_during_a_retry_wait_stops_at_once(self, tmp_path):
        cancel = threading.Event()

        class _ResetThenCancel(_FakeHttpClient):
            def stream_range(self, url, start, end):
                self.range_calls.append((start, end))
                cancel.set()
                raise ConnectionResetError("dropped")

        http = _ResetThenCancel(
            head=_HeadResult(content_length=1000, etag=None, accept_ranges="bytes"), bodies={},
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4, retry_delays=(60.0,))

        with pytest.raises(FileDownloadError, match="Cancelled"):
            downloader.download(
                plan=_make_plan(tmp_path, 1000),
                on_progress=lambda n: None,
                cancel_event=cancel,
                pause_event=threading.Event(),
            )

    def test_should_preserve_bytes_when_sidecar_file_is_corrupted_between_runs(self, tmp_path):
        size = 1000
        body = b"R" * size
        # Pretend first chunk already downloaded; .part has correct first 250 bytes
        part = tmp_path / "file.bin.part"
        part.write_bytes(body[:250] + b"\x00" * 750)
        meta = tmp_path / "file.bin.part.meta"

        # First save establishes a baseline; the second save will leave the first as .bak
        Sidecar(
            url="https://example.com/file.bin",
            etag='"same"',
            content_length=size,
            chunks=[
                ChunkState(index=0, start=0, end=249, bytes_done=250),
                ChunkState(index=1, start=250, end=499, bytes_done=0),
                ChunkState(index=2, start=500, end=749, bytes_done=0),
                ChunkState(index=3, start=750, end=999, bytes_done=0),
            ],
        ).save(meta)
        Sidecar(
            url="https://example.com/file.bin",
            etag='"same"',
            content_length=size,
            chunks=[
                ChunkState(index=0, start=0, end=249, bytes_done=250),
                ChunkState(index=1, start=250, end=499, bytes_done=0),
                ChunkState(index=2, start=500, end=749, bytes_done=0),
                ChunkState(index=3, start=750, end=999, bytes_done=0),
            ],
        ).save(meta)
        # Corrupt the primary sidecar file. The .bak written by save() should survive.
        meta.write_text("{broken", encoding="utf-8")

        bodies = {
            (250, 499): body[250:500],
            (500, 749): body[500:750],
            (750, 999): body[750:1000],
        }
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag='"same"', accept_ranges="bytes"),
            bodies=bodies,
        )
        downloader = ChunkedFileDownloader(http=http, n_chunks=4)

        downloader.download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        # Recovered via .bak: the already-downloaded first chunk is NOT refetched
        assert (0, 249) not in http.range_calls
        assert (tmp_path / "file.bin").read_bytes() == body

    def test_the_resume_record_only_claims_bytes_the_part_file_already_holds(self, tmp_path, monkeypatch):
        size = 1000
        body = bytes(i % 251 for i in range(size))
        bodies = {(start, start + 249): body[start : start + 250] for start in range(0, size, 250)}
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag=None, accept_ranges="bytes"), bodies=bodies,
        )
        monkeypatch.setattr(chunked_file_downloader, "_CHECKPOINT_SECONDS", 0)
        part_path = tmp_path / "file.bin.part"
        recorded: list[int] = []
        save = Sidecar.save

        def _checked_save(self: Sidecar, path: Path) -> None:
            if self.bytes_done:
                held = part_path.read_bytes()
                for chunk in self.chunks:
                    claimed = slice(chunk.start, chunk.start + chunk.bytes_done)
                    assert held[claimed] == body[claimed]
            recorded.append(self.bytes_done)
            save(self, path)

        monkeypatch.setattr(Sidecar, "save", _checked_save)

        ChunkedFileDownloader(http=http, n_chunks=4).download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert (tmp_path / "file.bin").read_bytes() == body
        assert recorded[-1] == size

    def test_a_resume_record_that_cant_be_written_doesnt_fail_the_download(self, tmp_path, monkeypatch):
        size = 1000
        body = bytes(i % 251 for i in range(size))
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag=None, accept_ranges="bytes"),
            bodies={(start, start + 249): body[start : start + 250] for start in range(0, size, 250)},
        )
        monkeypatch.setattr(chunked_file_downloader, "_CHECKPOINT_SECONDS", 0)
        save = Sidecar.save

        def _held_by_a_virus_scanner(self: Sidecar, path: Path) -> None:
            if self.bytes_done:
                raise PermissionError(13, "Access is denied")
            save(self, path)

        monkeypatch.setattr(Sidecar, "save", _held_by_a_virus_scanner)

        ChunkedFileDownloader(http=http, n_chunks=4).download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert (tmp_path / "file.bin").read_bytes() == body

    @staticmethod
    def _scanned(monkeypatch, times, meanwhile=lambda: None):
        """The first *times* times the finished file can't get its name, as on Windows while a virus scanner reads it."""
        replace, refused = os.replace, []

        def refuse_or_replace(source: Path, target: Path) -> None:
            if Path(source).suffix == ".part" and len(refused) < times:
                refused.append(source)
                meanwhile()
                raise PermissionError(13, "The process cannot access the file", str(source))
            replace(source, target)

        monkeypatch.setattr(os, "replace", refuse_or_replace)
        monkeypatch.setattr(chunked_file_downloader, "_SECONDS_BETWEEN_RENAMES", 0)

    @staticmethod
    def _download(tmp_path, *, ranges="bytes", pause_event=None):
        size = 1000
        body = bytes(i % 251 for i in range(size))
        pieces = 4 if ranges else 1
        length = size // pieces
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag=None, accept_ranges=ranges),
            bodies={(start, start + length - 1): body[start : start + length] for start in range(0, size, length)},
        )
        ChunkedFileDownloader(http=http, n_chunks=pieces).download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=pause_event or threading.Event(),
        )
        return (tmp_path / "file.bin").read_bytes() == body

    def test_a_virus_scanner_that_reads_the_finished_file_only_delays_its_name(self, tmp_path, monkeypatch):
        self._scanned(monkeypatch, times=100)

        assert self._download(tmp_path)
        assert [path.name for path in tmp_path.iterdir()] == ["file.bin"]

    def test_a_finished_file_that_stays_in_use_ends_the_download_with_a_sentence_and_nothing_is_fetched_twice(self, tmp_path, monkeypatch):
        with monkeypatch.context() as patched, pytest.raises(FileDownloadError, match="virus scanner or another program is still using"):
            self._scanned(patched, times=math.inf)
            self._download(tmp_path)
        monkeypatch.setattr(_FakeHttpClient, "stream_range", lambda *_args: pytest.fail("it was fetched again"))

        assert self._download(tmp_path)

    def test_a_download_that_waits_for_a_virus_scanner_can_be_paused(self, tmp_path, monkeypatch):
        paused = threading.Event()
        self._scanned(monkeypatch, times=math.inf, meanwhile=paused.set)

        with pytest.raises(FileDownloadError, match="Paused"):
            self._download(tmp_path, pause_event=paused)

    @pytest.mark.parametrize("ranges", ["bytes", None])
    def test_a_finished_file_isnt_given_up_because_the_record_of_its_pieces_cant_be_deleted(self, tmp_path, monkeypatch, ranges):
        delete = Path.unlink

        def refuse_or_delete(path: Path, missing_ok: bool = False) -> None:
            if ".part.meta" in path.name:
                raise PermissionError(13, "The process cannot access the file", str(path))
            delete(path, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", refuse_or_delete)

        assert self._download(tmp_path, ranges=ranges)

    def test_a_longer_leftover_without_its_resume_record_is_thrown_away(self, tmp_path):
        size = 1000
        body = bytes(i % 251 for i in range(size))
        (tmp_path / "file.bin.part").write_bytes(b"old" * size)
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag=None, accept_ranges="bytes"),
            bodies={(start, start + 249): body[start : start + 250] for start in range(0, size, 250)},
        )

        ChunkedFileDownloader(http=http, n_chunks=4).download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert (tmp_path / "file.bin").read_bytes() == body

    def test_a_long_file_is_fetched_from_start_to_end_and_not_in_far_apart_pieces(self, tmp_path, monkeypatch):
        size = 1000
        body = bytes(i % 251 for i in range(size))
        monkeypatch.setattr(chunked_file_downloader, "_CHUNK_BYTES", 100)
        http = _FakeHttpClient(
            head=_HeadResult(content_length=size, etag=None, accept_ranges="bytes"),
            bodies={(start, start + 99): body[start : start + 100] for start in range(0, size, 100)},
        )

        ChunkedFileDownloader(http=http, n_chunks=1).download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert (tmp_path / "file.bin").read_bytes() == body
        assert http.range_calls == [(start, start + 99) for start in range(0, size, 100)]


class _SliceHttpClient:
    """Serves arbitrary byte ranges straight from a payload buffer."""

    def __init__(self, body: bytes, accept_ranges: str | None = "bytes", etag: str | None = '"e1"') -> None:
        self._body = body
        self._head = _HeadResult(content_length=len(body), etag=etag, accept_ranges=accept_ranges)
        self.range_calls: list[tuple[int, int]] = []
        self.full_calls: list[str] = []

    def head(self, url: str) -> _HeadResult:
        return self._head

    def stream_range(self, url: str, start: int, end: int):
        self.range_calls.append((start, end))
        data = self._body[start : end + 1]
        mid = max(len(data) // 2, 1)
        yield data[:mid]
        if mid < len(data):
            yield data[mid:]

    def get_full(self, url: str) -> bytes:
        self.full_calls.append(url)
        return self._body


class TestSmallFileFastPathAndScaling:
    @pytest.mark.parametrize("size", [25, 10 * 1024, 512 * 1024 - 1])
    def test_small_files_use_single_stream_range_without_sidecar(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int,
    ) -> None:
        body = bytes(i % 251 for i in range(size))
        http = _SliceHttpClient(body)
        saves: list[Path] = []
        monkeypatch.setattr(Sidecar, "save", lambda self, path: saves.append(path))
        received: list[int] = []

        ChunkedFileDownloader(http=http, n_chunks=8).download(
            plan=_make_plan(tmp_path, size),
            on_progress=received.append,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert (tmp_path / "file.bin").read_bytes() == body
        assert http.range_calls == [(0, size - 1)]
        assert http.full_calls == []
        assert saves == []
        assert sum(received) == size
        assert not (tmp_path / "file.bin.part.meta").exists()

    def test_small_file_retries_without_double_counting_progress(self, tmp_path: Path) -> None:
        size = 4096
        body = bytes(i % 251 for i in range(size))
        attempts = 0

        class _FlakySmallHttp(_SliceHttpClient):
            def stream_range(self, url: str, start: int, end: int):
                nonlocal attempts
                attempts += 1
                self.range_calls.append((start, end))
                data = self._body[start : end + 1]
                if attempts == 1:
                    yield data[:1000]
                    raise ConnectionResetError("dropped mid-file")
                yield data[:2000]
                yield data[2000:]

        http = _FlakySmallHttp(body)
        received: list[int] = []

        ChunkedFileDownloader(http=http, n_chunks=8, retry_delays=(0.0,)).download(
            plan=_make_plan(tmp_path, size),
            on_progress=received.append,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert (tmp_path / "file.bin").read_bytes() == body
        assert attempts == 2
        assert sum(received) == size

    def test_small_file_with_existing_multi_chunk_sidecar_still_resumes(self, tmp_path: Path) -> None:
        size = 1000
        body = b"R" * size
        (tmp_path / "file.bin.part").write_bytes(body[:500] + b"\x00" * 500)
        Sidecar(
            url="https://example.com/file.bin",
            etag='"e1"',
            content_length=size,
            chunks=[
                ChunkState(index=0, start=0, end=499, bytes_done=500),
                ChunkState(index=1, start=500, end=999, bytes_done=0),
            ],
        ).save(tmp_path / "file.bin.part.meta")
        http = _SliceHttpClient(body)

        ChunkedFileDownloader(http=http, n_chunks=8).download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda _n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert http.range_calls == [(500, 999)]
        assert (tmp_path / "file.bin").read_bytes() == body

    @pytest.mark.parametrize(("size", "expected_chunks"), [
        (700 * 1024, 1),
        (1024 * 1024, 2),
        (4 * 1024 * 1024, 8),
    ])
    def test_medium_files_scale_chunk_count_with_min_chunk_bytes(
        self, tmp_path: Path, size: int, expected_chunks: int,
    ) -> None:
        body = bytes(i % 251 for i in range(size))
        http = _SliceHttpClient(body)

        ChunkedFileDownloader(http=http, n_chunks=8).download(
            plan=_make_plan(tmp_path, size),
            on_progress=lambda _n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )

        assert (tmp_path / "file.bin").read_bytes() == body
        assert len(http.range_calls) == expected_chunks
        assert http.full_calls == []

    def test_checkpoint_skips_redundant_sidecar_writes_when_no_bytes_arrived(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        part_path = tmp_path / "file.bin.part"
        meta_path = tmp_path / "file.bin.part.meta"
        part_path.write_bytes(b"\x00" * 100)
        sidecar = Sidecar(
            url="https://example.com/file.bin",
            etag=None,
            content_length=100,
            chunks=[
                ChunkState(index=0, start=0, end=49, bytes_done=0),
                ChunkState(index=1, start=50, end=99, bytes_done=0),
            ],
        )
        shared = chunked_file_downloader._SharedDownloadState(
            sidecar=sidecar,
            part_path=part_path,
            on_progress=lambda _n: None,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
        )
        saves: list[int] = []
        orig_save = Sidecar.save

        def _counting_save(self: Sidecar, path: Path) -> None:
            saves.append(self.bytes_done)
            orig_save(self, path)

        monkeypatch.setattr(Sidecar, "save", _counting_save)

        # No bytes arrived yet -> skipped.
        shared.checkpoint(meta_path)
        assert saves == []

        # New bytes arrive -> saved once; second call with no new bytes -> skipped.
        assert shared.take(0, b"A" * 20) is True
        shared.checkpoint(meta_path)
        shared.checkpoint(meta_path)
        shared.close()

        assert saves == [20]
        assert part_path.read_bytes()[:20] == b"A" * 20
