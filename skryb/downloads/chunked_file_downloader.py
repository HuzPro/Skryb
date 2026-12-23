import contextlib
import errno
import functools
import logging
import os
import shutil
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait, FIRST_EXCEPTION
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol, TypeVar

from skryb.downloads.chunk_plan import plan_chunks
from skryb.downloads.failure import disk_is_full
from skryb.downloads.sidecar import (
    Sidecar,
    SidecarCorruptError,
    SidecarVersionError,
)
from skryb.downloads.state import ChunkState


_logger = logging.getLogger(__name__)

# Connections at once.
_DEFAULT_N_CHUNKS = 8
# A longer file gets more ranges than connections. They are handed out in file order, so a hard disk
# writes, and later reads, the file nearly in one go.
_CHUNK_BYTES = 32 * 1024 * 1024
# How often what has arrived is put on disk and recorded, which is all a power cut can lose. As often, a download that
# waits for the server reports that nothing new has come.
_CHECKPOINT_SECONDS = 2.0
_FSCTL_SET_SPARSE = 0x900C4
_SIDECAR_BACKUP_SUFFIX = ".bak"
# Servers and CDNs drop long connections now and then; each chunk resumes
# where it stopped. The waits restart whenever an attempt made progress, so
# only a connection that stays dead fails the download.
_RETRY_DELAYS_SECONDS = (1.0, 2.0, 4.0, 8.0, 16.0)
# A minute in all, as npm gives them: some virus scanners need that long for a large file or a folder full of new ones.
_RENAMES = 120
_SECONDS_BETWEEN_RENAMES = 0.5
STILL_IN_USE = "A virus scanner or another program is still using Skryb's files. Try again in a few minutes."

_T = TypeVar("_T")


class FileDownloadError(Exception):
    """Raised when a file download cannot be completed (paused, cancelled, or failed)."""


@dataclass(frozen=True)
class FileDownloadPlan:
    url: str
    target: Path
    expected_size: int


@dataclass(frozen=True)
class HeadResult:
    content_length: int
    etag: str | None
    accept_ranges: str | None


def renamed_in_time(rename: Callable[[], object], stop_if_asked: Callable[[], None]) -> bool:
    """Try *rename* for a minute, and say whether it worked.

    Windows gives nothing a new name while a program has it open, or a file in it, and a virus scanner opens every new file.
    A folder's new name also has to be free, and an older folder stays while a file in it is in use.
    """
    for _ in range(_RENAMES):
        with contextlib.suppress(PermissionError, FileExistsError):
            rename()
            return True
        stop_if_asked()
        time.sleep(_SECONDS_BETWEEN_RENAMES)
    return False


def _stop_if_asked(cancel_event: threading.Event, pause_event: threading.Event) -> None:
    if pause_event.is_set():
        raise FileDownloadError("Paused")
    if cancel_event.is_set():
        raise FileDownloadError("Cancelled")


class HttpClient(Protocol):
    def head(self, url: str) -> HeadResult: ...
    def stream_range(self, url: str, start: int, end: int) -> Iterable[bytes]: ...
    def get_full(self, url: str) -> bytes: ...


@dataclass
class _SharedDownloadState:
    """Thread-safe mutable container for sidecar progress across chunk workers."""

    sidecar: Sidecar
    lock: threading.Lock = field(default_factory=threading.Lock)

    def update_chunk(self, index: int, bytes_done: int) -> None:
        with self.lock:
            self.sidecar = self.sidecar.with_chunk_progress(
                index=index, bytes_done=bytes_done
            )

    def checkpoint(self, part_path: Path, meta_path: Path) -> None:
        """Record what has arrived, once those bytes are on disk."""
        with self.lock:
            arrived = self.sidecar
        with open(part_path, "r+b") as fd:
            os.fsync(fd.fileno())
        try:
            arrived.save(meta_path)
        except OSError as exc:  # a virus scanner can have it open; the next one replaces it
            _logger.warning("The progress of %s wasn't recorded: %s", part_path.name, exc)

    def chunk(self, index: int) -> ChunkState:
        with self.lock:
            return next(c for c in self.sidecar.chunks if c.index == index)


def _pieces_of(target: Path) -> tuple[Path, Path]:
    """Where *target*'s pieces are kept until all have come, and the record of which have."""
    return target.with_suffix(target.suffix + ".part"), target.with_suffix(target.suffix + ".part.meta")


def bytes_brought(target: Path) -> int:
    """How much of *target* an interrupted download has left to go on from."""
    part_path, meta_path = _pieces_of(target)
    try:
        return Sidecar.load(meta_path).bytes_done if part_path.exists() else 0
    except (OSError, SidecarCorruptError, SidecarVersionError):
        return 0


def _create_part_file(part_path: Path, size: int) -> None:
    """An empty file whose ranges can arrive in any order.

    Sparse, because Windows otherwise writes zeros up to each range first, and Python's ``truncate``
    writes the whole file as zeros: every model reached the disk twice.
    """
    if part_path.exists():
        return
    if shutil.disk_usage(part_path.parent).free < size:  # said now, not once the disk is full
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
    with open(part_path, "wb") as fd:
        if os.name == "nt":
            import ctypes
            import msvcrt

            handle = ctypes.c_void_p(msvcrt.get_osfhandle(fd.fileno()))
            ctypes.windll.kernel32.DeviceIoControl(
                handle, _FSCTL_SET_SPARSE, None, 0, None, 0, ctypes.byref(ctypes.c_ulong()), None,
            )


def _still_running(futures: Sequence[Future[_T]]) -> bool:
    """Wait for the next checkpoint; false once every range is in or one of them failed."""
    done, waiting = wait(futures, timeout=_CHECKPOINT_SECONDS, return_when=FIRST_EXCEPTION)
    return bool(waiting) and not any(future.exception() for future in done)


class ChunkedFileDownloader:
    """Orchestrates the download of a single file.

    Probes the server with HEAD, chooses a strategy (multi-chunk vs full GET),
    resumes from a sidecar when available, and writes into ``<target>.part``
    before renaming to *target* on success.
    """

    def __init__(
        self,
        http: HttpClient,
        n_chunks: int = _DEFAULT_N_CHUNKS,
        retry_delays: Sequence[float] = _RETRY_DELAYS_SECONDS,
    ) -> None:
        self._http = http
        self._n_chunks = n_chunks
        self._retry_delays = tuple(retry_delays)

    def download(
        self,
        plan: FileDownloadPlan,
        on_progress: Callable[[int], None],
        cancel_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        part_path, meta_path = _pieces_of(plan.target)
        plan.target.parent.mkdir(parents=True, exist_ok=True)

        head = self._reporting_the_wait(
            lambda: self._retrying(lambda: self._http.head(plan.url), plan.url, cancel_event), on_progress,
        )
        sidecar = self._load_or_create_sidecar(
            meta_path=meta_path,
            part_path=part_path,
            plan=plan,
            head=head,
        )

        supports_ranges = (head.accept_ranges or "").lower() == "bytes"
        if supports_ranges and len(sidecar.chunks) > 1:
            final_sidecar = self._download_multi_chunk(
                plan=plan,
                part_path=part_path,
                meta_path=meta_path,
                sidecar=sidecar,
                on_progress=on_progress,
                cancel_event=cancel_event,
                pause_event=pause_event,
            )
            if not final_sidecar.is_complete:
                raise FileDownloadError(
                    f"Incomplete after all workers returned: "
                    f"{final_sidecar.bytes_done}/{final_sidecar.content_length}"
                )
        else:
            self._download_single_connection(
                plan=plan,
                part_path=part_path,
                meta_path=meta_path,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )

        self._finalize(plan, part_path, meta_path, functools.partial(_stop_if_asked, cancel_event, pause_event))

    def _retrying(
        self, call: Callable[[], _T], url: str, cancel_event: threading.Event,
    ) -> _T:
        for delay in self._retry_delays:
            try:
                return call()
            except Exception as exc:
                _logger.warning("Request to %s failed, retrying in %ss: %s", url, delay, exc)
            if cancel_event.wait(delay):
                raise FileDownloadError("Cancelled")
        return call()

    @staticmethod
    def _reporting_the_wait(call: Callable[[], _T], on_progress: Callable[[int], None]) -> _T:
        with ThreadPoolExecutor(max_workers=1) as pool:
            answer = pool.submit(call)
            while _still_running([answer]):
                on_progress(0)
            return answer.result()

    # ------------------------------------------------------------------
    # Sidecar handling
    # ------------------------------------------------------------------

    def _load_or_create_sidecar(
        self,
        meta_path: Path,
        part_path: Path,
        plan: FileDownloadPlan,
        head: HeadResult,
    ) -> Sidecar:
        if meta_path.exists() and part_path.exists():
            try:
                existing = Sidecar.load(meta_path)
            except (SidecarCorruptError, SidecarVersionError):
                existing = None
            else:
                if self._sidecar_matches_server(existing, head):
                    return existing
        # Nothing to resume, or not this file → wipe and start fresh
        self._wipe_partial(part_path=part_path, meta_path=meta_path)

        return self._create_fresh_sidecar(meta_path=meta_path, plan=plan, head=head)

    @staticmethod
    def _sidecar_matches_server(sidecar: Sidecar, head: HeadResult) -> bool:
        if sidecar.content_length != head.content_length:
            return False
        if head.etag is not None and sidecar.etag is not None:
            return sidecar.etag == head.etag
        return True

    def _create_fresh_sidecar(
        self, meta_path: Path, plan: FileDownloadPlan, head: HeadResult
    ) -> Sidecar:
        total = head.content_length
        supports_ranges = (head.accept_ranges or "").lower() == "bytes"
        if supports_ranges and total > 0:
            ranges = plan_chunks(total_size=total, n_chunks=max(self._n_chunks, total // _CHUNK_BYTES))
            chunks = [
                ChunkState(index=r.index, start=r.start, end=r.end, bytes_done=0)
                for r in ranges
            ]
        else:
            chunks = [ChunkState(index=0, start=0, end=max(total - 1, 0), bytes_done=0)]
        sidecar = Sidecar(
            url=plan.url,
            etag=head.etag,
            content_length=total,
            chunks=chunks,
        )
        sidecar.save(meta_path)
        return sidecar

    @staticmethod
    def _wipe_partial(part_path: Path, meta_path: Path) -> None:
        if part_path.exists():
            part_path.unlink()
        if meta_path.exists():
            meta_path.unlink()

    # ------------------------------------------------------------------
    # Multi-chunk path
    # ------------------------------------------------------------------

    def _download_multi_chunk(
        self,
        plan: FileDownloadPlan,
        part_path: Path,
        meta_path: Path,
        sidecar: Sidecar,
        on_progress: Callable[[int], None],
        cancel_event: threading.Event,
        pause_event: threading.Event,
    ) -> Sidecar:
        _create_part_file(part_path, sidecar.content_length)
        shared = _SharedDownloadState(sidecar=sidecar)
        if sidecar.bytes_done:
            on_progress(sidecar.bytes_done)

        workers = min(len(sidecar.chunks), self._n_chunks)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    self._download_one_chunk,
                    chunk, plan, part_path,
                    shared, on_progress, cancel_event, pause_event,
                )
                for chunk in sidecar.chunks
            ]
            try:
                while _still_running(futures):
                    shared.checkpoint(part_path, meta_path)
                    on_progress(0)
            finally:
                pool.shutdown(cancel_futures=True)
        shared.checkpoint(part_path, meta_path)

        for future in futures:
            failure = None if future.cancelled() else future.exception()
            if failure is not None:
                if disk_is_full(failure):
                    raise failure
                raise FileDownloadError(f"Chunk download failed: {failure}") from failure

        _stop_if_asked(cancel_event, pause_event)
        return shared.sidecar

    def _download_one_chunk(
        self,
        chunk: ChunkState,
        plan: FileDownloadPlan,
        part_path: Path,
        shared: _SharedDownloadState,
        on_progress: Callable[[int], None],
        cancel_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        delays = iter(self._retry_delays)
        while True:
            current = shared.chunk(chunk.index)
            if current.is_complete or cancel_event.is_set() or pause_event.is_set():
                return
            failure: Exception | None = None
            try:
                self._stream_chunk(
                    current, plan, part_path,
                    shared, on_progress, cancel_event, pause_event,
                )
            except Exception as exc:
                if disk_is_full(exc):  # waiting makes no room
                    raise
                failure = exc
            after = shared.chunk(chunk.index)
            if after.is_complete or cancel_event.is_set() or pause_event.is_set():
                return
            if after.bytes_done > current.bytes_done:
                delays = iter(self._retry_delays)
            delay = next(delays, None)
            if delay is None:
                raise failure or FileDownloadError(
                    f"Chunk {chunk.index} ended at {after.bytes_done}/{after.length} bytes"
                )
            _logger.warning(
                "Chunk %d of %s stopped at %d/%d bytes, retrying in %ss: %s",
                chunk.index, plan.url, after.bytes_done, after.length, delay,
                failure or "stream ended early",
            )
            if cancel_event.wait(delay):
                return

    def _stream_chunk(
        self,
        chunk: ChunkState,
        plan: FileDownloadPlan,
        part_path: Path,
        shared: _SharedDownloadState,
        on_progress: Callable[[int], None],
        cancel_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        stream = self._http.stream_range(
            plan.url, chunk.start + chunk.bytes_done, chunk.end
        )
        try:
            self._stream_into_part(
                stream=stream,
                chunk=chunk,
                part_path=part_path,
                shared=shared,
                on_progress=on_progress,
                cancel_event=cancel_event,
                pause_event=pause_event,
            )
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()

    @staticmethod
    def _stream_into_part(
        *,
        stream: Iterable[bytes],
        chunk: ChunkState,
        part_path: Path,
        shared: "_SharedDownloadState",
        on_progress: Callable[[int], None],
        cancel_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        cursor = chunk.start + chunk.bytes_done
        bytes_in_chunk = chunk.bytes_done
        with open(part_path, "r+b") as fd:
            for piece in stream:
                if not piece:
                    continue
                if cancel_event.is_set():
                    return
                fd.seek(cursor)
                fd.write(piece)
                fd.flush()
                cursor += len(piece)
                bytes_in_chunk += len(piece)
                shared.update_chunk(chunk.index, bytes_in_chunk)
                on_progress(len(piece))
                if pause_event.is_set():
                    return

    # ------------------------------------------------------------------
    # Single-connection fallback
    # ------------------------------------------------------------------

    def _download_single_connection(
        self,
        plan: FileDownloadPlan,
        part_path: Path,
        meta_path: Path,
        on_progress: Callable[[int], None],
        cancel_event: threading.Event,
    ) -> None:
        data = self._retrying(lambda: self._http.get_full(plan.url), plan.url, cancel_event)
        part_path.write_bytes(data)
        on_progress(len(data))

    # ------------------------------------------------------------------
    # Finalization
    # ------------------------------------------------------------------

    def _finalize(
        self, plan: FileDownloadPlan, part_path: Path, meta_path: Path, stop_if_asked: Callable[[], None],
    ) -> None:
        actual_size = part_path.stat().st_size
        if actual_size != plan.expected_size:
            raise FileDownloadError(
                f"Downloaded size {actual_size} != expected {plan.expected_size}"
            )
        if not renamed_in_time(functools.partial(os.replace, part_path, plan.target), stop_if_asked):
            raise FileDownloadError(STILL_IN_USE)
        for record in (meta_path, meta_path.with_suffix(meta_path.suffix + _SIDECAR_BACKUP_SUFFIX)):
            with contextlib.suppress(OSError):  # one that a virus scanner has open can stay: it counts only beside a .part
                record.unlink()
