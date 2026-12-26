"""Programs and libraries that come as archives, and several downloads that the user sees as one.

Every archive is checked against its size and SHA-256. A set of them is unpacked beside its final place and then
renamed, so a folder at that place is always a whole, verified one. What is already here is skipped, so a try after a
failure only fetches what is missing.
"""

import contextlib
import functools
import hashlib
import os
import shutil
import threading
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from skryb.downloads.chunked_file_downloader import STILL_IN_USE, FileDownloadPlan, bytes_brought, renamed_in_time
from skryb.downloads.download_manager import DownloadJob

_PARALLEL_UNPACK_BYTES = 4 * 1024 * 1024
_UNPACK_BUFFER_BYTES = 1024 * 1024
_FILE_OPEN_WEIGHT = 64 * 1024
_SMALL_ARCHIVE_BYTES = 4 * 1024 * 1024
_MAX_CONCURRENT_SMALL_ARCHIVES = 4
_MIN_CONCURRENT_SMALL_ARCHIVES = 3
_WINDOWS_ILLEGAL_CHARS = str.maketrans(':<>"|?*', "_______")
Progress = Callable[[int, int], None]
_TURNS: defaultdict[Path, threading.Lock] = defaultdict(threading.Lock)


def _nothing_more() -> None:
    return None


class InstallError(Exception):
    """A download that can't be used; ``str()`` is a sentence to show."""


class FileDownloader(Protocol):
    def download(
        self, plan: FileDownloadPlan, on_progress: Callable[[int], None], cancel_event: threading.Event, pause_event: threading.Event,
    ) -> None: ...


def unpack(archive: Path, folder: Path, leave_out: tuple[str, ...] = ()) -> None:
    """A zip or a wheel into *folder*, or the packages of a Python source archive. *leave_out* is how the paths begin that nobody needs."""
    # Both kinds drop absolute paths and ".." parts, so nothing lands outside ``folder``.
    if archive.name.endswith(".tar.gz"):
        import tarfile

        def only_packages(member: tarfile.TarInfo, place: str) -> tarfile.TarInfo | None:
            _, _, name = member.name.partition("/src/")
            return tarfile.data_filter(member.replace(name=name), place) if name else None

        with tarfile.open(archive) as bundle:
            bundle.extractall(folder, filter=only_packages)
        return
    with zipfile.ZipFile(archive) as bundle:
        kept_infos = [info for info in bundle.infolist() if not info.filename.startswith(leave_out)]
        file_infos = [info for info in kept_infos if not info.is_dir()]
        total_uncompressed = sum(info.file_size for info in file_infos)
        if len(file_infos) <= 1 or total_uncompressed < _PARALLEL_UNPACK_BYTES:
            bundle.extractall(folder, [info.filename for info in kept_infos])
            return
    _extract_zip_parallel(archive, folder, kept_infos)


def _safe_zip_target(folder_resolved: Path, member_name: str) -> Path | None:
    """Map a zip member path into *folder_resolved*, stripping drives, leading slashes and ``..``."""
    normalized = member_name.replace("\\", "/")
    if len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha():
        normalized = normalized[2:]
    parts: list[str] = []
    for segment in normalized.split("/"):
        if segment in ("", ".", ".."):
            continue
        if os.name == "nt":
            segment = segment.translate(_WINDOWS_ILLEGAL_CHARS).rstrip(". ")
            if not segment:
                continue
        parts.append(segment)
    if not parts:
        return None
    target = folder_resolved.joinpath(*parts)
    if not target.is_relative_to(folder_resolved):
        raise InstallError("The download was damaged. Try again.")
    return target


def _extract_zip_parallel(archive: Path, folder: Path, kept_infos: list[zipfile.ZipInfo]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    folder_resolved = folder.resolve()
    dirs: set[Path] = set()
    files: list[tuple[zipfile.ZipInfo, Path]] = []
    for info in kept_infos:
        target = _safe_zip_target(folder_resolved, info.filename)
        if target is None:
            continue
        if info.is_dir():
            dirs.add(target)
        else:
            files.append((info, target))
            dirs.add(target.parent)
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)
    if not files:
        return

    files.sort(key=lambda item: item[0].file_size, reverse=True)
    n_workers = min(os.cpu_count() or 4, 8, len(files))
    buckets: list[list[tuple[zipfile.ZipInfo, Path]]] = [[] for _ in range(n_workers)]
    bucket_sizes = [0] * n_workers
    for info, target in files:
        lightest = min(range(n_workers), key=bucket_sizes.__getitem__)
        buckets[lightest].append((info, target))
        bucket_sizes[lightest] += info.file_size + _FILE_OPEN_WEIGHT

    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_extract_zip_bucket, archive, bucket, stop) for bucket in buckets if bucket]
        try:
            _collect_futures(futures)
        except BaseException:
            stop.set()
            _cancel_pending(futures)
            raise


def _extract_zip_bucket(
    archive: Path,
    items: list[tuple[zipfile.ZipInfo, Path]],
    stop: threading.Event,
) -> None:
    with zipfile.ZipFile(archive) as bundle:
        for info, target in items:
            if stop.is_set():
                return
            with bundle.open(info) as src, target.open("wb", buffering=_UNPACK_BUFFER_BYTES) as dst:
                shutil.copyfileobj(src, dst, _UNPACK_BUFFER_BYTES)


@dataclass(frozen=True)
class Archive:
    url: str
    size: int
    sha256: str

    @property
    def file_name(self) -> str:
        return self.url.rsplit("/", 1)[1]


@dataclass(frozen=True)
class ArchivesJob:
    """Every one of *archives* into the folder *target*, where *landmark* is a file any whole copy has."""

    job_id: str
    archives: tuple[Archive, ...]
    target: Path
    landmark: str
    downloader: FileDownloader
    unpack: Callable[[Path, Path], None] = unpack
    then: Callable[[], None] = _nothing_more

    @property
    def total_bytes(self) -> int:
        return sum(archive.size for archive in self.archives)

    @property
    def done(self) -> bool:
        return (self.target / self.landmark).is_file()

    def room_needed(self) -> int:
        """The archives and what comes out of them take up to three times the download, for a while."""
        return 0 if self.done else 3 * self.total_bytes - sum(self._brought(archive) for archive in self.archives)

    def run(self, on_progress: Progress, cancel_event: threading.Event, pause_event: threading.Event) -> None:
        done = 0
        progress_lock = threading.Lock()

        def advance(delta: int) -> None:
            nonlocal done
            with progress_lock:
                done += delta
                on_progress(done, self.total_bytes)

        with self._turn(cancel_event, pause_event):
            if not self.done:
                self._fetch_and_unpack(advance, cancel_event, pause_event)
        self.then()
        on_progress(self.total_bytes, self.total_bytes)

    def discard(self) -> None:
        """Delete what has come so far, unless another model's download goes on with it. A folder that is whole stays."""
        turn = _TURNS[self.target]
        if turn.acquire(blocking=False):
            try:
                shutil.rmtree(self._downloads, ignore_errors=True)
            finally:
                turn.release()

    @contextlib.contextmanager
    def _turn(self, cancel_event: threading.Event, pause_event: threading.Event) -> Iterator[None]:
        """Two models can bring the same part along at once. The second waits here, and then finds it done."""
        turn = _TURNS[self.target]
        while not turn.acquire(timeout=0.5):
            _stop_if_asked(cancel_event, pause_event)
        try:
            yield
        finally:
            turn.release()

    @property
    def _downloads(self) -> Path:
        return self.target.parent / "downloads"

    def _brought(self, archive: Archive) -> int:
        staged = self._downloads / archive.file_name
        return archive.size if has_size(staged, archive.size) else bytes_brought(staged)

    def _fetch(
        self, archive: Archive, advance: Callable[[int], None], cancel_event: threading.Event, pause_event: threading.Event,
    ) -> Path:
        staged = self._downloads / archive.file_name
        if has_size(staged, archive.size):
            advance(archive.size)
        else:
            plan = FileDownloadPlan(url=archive.url, target=staged, expected_size=archive.size)
            self.downloader.download(plan, advance, cancel_event, pause_event)
        if _sha256_of(staged) != archive.sha256:
            staged.unlink(missing_ok=True)
            raise InstallError("The download was damaged. Try again.")
        return staged

    def _fetch_checked(
        self, archive: Archive, advance: Callable[[int], None], cancel_event: threading.Event, pause_event: threading.Event,
    ) -> Path:
        _stop_if_asked(cancel_event, pause_event)
        return self._fetch(archive, advance, cancel_event, pause_event)

    def _fetch_and_unpack(
        self, advance: Callable[[int], None], cancel_event: threading.Event, pause_event: threading.Event,
    ) -> None:
        unpacked = self._downloads / "unpacked"
        shutil.rmtree(unpacked, ignore_errors=True)
        try:
            self._run_pipeline(unpacked, advance, cancel_event, pause_event)
        finally:  # a disk that ran full gets the room back
            shutil.rmtree(unpacked, ignore_errors=True)
        shutil.rmtree(self._downloads, ignore_errors=True)

    def _run_pipeline(
        self,
        unpacked: Path,
        advance: Callable[[int], None],
        cancel_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        unpack_failed = threading.Event()
        unpack_futures: list[Future[None]] = []
        with ThreadPoolExecutor(max_workers=1) as unpack_pool:
            try:
                self._stream_archives_to_unpack(
                    unpacked, advance, cancel_event, pause_event, unpack_pool, unpack_futures, unpack_failed,
                )
            except BaseException:
                unpack_failed.set()
                _cancel_pending(unpack_futures)
                raise
            for future in unpack_futures:
                future.result()
        _stop_if_asked(cancel_event, pause_event)
        self._finalize_unpacked(unpacked, cancel_event, pause_event)

    def _stream_archives_to_unpack(
        self,
        unpacked: Path,
        advance: Callable[[int], None],
        cancel_event: threading.Event,
        pause_event: threading.Event,
        unpack_pool: ThreadPoolExecutor,
        unpack_futures: list[Future[None]],
        unpack_failed: threading.Event,
    ) -> None:
        small = [archive for archive in self.archives if archive.size < _SMALL_ARCHIVE_BYTES]
        large = [archive for archive in self.archives if archive.size >= _SMALL_ARCHIVE_BYTES]
        if len(small) < _MIN_CONCURRENT_SMALL_ARCHIVES:
            for archive in self.archives:
                staged = self._fetch_checked(archive, advance, cancel_event, pause_event)
                unpack_futures.append(
                    unpack_pool.submit(self._unpack_one, staged, unpacked, cancel_event, pause_event, unpack_failed)
                )
            return
        self._fetch_small_archives(
            small, unpacked, advance, cancel_event, pause_event, unpack_pool, unpack_futures, unpack_failed,
        )
        for archive in large:
            staged = self._fetch_checked(archive, advance, cancel_event, pause_event)
            unpack_futures.append(
                unpack_pool.submit(self._unpack_one, staged, unpacked, cancel_event, pause_event, unpack_failed)
            )

    def _fetch_small_archives(
        self,
        small: list[Archive],
        unpacked: Path,
        advance: Callable[[int], None],
        cancel_event: threading.Event,
        pause_event: threading.Event,
        unpack_pool: ThreadPoolExecutor,
        unpack_futures: list[Future[None]],
        unpack_failed: threading.Event,
    ) -> None:
        workers = min(len(small), _MAX_CONCURRENT_SMALL_ARCHIVES)
        with ThreadPoolExecutor(max_workers=workers) as fetch_pool:
            fetch_futures = [
                fetch_pool.submit(self._fetch_checked, archive, advance, cancel_event, pause_event)
                for archive in small
            ]
            try:
                self._queue_completed_fetches(
                    fetch_futures, unpacked, cancel_event, pause_event, unpack_pool, unpack_futures, unpack_failed,
                )
            except BaseException:
                _cancel_pending(fetch_futures)
                raise

    def _queue_completed_fetches(
        self,
        fetch_futures: list[Future[Path]],
        unpacked: Path,
        cancel_event: threading.Event,
        pause_event: threading.Event,
        unpack_pool: ThreadPoolExecutor,
        unpack_futures: list[Future[None]],
        unpack_failed: threading.Event,
    ) -> None:
        for future in as_completed(fetch_futures):
            staged = future.result()
            unpack_futures.append(
                unpack_pool.submit(self._unpack_one, staged, unpacked, cancel_event, pause_event, unpack_failed)
            )

    def _unpack_one(
        self,
        staged: Path,
        unpacked: Path,
        cancel_event: threading.Event,
        pause_event: threading.Event,
        unpack_failed: threading.Event,
    ) -> None:
        if unpack_failed.is_set():
            return
        try:
            self._perform_unpack(staged, unpacked, cancel_event, pause_event)
        except BaseException:
            unpack_failed.set()
            raise

    def _perform_unpack(
        self,
        staged: Path,
        unpacked: Path,
        cancel_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        _stop_if_asked(cancel_event, pause_event)
        self.unpack(staged, unpacked)

    def _finalize_unpacked(
        self,
        unpacked: Path,
        cancel_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        if not (unpacked / self.landmark).is_file():
            raise InstallError("The download was incomplete. Try again.")
        stop_if_asked = functools.partial(_stop_if_asked, cancel_event, pause_event)
        if not renamed_in_time(functools.partial(self._take_the_place_of_a_broken_copy, unpacked), stop_if_asked):
            raise InstallError(STILL_IN_USE)

    def _take_the_place_of_a_broken_copy(self, unpacked: Path) -> None:
        shutil.rmtree(self.target, ignore_errors=True)
        unpacked.rename(self.target)


class JobsInOrder:
    """Several downloads as one, with one bar. *then* runs once all of them are here."""

    def __init__(self, job_id: str, jobs: Sequence[DownloadJob], then: Callable[[], None] = _nothing_more) -> None:
        self.job_id = job_id
        self._jobs = jobs
        self._then = then

    @property
    def total_bytes(self) -> int:
        return sum(job.total_bytes for job in self._jobs)

    def run(self, on_progress: Progress, cancel_event: threading.Event, pause_event: threading.Event) -> None:
        before = 0
        for job in self._jobs:
            job.run(functools.partial(self._report, on_progress, before), cancel_event, pause_event)
            before += job.total_bytes
        self._then()

    def discard(self) -> None:
        for job in self._jobs:
            job.discard()

    def _report(self, on_progress: Progress, before: int, done: int, _of_this_job: int) -> None:
        on_progress(before + done, self.total_bytes)


def _stop_if_asked(cancel_event: threading.Event, pause_event: threading.Event) -> None:
    if cancel_event.is_set() or pause_event.is_set():
        raise InstallError("It was stopped before it was finished.")


def has_size(path: Path, size: int) -> bool:
    try:
        return path.stat().st_size == size
    except OSError:
        return False


def _collect_futures(futures: Sequence[Future[None]]) -> None:
    for future in as_completed(futures):
        future.result()


def _cancel_pending(futures: Sequence[Future[object]]) -> None:
    for future in futures:
        future.cancel()


def _sha256_of(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
