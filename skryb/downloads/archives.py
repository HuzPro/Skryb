"""Programs and libraries that come as archives, and several downloads that the user sees as one.

Every archive is checked against its size and SHA-256. A set of them is unpacked beside its final place and then
renamed, so a folder at that place is always a whole, verified one. What is already here is skipped, so a try after a
failure only fetches what is missing.
"""

import functools
import hashlib
import shutil
import threading
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from skryb.downloads.chunked_file_downloader import FileDownloadPlan
from skryb.downloads.download_manager import DownloadJob

_HASH_CHUNK_BYTES = 4 * 1024 * 1024
Progress = Callable[[int, int], None]


class InstallError(Exception):
    """A download that can't be used; ``str()`` is a sentence to show."""


class FileDownloader(Protocol):
    def download(
        self, plan: FileDownloadPlan, on_progress: Callable[[int], None], cancel_event: threading.Event, pause_event: threading.Event,
    ) -> None: ...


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

    @property
    def total_bytes(self) -> int:
        return sum(archive.size for archive in self.archives)

    @property
    def done(self) -> bool:
        return (self.target / self.landmark).is_file()

    def run(self, on_progress: Progress, cancel_event: threading.Event, pause_event: threading.Event) -> None:
        done = 0

        def advance(delta: int) -> None:
            nonlocal done
            done += delta
            on_progress(done, self.total_bytes)

        if not self.done:
            staged = [self._fetch(archive, advance, cancel_event, pause_event) for archive in self.archives]
            self._unpack(staged, cancel_event, pause_event)
        on_progress(self.total_bytes, self.total_bytes)

    def discard(self) -> None:
        """Delete what has come so far. A folder that is whole stays for whoever else needs it."""
        shutil.rmtree(self._downloads, ignore_errors=True)

    @property
    def _downloads(self) -> Path:
        return self.target.parent / "downloads"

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

    def _unpack(self, staged: Sequence[Path], cancel_event: threading.Event, pause_event: threading.Event) -> None:
        unpacked = self._downloads / "unpacked"
        shutil.rmtree(unpacked, ignore_errors=True)
        try:
            for archive in staged:
                if cancel_event.is_set() or pause_event.is_set():
                    raise InstallError("It was stopped before it was unpacked.")
                # ``extractall`` drops absolute paths and ".." parts, so nothing lands outside ``unpacked``.
                with zipfile.ZipFile(archive) as bundle:
                    bundle.extractall(unpacked)
            if not (unpacked / self.landmark).is_file():
                raise InstallError("The download was incomplete. Try again.")
            shutil.rmtree(self.target, ignore_errors=True)
            unpacked.rename(self.target)
        finally:  # a disk that ran full gets the room back
            shutil.rmtree(unpacked, ignore_errors=True)
        shutil.rmtree(self._downloads, ignore_errors=True)


class JobsInOrder:
    """Several downloads as one, with one bar."""

    def __init__(self, job_id: str, jobs: Sequence[DownloadJob]) -> None:
        self.job_id = job_id
        self._jobs = jobs

    @property
    def total_bytes(self) -> int:
        return sum(job.total_bytes for job in self._jobs)

    def run(self, on_progress: Progress, cancel_event: threading.Event, pause_event: threading.Event) -> None:
        before = 0
        for job in self._jobs:
            job.run(functools.partial(self._report, on_progress, before), cancel_event, pause_event)
            before += job.total_bytes

    def discard(self) -> None:
        for job in self._jobs:
            job.discard()

    def _report(self, on_progress: Progress, before: int, done: int, _of_this_job: int) -> None:
        on_progress(before + done, self.total_bytes)


def has_size(path: Path, size: int) -> bool:
    try:
        return path.stat().st_size == size
    except OSError:
        return False


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()
