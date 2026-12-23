import contextlib
import logging
import math
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Callable
from typing import Protocol

from skryb.core.text_file import delete_folder_patiently, delete_patiently
from skryb.downloads.chunked_file_downloader import FileDownloadPlan, bytes_brought
from skryb.downloads.failure import disk_is_full
from skryb.downloads.hf_repo_resolver import ResolvedFile


_logger = logging.getLogger(__name__)


class ModelDownloadError(Exception):
    """Raised when a model job cannot complete (individual file failures bubble up here)."""


# A step that runs once every file is on disk and the snapshot is
# complete, receiving the snapshot directory. Engines whose runtime needs
# a format the repo does not ship build it here rather than on a
# transcription path.
PostInstallStep = Callable[[Path], None]


def _no_post_install(snapshot: Path) -> None:
    """Default for models usable exactly as downloaded."""


def no_other_downloads() -> int:
    return 0


class _FileDownloader(Protocol):
    def download(
        self,
        plan: FileDownloadPlan,
        on_progress: Callable[[int], None],
        cancel_event: threading.Event,
        pause_event: threading.Event,
    ) -> None: ...


@dataclass
class ModelDownloadJob:
    """Downloads every file for a single model, then finalizes the cache dir.

    The job knows how to translate a list of :class:`ResolvedFile` objects
    into the HuggingFace cache layout (``models--org--repo/snapshots/<sha>/``
    plus ``refs/main`` pointing at the commit sha).

    ``post_install`` runs last, after ``refs/main`` makes the snapshot
    loadable. Running it *after* the completion barrier rather than
    before it keeps a failing step from discarding gigabytes of correctly
    downloaded weights: the snapshot stays installed and the step is
    retried by whoever needs its output.

    ``others_to_come`` is how many bytes the other downloads running have
    yet to bring. Their files take up room only as they fill, so what the
    disk calls free is partly theirs. ``room_after`` is what comes along
    with this model and has yet to be fetched and unpacked.
    ``beside_another`` says that the same folder holds another form of the
    model, and that one is complete.
    """

    job_id: str
    repo_id: str
    commit_sha: str
    files: list[ResolvedFile]
    models_dir: Path
    file_downloader: _FileDownloader
    post_install: PostInstallStep = _no_post_install
    others_to_come: Callable[[], int] = no_other_downloads
    room_after: Callable[[], int] = no_other_downloads
    beside_another: bool = False
    _bytes_done: int = field(default=0, init=False)
    _fetched: list[Path] = field(default_factory=list, init=False)
    _progress_lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def repo_dir(self) -> Path:
        safe_repo = self.repo_id.replace("/", "--")
        return self.models_dir / f"models--{safe_repo}"

    @property
    def snapshot_dir(self) -> Path:
        return self.repo_dir / "snapshots" / self.commit_sha

    @property
    def refs_main(self) -> Path:
        return self.repo_dir / "refs" / "main"

    def run(
        self,
        on_progress: Callable[[int, int], None],
        cancel_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        self._bytes_done = 0
        total = self.total_bytes
        snapshot = self.snapshot_dir
        snapshot.mkdir(parents=True, exist_ok=True)
        self._check_room()

        for resolved in self.files:
            if cancel_event.is_set():
                raise ModelDownloadError("Cancelled")
            if pause_event.is_set():
                raise ModelDownloadError("Paused")
            target = snapshot / resolved.filename
            # A download picked up again after a stop keeps the files it already finished, whole 5 GB shards included.
            if self._is_here(resolved):
                self._on_file_progress(resolved.size, total, on_progress)
                continue
            self._fetched.append(target)
            plan = FileDownloadPlan(
                url=resolved.url,
                target=target,
                expected_size=resolved.size,
            )
            try:
                self.file_downloader.download(
                    plan=plan,
                    on_progress=lambda n: self._on_file_progress(n, total, on_progress),
                    cancel_event=cancel_event,
                    pause_event=pause_event,
                )
            except Exception as exc:
                if disk_is_full(exc):
                    raise
                raise ModelDownloadError(
                    f"Failed to download {resolved.filename}: {exc}"
                ) from exc

        self._write_refs_main()
        self.post_install(snapshot)

    def discard(self) -> None:
        """Delete what this download, and any earlier try at it, brought. A model it found complete stays."""
        if self.beside_another:
            for target in self._fetched:
                for path in (target, *target.parent.glob(f"{target.name}.part*")):
                    delete_patiently(path)
            return
        if self._is_finished():
            if not self._fetched:
                return
            delete_patiently(self.refs_main)  # first, so that a half-deleted model never passes for a downloaded one
        delete_folder_patiently(self.snapshot_dir)
        if self.snapshot_dir.exists():
            _logger.warning("Another program holds a file in %s, so it wasn't all deleted", self.snapshot_dir)
        for folder in (self.snapshot_dir.parent, self.refs_main.parent, self.repo_dir):
            with contextlib.suppress(OSError):
                if not any(folder.iterdir()):  # Windows takes a link away however much is in the folder behind it
                    folder.rmdir()

    def _is_here(self, resolved: ResolvedFile) -> bool:
        target = self.snapshot_dir / resolved.filename
        return bool(resolved.size) and target.is_file() and target.stat().st_size == resolved.size

    def _check_room(self) -> None:
        missing = self.room_after() + sum(
            max(0, resolved.size - bytes_brought(self.snapshot_dir / resolved.filename))
            for resolved in self.files if not self._is_here(resolved)
        )
        others = self.others_to_come()
        free = max(0, shutil.disk_usage(self.snapshot_dir).free - others)
        if free < missing:
            beside = " once the other downloads are in" if others else ""
            raise ModelDownloadError(
                f"You need {math.ceil(missing / 1e8) / 10} GB free for this, "
                f"and there's {math.floor(free / 1e8) / 10} GB at {self.models_dir}{beside}. "
                "Free up some space, then try again."
            )

    def _is_finished(self) -> bool:
        return self.refs_main.is_file() and self.refs_main.read_text().strip() == self.commit_sha

    def _on_file_progress(
        self,
        delta: int,
        total: int,
        on_progress: Callable[[int, int], None],
    ) -> None:
        with self._progress_lock:
            self._bytes_done += delta
            done = self._bytes_done
        on_progress(done, total)

    def _write_refs_main(self) -> None:
        self.refs_main.parent.mkdir(parents=True, exist_ok=True)
        self.refs_main.write_text(self.commit_sha)
