import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

from skryb.core.event_bus import EventBus
from skryb.core.events import (
    DownloadCompletedEvent,
    DownloadFailedEvent,
    DownloadProgressEvent,
    DownloadStateChangedEvent,
)
from skryb.downloads.failure import in_words
from skryb.downloads.state import DownloadState, DownloadStats

_logger = logging.getLogger(__name__)

# Eight connections bring their pieces nearly together, ten seconds apart on a slow line. So the speed is taken over
# several rounds of them, and not before a second round can have begun.
_SPEED_WINDOW_SECONDS = 30.0
_LEAST_SECONDS_FOR_A_SPEED = 3.0
_SAMPLE_SECONDS = 0.5
# More than this in one report is what an earlier try left on the disk, and says nothing about the line.
_MOST_FROM_THE_LINE_AT_ONCE = 8 * 1024 * 1024
# A download that waits for the server repeats its last report every two seconds.
_REPEATS_OF_A_SILENT_SERVER = 7


class DownloadJob(Protocol):
    """What the manager runs: :class:`ModelDownloadJob` or any job shaped like it."""

    @property
    def job_id(self) -> str: ...

    @property
    def total_bytes(self) -> int: ...

    def run(
        self,
        on_progress: Callable[[int, int], None],
        cancel_event: threading.Event,
        pause_event: threading.Event,
    ) -> None: ...

    def discard(self) -> None:
        """Delete what this download, and any earlier try at it, brought. Only a cancelled one is told to."""


class DownloadHandle:
    """Caller-facing command interface for one enqueued job."""

    def __init__(self, job_id: str, manager: "DownloadManager") -> None:
        self._job_id = job_id
        self._manager = manager

    @property
    def id(self) -> str:
        return self._job_id

    def state(self) -> DownloadState:
        return self._manager.state_of(self._job_id)

    def stats(self) -> DownloadStats:
        return self._manager.stats_of(self._job_id)

    def pause(self) -> None:
        self._manager.pause(self._job_id)

    def resume(self) -> None:
        self._manager.resume(self._job_id)

    def cancel(self) -> None:
        self._manager.cancel(self._job_id)


@dataclass
class _ActiveJob:
    job: DownloadJob
    state: DownloadState = DownloadState.QUEUED
    cancel_event: threading.Event = field(default_factory=threading.Event)
    pause_event: threading.Event = field(default_factory=threading.Event)
    bytes_done: int = 0
    bytes_total: int = 0
    speed_samples: deque[tuple[float, int]] = field(default_factory=deque)
    last_report: int = 0
    repeats: int = 0
    future: Future[None] | None = None


def _current_speed(active: _ActiveJob) -> float:
    samples = active.speed_samples
    if len(samples) < 2:
        return 0.0
    t0, b0 = samples[0]
    t1, b1 = samples[-1]
    if t1 - t0 < _LEAST_SECONDS_FOR_A_SPEED:
        return 0.0
    return (b1 - b0) / (t1 - t0)


def _current_eta(active: _ActiveJob) -> float | None:
    speed = _current_speed(active)
    if speed <= 0 or active.bytes_total <= 0:
        return None
    remaining = active.bytes_total - active.bytes_done
    if remaining <= 0:
        return 0.0
    return remaining / speed


def _is_in_flight(state: DownloadState) -> bool:
    """Whether a job is actively queued or running (not re-enqueuable).

    Any other state - PAUSED, FAILED, CANCELLED, COMPLETED - is terminal
    or idle, so a fresh ``enqueue`` of the same id must start a new run
    rather than no-op. Only an in-flight job is protected from a duplicate
    submit.
    """
    return state in (DownloadState.QUEUED, DownloadState.DOWNLOADING)


class DownloadManager:
    """Bounded thread pool that runs :class:`DownloadJob` instances and
    publishes their lifecycle on the shared :class:`EventBus`.

    Exposes pause/resume/cancel via :class:`DownloadHandle`.
    """

    def __init__(
        self,
        event_bus: EventBus,
        max_concurrent_downloads: int = 5,
    ) -> None:
        self._event_bus = event_bus
        self._pool = ThreadPoolExecutor(max_workers=max_concurrent_downloads)
        self._jobs: dict[str, _ActiveJob] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enqueue(self, job: DownloadJob) -> DownloadHandle:
        with self._lock:
            existing = self._jobs.get(job.job_id)
            if existing is not None and _is_in_flight(existing.state):
                return DownloadHandle(job.job_id, self)
            # Terminal/idle (or never-seen) job: start a fresh run. Replacing
            # the _ActiveJob - rather than mutating it - zeroes the progress
            # counters and hands out new cancel/pause Events, so a re-download
            # after cancel/complete/fail starts clean and a still-running
            # orphan worker can only mutate the object we just dropped.
            active = _ActiveJob(job=job, bytes_total=job.total_bytes)
            self._jobs[job.job_id] = active
        # Announced before the job is submitted, so it can't land after the
        # worker's "downloading". Past the pool's limit the job waits its
        # turn, and saying so keeps the click from looking ignored.
        self._publish_state(active, DownloadState.QUEUED)
        with self._lock:
            active.future = self._pool.submit(self._run_job, active)
        return DownloadHandle(job.job_id, self)

    def pause(self, job_id: str) -> None:
        with self._lock:
            active = self._jobs.get(job_id)
            if active is None or active.state != DownloadState.DOWNLOADING:
                return
            active.pause_event.set()

    def resume(self, job_id: str) -> None:
        with self._lock:
            active = self._jobs.get(job_id)
            if active is None or active.state != DownloadState.PAUSED:
                return
            active.state = DownloadState.QUEUED  # or a second click would start it twice
            active.pause_event.clear()
            active.speed_samples.clear()  # the pause would count as a slow line
        self._publish_state(active, DownloadState.QUEUED)
        with self._lock:
            active.future = self._pool.submit(self._run_job, active)

    def cancel(self, job_id: str) -> None:
        with self._lock:
            active = self._jobs.get(job_id)
            if active is None:
                return
            active.cancel_event.set()
            if active.state in (DownloadState.PAUSED, DownloadState.FAILED):
                # No worker is left to notice. Queued, so that a new download can't start before this one is gone.
                active.state = DownloadState.QUEUED
                active.future = self._pool.submit(self._run_job, active)

    def shutdown(self) -> None:
        """Stop every download as a pause does: what it has brought is there for the next start."""
        with self._lock:
            for active in self._jobs.values():
                active.pause_event.set()
        # ``wait=False`` so a worker that is making a model ready cannot
        # block the caller (typically the tray-quit handler). The
        # process is about to ``os._exit`` anyway, which terminates any
        # surviving worker thread along with everything else.
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------
    # Handle accessors
    # ------------------------------------------------------------------

    def state_of(self, job_id: str) -> DownloadState:
        with self._lock:
            active = self._jobs.get(job_id)
            return active.state if active else DownloadState.FAILED

    def stats_of(self, job_id: str) -> DownloadStats:
        with self._lock:
            active = self._jobs.get(job_id)
            if active is None:
                return DownloadStats(0, 0, 0.0, None)
            return DownloadStats(
                bytes_done=active.bytes_done,
                bytes_total=active.bytes_total,
                speed_bps=_current_speed(active),
                eta_seconds=_current_eta(active),
            )

    def others_to_come(self, job_id: str) -> int:
        """How many bytes the downloads running beside *job_id* have yet to bring."""
        with self._lock:
            return sum(
                max(0, active.bytes_total - active.bytes_done) for active in self._jobs.values()
                if active.state is DownloadState.DOWNLOADING and active.job.job_id != job_id
            )

    # ------------------------------------------------------------------
    # Worker entry point
    # ------------------------------------------------------------------

    def _run_job(self, active: _ActiveJob) -> None:
        if active.cancel_event.is_set():
            self._discard(active)
            return
        active.last_report = active.repeats = 0
        self._transition(active, DownloadState.DOWNLOADING)
        try:
            active.job.run(
                on_progress=lambda done, total: self._on_progress(active, done, total),
                cancel_event=active.cancel_event,
                pause_event=active.pause_event,
            )
        except Exception as exc:
            if active.cancel_event.is_set():
                self._discard(active)
            elif active.pause_event.is_set():
                self._transition(active, DownloadState.PAUSED)
            else:
                _logger.warning("The download of '%s' failed: %s", active.job.job_id, exc)
                self._transition(active, DownloadState.FAILED)
                self._event_bus.publish(
                    DownloadFailedEvent(job_id=active.job.job_id, error=in_words(exc))
                )
            return

        # Job returned normally - check for silent pause/cancel signals.
        if active.cancel_event.is_set():
            self._discard(active)
            return
        if active.pause_event.is_set():
            self._transition(active, DownloadState.PAUSED)
            return

        self._transition(active, DownloadState.COMPLETED)
        self._event_bus.publish(DownloadCompletedEvent(job_id=active.job.job_id))

    def _discard(self, active: _ActiveJob) -> None:
        try:
            active.job.discard()
        except OSError:
            _logger.exception("Could not delete what the download of '%s' brought", active.job.job_id)
        self._transition(active, DownloadState.CANCELLED)

    def _on_progress(self, active: _ActiveJob, done: int, total: int) -> None:
        with self._lock:
            active.repeats = active.repeats + 1 if done == active.last_report else 0
            active.last_report = done
            repeats = active.repeats
        if not repeats:
            self._on_bytes(active, done, total)
        elif repeats == _REPEATS_OF_A_SILENT_SERVER:
            self._on_silence(active)

    def _on_silence(self, active: _ActiveJob) -> None:
        with self._lock:
            active.speed_samples.clear()  # the silence would count as a slow line
            done, total = active.bytes_done, active.bytes_total
        self._event_bus.publish(
            DownloadProgressEvent(job_id=active.job.job_id, bytes_done=done, bytes_total=total, silent=True)
        )

    def _on_bytes(self, active: _ActiveJob, done: int, total: int) -> None:
        with self._lock:
            now = time.monotonic()
            if done - active.bytes_done > _MOST_FROM_THE_LINE_AT_ONCE:
                active.speed_samples.clear()
            active.bytes_done = done
            active.bytes_total = total
            if not active.speed_samples or now - active.speed_samples[-1][0] >= _SAMPLE_SECONDS:
                active.speed_samples.append((now, done))
            cutoff = now - _SPEED_WINDOW_SECONDS
            while active.speed_samples and active.speed_samples[0][0] < cutoff:
                active.speed_samples.popleft()
            speed = _current_speed(active)
            eta = _current_eta(active)

        self._event_bus.publish(
            DownloadProgressEvent(
                job_id=active.job.job_id,
                bytes_done=done,
                bytes_total=total,
                speed_bps=speed,
                eta_seconds=eta,
            )
        )

    def _transition(self, active: _ActiveJob, new_state: DownloadState) -> None:
        with self._lock:
            active.state = new_state
        self._publish_state(active, new_state)

    def _publish_state(self, active: _ActiveJob, new_state: DownloadState) -> None:
        self._event_bus.publish(
            DownloadStateChangedEvent(
                job_id=active.job.job_id,
                state=new_state.value,
            )
        )
