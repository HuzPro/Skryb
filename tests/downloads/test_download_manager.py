import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import (
    DownloadCompletedEvent,
    DownloadFailedEvent,
    DownloadProgressEvent,
    DownloadStateChangedEvent,
)
from skryb.downloads import download_manager
from skryb.downloads.download_manager import DownloadManager
from skryb.downloads.hf_repo_resolver import ResolvedFile
from skryb.downloads.model_download_job import ModelDownloadJob
from skryb.downloads.state import DownloadState


@dataclass
class _SlowDownloader:
    """Stand-in for ChunkedFileDownloader that takes a while to finish so we
    can observe intermediate state."""

    payload: bytes = b"X" * 100
    delay_seconds: float = 0.05

    def download(self, plan, on_progress, cancel_event, pause_event):
        plan.target.parent.mkdir(parents=True, exist_ok=True)
        plan.target.write_bytes(self.payload)
        time.sleep(self.delay_seconds)
        on_progress(len(self.payload))


def _make_job(
    tmp_path: Path,
    job_id: str = "test-model",
    downloader=None,
    files=None,
) -> ModelDownloadJob:
    resolved = files or [ResolvedFile(filename="f.bin", size=100, url="u/f")]
    return ModelDownloadJob(
        job_id=job_id,
        repo_id="org/repo",
        commit_sha="sha",
        files=resolved,
        models_dir=tmp_path,
        file_downloader=downloader or _SlowDownloader(),
    )


def _wait_for(predicate, timeout: float = 2.0, interval: float = 0.01) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    raise AssertionError("Predicate did not become true within timeout")


class TestDownloadManagerEnqueue:
    def test_enqueue_should_return_handle_with_queued_state(self, tmp_path):
        manager = DownloadManager(
            event_bus=SimpleEventBus(), max_concurrent_downloads=1
        )
        job = _make_job(tmp_path)

        handle = manager.enqueue(job)

        try:
            assert handle.id == "test-model"
            assert handle.state() in (DownloadState.QUEUED, DownloadState.DOWNLOADING, DownloadState.COMPLETED)
        finally:
            manager.shutdown()

    def test_enqueue_should_run_job_and_publish_completed_event(self, tmp_path):
        bus = SimpleEventBus()
        completed: list = []
        bus.subscribe(DownloadCompletedEvent, completed.append)

        manager = DownloadManager(event_bus=bus, max_concurrent_downloads=1)
        job = _make_job(tmp_path)

        handle = manager.enqueue(job)
        _wait_for(lambda: handle.state() == DownloadState.COMPLETED)

        assert len(completed) == 1
        assert completed[0].job_id == "test-model"
        manager.shutdown()

    def test_enqueue_should_publish_progress_events(self, tmp_path):
        bus = SimpleEventBus()
        progress: list = []
        bus.subscribe(DownloadProgressEvent, progress.append)

        manager = DownloadManager(event_bus=bus, max_concurrent_downloads=1)
        job = _make_job(tmp_path)

        handle = manager.enqueue(job)
        _wait_for(lambda: handle.state() == DownloadState.COMPLETED)

        assert len(progress) >= 1
        assert progress[-1].bytes_done == 100
        assert progress[-1].bytes_total == 100
        manager.shutdown()

    def test_enqueue_should_publish_state_changes(self, tmp_path):
        bus = SimpleEventBus()
        states: list = []
        bus.subscribe(DownloadStateChangedEvent, lambda e: states.append(e.state))

        manager = DownloadManager(event_bus=bus, max_concurrent_downloads=1)
        job = _make_job(tmp_path)
        handle = manager.enqueue(job)

        _wait_for(lambda: handle.state() == DownloadState.COMPLETED)

        assert "downloading" in states
        assert "completed" in states
        manager.shutdown()


_MODEL_BYTES = 1_260_000_000
_PIECE_BYTES = 256 * 1024


class _Line:
    """A downloader on a line of ``speed`` bytes a second: eight connections, each with a piece at nearly the same time."""

    def __init__(self, speed: float, kept_from_before: int = 0, silent_at: int = 0) -> None:
        self.now = 1_000.0
        self._speed = speed
        self._kept = kept_from_before
        self._silent_at = silent_at

    def download(self, plan, on_progress, cancel_event, pause_event):
        plan.target.parent.mkdir(parents=True, exist_ok=True)
        self.now += 0.3
        if self._kept:
            on_progress(self._kept)
        left = plan.expected_size - self._kept
        round_seconds = 8 * _PIECE_BYTES / self._speed
        while left > 0:
            if self._silent_at and left <= self._silent_at:
                self._silent_at = 0
                for _ in range(12):
                    self.now += 2.0
                    on_progress(0)
            self.now += round_seconds * 0.8
            for _ in range(8):
                if pause_event.is_set():
                    self._kept = plan.expected_size - left
                    raise RuntimeError("Paused")
                piece = min(_PIECE_BYTES, left)
                left -= piece
                self.now += round_seconds * 0.2 / 8
                on_progress(piece)


def _estimates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: _Line, speed: float) -> list[tuple[float, float | None, float]]:
    """For each report of a whole download: seconds since it began, the time left it gave, and the true one."""
    monkeypatch.setattr(download_manager, "time", SimpleNamespace(monotonic=lambda: line.now))
    bus = SimpleEventBus()
    began = line.now
    seen: list[tuple[float, float | None, float]] = []
    bus.subscribe(DownloadProgressEvent, lambda event: seen.append(
        (line.now - began, event.eta_seconds, (event.bytes_total - event.bytes_done) / speed),
    ))
    manager = DownloadManager(event_bus=bus, max_concurrent_downloads=1)
    files = [ResolvedFile(filename="model.safetensors", size=_MODEL_BYTES, url="u/model")]
    handle = manager.enqueue(_make_job(tmp_path, downloader=line, files=files))
    _wait_for(lambda: handle.state() == DownloadState.COMPLETED, timeout=30.0)
    manager.shutdown()
    return seen


class TestTimeLeft:
    @pytest.mark.parametrize("speed", [150_000, 2_000_000, 12_000_000, 90_000_000])
    def test_it_is_near_the_truth_on_slow_and_fast_lines_from_the_first_time_it_is_given(self, tmp_path, monkeypatch, speed):
        seen = _estimates(tmp_path, monkeypatch, _Line(speed), speed)

        two_rounds = 2 * 8 * _PIECE_BYTES / speed
        assert max(at for at, left, _true in seen if left is None) < 4 + two_rounds
        assert all(left == pytest.approx(true, rel=0.35) for _at, left, true in seen if left is not None and true > 5)

    def test_what_an_earlier_try_left_on_the_disk_does_not_count_as_speed(self, tmp_path, monkeypatch):
        seen = _estimates(tmp_path, monkeypatch, _Line(2_000_000, kept_from_before=900_000_000), 2_000_000)

        first = next((left, true) for _at, left, true in seen if left is not None)
        assert first[0] == pytest.approx(first[1], rel=0.35)

    def test_a_silent_server_does_not_count_as_a_slow_line_once_it_goes_on(self, tmp_path, monkeypatch):
        seen = _estimates(tmp_path, monkeypatch, _Line(2_000_000, silent_at=_MODEL_BYTES // 2), 2_000_000)

        given = [(left, true) for at, left, true in seen if left is not None and at > 330]
        assert given and all(left == pytest.approx(true, rel=0.35) for left, true in given if true > 5)

    def test_a_pause_does_not_count_as_a_slow_line(self, tmp_path, monkeypatch):
        line = _Line(12_000_000)
        monkeypatch.setattr(download_manager, "time", SimpleNamespace(monotonic=lambda: line.now))
        bus = SimpleEventBus()
        manager = DownloadManager(event_bus=bus, max_concurrent_downloads=1)
        seen: list[tuple[float | None, float]] = []

        def pause_halfway(event: DownloadProgressEvent) -> None:
            if event.bytes_done > _MODEL_BYTES / 2:
                manager.pause(event.job_id)

        bus.subscribe(DownloadProgressEvent, pause_halfway)
        files = [ResolvedFile(filename="model.safetensors", size=_MODEL_BYTES, url="u/model")]
        handle = manager.enqueue(_make_job(tmp_path, downloader=line, files=files))
        _wait_for(lambda: handle.state() == DownloadState.PAUSED, timeout=30.0)
        bus.unsubscribe(DownloadProgressEvent, pause_halfway)
        bus.subscribe(DownloadProgressEvent, lambda event: seen.append(
            (event.eta_seconds, (event.bytes_total - event.bytes_done) / 12_000_000),
        ))

        line.now += 20
        handle.resume()
        _wait_for(lambda: handle.state() == DownloadState.COMPLETED, timeout=30.0)
        manager.shutdown()

        given = [(left, true) for left, true in seen if left is not None and true > 5]
        assert given and all(left == pytest.approx(true, rel=0.35) for left, true in given)

    def test_nothing_is_given_in_the_first_seconds_while_the_line_gets_up_to_speed(self, tmp_path, monkeypatch):
        seen = _estimates(tmp_path, monkeypatch, _Line(12_000_000), 12_000_000)

        assert all(left is None for at, left, _true in seen if at < 3)


class TestDownloadManagerFailure:
    def test_should_publish_failed_event_when_job_raises(self, tmp_path):
        bus = SimpleEventBus()
        failed: list = []
        bus.subscribe(DownloadFailedEvent, failed.append)

        broken = MagicMock()
        broken.download.side_effect = OSError(28, "No space left on device")
        manager = DownloadManager(event_bus=bus, max_concurrent_downloads=1)
        job = _make_job(tmp_path, downloader=broken)

        handle = manager.enqueue(job)
        _wait_for(lambda: handle.state() == DownloadState.FAILED)

        assert [event.error for event in failed] == ["The disk is full. Free up some space, then try again."]
        manager.shutdown()


class TestDownloadManagerPauseResume:
    def test_pause_should_set_paused_state(self, tmp_path):
        bus = SimpleEventBus()

        # Job that takes long enough to be paused mid-run
        class _HangingDownloader:
            def __init__(self) -> None:
                self.started = threading.Event()

            def download(self, plan, on_progress, cancel_event, pause_event):
                self.started.set()
                while not pause_event.is_set() and not cancel_event.is_set():
                    time.sleep(0.01)

        downloader = _HangingDownloader()
        manager = DownloadManager(event_bus=bus, max_concurrent_downloads=1)
        job = _make_job(tmp_path, downloader=downloader)
        handle = manager.enqueue(job)

        downloader.started.wait(timeout=2)
        handle.pause()

        _wait_for(lambda: handle.state() == DownloadState.PAUSED)
        manager.shutdown()

    def test_cancel_should_set_cancelled_state(self, tmp_path):
        class _HangingDownloader:
            def __init__(self) -> None:
                self.started = threading.Event()

            def download(self, plan, on_progress, cancel_event, pause_event):
                self.started.set()
                while not cancel_event.is_set():
                    time.sleep(0.01)
                raise RuntimeError("cancelled")

        downloader = _HangingDownloader()
        manager = DownloadManager(
            event_bus=SimpleEventBus(), max_concurrent_downloads=1
        )
        job = _make_job(tmp_path, downloader=downloader)
        handle = manager.enqueue(job)

        downloader.started.wait(timeout=2)
        handle.cancel()

        _wait_for(lambda: handle.state() == DownloadState.CANCELLED)
        manager.shutdown()


class _HangingDownloader:
    """Blocks until cancelled/paused so a job can be observed mid-flight."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.calls = 0

    def download(self, plan, on_progress, cancel_event, pause_event):
        self.calls += 1
        self.started.set()
        while not pause_event.is_set() and not cancel_event.is_set():
            time.sleep(0.005)
        raise RuntimeError("interrupted")


class TestDownloadManagerRestart:
    """A re-download with the same job_id must start a fresh run once the
    previous one reached a terminal state (CANCELLED, COMPLETED, FAILED),
    not silently no-op. Only an in-flight job (QUEUED/DOWNLOADING) is
    protected from a duplicate submit.
    """

    def test_enqueue_should_rerun_a_cancelled_job_when_re_enqueued_with_same_id(
        self, tmp_path,
    ):
        bus = SimpleEventBus()
        completed: list = []
        bus.subscribe(DownloadCompletedEvent, completed.append)
        manager = DownloadManager(event_bus=bus, max_concurrent_downloads=1)

        hanging = _HangingDownloader()
        handle = manager.enqueue(_make_job(tmp_path, downloader=hanging))
        hanging.started.wait(timeout=2)
        handle.cancel()
        _wait_for(lambda: handle.state() == DownloadState.CANCELLED)

        # Re-download the same model with a downloader that finishes.
        manager.enqueue(_make_job(tmp_path, downloader=_SlowDownloader()))
        _wait_for(lambda: handle.state() == DownloadState.COMPLETED)

        assert any(e.job_id == "test-model" for e in completed)
        manager.shutdown()

    def test_enqueue_should_rerun_a_completed_job_when_re_enqueued_with_same_id(
        self, tmp_path,
    ):
        bus = SimpleEventBus()
        completed: list = []
        bus.subscribe(DownloadCompletedEvent, completed.append)
        manager = DownloadManager(event_bus=bus, max_concurrent_downloads=1)

        handle = manager.enqueue(_make_job(tmp_path))
        _wait_for(lambda: handle.state() == DownloadState.COMPLETED)
        assert len(completed) == 1

        # Re-download (e.g. after the model was deleted from disk).
        manager.enqueue(_make_job(tmp_path))
        _wait_for(lambda: len(completed) == 2)

        manager.shutdown()

    def test_enqueue_should_be_a_noop_while_job_is_still_downloading(
        self, tmp_path,
    ):
        manager = DownloadManager(
            event_bus=SimpleEventBus(), max_concurrent_downloads=2,
        )
        hanging = _HangingDownloader()
        manager.enqueue(_make_job(tmp_path, downloader=hanging))
        hanging.started.wait(timeout=2)

        # Same id while in-flight: must not start a second worker.
        manager.enqueue(_make_job(tmp_path, downloader=hanging))
        time.sleep(0.1)

        assert hanging.calls == 1
        manager.shutdown()

    def test_re_enqueue_after_cancel_should_reset_progress_counters_to_zero(
        self, tmp_path,
    ):
        manager = DownloadManager(
            event_bus=SimpleEventBus(), max_concurrent_downloads=1,
        )

        class _ProgressThenHang:
            def __init__(self) -> None:
                self.started = threading.Event()

            def download(self, plan, on_progress, cancel_event, pause_event):
                on_progress(50)
                self.started.set()
                while not cancel_event.is_set():
                    time.sleep(0.005)
                raise RuntimeError("cancelled")

        first = _ProgressThenHang()
        handle = manager.enqueue(_make_job(tmp_path, downloader=first))
        first.started.wait(timeout=2)
        _wait_for(lambda: handle.stats().bytes_done == 50)
        handle.cancel()
        _wait_for(lambda: handle.state() == DownloadState.CANCELLED)

        # A fresh run replaces the _ActiveJob, so counters start at zero
        # rather than showing the stale partial fill from the cancelled run.
        blocker = _HangingDownloader()
        manager.enqueue(_make_job(tmp_path, downloader=blocker))
        blocker.started.wait(timeout=2)

        assert handle.stats().bytes_done == 0
        assert handle.stats().speed_bps == 0.0
        manager.shutdown()


class TestDownloadManagerConcurrency:
    def test_should_run_up_to_max_concurrent_jobs_simultaneously(self, tmp_path):
        in_flight = 0
        peak = 0
        lock = threading.Lock()

        class _TrackingDownloader:
            def download(self, plan, on_progress, cancel_event, pause_event):
                nonlocal in_flight, peak
                with lock:
                    in_flight += 1
                    peak = max(peak, in_flight)
                time.sleep(0.05)
                with lock:
                    in_flight -= 1
                plan.target.parent.mkdir(parents=True, exist_ok=True)
                plan.target.write_bytes(b"x" * 100)
                on_progress(100)

        manager = DownloadManager(
            event_bus=SimpleEventBus(), max_concurrent_downloads=3
        )
        downloader = _TrackingDownloader()
        handles = [
            manager.enqueue(_make_job(tmp_path, job_id=f"job{i}", downloader=downloader))
            for i in range(5)
        ]

        for h in handles:
            _wait_for(lambda h=h: h.state() == DownloadState.COMPLETED, timeout=5)

        assert peak <= 3
        assert peak >= 2  # at least 2 ran in parallel
        manager.shutdown()


class _GatedJob:
    """A job that holds its slot until the test opens the gate."""

    def __init__(self, job_id: str, gate: threading.Event, started: list[str]) -> None:
        self.job_id = job_id
        self.total_bytes = 100
        self._gate = gate
        self._started = started

    def run(self, on_progress, cancel_event, pause_event) -> None:
        self._started.append(self.job_id)
        self._gate.wait(5)
        on_progress(100, 100)

    def discard(self) -> None:
        pass


class TestDownloadsPastTheLimitWaitTheirTurn:
    def test_five_downloads_run_at_once_by_default(self):
        gate, started = threading.Event(), []
        manager = DownloadManager(event_bus=SimpleEventBus())
        try:
            for index in range(7):
                manager.enqueue(_GatedJob(f"model-{index}", gate, started))
            _wait_for(lambda: len(started) == 5)
            time.sleep(0.05)
            assert len(started) == 5
        finally:
            gate.set()
            manager.shutdown()

    def test_every_click_is_announced_as_queued_at_once(self):
        bus = SimpleEventBus()
        states: list[tuple[str, str]] = []
        bus.subscribe(DownloadStateChangedEvent, lambda event: states.append((event.job_id, event.state)))
        gate, started = threading.Event(), []
        manager = DownloadManager(event_bus=bus, max_concurrent_downloads=5)
        names = ["parakeet-tdt-0.6b-v3", "parakeet-ultra", "nemotron-speech-streaming-en-0.6b", "qwen3-asr-1.7b",
                 "crisperwhisper-2.0-large", "phonon-2.5-english", "crisperwhisper-2.0-turbo"]
        try:
            for name in names:
                manager.enqueue(_GatedJob(name, gate, started))
            assert [job for job, state in states if state == "queued"] == names
            _wait_for(lambda: len(started) == 5)
            assert manager.state_of("phonon-2.5-english") is DownloadState.QUEUED
            assert manager.state_of("crisperwhisper-2.0-turbo") is DownloadState.QUEUED
        finally:
            gate.set()
            manager.shutdown()

    def test_a_queued_download_starts_when_a_slot_frees(self):
        first_gate, second_gate, started = threading.Event(), threading.Event(), []
        manager = DownloadManager(event_bus=SimpleEventBus(), max_concurrent_downloads=1)
        try:
            manager.enqueue(_GatedJob("first", first_gate, started))
            manager.enqueue(_GatedJob("second", second_gate, started))
            _wait_for(lambda: started == ["first"])

            first_gate.set()

            _wait_for(lambda: started == ["first", "second"])
        finally:
            second_gate.set()
            manager.shutdown()

    def test_a_second_click_on_resume_while_it_waits_its_turn_does_not_start_it_twice(self):
        bus = SimpleEventBus()
        states: list[str] = []
        bus.subscribe(DownloadStateChangedEvent, lambda event: event.job_id == "paused" and states.append(event.state))
        gate, busy, started = threading.Event(), threading.Event(), []
        manager = DownloadManager(event_bus=bus, max_concurrent_downloads=1)
        try:
            handle = manager.enqueue(_GatedJob("paused", gate, started))
            _wait_for(lambda: started == ["paused"])
            handle.pause()
            gate.set()
            _wait_for(lambda: handle.state() is DownloadState.PAUSED)
            manager.enqueue(_GatedJob("running", busy, started))

            handle.resume()
            handle.resume()

            assert handle.state() is DownloadState.QUEUED
            busy.set()
            _wait_for(lambda: handle.state() is DownloadState.COMPLETED)
            assert started == ["paused", "running", "paused"]
            assert states == ["queued", "downloading", "paused", "queued", "downloading", "completed"]
        finally:
            busy.set()
            manager.shutdown()

    def test_cancelling_a_queued_download_never_starts_it(self):
        bus = SimpleEventBus()
        states: list[str] = []
        bus.subscribe(DownloadStateChangedEvent, lambda event: event.job_id == "waiting" and states.append(event.state))
        gate, started = threading.Event(), []
        manager = DownloadManager(event_bus=bus, max_concurrent_downloads=1)
        try:
            manager.enqueue(_GatedJob("running", gate, started))
            manager.enqueue(_GatedJob("waiting", threading.Event(), started))
            manager.cancel("waiting")

            gate.set()

            _wait_for(lambda: manager.state_of("waiting") is DownloadState.CANCELLED)
            assert started == ["running"]
            assert states == ["queued", "cancelled"]
        finally:
            manager.shutdown()


def test_speed_samples_deque_evicts_expired_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections import deque

    now = 100.0
    monkeypatch.setattr(download_manager, "time", SimpleNamespace(monotonic=lambda: now))
    manager = DownloadManager(event_bus=SimpleEventBus(), max_concurrent_downloads=1)
    try:
        active = download_manager._ActiveJob(job=_GatedJob("m", threading.Event(), []), bytes_total=10_000_000)
        assert isinstance(active.speed_samples, deque)
        for step in range(40):
            now += 1.0
            manager._on_bytes(active, (step + 1) * 100_000, 10_000_000)
        assert active.speed_samples[0][0] >= now - download_manager._SPEED_WINDOW_SECONDS
        assert len(active.speed_samples) <= int(download_manager._SPEED_WINDOW_SECONDS) + 1
    finally:
        manager.shutdown()
