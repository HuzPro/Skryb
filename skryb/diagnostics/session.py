from __future__ import annotations

import logging
import shutil
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from skryb.core.build_info import app_version
from skryb.core.config import ConfigurationStore
from skryb.core.exceptions import ConfigurationError
from skryb.core.paths import AppPaths
from skryb.core.timestamps import utc_iso, utc_now
from skryb.core.startup_log import (
    is_owned_session,
    process_started_at,
    process_uptime_seconds,
)
from skryb.diagnostics.jsonl import JsonlWriter
from skryb.diagnostics.profiler import NULL_PROFILER, LatencyProfiler
from skryb.downloads.failure import in_words
from skryb.output.dictation_trace import TYPED_FIELD, DictationTrace
from skryb.diagnostics.timing_estimate import (
    TranscriptionTimeEstimate,
    engine_key,
)
from skryb.recording.audio_segment import AudioSegment, save_recording
from skryb.transcription.engine_factory import (
    probed_hardware_kind,
    resolve_device,
    resolve_engine_id,
    selectable_engine_ids,
)
from skryb.transcription.engine_registry import EngineRegistry
from skryb.transcription.hardware_detector import HardwareDetector
from skryb.transcription.model_info import DEFAULT_MODEL, get_model_info
from skryb.transcription.result import TranscriptionResult

if TYPE_CHECKING:
    import numpy as np

_logger = logging.getLogger(__name__)

# 20 ms is short enough that the quietest tenth of the frames is room
# tone rather than speech, which is what makes it usable as a noise
# floor. Without it a bad transcription cannot be told apart from a
# noisy room after the fact.
_LEVEL_FRAME_SECONDS = 0.02
_NOISE_FLOOR_QUANTILE = 0.1


def content_recording_enabled(config: ConfigurationStore) -> bool:
    return (
        config.get("diagnostics.enabled", True) is True
        and config.get("diagnostics.capture_content", False) is True
    )


@dataclass(frozen=True)
class _AudioLevels:
    rms: float
    peak: float
    noise_floor: float


def _trace_fields(trace: DictationTrace | None, capture_content: bool) -> dict[str, object]:
    if trace is None or not capture_content:
        return {}
    return {TYPED_FIELD: trace.typed or ""}


def _audio_levels(audio: AudioSegment) -> _AudioLevels:
    import numpy as np

    samples = np.asarray(audio.data, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        return _AudioLevels(rms=0.0, peak=0.0, noise_floor=0.0)
    return _AudioLevels(
        rms=float(np.sqrt(np.mean(np.square(samples)))),
        peak=float(np.max(np.abs(samples))),
        noise_floor=_noise_floor(samples, audio.sample_rate),
    )


def _noise_floor(samples: np.ndarray, sample_rate: int) -> float:
    import numpy as np

    frame = max(int(sample_rate * _LEVEL_FRAME_SECONDS), 1)
    whole_frames = samples.size // frame
    if whole_frames == 0:
        return float(np.sqrt(np.mean(np.square(samples))))
    frames = samples[: whole_frames * frame].reshape(whole_frames, frame)
    frame_levels = np.sqrt(np.mean(np.square(frames), axis=1))
    return float(np.quantile(frame_levels, _NOISE_FLOOR_QUANTILE))


def _holds_dictations(session_dir: Path) -> bool:
    return any(any((session_dir / folder).glob("*")) for folder in ("audio", "transcripts"))


class SessionDiagnostics:
    def __init__(
        self,
        paths: AppPaths,
        config: ConfigurationStore,
        registry: EngineRegistry,
        hardware_detector: HardwareDetector,
        *,
        defer_startup_io: bool = False,
        profiler: LatencyProfiler = NULL_PROFILER,
    ) -> None:
        self._paths = paths
        self._config = config
        self._registry = registry
        self._hardware_detector = hardware_detector
        self._profiler = profiler
        retain_sessions = config.get("diagnostics.retain_sessions", 50)
        self._retain_sessions = (
            retain_sessions
            if isinstance(retain_sessions, int)
            and not isinstance(retain_sessions, bool)
            else 50
        )
        self._events = JsonlWriter(paths.session_dir / "session.jsonl")
        self._lock = threading.Lock()
        self._transcription_count = 0
        self._stopped = False
        self._housekeeping_started = False
        self._active_model, self._active_engine = self._model_context()
        self._active_device = self._configured_device()
        self._timing = TranscriptionTimeEstimate()
        if not defer_startup_io:
            self._prune_sessions()
        self._record_app_started()
        if not defer_startup_io:
            self._housekeeping_started = True
            self._start_timing_seed_thread()

    def start_background_housekeeping(self) -> None:
        """Run session pruning and timing-seed off the startup path once the app is idle."""
        with self._lock:
            if self._housekeeping_started:
                return
            self._housekeeping_started = True
        threading.Thread(
            target=self._run_housekeeping,
            name="diagnostics-housekeeping",
            daemon=True,
        ).start()

    def _run_housekeeping(self) -> None:
        self._prune_sessions()
        self._timing.seed_from(
            self._paths.diagnostics_dir,
            self._paths.session_dir,
            target_key=self._engine_key(),
        )

    def _start_timing_seed_thread(self) -> None:
        threading.Thread(
            target=self._timing.seed_from,
            args=(self._paths.diagnostics_dir, self._paths.session_dir),
            name="timing-seed",
            daemon=True,
        ).start()

    def estimate_transcription_seconds(self, audio_seconds: float) -> float | None:
        return self._timing.estimate(self._engine_key(), audio_seconds)

    def recording_cancelled(self, audio: AudioSegment | None) -> None:
        """Keep a cancelled recording, so a stray cancel can be undone."""
        index = self._next_transcription_index()
        audio_path = Path("audio") / f"{index:04d}.flac"
        saved = content_recording_enabled(self._config) and audio is not None
        if saved:
            self._attempt_write(
                f"audio {index}",
                lambda: self._save_audio(self._paths.session_dir / audio_path, audio),
            )
        self._write_event(
            {
                "event": "cancelled",
                "index": index,
                "at": utc_iso(utc_now()),
                "model": self._active_model,
                "engine": self._active_engine,
                "audio_seconds": audio.duration_seconds if audio is not None else 0.0,
                "audio_path": audio_path.as_posix() if saved else "",
            }
        )
        _logger.info("recording cancelled index=%d", index)

    def _engine_key(self) -> str:
        return engine_key(self._active_model, self._active_engine, self._active_device)

    @property
    def active_device(self) -> str:
        """The device the engine last loaded on, or the configured one before that."""
        return self._active_device

    @property
    def active_model(self) -> str:
        return self._active_model

    @property
    def active_engine(self) -> str:
        return self._active_engine

    def engine_loaded(self, seconds: float, device: str) -> None:
        model, engine = self._model_context()
        self._active_model = model
        self._active_engine = engine
        self._active_device = device
        self._write_event(
            {
                "event": "engine_loaded",
                "at": utc_iso(utc_now()),
                "model": model,
                "engine": engine,
                "device": device,
                "seconds": seconds,
                "error": None,
            }
        )
        self._profiler.record_engine_event(
            "engine_loaded", model=model, engine=engine, device=device, seconds=round(seconds, 3),
        )

    def engine_load_failed(
        self,
        seconds: float,
        error: Exception,
        device: str,
    ) -> None:
        model, engine = self._model_context()
        self._write_event(
            {
                "event": "engine_load_failed",
                "at": utc_iso(utc_now()),
                "model": model,
                "engine": engine,
                "device": device,
                "seconds": seconds,
                "error": str(error),
            }
        )
        self._profiler.record_engine_event(
            "engine_load_failed", model=model, engine=engine, device=device, seconds=round(seconds, 3),
        )

    def transcription_finished(
        self,
        audio: AudioSegment | None,
        outcome: TranscriptionResult | Exception,
        requested_at: datetime,
        output_seconds: float = 0.0,
        trace: DictationTrace | None = None,
    ) -> Path | None:
        """Log one transcription, and return the file its sound was saved in, if it was.

        ``output_seconds`` is the part of the wall time spent after the
        engine, in the text pipeline; the timing estimate leaves it out.
        ``trace`` adds what was typed, only while content capture is on,
        like the transcript itself. What went into a password box is not kept.
        """
        index = self._next_transcription_index()
        finished_at = utc_now()
        if audio is not None and not isinstance(outcome, Exception):
            self._timing.record(
                self._engine_key(),
                audio.duration_seconds,
                (finished_at - requested_at).total_seconds() - output_seconds,
            )
        if isinstance(outcome, Exception):
            text = ""
            engine_seconds: float | None = None
            language_probability = 0.0
            error: str | None = in_words(outcome)
        else:
            text = outcome.text
            engine_seconds = outcome.transcription_seconds
            language_probability = outcome.language_probability
            error = None
        is_empty = not text.strip()
        secret = trace is not None and trace.secret
        if secret:
            text = ""  # so not even its length is on record
        levels = (
            _audio_levels(audio) if audio is not None
            else _AudioLevels(rms=0.0, peak=0.0, noise_floor=0.0)
        )
        audio_path = Path("audio") / f"{index:04d}.flac"
        transcript_path = Path("transcripts") / f"{index:04d}.txt"
        capture_content = content_recording_enabled(self._config) and not secret
        sound_is_saved = capture_content and audio is not None and self._attempt_write(
            f"audio {index}",
            lambda: self._save_audio(self._paths.session_dir / audio_path, audio),
        )
        if capture_content:
            self._attempt_write(
                f"transcript {index}",
                lambda: self._save_transcript(
                    self._paths.session_dir / transcript_path,
                    text,
                ),
            )
        if self._config.get("diagnostics.enabled", True) is True:
            question_fields = (
                {"question_probability": round(outcome.question_probability, 4)}
                if not isinstance(outcome, Exception) and outcome.question_probability is not None
                else {}
            )
            self._write_event(
                {
                    "event": "transcription",
                    "index": index,
                    "requested_at": utc_iso(requested_at),
                    "finished_at": utc_iso(finished_at),
                    "wall_seconds": (finished_at - requested_at).total_seconds(),
                    "output_seconds": output_seconds,
                    "engine_seconds": engine_seconds,
                    "model": self._active_model,
                    "engine": self._active_engine,
                    "device": self._active_device,
                    "audio_seconds": audio.duration_seconds
                    if audio is not None
                    else 0.0,
                    **question_fields,
                    "sample_rate": audio.sample_rate if audio is not None else 0,
                    "audio_rms": levels.rms,
                    "audio_peak": levels.peak,
                    "audio_noise_floor": levels.noise_floor,
                    "language_probability": language_probability,
                    "unsure": not isinstance(outcome, Exception) and outcome.unsure,
                    "audio_path": audio_path.as_posix()
                    if capture_content and audio is not None else "",
                    "text": text if capture_content else "",
                    "transcript_path": transcript_path.as_posix()
                    if capture_content else "",
                    "char_count": len(text),
                    "word_count": len(text.split()),
                    "is_empty": is_empty,
                    "error": error,
                    **_trace_fields(trace, capture_content),
                }
            )
        _logger.info(
            "transcription index=%d audio_seconds=%.3f engine_seconds=%s "
            "char_count=%d word_count=%d",
            index,
            audio.duration_seconds if audio is not None else 0.0,
            f"{engine_seconds:.3f}" if engine_seconds is not None else "n/a",
            len(text),
            len(text.split()),
        )
        return self._paths.session_dir / audio_path if sound_is_saved else None

    def dispose(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            transcription_count = self._transcription_count
        self._write_event(
            {
                "event": "app_stopped",
                "stopped_at": utc_iso(utc_now()),
                "uptime_seconds": process_uptime_seconds(),
                "transcription_count": transcription_count,
            }
        )

    def _record_app_started(self) -> None:
        self._write_event(
            {
                "event": "app_started",
                "started_at": utc_iso(process_started_at()),
                "app_version": self._app_version(),
                "model": self._active_model,
                "engine": self._active_engine,
                "device": self._active_device,
                "hardware_kind": probed_hardware_kind(
                    self._config, self._registry, self._hardware_detector,
                    self._paths.models_dir,
                ),
                "os": _os_label(),
                "python_version": _python_version(),
            }
        )

    def _write_event(self, event: dict[str, object]) -> None:
        if self._config.get("diagnostics.enabled", True) is not True:
            return
        self._attempt_write(
            str(event["event"]),
            lambda: self._events.append(event),
        )

    def _attempt_write(self, operation: str, write: Callable[[], None]) -> bool:
        try:
            write()
        except Exception as exc:  # noqa: BLE001
            _logger.warning("Diagnostics write failed for %s: %s", operation, exc)
            return False
        return True

    def _prune_sessions(self) -> None:
        if self._retain_sessions <= 0:
            return  # 0 keeps every session: the logs double as a training set.
        retained_previous = self._retain_sessions - 1
        try:
            previous = sorted(
                path
                for path in self._paths.diagnostics_dir.iterdir()
                if path != self._paths.session_dir and is_owned_session(path)
            )
        except Exception as exc:  # noqa: BLE001
            _logger.warning("Diagnostics session scan failed: %s", exc)
            return
        expired_count = max(len(previous) - retained_previous, 0)
        for path in previous[:expired_count]:
            if _holds_dictations(path):
                continue  # those stay as long as the history's own "Keep for" setting says
            self._attempt_write(
                f"prune {path.name}",
                lambda path=path: shutil.rmtree(path),
            )

    def _next_transcription_index(self) -> int:
        with self._lock:
            self._transcription_count += 1
            return self._transcription_count

    def _model_context(self) -> tuple[str, str]:
        model = str(self._config.get("transcription.model_size", DEFAULT_MODEL))
        try:
            model_info = get_model_info(model)
        except ConfigurationError:
            return model, "unknown"
        configured_engine = self._config.get("transcription.engine", "auto")
        if isinstance(configured_engine, str) and configured_engine != "auto":
            return model, configured_engine
        if not model_info.compatible_engines:
            return model, "unknown"
        # The engine auto-selection would run here, not merely the first one listed.
        return model, resolve_engine_id(
            self._config, model_info, self._hardware_detector, self._registry,
        )

    def _configured_device(self) -> str:
        return resolve_device(
            self._config,
            self._registry,
            self._hardware_detector,
            selectable_engine_ids(
                self._config, self._registry, self._paths.models_dir,
            ),
        )

    @staticmethod
    def _save_audio(path: Path, audio: AudioSegment) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_recording(path, audio)

    @staticmethod
    def _save_transcript(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    @staticmethod
    def _app_version() -> str:
        return app_version()


def _os_label() -> str:
    if sys.platform == "win32":
        ver = sys.getwindowsversion()
        release = "11" if ver.major == 10 and ver.build >= 22000 else str(ver.major)
        return f"Windows-{release}-{ver.major}.{ver.minor}.{ver.build}"
    import platform

    return platform.platform()


def _python_version() -> str:
    info = sys.version_info
    return f"{info.major}.{info.minor}.{info.micro}"
