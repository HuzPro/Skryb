import json
import logging
import math
import threading
from collections import deque
from pathlib import Path

_logger = logging.getLogger(__name__)

_SAMPLES_PER_ENGINE = 200
_MIN_SAMPLES = 3
_MIN_ESTIMATE_SECONDS = 0.05
_SESSIONS_TO_SEED_FROM = 100


class TranscriptionTimeEstimate:
    """How long a transcription should take, learnt from how long past ones did.

    Kept per model, engine and device, since a model on the CPU and the same
    model on the GPU are different machines as far as the wait goes. The
    fit is a straight line through (audio length, wall time), because a
    fixed start-up cost dominates short clips and the audio length
    dominates long ones.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: dict[str, deque[tuple[float, float]]] = {}

    def record(self, key: str, audio_seconds: float, wall_seconds: float) -> None:
        if not (_is_positive(audio_seconds) and _is_positive(wall_seconds)):
            return
        with self._lock:
            self._samples.setdefault(
                key, deque(maxlen=_SAMPLES_PER_ENGINE),
            ).append((audio_seconds, wall_seconds))

    def estimate(self, key: str, audio_seconds: float) -> float | None:
        with self._lock:
            samples = list(self._samples.get(key, ()))
        if len(samples) < _MIN_SAMPLES or not _is_positive(audio_seconds):
            return None
        audio = [sample[0] for sample in samples]
        wall = [sample[1] for sample in samples]
        # ponytail: least squares, so a slow first run after a model load
        # skews it for a while. Switch to Theil-Sen if the bar visibly lies.
        if max(audio) > min(audio):
            count = len(audio)
            mean_x = sum(audio) / count
            mean_y = sum(wall) / count
            var_x = sum((x - mean_x) ** 2 for x in audio)
            if var_x > 0.0:
                slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(audio, wall)) / var_x
                intercept = mean_y - slope * mean_x
                if slope >= 0.0:
                    return max(float(intercept + slope * audio_seconds), _MIN_ESTIMATE_SECONDS)
        return max(_median(wall), _MIN_ESTIMATE_SECONDS)

    def seed_from(
        self,
        diagnostics_dir: Path,
        skip: Path,
        *,
        target_key: str | None = None,
    ) -> None:
        """Load past timings, oldest first, from the newest session folders."""
        try:
            sessions = sorted(
                (path for path in diagnostics_dir.iterdir() if path != skip),
                reverse=True,
            )[:_SESSIONS_TO_SEED_FROM]
        except OSError as exc:
            _logger.debug("No past timings to learn from: %s", exc)
            return
        if target_key is not None:
            self._seed_newest_for_key(sessions, target_key)
            return
        for session in reversed(sessions):
            for event in _transcription_events(session / "session.jsonl"):
                self._record_event(event)

    def _seed_newest_for_key(self, sessions_newest_first: list[Path], target_key: str) -> None:
        batches: list[list[dict[str, object]]] = []
        target_count = 0
        for session in sessions_newest_first:
            events = _transcription_events(session / "session.jsonl")
            if not events:
                continue
            batches.append(events)
            for event in events:
                if engine_key(event.get("model"), event.get("engine"), event.get("device")) == target_key:
                    audio = _number(event.get("audio_seconds"))
                    wall = _number(event.get("wall_seconds")) - _number(event.get("output_seconds"))
                    if _is_positive(audio) and _is_positive(wall):
                        target_count += 1
            if target_count >= _SAMPLES_PER_ENGINE:
                break
        for events in reversed(batches):
            for event in events:
                self._record_event(event)

    def _record_event(self, event: dict[str, object]) -> None:
        self.record(
            engine_key(event.get("model"), event.get("engine"), event.get("device")),
            _number(event.get("audio_seconds")),
            _number(event.get("wall_seconds")) - _number(event.get("output_seconds")),
        )


def engine_key(model: object, engine: object, device: object) -> str:
    return f"{model}|{engine}|{device}"


def _transcription_events(path: Path) -> list[dict[str, object]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    events = []
    for line in lines:
        if '"transcription"' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if (
            isinstance(event, dict)
            and event.get("event") == "transcription"
            and not event.get("error")
        ):
            events.append(event)
    return events


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


def _is_positive(value: float) -> bool:
    return math.isfinite(value) and value > 0


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return 0.5 * (ordered[mid - 1] + ordered[mid])
