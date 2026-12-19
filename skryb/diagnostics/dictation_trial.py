"""Setup's try-it step: record one take and have the chosen model write it out.

It finds what a first real dictation would otherwise leave the user to discover:
a microphone that hears nothing, sound with no words in it, or a model too slow
for this PC.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from skryb.recording.input_devices import loudness

if TYPE_CHECKING:
    import numpy as np

    from skryb.recording.audio_segment import AudioSegment
    from skryb.recording.recorder import AudioRecorder
    from skryb.transcription.engine import TranscriptionEngine

_logger = logging.getLogger(__name__)

# The meter's 0..1 scale runs from -60 dBFS to full scale; a quiet room sits near 0.15 and speech
# peaks past 0.5. Nothing louder than this in a whole take means the microphone heard no voice.
SILENT_PEAK = 0.2
# A dictation that takes longer to come back than it took to say is too slow to use, past a short
# clip's fixed start-up cost.
SLOW_FLOOR_SECONDS = 2.0


@dataclass(frozen=True)
class TrialTake:
    """One try-it dictation as measured: text is None when no model was there to write it."""

    audio_seconds: float
    peak_level: float
    text: str | None = None
    transcribe_seconds: float | None = None


def trial_problem(take: TrialTake) -> str | None:
    """What went wrong with a try-it dictation: "silent", "no_words", "slow", or None."""
    if take.peak_level < SILENT_PEAK:
        return "silent"
    if take.text is None or take.transcribe_seconds is None:
        return None
    if not take.text.strip():
        return "no_words"
    if take.transcribe_seconds > max(SLOW_FLOOR_SECONDS, take.audio_seconds):
        return "slow"
    return None


class DictationTrial:
    """Records a take on a microphone, then times the chosen model writing it.

    The model stays loaded between takes so "try again" is quick; ``dispose``
    frees it before the app loads its own.
    """

    def __init__(
        self,
        recorder_for: Callable[[str], AudioRecorder],
        engine_for: Callable[[str], TranscriptionEngine],
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._recorder_for = recorder_for
        self._engine_for = engine_for
        self._clock = clock
        self._lock = threading.Lock()
        self._recorder: AudioRecorder | None = None
        self._engine: TranscriptionEngine | None = None
        self._engine_model = ""
        self._peak = 0.0

    def start(self, device: str, on_level: Callable[[float], None]) -> bool:
        """Listen on *device*, reporting its loudness (0..1); False when it cannot be opened."""
        with self._lock:
            self.abandon()
            self._peak = 0.0

            def heard(frame: np.ndarray) -> None:
                level = loudness(float((frame.astype("float64") ** 2).mean() ** 0.5))
                self._peak = max(self._peak, level)
                on_level(level)

            recorder = self._recorder_for(device)
            try:
                recorder.start_recording(heard)
            except Exception:  # whatever the audio driver raises, the take cannot start
                _logger.warning("Opening %r for a try-it take failed.", device, exc_info=True)
                recorder.dispose()
                return False
            self._recorder = recorder
            return True

    def stop(self, model: str = "") -> TrialTake:
        """End the take and measure it. Without a *model* only the microphone is judged.

        Raises whatever loading or running the model raises.
        """
        # ponytail: the model loads here, on the first Stop; load it at Start on a thread if the wait bothers anyone.
        with self._lock:
            segment = self.abandon()
            take = TrialTake(audio_seconds=segment.duration_seconds if segment else 0.0, peak_level=self._peak)
            if segment is None or not model or take.peak_level < SILENT_PEAK:
                return take
            engine = self._engine_with(model)
            started = self._clock()
            text = engine.transcribe(segment).text
            return replace(take, text=text, transcribe_seconds=self._clock() - started)

    def abandon(self) -> AudioSegment | None:
        """Let go of the microphone, whether or not a take was running."""
        recorder, self._recorder = self._recorder, None
        if recorder is None:
            return None
        try:
            return recorder.stop_recording()
        except Exception:  # a take that will not stop cleanly is a take with nothing in it
            _logger.warning("Ending a try-it take failed.", exc_info=True)
            return None
        finally:
            recorder.dispose()

    def dispose(self) -> None:
        self.abandon()
        with self._lock:
            self._drop_engine()

    def _engine_with(self, model: str) -> TranscriptionEngine:
        if self._engine is not None and self._engine_model == model:
            return self._engine
        self._drop_engine()
        self._engine, self._engine_model = self._engine_for(model), model
        try:
            # The warm-up pays the first run's one-off cost, so the take is timed at everyday speed.
            self._engine.load_model()
            self._engine.warmup()
        except Exception:
            self._drop_engine()
            raise
        return self._engine

    def _drop_engine(self) -> None:
        engine, self._engine, self._engine_model = self._engine, None, ""
        if engine is not None:
            engine.dispose()
