from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

from skryb.recording.recording_cue_player import (
    SAMPLE_RATE,
    START_FREQUENCY_HZ,
    STOP_FREQUENCY_HZ,
    ReadyCuePlayer,
    RecordingCuePlayer,
    ready_chime_to_samples,
    tone_to_samples,
    warning_to_samples,
)
from skryb.recording.preferences import RecordingPreferences

if TYPE_CHECKING:
    import numpy as np


_logger = logging.getLogger(__name__)

# The volume setting's default plays the cues exactly as loud as they were
# before there was a setting; the top of the slider is a little louder.
_UNCHANGED_VOLUME = RecordingPreferences.cue_volume
# Device buffering beyond the cue's own length, so all of it fits in the primed buffers.
_HEADROOM_SECONDS = 0.1


def _on() -> bool:
    return True


def _unchanged() -> float:
    return _UNCHANGED_VOLUME


class SoundDeviceCuePlayer(RecordingCuePlayer, ReadyCuePlayer):
    """Plays cues on the default output device via sounddevice (non-blocking).

    Cue playback must never break recording, so a missing or busy output
    device is swallowed (logged at debug) rather than raised. Whether to
    play and how loud are asked at every cue, so the settings apply live.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        enabled: Callable[[], bool] = _on,
        volume: Callable[[], float] = _unchanged,
    ) -> None:
        self._sample_rate = sample_rate
        self._enabled = enabled
        self._volume = volume
        self._start: np.ndarray | None = None
        self._stop: np.ndarray | None = None
        self._ready: np.ndarray | None = None
        self._warning: np.ndarray | None = None
        self._lock = threading.Lock()
        self._stream = None

    def _tone(self, name: str) -> np.ndarray:
        if name == "start":
            if self._start is None:
                self._start = tone_to_samples(START_FREQUENCY_HZ)
            return self._start
        if name == "stop":
            if self._stop is None:
                self._stop = tone_to_samples(STOP_FREQUENCY_HZ)
            return self._stop
        if name == "ready":
            if self._ready is None:
                self._ready = ready_chime_to_samples()
            return self._ready
        if self._warning is None:
            self._warning = warning_to_samples()
        return self._warning

    def play_start(self) -> None:
        self._play("start")

    def play_stop(self) -> None:
        self._play("stop")

    def play_ready(self) -> None:
        self._play("ready")

    def play_warning(self) -> None:
        self._play("warning")

    def preview(self, cue: str, volume: float) -> None:
        """The start or stop tone at *volume*, so the Settings slider can be heard before saving."""
        self._play_at(self._tone("stop" if cue == "stop" else "start"), volume)

    def _play(self, tone_name: str) -> None:
        if self._enabled():
            self._play_at(self._tone(tone_name), self._volume())

    def _play_at(self, samples: np.ndarray, volume: float) -> None:
        gain = min(max(volume, 0.0), 1.0) / _UNCHANGED_VOLUME
        if not math.isfinite(gain) or gain <= 0:
            return
        try:
            import numpy as np

            self._emit(samples * np.float32(gain))
        except Exception:  # noqa: BLE001 - a cue must never break recording
            _logger.debug("recording cue playback failed", exc_info=True)

    def _emit(self, samples: np.ndarray) -> None:
        import sounddevice as sd

        # sd.play feeds the device from a Python callback as it plays, so a thread holding the GIL
        # stutters the cue; the first dictation after a load held it ~0.5 s reading the tokenizer.
        # Priming hands the whole cue to the device inside start(), before anything else runs.
        stream = sd.OutputStream(
            self._sample_rate, channels=1, dtype="float32",
            callback=_feeder(samples, sd.CallbackStop),
            latency=len(samples) / self._sample_rate + _HEADROOM_SECONDS,
            prime_output_buffers_using_stream_callback=True,
        )
        with self._lock:
            if self._stream is not None:
                self._stream.close()
            self._stream = stream
            stream.start()


def _feeder(samples: np.ndarray, finished: type[Exception]) -> Callable[..., None]:
    """A stream callback that writes *samples* out block by block, then silence, and ends the stream."""
    remaining = samples

    def fill(outdata: np.ndarray, frames: int, _time: object, _status: object) -> None:
        nonlocal remaining
        chunk, remaining = remaining[:frames], remaining[frames:]
        outdata[:len(chunk), 0] = chunk
        outdata[len(chunk):] = 0
        if not len(remaining):
            raise finished

    return fill
