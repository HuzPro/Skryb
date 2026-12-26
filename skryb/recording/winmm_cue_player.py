from __future__ import annotations

import ctypes
import io
import logging
import math
import threading
import wave
from collections.abc import Callable
from typing import TYPE_CHECKING

from skryb.recording.preferences import RecordingPreferences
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

if TYPE_CHECKING:
    import numpy as np

_logger = logging.getLogger(__name__)

_UNCHANGED_VOLUME = RecordingPreferences.cue_volume
_SND_ASYNC = 0x0001
_SND_NODEFAULT = 0x0002
_SND_MEMORY = 0x0004
_PLAY_FLAGS = _SND_MEMORY | _SND_ASYNC | _SND_NODEFAULT
_WAV_CACHE_LIMIT = 16


def _on() -> bool:
    return True


def _unchanged() -> float:
    return _UNCHANGED_VOLUME


def _pcm_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode float32 mono samples in [-1, 1] into an in-memory 16-bit PCM WAV."""
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _play_wav_bytes(wav_bytes: bytes) -> None:
    ctypes.windll.winmm.PlaySoundW(wav_bytes, None, _PLAY_FLAGS)


class WinmmCuePlayer(RecordingCuePlayer, ReadyCuePlayer):
    """Plays short cues through Windows' ``PlaySoundW`` without touching PortAudio.

    Opening a fresh ``sounddevice.OutputStream`` costs ~30 ms and contends on
    PortAudio's global lock with microphone open/start. ``PlaySoundW`` hands an
    in-memory WAV straight to Windows' audio mixer in ~0.1 ms, and automatically
    cuts off any previous cue still playing.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        enabled: Callable[[], bool] = _on,
        volume: Callable[[], float] = _unchanged,
        play_wav: Callable[[bytes], None] = _play_wav_bytes,
    ) -> None:
        self._sample_rate = sample_rate
        self._enabled = enabled
        self._volume = volume
        self._play_wav = play_wav
        self._tones: dict[str, np.ndarray] = {}
        self._wav_cache: dict[tuple[str, float], bytes] = {}
        # Pin the last played WAV buffer so GC cannot free it while PlaySoundW plays asynchronously.
        self._active_wav: bytes | None = None
        self._lock = threading.Lock()

    def warm_in_background(self) -> None:
        """Pre-render the start and stop WAV buffers off the startup path."""
        threading.Thread(target=self._warm_safely, daemon=True, name="cue-warm").start()

    def _warm_safely(self) -> None:
        try:
            self._warm_buffers()
        except Exception:  # noqa: BLE001 - warming cues must never crash startup
            _logger.debug("cue warmup failed", exc_info=True)

    def _warm_buffers(self) -> None:
        gain = self._gain_for(self._volume())
        if gain is None:
            return
        with self._lock:
            for name in ("start", "stop", "ready"):
                self._wav_for(name, gain)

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
        self._play_at("stop" if cue == "stop" else "start", volume)

    def _play(self, tone_name: str) -> None:
        if self._enabled():
            self._play_at(tone_name, self._volume())

    def _play_at(self, tone_name: str, volume: float) -> None:
        gain = self._gain_for(volume)
        if gain is None:
            return
        try:
            self._emit(tone_name, gain)
        except Exception:  # noqa: BLE001 - a cue must never break recording
            _logger.debug("recording cue playback failed", exc_info=True)

    def _emit(self, tone_name: str, gain: float) -> None:
        with self._lock:
            wav_bytes = self._wav_for(tone_name, gain)
            self._active_wav = wav_bytes
            self._play_wav(wav_bytes)

    def _wav_for(self, tone_name: str, gain: float) -> bytes:
        key = (tone_name, round(gain, 4))
        cached = self._wav_cache.get(key)
        if cached is not None:
            return cached
        import numpy as np

        wav_bytes = _pcm_wav(self._tone(tone_name) * np.float32(gain), self._sample_rate)
        if len(self._wav_cache) >= _WAV_CACHE_LIMIT:
            self._wav_cache.clear()
        self._wav_cache[key] = wav_bytes
        return wav_bytes

    def _tone(self, name: str) -> np.ndarray:
        tone = self._tones.get(name)
        if tone is not None:
            return tone
        if name == "start":
            tone = tone_to_samples(START_FREQUENCY_HZ, sample_rate=self._sample_rate)
        elif name == "stop":
            tone = tone_to_samples(STOP_FREQUENCY_HZ, sample_rate=self._sample_rate)
        elif name == "ready":
            tone = ready_chime_to_samples(sample_rate=self._sample_rate)
        else:
            tone = warning_to_samples(sample_rate=self._sample_rate)
        self._tones[name] = tone
        return tone

    @staticmethod
    def _gain_for(volume: float) -> float | None:
        gain = min(max(volume, 0.0), 1.0) / _UNCHANGED_VOLUME
        return gain if math.isfinite(gain) and gain > 0 else None
