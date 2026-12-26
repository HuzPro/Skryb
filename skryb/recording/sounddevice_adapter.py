from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from skryb.core.exceptions import AudioRecorderError
from skryb.recording.audio_segment import AudioSegment, without_broken_samples
from skryb.recording.input_devices import (
    SYSTEM_DEFAULT,
    close_tracked_stream,
    connected_preferred_microphone,
    input_device_index,
    microphones_changed,
    open_stream,
    pause_stream,
    portaudio_generation,
    refresh_portaudio,
    restart_stream,
    start_stream,
)
from skryb.recording.microphone_trouble import microphone_error
from skryb.recording.recorder import AudioRecorder

if TYPE_CHECKING:
    import numpy as np
    import sounddevice as sd

_logger = logging.getLogger(__name__)
sd: object | None = None
# 32 ms at 16 kHz: halves first-block latency against 1024 without stressing driver buffers.
_BLOCKSIZE = 512


def _sounddevice() -> object:
    global sd
    if sd is None:
        import sounddevice as _sd

        sd = _sd
    return sd


def _system_default() -> str:
    return SYSTEM_DEFAULT


def _ignore_missing(_name: str) -> None:
    return None


def _no_preferences() -> Sequence[str]:
    return ()


class SoundDeviceAdapter(AudioRecorder):
    """Records from the chosen microphone, or the Windows default without it.

    The choice is read at every start, so picking another microphone, or
    another default in Windows, takes effect on the next recording, and one
    that was unplugged is used again as soon as it is back. The first connected microphone in
    ``preferred_names`` beats the chosen one. ``on_device_missing`` hears
    about one that is gone or won't open once, not once per recording.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        device_name: Callable[[], str] = _system_default,
        on_device_missing: Callable[[str], None] = _ignore_missing,
        device_index: Callable[[str], int | None] = input_device_index,
        devices_changed: Callable[[], bool] = microphones_changed,
        refresh_devices: Callable[[], None] = refresh_portaudio,
        preferred_names: Callable[[], Sequence[str]] = _no_preferences,
        find_preferred: Callable[
            [Sequence[str]], str | None,
        ] = connected_preferred_microphone,
        tail_seconds: float = 0.0,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self._sample_rate = sample_rate
        self._device_name = device_name
        self._preferred_names = preferred_names
        self._find_preferred = find_preferred
        self._on_device_missing = on_device_missing
        self._device_index = device_index
        self._devices_changed = devices_changed
        self._refresh_devices = refresh_devices
        self._tail_seconds = max(0.0, tail_seconds)
        self._sleeper = sleeper
        self._reported_missing: str | None = None
        self._stream: sd.InputStream | None = None
        self._stream_device: int | None = None
        self._stream_generation: int = -1
        self._has_stream_key: bool = False
        self._chunks: list[np.ndarray] = []
        self._is_recording: bool = False
        self._paused = False
        self._on_frame: Callable[[np.ndarray], None] | None = None
        self._np: object | None = None
        self._heard = threading.Event()
        self._lock = threading.Lock()
        self.current_rms = 0.0
        # Every block the driver ever handed over, silent and paused ones too.
        self.blocks = 0
        # What the last recording opened; SYSTEM_DEFAULT for Windows' default.
        self.device_name = SYSTEM_DEFAULT

    def warm_in_background(self) -> None:
        """Open the idle microphone stream on a daemon thread so the first dictation skips cold init."""
        threading.Thread(target=self._warm_safely, daemon=True, name="mic-prewarm").start()

    def _warm_safely(self) -> None:
        try:
            self._warm_stream()
        except Exception:  # noqa: BLE001 - pre-opening must never surface an error or break startup
            _logger.debug("Pre-opening the microphone stream failed.", exc_info=True)

    def _warm_stream(self) -> None:
        with self._lock:
            if self._is_recording or self._stream is not None:
                return
            if self._devices_changed():
                self._refresh_devices()
            name = self._microphone_to_use()
            device = None if name == SYSTEM_DEFAULT else self._device_index(name)
            import numpy as np

            self._np = np
            self._stream = open_stream(lambda: self._create_stream(device))
            self._stream_device = device
            self._stream_generation = portaudio_generation()
            self._has_stream_key = True

    def start_recording(
        self, on_frame: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        with self._lock:
            if self._is_recording:
                raise AudioRecorderError("already recording")
            self._chunks = []
            self.current_rms = 0.0
            self._paused = False
            self._on_frame = on_frame
            self._heard = threading.Event()
            if self._devices_changed():
                self._close_cached_stream()
                self._refresh_devices()
            name = self._microphone_to_use()
            import numpy as np

            self._np = np
            self._is_recording = True
            try:
                self.device_name = self._start_target_stream(name)
            except Exception:
                self._is_recording = False
                self._on_frame = None
                raise

    def _start_target_stream(self, name: str) -> str:
        stream = self._open_by_name(name)
        if stream is not None:
            self._stream = stream
            return name
        self._stream = self._open_default()
        self._report_missing(name)
        return SYSTEM_DEFAULT

    def _microphone_to_use(self) -> str:
        try:
            preferred = self._find_preferred(self._preferred_names())
        except Exception:  # a broken device list falls back to the chosen one
            _logger.warning("Looking for a preferred microphone failed.", exc_info=True)
            preferred = None
        return preferred or self._device_name()

    def _open_by_name(self, name: str) -> sd.InputStream | None:
        """The microphone called ``name``, or None when it's gone or refuses."""
        if name == SYSTEM_DEFAULT:
            return None
        try:
            device = self._device_index(name)
            stream = None if device is None else self._start_or_open(device)
        except _sounddevice().PortAudioError:
            _logger.warning("Opening microphone %r failed.", name, exc_info=True)
            return None
        if stream is not None:
            self._reported_missing = None
        return stream

    def _open_default(self) -> sd.InputStream:
        try:
            return self._open_default_twice()
        except _sounddevice().PortAudioError as error:
            raise microphone_error(error) from error

    def _open_default_twice(self) -> sd.InputStream:
        try:
            return self._start_or_open(None)
        except _sounddevice().PortAudioError:
            _logger.warning("Opening the default microphone failed, so trying once more.", exc_info=True)
            self._close_cached_stream()
            self._refresh_devices()
            return self._open(None)

    def _start_or_open(self, device: int | None) -> sd.InputStream:
        reused = self._reuse_stream(device)
        if reused is not None:
            return reused
        self._close_cached_stream()
        return self._open(device)

    def _reuse_stream(self, device: int | None) -> sd.InputStream | None:
        if (
            self._stream is None
            or not self._has_stream_key
            or self._stream_device != device
            or self._stream_generation != portaudio_generation()
        ):
            return None
        if self._try_restart_cached_stream():
            return self._stream
        self._stream = None
        self._has_stream_key = False
        return None

    def _try_restart_cached_stream(self) -> bool:
        try:
            return restart_stream(self._stream, recording=True)
        except _sounddevice().PortAudioError:
            _logger.debug("Reusing the open microphone stream failed; reopening.", exc_info=True)
            return False

    def _close_cached_stream(self) -> None:
        stream, self._stream = self._stream, None
        self._has_stream_key = False
        if stream is not None:
            close_tracked_stream(stream)

    def _create_stream(self, device: int | None) -> sd.InputStream:
        sd_mod = _sounddevice()
        return sd_mod.InputStream(
            samplerate=self._sample_rate,
            device=device,
            channels=1,
            dtype="float32",
            blocksize=_BLOCKSIZE,
            callback=self._audio_callback,
        )

    def _open(self, device: int | None) -> sd.InputStream:
        stream = start_stream(lambda: self._create_stream(device), recording=True)
        self._stream_device = device
        self._stream_generation = portaudio_generation()
        self._has_stream_key = True
        return stream

    def _report_missing(self, name: str) -> None:
        if name == SYSTEM_DEFAULT or self._reported_missing == name:
            return
        self._reported_missing = name
        try:
            self._on_device_missing(name)
        except Exception:  # a notice must never stop a recording
            _logger.exception("Reporting a missing microphone failed.")

    def stop_recording(self, tail: bool = True) -> AudioSegment | None:
        with self._lock:
            if not self._is_recording:
                raise AudioRecorderError("not recording")
            should_tail = tail and self._tail_seconds > 0.0 and not self._paused
        if should_tail:
            self._sleeper(self._tail_seconds)
        with self._lock:
            if not self._is_recording:
                return None
            self._is_recording = False
            self._on_frame = None
            if self._stream is not None and not pause_stream(self._stream):
                self._stream = None
                self._has_stream_key = False
            chunks = self._chunks
            self._chunks = []
            self.current_rms = 0.0
        if not chunks:
            return None
        import numpy as np

        audio_data = np.concatenate(chunks, axis=0).flatten()
        return AudioSegment(data=audio_data, sample_rate=self._sample_rate)

    def is_recording(self) -> bool:
        return self._is_recording

    def wait_for_sound(self, seconds: float) -> bool:
        return self._heard.wait(seconds)

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        if paused:
            self.current_rms = 0.0

    def dispose(self) -> None:
        with self._lock:
            self._on_frame = None
            self._is_recording = False
            self._close_cached_stream()
            self._chunks = []
            self.current_rms = 0.0

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        if not self._is_recording:
            return
        self.blocks += 1
        self._heard.set()
        # sounddevice delivers (frames, channels); for our mono stream that
        # is (frames, 1). Flatten to a 1-D (frames,) mono buffer so every
        # consumer gets the "float32, mono" frame the recorder contract
        # promises. The batch path already flattened at stop; the streaming
        # path fed the raw 2-D frame straight into the model, where
        # ``torch.stft`` reflect-padded the size-1 trailing axis and crashed.
        if self._paused:
            return
        chunk = without_broken_samples(indata.reshape(-1))
        np_mod = self._np
        if np_mod is None:
            import numpy as np_mod

            self._np = np_mod
        self.current_rms = float(np_mod.sqrt(np_mod.mean(np_mod.square(chunk))))
        self._chunks.append(chunk)
        on_frame = self._on_frame
        if on_frame is not None:
            on_frame(chunk)
