"""Speaker output (WASAPI loopback) and microphone, captured as two 16 kHz mono tracks."""

import collections
import contextlib
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol

import numpy as np

from skryb.recording.audio_segment import without_broken_samples
from skryb.recording.microphone_trouble import microphone_error

RATE = 16000
_GAP = int(0.2 * RATE)  # this far behind the clock means the device went quiet
_MARGIN = int(0.05 * RATE)  # room for a packet still in flight
_POLL_SECONDS = 2.0
_STALL_SECONDS = 5.0
_ASLEEP_SECONDS = 600.0  # neither a block nor a read for this long means the PC slept
_AUDIBLE_PEAK = 0.01
_ZERO_CROSSINGS = 8
_PASSBAND = 0.92
_LOOPBACK_SUFFIX = " [Loopback]"

_log = logging.getLogger(__name__)

Samples = np.ndarray


class Resampler:
    """Windowed-sinc resampling to 16 kHz that carries its filter state from block to block.

    Output sample j sits at input sample j*rate/16000 exactly, so blocks join
    without a click and an hour of audio does not drift. Output lags input by
    half the filter, under a millisecond.
    """

    def __init__(self, rate: int) -> None:
        self.rate = rate
        common = math.gcd(rate, RATE)
        self._up, self._down = RATE // common, rate // common
        cutoff = 0.5 * min(1.0, RATE / rate) * _PASSBAND  # cycles per input sample
        self._half = math.ceil(_ZERO_CROSSINGS / (2 * cutoff))
        self._taps = np.arange(-self._half + 1, self._half + 1)
        distance = self._taps[None, :] - np.arange(self._up)[:, None] / self._up
        window = 0.5 * (1 + np.cos(np.pi * np.clip(distance / self._half, -1, 1)))
        self._kernels = (2 * cutoff * np.sinc(2 * cutoff * distance) * window).astype(np.float32)
        self._buffer = np.zeros(self._half, np.float32)
        self._first = -self._half  # input index of _buffer[0]
        self._next = 0  # index of the next output sample

    def __call__(self, samples: Samples) -> Samples:
        buffer = np.concatenate([self._buffer, samples.astype(np.float32, copy=False)])
        usable = self._first + len(buffer) - 1 - self._half
        last = ((usable + 1) * self._up - 1) // self._down if usable >= 0 else -1
        count = max(0, last + 1 - self._next)
        if count > 8 * self._up:
            # A file's long blocks: every up-th output shares a kernel, so its windows are views, not copies.
            out = np.empty(count, np.float32)
            every = np.lib.stride_tricks.sliding_window_view(buffer, len(self._taps))
            for i in range(self._up):
                base, phase = divmod((self._next + i) * self._down, self._up)
                rows = every[base - self._first + self._taps[0]::self._down][:len(out[i::self._up])]
                out[i::self._up] = np.einsum("ij,j->i", rows, self._kernels[phase])
        else:
            outputs = np.arange(self._next, last + 1, dtype=np.int64)
            bases = outputs * self._down // self._up
            phases = outputs * self._down % self._up
            windows = buffer[(bases - self._first)[:, None] + self._taps[None, :]]
            out = np.einsum("ij,ij->i", windows, self._kernels[phases])
        self._next = max(self._next, last + 1)
        drop = max(0, self._next * self._down // self._up - self._half + 1 - self._first)
        self._buffer, self._first = buffer[drop:], self._first + drop
        return out

    def flush(self) -> Samples:
        """What is still held back, with silence for the missing right context."""
        return self(np.zeros(self._half + 1, np.float32))


class Track:
    """One 16 kHz mono stream whose sample N always sits N/16000 s after start().

    WASAPI loopback sends nothing at all while nothing plays, so read() fills
    those gaps with silence from the wall clock instead of letting time collapse.
    Only the time the PC slept is left out: a night of silence is 2 GB a track.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._blocks: collections.deque[tuple[float, int, int, bytes]] = collections.deque()
        self._t0 = 0.0
        self._awake_at = 0.0
        self._emitted = 0
        self._resampler: Resampler | None = None
        self.last_block_at = 0.0

    def start(self) -> None:
        self._t0 = self._clock()
        self.last_block_at = self._awake_at = self._t0

    def feed(self, data: bytes, rate: int, channels: int) -> None:
        """Audio-callback side: stash the block; read() does the work."""
        now = self._clock()
        self.last_block_at = now
        self._blocks.append((now, rate, channels, data))

    def read(self) -> Samples:
        out: list[Samples] = []
        while self._blocks:
            arrived, rate, channels, data = self._blocks.popleft()
            numbers = without_broken_samples(np.frombuffer(data, np.float32))
            mono = numbers.reshape(-1, channels).mean(axis=1)
            samples = self._resample(mono, rate)
            self._pad_to(self._position(arrived) - len(samples), out)
            out.append(samples)
            self._emitted += len(samples)
        self._pad_to(self._position(self._clock()) - _MARGIN, out)
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def _resample(self, mono: Samples, rate: int) -> Samples:
        tail = np.zeros(0, np.float32)
        if self._resampler is None or rate != self._resampler.rate:
            if self._resampler is not None:
                tail = self._resampler.flush()
            self._resampler = Resampler(rate)
        return np.concatenate([tail, self._resampler(mono)])

    def _position(self, t: float) -> int:
        if t - self._awake_at > _ASLEEP_SECONDS:
            self._t0 += t - self._awake_at
        self._awake_at = t
        return int((t - self._t0) * RATE)

    def _pad_to(self, position: int, out: list[Samples]) -> None:
        if position - self._emitted > _GAP:
            out.append(np.zeros(position - self._emitted, np.float32))
            self._emitted = position


def pick_output(busy: list[str], current: str | None, communications: str | None, default: str | None) -> str | None:
    """The output device to record: stay put while it is still in use, else prefer
    the communications default, then the normal default, then anything busy."""
    if current in busy:
        return current
    for name in (communications, default):
        if name in busy:
            return name
    if busy:
        return busy[0]
    return current or default


class _Stream(Protocol):
    def start_stream(self) -> None: ...
    def is_active(self) -> bool: ...
    def stop_stream(self) -> None: ...
    def close(self) -> None: ...


DeviceInfo = dict[str, object]


class Capture:
    """Records speaker output and a microphone, keeping the speaker side on whichever
    output device a meeting app is actually playing through, and the microphone on the
    first of ``microphones`` that opens: Windows' ids, or none to leave it out."""

    def __init__(self, microphones: Callable[[], Sequence[str]]) -> None:
        self.them = Track()
        self.me = Track()
        self.output_name: str | None = None
        self.warning: str | None = None
        self._microphones = microphones
        self._pa: Any = None  # pyaudiowpatch ships no types
        # By Windows' id and by name, None for one PyAudio doesn't have.
        self._inputs: dict[str, DeviceInfo | None] = {}
        self._outputs: dict[str | None, DeviceInfo | None] = {}
        self._loopback: _Stream | None = None
        self._mic: _Stream | None = None
        self._mic_id: str | None = None  # until one has opened
        self._candidate: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._start_audio()
        self.them.start()
        self.me.start()
        try:
            self._open_first_loopback()
        except Exception as exc:
            self._pa.terminate()
            raise RuntimeError("Skryb couldn't find any sound output to record. Check your sound settings in Windows.") from exc
        try:
            self._open_mic()
        except Exception as exc:  # it is optional: without one, only the speakers are transcribed
            self.warning = f"{microphone_error(exc)} Only what your PC plays is being recorded."
        self._thread = threading.Thread(target=self._watch, name="meeting-capture-watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._end_audio()

    def _start_audio(self) -> None:
        import pyaudiowpatch

        self._pa = pyaudiowpatch.PyAudio()
        for info in self._pa.get_loopback_device_info_generator():
            self._outputs.setdefault(str(info["name"]).removesuffix(_LOOPBACK_SUFFIX), info)

    def _end_audio(self) -> None:
        for stream in (self._loopback, self._mic):
            _close(stream)
        self._loopback = self._mic = None
        self._inputs, self._outputs = {}, {}
        self._audio().terminate()

    def _find_new_devices(self) -> None:
        """PyAudio lists the devices only when it starts. For one plugged in since it has to start again,
        which ends its streams, and the checks that come next open them anew."""
        self._end_audio()
        self._start_audio()

    def _open_first_loopback(self) -> None:
        busy, communications, default, _connected = _output_state()
        self._open_loopback(pick_output(busy, None, communications, default))

    def _audio(self) -> Any:
        assert self._pa is not None
        return self._pa

    def _open_mic(self) -> None:
        """Record the first microphone that opens, or go on with it."""
        wanted = self._microphones()
        if wanted and not self._inputs:  # PyAudio has just started
            inputs = _inputs_of(self._audio())
            self._inputs = dict.fromkeys(wanted)
            self._inputs.update(_by_windows_id(inputs))
        refusal: OSError | None = None
        for microphone in wanted:
            if microphone == self._mic_id and self._mic is not None and self._mic.is_active():
                return
            try:
                self._switch_mic_to(microphone)
            except OSError as exc:
                refusal = exc
            else:
                return
        if refusal is not None:
            raise refusal

    def _switch_mic_to(self, microphone: str) -> None:
        # The one PyAudio takes for Windows' own stands in for one it doesn't have.
        info = self._inputs.get(microphone) or self._audio().get_default_wasapi_device(d_in=True)
        mic = self._open(info, self.me, start=False)  # if it refuses, the old one goes on
        _close(self._mic)
        self._mic, self._mic_id = mic, microphone
        mic.start_stream()
        _log.info("Meeting microphone: %s", info["name"])

    def _open_loopback(self, output_name: str | None) -> None:
        _close(self._loopback)
        self._loopback = None
        if output_name not in self._outputs:
            self._find_new_devices()
            self._outputs.setdefault(output_name, None)
        info = self._outputs[output_name] or self._audio().get_default_wasapi_loopback()
        self._loopback = self._open(info, self.them)
        self.output_name = str(info["name"]).removesuffix(_LOOPBACK_SUFFIX)
        _log.info("Meeting speakers: %s", self.output_name)

    def _open(self, info: DeviceInfo, track: Track, *, start: bool = True) -> _Stream:
        import pyaudiowpatch

        rate, channels = int(float(str(info["defaultSampleRate"]))), int(str(info["maxInputChannels"]))

        def callback(data: bytes, frames: int, time_info: object, status: int) -> tuple[None, int]:
            track.feed(data, rate, channels)
            return None, pyaudiowpatch.paContinue

        stream: _Stream = self._audio().open(
            format=pyaudiowpatch.paFloat32, channels=channels, rate=rate, input=True,
            input_device_index=info["index"], frames_per_buffer=rate // 100, stream_callback=callback, start=start,
        )
        return stream

    def _watch(self) -> None:
        import comtypes

        comtypes.CoInitialize()
        try:
            while not self._stop.wait(_POLL_SECONDS):
                self._check_streams()
        finally:
            comtypes.CoUninitialize()

    def _check_streams(self) -> None:
        for check in (self._look_for_new_microphones, self._follow_meeting_output, self._follow_microphones):
            try:
                check()
            except Exception:
                _log.exception("A check of what the meeting records failed.")

    def _look_for_new_microphones(self) -> None:
        if any(one and one not in self._inputs for one in self._microphones()):
            self._find_new_devices()

    def _follow_microphones(self) -> None:
        first = self._mic_id is None
        with contextlib.suppress(OSError):  # none opens; the next check tries again
            self._open_mic()
        if first and self._mic_id is not None:
            self.warning = "Your microphone works now, so it's being recorded too."

    def _follow_meeting_output(self) -> None:
        busy, communications, default, connected = _output_state()
        current = self.output_name if self.output_name in connected else None
        wanted = pick_output(busy, current, communications, default)
        if self._loopback is None or not self._loopback.is_active():
            _log.warning("The speaker stream stopped; reopening it on %s.", wanted)
            self._open_loopback(wanted)
            self._candidate = None
            return
        if wanted != self.output_name:
            # Switch only when two polls in a row agree, so a blip does not cut audio.
            if self._candidate == wanted:
                self._open_loopback(wanted)
                self._candidate = None
            else:
                self._candidate = wanted
            return
        self._candidate = None
        if self._is_stalled():
            self.warning = f"The sound from {self.output_name} stopped coming through, so Skryb reconnected to it."
            _log.warning(self.warning)
            self._open_loopback(self.output_name)

    def _is_stalled(self) -> bool:
        silent_for = time.monotonic() - self.them.last_block_at
        return silent_for > _STALL_SECONDS and _peak(self.output_name) > _AUDIBLE_PEAK


def _close(stream: _Stream | None) -> None:
    if stream is None:
        return
    try:
        stream.stop_stream()
        stream.close()
    except OSError:
        pass


def _inputs_of(audio: Any) -> list[DeviceInfo]:
    import pyaudiowpatch

    devices = audio.get_device_info_generator_by_host_api(host_api_type=pyaudiowpatch.paWASAPI)
    return [info for info in devices if info["maxInputChannels"]]


def _by_windows_id(inputs: list[DeviceInfo]) -> Iterator[tuple[str, DeviceInfo]]:
    """PyAudio tells a microphone's name, and not its id. Those of one name it has in the same order as Windows."""
    for device in _devices("eCapture"):
        name = str(device.FriendlyName).encode()[:127].decode(errors="ignore")  # all that PyAudio has of a longer one
        info = next((one for one in inputs if one["name"] == name), None)
        if info is not None:
            inputs.remove(info)
            yield device.id, info


def _devices(kind: str) -> list[Any]:
    from pycaw.constants import DEVICE_STATE, EDataFlow
    from pycaw.utils import AudioUtilities

    found = AudioUtilities.GetDeviceEnumerator().EnumAudioEndpoints(EDataFlow[kind].value, DEVICE_STATE.ACTIVE.value)
    return [_named(found.Item(number)) for number in range(found.GetCount())]


def _named(device: Any) -> Any:
    """With its name alone. pycaw's own way reads all of a device's seventy properties, and a meeting looks at
    every device each two seconds."""
    from comtypes import GUID, COMError
    from pycaw.api.mmdeviceapi import PROPERTYKEY
    from pycaw.constants import STGM
    from pycaw.utils import AudioDevice

    friendly_name = PROPERTYKEY(GUID("{A45C254E-DF1C-4EFD-8020-67D146A850E0}"), 14)
    properties: dict[str, object] = {}
    with contextlib.suppress(COMError):  # one without a name is there all the same
        value = device.OpenPropertyStore(STGM.STGM_READ.value).GetValue(friendly_name)
        properties[str(friendly_name)] = value.GetValue()
        value.clear()
    return AudioDevice(device.GetId(), None, properties, device)


def _output_state() -> tuple[list[str], str | None, str | None, list[str]]:
    """Output devices another process is playing on, the communications and normal defaults, and all there are."""
    from pycaw.api.audiopolicy import IAudioSessionControl2
    from pycaw.constants import EDataFlow, ERole
    from pycaw.utils import AudioUtilities

    me = os.getpid()
    busy: list[str] = []
    devices = _devices("eRender")
    for device in devices:
        sessions = device.AudioSessionManager.GetSessionEnumerator()
        for i in range(sessions.GetCount()):
            control = sessions.GetSession(i)
            if control is None:
                continue
            session = control.QueryInterface(IAudioSessionControl2)
            if session.GetState() == 1 and session.GetProcessId() != me:
                busy.append(str(device.FriendlyName))
                break
    enumerator = AudioUtilities.GetDeviceEnumerator()
    defaults: list[str | None] = []
    for role in (ERole.eCommunications, ERole.eConsole):
        defaults.append(str(_named(enumerator.GetDefaultAudioEndpoint(EDataFlow.eRender.value, role.value)).FriendlyName))
    return busy, defaults[0], defaults[1], [str(device.FriendlyName) for device in devices]


def _peak(output_name: str | None) -> float:
    import comtypes
    from pycaw.api.endpointvolume import IAudioMeterInformation

    for device in _devices("eRender"):
        if device.FriendlyName == output_name:
            meter = device._dev.Activate(IAudioMeterInformation._iid_, comtypes.CLSCTX_ALL, None)
            return float(meter.QueryInterface(IAudioMeterInformation).GetPeakValue())
    return 0.0
