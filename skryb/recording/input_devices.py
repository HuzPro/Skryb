"""The microphones PortAudio can see, named the way the user picks them.

Devices are chosen by name, not index: PortAudio renumbers them whenever a
device is plugged in or out, so a saved index would quietly point at a
different microphone. Only the default host API is listed, because every
API repeats the same hardware under its own name and not all of them can
open at the 16 kHz the recorder asks for.
"""

import ctypes
import logging
import math
import sys
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from skryb.core.exceptions import MicrophoneError

_logger = logging.getLogger(__name__)

SYSTEM_DEFAULT = ""
DEFAULT_LABEL = "Windows default"
# Restarting PortAudio while another thread lists devices, opens a stream or
# restarts it too can crash inside the driver; the tray menu and a plugged-in
# device can both ask at once.
_PORTAUDIO_LOCK = threading.Lock()
_PORTAUDIO_GENERATION = 0
# Every stream ``start_stream`` opened, and whether it is a recording.
_streams: weakref.WeakKeyDictionary[Any, bool] = weakref.WeakKeyDictionary()


def portaudio_generation() -> int:
    """Bumped on every PortAudio re-scan so cached streams know when they were invalidated."""
    return _PORTAUDIO_GENERATION

# Host APIs' own names for "whatever Windows' default is", which the
# picker already offers as the default.
_DEFAULT_ALIASES = frozenset({
    "Microsoft Sound Mapper - Input",
    "Primary Sound Capture Driver",
})
# Windows translates that name ("Mappeur de sons Microsoft"); PortAudio lists it first and adds this.
_MAPPER_SUFFIX = " - Input"

_WAVE_MAPPER = ctypes.c_void_p(0xFFFFFFFF)
_DRVM_MAPPER_PREFERRED_GET = 0x2015
_DRV_QUERYFUNCTIONINSTANCEID = 0x0811
_DRV_QUERYFUNCTIONINSTANCEIDSIZE = 0x0812
_WINDOWS_MICROPHONES = r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture"
_CONNECTED_THROUGH = "{a45c254e-df1c-4efd-8020-67d146a850e0},24"  # PKEY_Device_EnumeratorName

# Returns ``sd.query_devices()`` and the default host API's index.
DeviceQuery = Callable[[], tuple[Sequence[dict[str, Any]], int]]


def query_portaudio() -> tuple[Sequence[dict[str, Any]], int]:
    import sounddevice as sd

    with _PORTAUDIO_LOCK:
        return sd.query_devices(), sd.default.hostapi


def refresh_portaudio() -> None:
    """Re-scan the hardware; PortAudio only looks once, at start-up.

    That restarts PortAudio and so closes every open stream, which is why
    nothing happens during a recording.
    """
    import sounddevice as sd

    with _PORTAUDIO_LOCK:
        if any(recording and not stream.closed for stream, recording in list(_streams.items())):
            return
        try:
            _restart(sd)
        except Exception:  # a failed re-scan keeps the old list
            _logger.warning("Could not re-scan audio devices.", exc_info=True)


def _restart(sd: Any) -> None:
    global _PORTAUDIO_GENERATION
    # PortAudio frees the streams it still has. Whoever closes one of those later can
    # close a newer stream that got its address, so each is closed here, by its own object.
    sd.stop()
    for stream in list(_streams):
        close_stream(stream)
    if sd._initialized:  # not after a restart that failed halfway
        sd._terminate()  # the only way to see hot-plugged devices
    sd._initialize()
    _PORTAUDIO_GENERATION += 1


def _start_or_close(stream: Any) -> None:
    try:
        stream.start()
    except Exception:
        close_stream(stream)
        raise


def open_stream(create: Callable[[], Any]) -> Any:
    """Open a stream without starting it, tracked so a PortAudio re-scan closes it safely."""
    with _PORTAUDIO_LOCK:
        stream = create()
        _streams[stream] = False
        return stream


def restart_stream(stream: Any, *, recording: bool = False) -> bool:
    """Start an already-open stream under the PortAudio lock, or return False if a re-scan closed it."""
    with _PORTAUDIO_LOCK:
        if getattr(stream, "closed", False) is True or stream not in _streams:
            return False
        _start_or_close(stream)
        _streams[stream] = recording
        return True


def pause_stream(stream: Any) -> bool:
    """Abort ``stream`` and keep it open for reuse; closes it and returns False if it refuses to stop."""
    with _PORTAUDIO_LOCK:
        if stream in _streams:
            _streams[stream] = False
        stream.abort()
        if not stream.stopped:
            stream.stop()
            stream.close()
            return False
        return True


def close_tracked_stream(stream: Any) -> None:
    """Close a tracked stream under the PortAudio lock, ignoring one already closed by a re-scan."""
    with _PORTAUDIO_LOCK:
        if getattr(stream, "closed", False) is True:
            return
        close_stream(stream)


def start_stream(
    open_stream: Callable[[], Any], *, recording: bool = False, instead_of: Any = None,
) -> Any:
    """Open a stream and start it with no re-scan in between, closing ``instead_of`` first."""
    with _PORTAUDIO_LOCK:
        stream = open_stream()
        _streams[stream] = recording
        if instead_of is not None:
            close_stream(instead_of)
        _start_or_close(stream)
        return stream


def play(samples: Any, sample_rate: int) -> None:
    """Play *samples* without waiting, with no re-scan in between, which would free the stream just opened."""
    import sounddevice as sd

    with _PORTAUDIO_LOCK:
        sd.play(samples, sample_rate)


def stop_playing() -> None:
    import sounddevice as sd

    with _PORTAUDIO_LOCK:
        sd.stop()


def close_stream(stream: Any) -> None:
    """Close ``stream`` at once; closing it twice does nothing."""
    # stop() waits about 40 ms for the block being filled, and then never hands it over.
    stream.abort()
    if not stream.stopped:
        # An unplugged device can refuse abort(), and close() then leaves it open for good.
        stream.stop()
    stream.close()


class _WaveInCaps(ctypes.Structure):
    _fields_ = [
        ("manufacturer", ctypes.c_uint16),
        ("product", ctypes.c_uint16),
        ("version", ctypes.c_uint32),
        ("name", ctypes.c_wchar * 32),
        ("formats", ctypes.c_uint32),
        ("channels", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16),
    ]


def _windows_inputs() -> tuple[int, list[str]] | None:
    """Which microphone is Windows' default right now, and all their names."""
    if sys.platform != "win32":
        return None
    winmm = ctypes.windll.winmm
    default, flags = ctypes.c_int(-1), ctypes.c_int()
    winmm.waveInMessage(
        _WAVE_MAPPER, _DRVM_MAPPER_PREFERRED_GET, ctypes.byref(default), ctypes.byref(flags),
    )
    names: list[str] = []
    caps = _WaveInCaps()
    for number in range(winmm.waveInGetNumDevs()):
        if winmm.waveInGetDevCapsW(number, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
            names.append(caps.name.strip())  # Windows cuts them at 31 characters, also right after a space
    return default.value, names


def windows_endpoint(name: str) -> str:
    """Windows' own id for the microphone called ``name``, for the parts of it that don't go by name."""
    default, names = _windows_inputs() or (-1, [])
    number = ctypes.c_void_p(names.index(name) if name != SYSTEM_DEFAULT else default)
    winmm, size = ctypes.windll.winmm, ctypes.c_size_t()
    winmm.waveInMessage(number, _DRV_QUERYFUNCTIONINSTANCEIDSIZE, ctypes.byref(size), None)
    endpoint = ctypes.create_unicode_buffer(size.value // ctypes.sizeof(ctypes.c_wchar))
    winmm.waveInMessage(number, _DRV_QUERYFUNCTIONINSTANCEID, endpoint, size)
    return endpoint.value


def is_bluetooth(name: str) -> bool:
    """Whether the microphone called ``name`` is on Bluetooth, which carries its sound the way a phone call does."""
    if sys.platform != "win32":
        return False
    import winreg

    try:
        endpoint = windows_endpoint(name).rpartition(".")[2]
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"{_WINDOWS_MICROPHONES}\{endpoint}\Properties") as properties:
            return str(winreg.QueryValueEx(properties, _CONNECTED_THROUGH)[0]).startswith("BTH")
    except (OSError, ValueError):  # only a hint on screen is at stake
        return False


def windows_has_no_microphone() -> bool:
    inputs = _windows_inputs()
    return inputs is not None and not inputs[1]


def default_microphone() -> str:
    """The microphone Windows uses when none is picked, or "" when it won't say."""
    try:
        default, names = _windows_inputs() or (-1, [])
        return names[default] if default >= 0 else SYSTEM_DEFAULT
    except Exception:  # only a name on screen is at stake
        _logger.warning("Asking Windows for its default microphone failed.", exc_info=True)
        return SYSTEM_DEFAULT


def _portaudio_inputs() -> tuple[int, list[str]]:
    """The same, as it was when PortAudio last looked."""
    import sounddevice as sd

    with _PORTAUDIO_LOCK:
        devices, host_api, default = sd.query_devices(), sd.default.hostapi, sd.default.device[0]
    # The first entry is the Sound Mapper, which Windows doesn't count as a microphone.
    names = [
        device["name"].strip() for device in devices
        if device["hostapi"] == host_api and device["max_input_channels"] > 0
    ][1:]
    return max(default - 1, -1), names


def microphones_changed() -> bool:
    """Whether Windows' microphones, or its default one, changed since PortAudio looked.

    PortAudio keeps the default it found, and opens a microphone by the
    number it had then.
    """
    try:
        now = _windows_inputs()
        return now is not None and now != _portaudio_inputs()
    except Exception:  # not knowing must never stop a recording
        _logger.warning("Asking Windows for its microphones failed.", exc_info=True)
        return False


def _input_names_from(devices: Sequence[dict[str, Any]], host_api: int) -> list[str]:
    names = [
        str(device.get("name", "")).strip()
        for device in devices
        if device.get("hostapi") == host_api and device.get("max_input_channels", 0) > 0
    ]
    if names and names[0].endswith(_MAPPER_SUFFIX):
        del names[0]
    return [name for name in dict.fromkeys(names) if name and name not in _DEFAULT_ALIASES]


def _full_names_from(names: Sequence[str], devices: Sequence[dict[str, Any]]) -> dict[str, str]:
    inputs = [
        str(device.get("name", "")).strip()
        for device in devices
        if device.get("max_input_channels", 0) > 0
    ]
    return {
        name: max((full for full in inputs if full.startswith(name)), key=len, default=name)
        for name in names
    }


def input_device_names(query: DeviceQuery = query_portaudio) -> list[str]:
    """Every microphone on the default host API, once each, in PortAudio order."""
    devices, host_api = query()
    return _input_names_from(devices, host_api)


def full_names(names: Sequence[str], query: DeviceQuery = query_portaudio) -> dict[str, str]:
    """Each name as the user would recognise it.

    The default host API on Windows (MME) cuts names at 31 characters;
    another API usually lists the same microphone in full, and the full
    name is the longest one that starts with the cut one.
    """
    devices, _host_api = query()
    return _full_names_from(names, devices)


def input_device_index(
    name: str, query: DeviceQuery = query_portaudio,
) -> int | None:
    """PortAudio's index for the microphone called ``name``, or None."""
    if name == SYSTEM_DEFAULT:
        return None
    devices, host_api = query()
    for index, device in enumerate(devices):
        if (
            str(device.get("name", "")).strip() == name
            and device.get("hostapi") == host_api
            and device.get("max_input_channels", 0) > 0
        ):
            return index
    return None


def preferred_microphone(
    preferred: Sequence[str], connected: Sequence[str], labels: Mapping[str, str],
) -> str | None:
    """The connected microphone that comes first in ``preferred``, or None.

    ``preferred`` holds full names and ``connected`` the names PortAudio
    opens them by, which the default host API may have cut short, so a
    wish matches either the name or its full label.
    """
    by_either: dict[str, str] = {}
    for name in connected:
        by_either.setdefault(name, name)
        by_either.setdefault(labels.get(name, name), name)
    return next((by_either[wish] for wish in preferred if wish in by_either), None)


def connected_preferred_microphone(
    preferred: Sequence[str], query: DeviceQuery = query_portaudio,
) -> str | None:
    if not preferred:
        return None
    names = input_device_names(query)
    return preferred_microphone(preferred, names, full_names(names, query))


def short_microphone_name(name: str) -> str:
    """The hardware part of a name, "Maono PD300X" for "Microphone (Maono PD300X)".

    Windows names most microphones for the kind of endpoint first and the
    hardware second, in brackets that a cut-short name may never close.
    """
    _kind, bracket, hardware = name.partition(" (")
    return (hardware.removesuffix(")").strip() if bracket else "") or name.strip()


def _never_busy() -> bool:
    return False


class Microphones:
    """What the settings page and the tray menu need to offer a microphone.

    ``is_busy`` guards the re-scan: restarting PortAudio mid-recording
    would cut the recording off, so a busy app lists what it already knows.
    """

    def __init__(
        self,
        is_busy: Callable[[], bool] = _never_busy,
        query: DeviceQuery = query_portaudio,
        refresh: Callable[[], None] = refresh_portaudio,
    ) -> None:
        self._is_busy = is_busy
        self._query = query
        self._refresh = refresh
        self._meter: Any = None
        self._full_names: dict[str, str] = {}

    def connected_now(self) -> dict[str, str]:
        """The name and the label of each microphone Windows has right now, without waiting for PortAudio.

        The menu by the clock asks on the GUI thread. A re-scan would hold that up, and so would a
        microphone that is just being opened. The labels are those last read, so a microphone that
        PortAudio hasn't seen yet goes by the name Windows cuts short.
        """
        inputs = _windows_inputs()
        names = self.names() if inputs is None else inputs[1]
        return {name: self._full_names.get(name, name) for name in names if name}

    def labels(self, names: Sequence[str]) -> dict[str, str]:
        try:
            return self._remembered(full_names(names, self._query))
        except Exception:  # fall back to the names as the device reports them
            _logger.debug("Looking up full microphone names failed.", exc_info=True)
            return {name: name for name in names}

    def label(self, name: str) -> str:
        """``name`` in full; for the default, the microphone that is right now."""
        name = name or default_microphone()
        return self.labels([name]).get(name, name) if name else DEFAULT_LABEL

    def names(self, rescan: bool = False) -> list[str]:
        if rescan and not self._is_busy() and self._meter is None:
            self._refresh()
        try:
            return input_device_names(self._query)
        except Exception:  # an audio stack that will not answer lists nothing
            _logger.warning("Listing microphones failed.", exc_info=True)
            return []

    def names_and_labels(self, rescan: bool = False) -> tuple[list[str], dict[str, str]]:
        """Input names and their full labels from a single PortAudio query."""
        if rescan and not self._is_busy() and self._meter is None:
            self._refresh()
        try:
            return self._read_names_and_labels()
        except Exception:  # an audio stack that will not answer lists nothing
            _logger.warning("Listing microphones failed.", exc_info=True)
            return [], {}

    def _read_names_and_labels(self) -> tuple[list[str], dict[str, str]]:
        devices, host_api = self._query()
        names = _input_names_from(devices, host_api)
        return names, self._remembered(_full_names_from(names, devices))

    def _remembered(self, labels: dict[str, str]) -> dict[str, str]:
        self._full_names.update(labels)
        return labels

    def start_meter(self, name: str, on_level: Callable[[float], None]) -> None:
        """Report the loudness of ``name`` (0..1) until ``stop_meter``; raises when it won't open."""
        self.stop_meter()
        if not self._is_busy() and microphones_changed():
            self._refresh()
        device = input_device_index(name, self._query)
        if device is None and name != SYSTEM_DEFAULT:
            raise MicrophoneError("This microphone isn't connected.")
        import sounddevice as sd

        def callback(indata, _frames, _time, _status) -> None:
            rms = float((indata.astype("float64") ** 2).mean() ** 0.5)
            on_level(loudness(rms))

        self._meter = start_stream(lambda: sd.InputStream(
            device=device,
            channels=1,
            dtype="float32",
            blocksize=1024,
            callback=callback,
        ))

    def stop_meter(self) -> None:
        meter, self._meter = self._meter, None
        if meter is None:
            return
        try:
            with _PORTAUDIO_LOCK:
                close_stream(meter)
        except Exception:
            _logger.debug("Closing the level meter failed.", exc_info=True)


_METER_FLOOR_DB = -60.0


def loudness(rms: float) -> float:
    """``rms`` on a decibel scale from 0 (-60 dBFS or quieter) to 1 (full scale)."""
    if not math.isfinite(rms) or rms <= 0:
        return 0.0
    decibels = 20 * math.log10(rms)
    return min(max(1 - decibels / _METER_FLOOR_DB, 0.0), 1.0)
