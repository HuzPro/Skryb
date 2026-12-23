import contextlib
import ctypes
import math
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from skryb.core.exceptions import MicrophoneError
from skryb.recording import input_devices
from skryb.recording.input_devices import (
    DEFAULT_LABEL,
    SYSTEM_DEFAULT,
    Microphones,
    connected_preferred_microphone,
    default_microphone,
    full_names,
    input_device_index,
    input_device_names,
    is_bluetooth,
    loudness,
    microphones_changed,
    preferred_microphone,
    short_microphone_name,
    windows_endpoint,
)

_windows_inputs = input_devices._windows_inputs

_MME = 0
_WASAPI = 2


def _device(name, hostapi=_MME, inputs=1, outputs=0) -> dict:
    return {
        "name": name,
        "hostapi": hostapi,
        "max_input_channels": inputs,
        "max_output_channels": outputs,
    }


# Shaped like the real list on this machine: MME cuts names at 31
# characters, WASAPI repeats the same hardware in full.
_DEVICES = [
    _device("Microsoft Sound Mapper - Input"),
    _device("Microphone (Maono PD300X Microp"),
    _device("Microphone (DroidCam Audio)"),
    _device("Speakers (Realtek(R) Audio)", inputs=0, outputs=2),
    _device("Microphone (Maono PD300X Microp"),
    _device("   "),
    _device("Mikrofon (Gerät für Café ✓)"),
    _device("Microphone (Maono PD300X Microphone)", hostapi=_WASAPI),
    _device("Microphone (DroidCam Audio)", hostapi=_WASAPI),
]


def _query():
    return _DEVICES, _MME


class TestListing:
    def test_lists_each_microphone_once_in_device_order(self):
        assert input_device_names(_query) == [
            "Microphone (Maono PD300X Microp",
            "Microphone (DroidCam Audio)",
            "Mikrofon (Gerät für Café ✓)",
        ]

    def test_leaves_out_speakers_blank_names_and_the_default_alias(self):
        names = input_device_names(_query)

        assert "Speakers (Realtek(R) Audio)" not in names
        assert "Microsoft Sound Mapper - Input" not in names
        assert all(name.strip() for name in names)

    @pytest.mark.parametrize("mapper", [
        "Microsoft Soundmapper - Input", "Mappeur de sons Microsoft - Input", "Microsoft サウンド マッパー - Input",
    ])
    def test_leaves_out_the_default_alias_in_every_language_of_windows(self, mapper):
        devices = [_device(mapper), *_DEVICES[1:], _device("Studio desk - Input")]

        names = input_device_names(lambda: (devices, _MME))

        assert names == [*input_device_names(_query), "Studio desk - Input"]

    def test_lists_only_the_default_host_api(self):
        assert "Microphone (Maono PD300X Microphone)" not in input_device_names(_query)

    def test_copes_with_thousands_of_devices(self):
        devices = [_device(f"Mic {index % 700}") for index in range(5000)]

        names = input_device_names(lambda: (devices, _MME))

        assert len(names) == 700


class TestFullNames:
    def test_restores_a_name_the_host_api_cut_short(self):
        labels = full_names(["Microphone (Maono PD300X Microp"], _query)

        assert labels == {
            "Microphone (Maono PD300X Microp": "Microphone (Maono PD300X Microphone)",
        }

    def test_keeps_a_name_that_was_never_cut(self):
        assert full_names(["Mikrofon (Gerät für Café ✓)"], _query) == {
            "Mikrofon (Gerät für Café ✓)": "Mikrofon (Gerät für Café ✓)",
        }


class TestFindingTheDevice:
    def test_finds_the_first_matching_microphone_on_the_default_api(self):
        assert input_device_index("Microphone (Maono PD300X Microp", _query) == 1

    def test_the_default_is_never_a_specific_device(self):
        assert input_device_index(SYSTEM_DEFAULT, _query) is None

    @pytest.mark.parametrize(
        "name",
        ["Unplugged USB Mic", "Speakers (Realtek(R) Audio)", "Microphone (Maono PD300X Microphone)"],
    )
    def test_reports_none_for_a_microphone_it_cannot_record_from(self, name):
        assert input_device_index(name, _query) is None


class FakeWinmm:
    """Windows' own list of microphones, and which of them is the default."""

    def __init__(self, default: int, names: list[str | None]) -> None:
        self.default = default
        self.names = names

    def waveInMessage(self, device, message, answer, _more) -> int:
        if message == 0x2015:
            answer._obj.value = self.default
            return 0
        endpoint = f"{{0.0.1.00000000}}.{{{device.value or 0}}}"
        if message == 0x0812:
            answer._obj.value = (len(endpoint) + 1) * ctypes.sizeof(ctypes.c_wchar)
        else:
            answer.value = endpoint
        return 0

    def waveInGetNumDevs(self) -> int:
        return len(self.names)

    def waveInGetDevCapsW(self, number, caps, _size) -> int:
        if self.names[number] is None:
            return 2
        caps._obj.name = self.names[number]
        return 0


class FakeRegistry:
    """``winreg`` with these keys, each with the one value read here or None without it."""

    HKEY_LOCAL_MACHINE = "HKLM"

    def __init__(self, keys: dict[str, str | None]) -> None:
        self._keys = keys

    def OpenKey(self, _root, path):
        if path not in self._keys:
            raise FileNotFoundError(path)
        return contextlib.nullcontext(path)

    def QueryValueEx(self, key, name):
        if self._keys[key] is None or name != "{a45c254e-df1c-4efd-8020-67d146a850e0},24":
            raise FileNotFoundError(name)
        return self._keys[key], 1


def _as_portaudio_lists(names: list[str], default: int) -> SimpleNamespace:
    """sounddevice with these microphones, after the entry PortAudio puts first, and other devices after."""
    devices = [_device("Microsoft Soundmapper - Input")] if names else []
    devices += [_device(name) for name in names]
    devices += [
        _device("Speakers (Realtek(R) Audio)", inputs=0, outputs=2),
        _device("Microphone (Another host API)", hostapi=_WASAPI),
    ]
    return SimpleNamespace(
        query_devices=lambda: devices,
        default=SimpleNamespace(hostapi=_MME, device=(default + 1 if names else -1, 0)),
    )


class TestNoticingThatWindowsChanged:
    _HEADSET, _YETI, _BUILT_IN = "Headset (Gerät für Café ✓)", "Blue Yeti", "Microphone Array"

    @pytest.mark.parametrize(
        ("before", "now", "changed"),
        [
            ((1, [_HEADSET, _YETI]), (1, [_HEADSET, _YETI]), False),
            ((0, [_HEADSET, _YETI]), (1, [_HEADSET, _YETI]), True),
            ((0, [_HEADSET, _YETI]), (0, [_YETI, _HEADSET]), True),
            ((0, [_YETI]), (0, [_YETI, _HEADSET]), True),
            ((0, [_YETI, _HEADSET]), (0, [_YETI]), True),
            ((0, [_YETI, _YETI]), (1, [_YETI, _YETI]), True),
            ((-1, []), (0, [_BUILT_IN]), True),
            ((0, [_BUILT_IN]), (-1, []), True),
            ((-1, []), (-1, []), False),
            ((-1, [_BUILT_IN]), (-1, [_BUILT_IN]), False),
        ],
        ids=[
            "nothing changed", "another default", "another default, listed first", "plugged in", "unplugged",
            "the other of two the same", "the first microphone", "the last one gone", "none at all", "no default",
        ],
    )
    def test_it_compares_windows_now_with_what_portaudio_saw(self, monkeypatch, before, now, changed):
        default, names = before
        monkeypatch.setitem(sys.modules, "sounddevice", _as_portaudio_lists(names, default))
        monkeypatch.setattr(input_devices, "_windows_inputs", lambda: now)

        assert microphones_changed() is changed

    def test_a_thousand_microphones_in_the_same_order_are_no_change(self, monkeypatch):
        names = [f"Microphone {index % 400} (Generic USB Audio Device)"[:31] for index in range(1000)]
        monkeypatch.setitem(sys.modules, "sounddevice", _as_portaudio_lists(names, 999))
        monkeypatch.setattr(input_devices, "_windows_inputs", lambda: (999, list(names)))

        assert microphones_changed() is False

    def test_where_windows_cannot_be_asked_nothing_changed(self, monkeypatch):
        monkeypatch.setattr(input_devices, "_windows_inputs", lambda: None)

        assert microphones_changed() is False

    def test_an_audio_stack_that_fails_to_answer_never_stops_a_recording(self, monkeypatch):
        def broken():
            raise OSError("PortAudio not initialized")

        monkeypatch.setattr(input_devices, "_windows_inputs", broken)

        assert microphones_changed() is False

    def test_windows_answers_with_its_default_and_every_name(self, monkeypatch):
        winmm = FakeWinmm(0, ["Mikrofon (Gerät für Café ✓)", "Blue Yeti", None, "Blue Yeti"])
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(ctypes, "windll", SimpleNamespace(winmm=winmm), raising=False)

        assert _windows_inputs() == (0, ["Mikrofon (Gerät für Café ✓)", "Blue Yeti", "Blue Yeti"])

    @pytest.mark.parametrize(("name", "number"), [("Blue Yeti", 2), ("Webcam", 0), (SYSTEM_DEFAULT, 1)])
    def test_windows_own_id_is_that_of_the_microphone_or_of_the_default(self, monkeypatch, name, number):
        winmm = FakeWinmm(1, ["Webcam", "Mikrofon (Gerät für Café ✓)", "Blue Yeti"])
        monkeypatch.setattr(ctypes, "windll", SimpleNamespace(winmm=winmm), raising=False)
        monkeypatch.setattr(input_devices, "_windows_inputs", lambda: (1, winmm.names))

        assert windows_endpoint(name) == f"{{0.0.1.00000000}}.{{{number}}}"

    @pytest.mark.parametrize(("connected_through", "expected"), [
        ("BTHHFENUM", True), ("BTHENUM", True), ("BTHLEENUM", True), ("USB", False), ("HDAUDIO", False), ("ROOT", False), (None, False),
    ])
    def test_a_microphone_is_on_bluetooth_when_windows_connects_it_that_way(self, monkeypatch, connected_through, expected):
        registry = FakeRegistry({
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture\{1}\Properties": connected_through,
        })
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setitem(sys.modules, "winreg", registry)
        monkeypatch.setattr(ctypes, "windll", SimpleNamespace(winmm=FakeWinmm(1, ["Webcam", "Kopfhörer (Büro ✓)"])), raising=False)
        monkeypatch.setattr(input_devices, "_windows_inputs", _windows_inputs)

        assert is_bluetooth("Kopfhörer (Büro ✓)") is is_bluetooth(SYSTEM_DEFAULT) is expected
        assert is_bluetooth("Webcam") is is_bluetooth("Unplugged since") is False

    def test_a_microphone_whose_name_windows_cuts_at_a_space_is_recognised_everywhere(self, monkeypatch):
        laptop = "Microphone Array (Intel® Smart Sound Technology for Digital Microphones)"
        as_windows_cuts_them = [laptop[:31], "Blue Yeti"]
        portaudio = _as_portaudio_lists(as_windows_cuts_them, 0)
        monkeypatch.setitem(sys.modules, "sounddevice", portaudio)
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(ctypes, "windll", SimpleNamespace(winmm=FakeWinmm(0, as_windows_cuts_them)), raising=False)
        monkeypatch.setattr(input_devices, "_windows_inputs", _windows_inputs)

        listed, _yeti = input_device_names(lambda: (portaudio.query_devices(), _MME))

        assert default_microphone() == listed
        assert windows_endpoint(listed) == "{0.0.1.00000000}.{0}"
        assert microphones_changed() is False

    def test_there_is_no_windows_to_ask_on_another_system(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")

        assert _windows_inputs() is None


class TestTheLevelMeter:
    def _meter(self, monkeypatch, busy: bool, changed: bool) -> list[str]:
        happened: list[str] = []
        monkeypatch.setattr(input_devices, "microphones_changed", lambda: changed)
        stream = Mock()
        stream.start.side_effect = lambda: happened.append("listening")
        monkeypatch.setitem(
            sys.modules, "sounddevice", SimpleNamespace(InputStream=lambda **_kwargs: stream),
        )
        microphones = Microphones(
            is_busy=lambda: busy, query=_query, refresh=lambda: happened.append("rescan"),
        )

        microphones.start_meter(SYSTEM_DEFAULT, on_level=lambda _level: None)
        return happened

    def test_it_listens_to_the_windows_default_of_the_moment(self, monkeypatch):
        assert self._meter(monkeypatch, busy=False, changed=True) == ["rescan", "listening"]

    def test_it_looks_again_only_when_something_changed(self, monkeypatch):
        assert self._meter(monkeypatch, busy=False, changed=False) == ["listening"]

    def test_it_never_looks_again_mid_recording(self, monkeypatch):
        assert self._meter(monkeypatch, busy=True, changed=True) == ["listening"]

    def test_one_that_is_unplugged_is_never_shown_with_the_level_of_another(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(InputStream=Mock()))
        levels: list[float] = []

        with pytest.raises(MicrophoneError, match="^This microphone isn't connected.$"):
            Microphones(query=_query).start_meter("Mikrofon (Büro ✓)", levels.append)

        assert levels == []
        assert not sys.modules["sounddevice"].InputStream.called


class TestLoudness:
    @pytest.mark.parametrize(
        ("rms", "expected"),
        [(1.0, 1.0), (0.1, 2 / 3), (0.001, 0.0), (0.0, 0.0), (-1.0, 0.0), (math.nan, 0.0)],
    )
    def test_maps_level_onto_a_sixty_decibel_scale(self, rms, expected):
        assert loudness(rms) == pytest.approx(expected)


class TestRescanning:
    def _microphones(self, busy: bool) -> tuple[Microphones, list[str]]:
        rescans: list[str] = []
        microphones = Microphones(
            is_busy=lambda: busy, query=_query, refresh=lambda: rescans.append("rescan"),
        )
        return microphones, rescans

    def test_rescans_for_new_hardware_when_asked_and_idle(self):
        microphones, rescans = self._microphones(busy=False)

        microphones.names(rescan=True)

        assert rescans == ["rescan"]

    def test_never_rescans_mid_recording(self):
        microphones, rescans = self._microphones(busy=True)

        names = microphones.names(rescan=True)

        assert rescans == []
        assert names

    def test_lists_nothing_rather_than_failing_when_audio_is_broken(self):
        def broken():
            raise OSError("PortAudio not initialized")

        assert Microphones(query=broken).names() == []

    def test_labels_fall_back_to_the_raw_names_when_audio_is_broken(self):
        def broken():
            raise OSError("PortAudio not initialized")

        assert Microphones(query=broken).labels(["Mic A"]) == {"Mic A": "Mic A"}


def crowded_device_query():
    """A thousand-odd inputs: MME cuts, WASAPI full names, duplicates, blanks."""
    devices = [_device("Microsoft Sound Mapper - Input")]
    for index in range(1000):
        name = f"Microphone {index % 400} (Generic USB Audio Device)"
        devices.append(_device(name[:31]))
        devices.append(_device(name, hostapi=_WASAPI))
    devices += [
        _device(""),
        _device("   "),
        _device("Mikrofon (Gerät für Café ✓)"),
        _device("Microphone (Maono PD300X Microp"),
        _device("Microphone (Maono PD300X Microphone)", hostapi=_WASAPI),
        _device("Headset (Jabra Evolve 20 MS Ste"),
        _device("Headset (Jabra Evolve 20 MS Stereo)", hostapi=_WASAPI),
    ]
    return devices, _MME


class TestTheMenuByTheClock:
    """It asks on the GUI thread, so it can wait neither for a re-scan nor for a microphone that is just opening."""

    CUT, FULL = "Microphone (Maono PD300X Microp", "Microphone (Maono PD300X Microphone)"

    def _connected(self, monkeypatch, *names: str) -> None:
        monkeypatch.setattr(input_devices, "_windows_inputs", lambda: (0, list(names)))

    def test_lists_what_windows_has_right_now_by_the_full_names_last_read(self, monkeypatch):
        microphones = Microphones(query=_query)
        microphones.names_and_labels()

        self._connected(monkeypatch, "Mikrofon (Gerät für Café ✓)", self.CUT, "Headset (Jabra Evolve 20 MS Ste", self.CUT)

        assert microphones.connected_now() == {
            "Mikrofon (Gerät für Café ✓)": "Mikrofon (Gerät für Café ✓)", self.CUT: self.FULL,
            "Headset (Jabra Evolve 20 MS Ste": "Headset (Jabra Evolve 20 MS Ste",
        }
        self._connected(monkeypatch)
        assert microphones.connected_now() == {}

    def test_never_asks_portaudio_which_may_be_busy_for_seconds(self, monkeypatch):
        asked: list[str] = []
        microphones = Microphones(query=lambda: asked.append("query") or _query(), refresh=lambda: asked.append("re-scan"))
        microphones.labels([self.CUT])
        asked.clear()
        self._connected(monkeypatch, self.CUT)

        assert microphones.connected_now() == {self.CUT: self.FULL}
        assert asked == []

    def test_where_windows_cannot_be_asked_portaudio_is(self, monkeypatch):
        monkeypatch.setattr(input_devices, "_windows_inputs", lambda: None)

        assert list(Microphones(query=_query).connected_now()) == input_device_names(_query)


class TestPreferredMicrophones:
    def test_the_first_connected_one_in_the_list_wins_by_its_full_name(self):
        preferred = [
            "Unplugged Blue Yeti",
            "Headset (Jabra Evolve 20 MS Stereo)",
            "Microphone (Maono PD300X Microphone)",
        ]

        chosen = connected_preferred_microphone(preferred, crowded_device_query)

        assert chosen == "Headset (Jabra Evolve 20 MS Ste"

    def test_a_name_saved_the_way_windows_cut_it_still_matches(self):
        chosen = connected_preferred_microphone(
            ["Microphone (Maono PD300X Microp"], crowded_device_query,
        )

        assert chosen == "Microphone (Maono PD300X Microp"

    def test_unicode_names_match_exactly(self):
        assert connected_preferred_microphone(
            ["Mikrofon (Gerät für Café ✓)"], crowded_device_query,
        ) == "Mikrofon (Gerät für Café ✓)"

    def test_nothing_connected_from_the_list_means_no_preference(self):
        assert connected_preferred_microphone(
            ["Unplugged Blue Yeti", "", "   "], crowded_device_query,
        ) is None

    def test_an_empty_list_never_touches_the_audio_stack(self):
        def untouchable():
            raise AssertionError("queried PortAudio for nothing")

        assert connected_preferred_microphone([], untouchable) is None

    def test_duplicate_devices_resolve_to_the_first_of_them(self):
        connected = ["Mic", "Mic", "Mic 2"]

        assert preferred_microphone(["Mic 2", "Mic"], connected, {}) == "Mic 2"
        assert preferred_microphone(["Mic"], connected, {}) == "Mic"

    def test_a_short_name_is_never_mistaken_for_a_longer_one(self):
        assert preferred_microphone(["Mic 2 (USB)"], ["Mic"], {"Mic": "Mic"}) is None


class TestShortNames:
    @pytest.mark.parametrize(
        ("name", "short"),
        [
            ("Microphone (Maono PD300X Microphone)", "Maono PD300X Microphone"),
            ("Microphone (Maono PD300X Microp", "Maono PD300X Microp"),
            ("Microphone (Realtek(R) Audio)", "Realtek(R) Audio"),
            ("Mikrofon (Gerät für Café ✓)", "Gerät für Café ✓"),
            ("Blue Yeti", "Blue Yeti"),
            ("Microphone ()", "Microphone ()"),
            (DEFAULT_LABEL, DEFAULT_LABEL),
        ],
    )
    def test_keeps_the_part_that_names_the_hardware(self, name, short):
        assert short_microphone_name(name) == short


class TestLabels:
    def test_the_windows_default_reads_as_such(self):
        assert Microphones(query=_query).label(SYSTEM_DEFAULT) == "Windows default"

    @pytest.mark.parametrize(("windows", "label"), [
        ((1, ["Mikrofon (Gerät für Café ✓)", "Microphone (Maono PD300X Microp"]), "Microphone (Maono PD300X Microphone)"),
        ((0, ["Mikrofon (Gerät für Café ✓)"]), "Mikrofon (Gerät für Café ✓)"),
        ((-1, []), "Windows default"),
        ((4, ["Mikrofon (Gerät für Café ✓)"]), "Windows default"),
    ], ids=["cut short by Windows", "short enough", "no microphone", "unplugged while asking"])
    def test_the_default_is_named_after_the_microphone_windows_uses_right_now(self, monkeypatch, windows, label):
        monkeypatch.setattr(input_devices, "_windows_inputs", lambda: windows)

        assert Microphones(query=_query).label(SYSTEM_DEFAULT) == label

    def test_a_cut_name_reads_in_full(self):
        assert Microphones(query=_query).label("Microphone (Maono PD300X Microp") == (
            "Microphone (Maono PD300X Microphone)"
        )
