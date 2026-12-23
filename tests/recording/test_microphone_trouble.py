"""What Windows says keeps a microphone from being heard, and how the user is told."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest

from skryb.core.exceptions import MicrophoneError
from skryb.recording import input_devices, microphone_trouble
from skryb.recording.microphone_trouble import is_blocked_by_windows, is_muted_in_windows, microphone_error

_HEADSET, _BUILT_IN = "Headset (Gerät für Café ✓)", "Microphone Array"
_SWITCHES = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
_FOR_EVERYONE = ("HKLM", _SWITCHES)
_FOR_ALL_APPS = ("HKCU", _SWITCHES)
_FOR_DESKTOP_APPS = ("HKCU", rf"{_SWITCHES}\NonPackaged")


class PortAudioError(Exception):
    """Shaped like sounddevice's: a text, PortAudio's number, and (driver, number, text) from Windows."""


_BUSY = PortAudioError("Error opening InputStream: Device unavailable [PaErrorCode -9985]", -9985)
_REFUSED = PortAudioError(
    "Error opening InputStream: Unanticipated host error [PaErrorCode -9999]", -9999,
    (0, 1, "Undefinierter externer Fehler."),
)
_WRONG_FORMAT = PortAudioError(
    "Error opening InputStream: Unanticipated host error [PaErrorCode -9999]", -9999,
    (0, 32, "Das angegebene Format wird nicht unterstützt."),
)
_NOTHING_TO_OPEN = PortAudioError("Error querying device -1")
_MEETING_BUSY = OSError(-9985, "Device unavailable")
_MEETING_REFUSED = OSError(-9999, "Unanticipated host error")


class FakeRegistry(ModuleType):
    HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER = "HKLM", "HKCU"

    def __init__(self) -> None:
        super().__init__("winreg")
        self.switches: dict[tuple[str, str], str] = {}

    @contextmanager
    def OpenKey(self, root: str, path: str) -> Iterator[tuple[str, str]]:
        yield root, path

    def QueryValueEx(self, key: tuple[str, str], name: str) -> tuple[str, int]:
        if name != "Value" or key not in self.switches:
            raise FileNotFoundError(2, "Das System kann die angegebene Datei nicht finden")
        return self.switches[key], 1


@pytest.fixture
def switches(monkeypatch) -> dict[tuple[str, str], str]:
    """Windows' switches for the microphone, all on."""
    registry = FakeRegistry()
    registry.switches = dict.fromkeys((_FOR_EVERYONE, _FOR_ALL_APPS, _FOR_DESKTOP_APPS), "Allow")
    monkeypatch.setitem(sys.modules, "winreg", registry)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(microphone_trouble, "is_blocked_by_windows", is_blocked_by_windows)
    return registry.switches


class TestBeingBlockedByWindows:
    @pytest.mark.parametrize("switch", [_FOR_EVERYONE, _FOR_ALL_APPS, _FOR_DESKTOP_APPS])
    def test_one_switch_that_is_off_is_enough(self, switches, switch: tuple[str, str]) -> None:
        assert not is_blocked_by_windows()

        switches[switch] = "Deny"

        assert is_blocked_by_windows()

    def test_a_switch_nobody_ever_touched_blocks_nothing(self, switches) -> None:
        switches[_FOR_ALL_APPS] = "Prompt"
        del switches[_FOR_EVERYONE], switches[_FOR_DESKTOP_APPS]

        assert not is_blocked_by_windows()

    def test_another_system_has_no_such_switches(self, switches, monkeypatch) -> None:
        switches[_FOR_EVERYONE] = "Deny"
        monkeypatch.setattr(sys, "platform", "linux")

        assert not is_blocked_by_windows()


class TestAMicrophoneThatWillNotOpen:
    @pytest.mark.parametrize("error", [_REFUSED, _BUSY, _NOTHING_TO_OPEN, _MEETING_REFUSED])
    def test_blocked_is_the_reason_whatever_the_driver_says(self, switches, error: Exception) -> None:
        switches[_FOR_DESKTOP_APPS] = "Deny"

        told = microphone_error(error)

        assert str(told) == "Windows is blocking the microphone for Skryb."
        assert told.settings == "privacy-microphone"

    @pytest.mark.parametrize("error", [_NOTHING_TO_OPEN, _BUSY, _MEETING_REFUSED])
    def test_without_any_microphone_that_is_what_is_said(self, switches, monkeypatch, error: Exception) -> None:
        monkeypatch.setattr(input_devices, "_windows_inputs", lambda: (-1, []))

        told = microphone_error(error)

        assert (str(told), told.settings) == ("No microphone found.", "")

    @pytest.mark.parametrize(("error", "words", "settings"), [
        (_BUSY, "Another app is using the microphone.", ""),
        (_MEETING_BUSY, "Another app is using the microphone.", ""),
        (_WRONG_FORMAT, "Skryb can't use this microphone's format. Set it to 48000 Hz in Windows.", "sound"),
        (OSError(-9997, "Invalid sample rate"),
         "Skryb can't use this microphone's format. Set it to 48000 Hz in Windows.", "sound"),
        (_REFUSED, "Couldn't open the microphone.", ""),
        (_NOTHING_TO_OPEN, "Couldn't open the microphone.", ""),
        (_MEETING_REFUSED, "Couldn't open the microphone.", ""),
        (RuntimeError(), "Couldn't open the microphone.", ""),
    ])
    def test_the_drivers_numbers_are_put_in_plain_words(
        self, switches, monkeypatch, error: Exception, words: str, settings: str,
    ) -> None:
        monkeypatch.setattr(input_devices, "_windows_inputs", lambda: (0, [_HEADSET, _BUILT_IN]))

        told = microphone_error(error)

        assert (str(told), told.settings) == (words, settings)

    def test_the_drivers_own_words_go_to_the_log(self, switches, app_caplog) -> None:
        microphone_error(_REFUSED)

        assert "Undefinierter externer Fehler." in app_caplog.text

    def test_a_reason_that_was_already_put_in_words_stays_as_it_is(self, switches) -> None:
        said = MicrophoneError("This microphone isn't connected.")

        assert microphone_error(said) is said


@pytest.fixture
def windows(monkeypatch) -> set[str]:
    """A Windows with two microphones, the headset its default; what is in the set is on mute."""
    muted: set[str] = set()
    joined: list[str] = []

    def endpoint_of(name: str) -> str:
        return {"": "{headset}", _HEADSET: "{headset}", _BUILT_IN: "{array}"}[name]

    def device(endpoint: str) -> SimpleNamespace:
        assert joined, "Core Audio was asked on a thread that hasn't joined COM"
        volume = SimpleNamespace(GetMute=lambda: int(endpoint in muted))
        activated = SimpleNamespace(QueryInterface=lambda _interface: volume)
        return SimpleNamespace(Activate=lambda *_args: activated)

    comtypes = ModuleType("comtypes")
    comtypes.CLSCTX_ALL = 23
    comtypes.CoInitialize = lambda: joined.append("com")
    comtypes.CoUninitialize = joined.pop
    utils = ModuleType("pycaw.utils")
    utils.AudioUtilities = SimpleNamespace(GetDeviceEnumerator=lambda: SimpleNamespace(GetDevice=device))
    volumes = ModuleType("pycaw.api.endpointvolume")
    volumes.IAudioEndpointVolume = SimpleNamespace(_iid_="{volume}")
    for name, module in (
        ("comtypes", comtypes), ("pycaw", ModuleType("pycaw")), ("pycaw.utils", utils),
        ("pycaw.api", ModuleType("pycaw.api")), ("pycaw.api.endpointvolume", volumes),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(microphone_trouble, "windows_endpoint", endpoint_of)
    yield muted
    assert not joined, "the thread never left COM"


class TestBeingMutedInWindows:
    def test_it_is_read_from_the_microphone_asked_about(self, windows) -> None:
        windows.add("{array}")

        assert is_muted_in_windows(_BUILT_IN)
        assert not is_muted_in_windows(_HEADSET)

    def test_the_default_is_the_one_windows_uses(self, windows) -> None:
        windows.add("{headset}")

        assert is_muted_in_windows("")

    def test_a_microphone_that_is_gone_is_not_called_muted(self, windows) -> None:
        assert not is_muted_in_windows("Unplugged USB Mic")

    def test_another_system_has_no_such_switch(self, windows, monkeypatch) -> None:
        windows.add("{headset}")
        monkeypatch.setattr(sys, "platform", "linux")

        assert not is_muted_in_windows("")
