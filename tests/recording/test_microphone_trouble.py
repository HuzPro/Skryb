"""What Windows says keeps a microphone from being heard."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from skryb.recording import microphone_trouble
from skryb.recording.microphone_trouble import is_muted_in_windows

_HEADSET, _BUILT_IN = "Headset (Gerät für Café ✓)", "Microphone Array"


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
