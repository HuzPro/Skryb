import ctypes
import ctypes.wintypes
from collections.abc import Callable

import pytest

from skryb.hotkeys import keys
from skryb.hotkeys import win32_raw_keyboard as wrk
from skryb.output.win32_key_sender import SKRYB_INPUT_TAG

_BOTH_SIDES = {
    keys.VK_LCONTROL: (0x11, 0, 0x1D), keys.VK_RCONTROL: (0x11, 2, 0x1D),
    keys.VK_LMENU: (0x12, 0, 0x38), keys.VK_RMENU: (0x12, 2, 0x38),
    keys.VK_LSHIFT: (0x10, 0, 0x2A), keys.VK_RSHIFT: (0x10, 0, 0x36),
    keys.VK_LWIN: (0x5B, 2, 0x5B), 0x4D: (0x4D, 0, 0x32), 0x0D: (0x0D, 2, 0x1C), 0x2D: (0x2D, 0, 0x52),
}


def _windows_has(vk: int, flags: int, place: int, extra: int = 0) -> Callable[..., int]:
    def get_raw_input_data(_handle: int, _what: int, into: object, _size: object, _header: int) -> int:
        raw = into._obj
        raw.VKey, raw.Flags, raw.MakeCode, raw.ExtraInformation = vk, flags, place, extra
        return ctypes.sizeof(raw)
    return get_raw_input_data


@pytest.mark.parametrize(("named_by_the_hook", "raw"), _BOTH_SIDES.items())
def test_a_key_has_the_name_the_keyboard_hook_gives_it(monkeypatch, named_by_the_hook, raw) -> None:
    """As Windows 11 and Windows Server 2022 gave them to both for the same key."""
    vk, flags, place = raw
    message = ctypes.wintypes.MSG(time=4_000_000_000)

    monkeypatch.setattr(wrk._user32, "GetRawInputData", _windows_has(vk, flags, place))
    down = wrk.Win32RawKeyboard().read(message)
    monkeypatch.setattr(wrk._user32, "GetRawInputData", _windows_has(vk, flags | 1, place))
    up = wrk.Win32RawKeyboard().read(message)

    assert (down, up) == ((named_by_the_hook, True, 4_000_000_000), (named_by_the_hook, False, 4_000_000_000))


def test_a_key_that_skryb_pressed_itself_is_left_out(monkeypatch) -> None:
    monkeypatch.setattr(wrk._user32, "GetRawInputData", _windows_has(0x56, 0, 0, SKRYB_INPUT_TAG))

    assert wrk.Win32RawKeyboard().read(ctypes.wintypes.MSG()) is None


def test_the_log_says_when_windows_gives_no_raw_input(monkeypatch, app_caplog) -> None:
    monkeypatch.setattr(wrk._user32, "CreateWindowExW", lambda *_window: None)
    monkeypatch.setattr(wrk._user32, "RegisterRawInputDevices", lambda *_wanted: 0)

    wrk.Win32RawKeyboard().listen()

    assert "No raw input, so a key can be missed" in app_caplog.text
