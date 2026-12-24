import ctypes
import ctypes.wintypes
import threading

import pytest

from tests.fakes.hotkeys import raw_input_says
from skryb.hotkeys import keys
from skryb.hotkeys import win32_raw_keyboard as wrk
from skryb.output.win32_key_sender import SKRYB_INPUT_TAG

_BY_BOTH = [
    (keys.VK_LCONTROL, (0x11, 0, 0x1D)), (keys.VK_RCONTROL, (0x11, 2, 0x1D)),
    (keys.VK_LMENU, (0x12, 0, 0x38)), (keys.VK_RMENU, (0x12, 2, 0x38)),
    (keys.VK_LSHIFT, (0x10, 0, 0x2A)), (keys.VK_RSHIFT, (0x10, 0, 0x36)),
    pytest.param(keys.VK_LCONTROL, (0x11, 2, 0x38), id="the Ctrl that comes with AltGr, before its right Alt"),
    (keys.VK_LWIN, (0x5B, 2, 0x5B)), (0x4D, (0x4D, 0, 0x32)), (0x0D, (0x0D, 2, 0x1C)), (0x2D, (0x2D, 0, 0x52)),
    pytest.param(0x67, (0x67, 0, 0x47), id="7 on the number pad with NumLock on"),
    pytest.param(0x24, (0x24, 0, 0x47), id="and off, or with Shift"),
    pytest.param(0x13, (0x13, 4, 0x1D), id="Pause"), pytest.param(0x03, (0x03, 2, 0x46), id="Ctrl and Break"),
]


@pytest.mark.parametrize(("named_by_the_hook", "raw"), _BY_BOTH)
def test_a_key_has_the_name_the_keyboard_hook_gives_it(monkeypatch, named_by_the_hook, raw) -> None:
    """As Windows 11 and Windows Server 2022 gave them to both for the same key."""
    vk, flags, place = raw
    message = ctypes.wintypes.MSG(time=4_000_000_000)

    monkeypatch.setattr(wrk._user32, "GetRawInputData", raw_input_says(vk, flags, place))
    down = wrk.Win32RawKeyboard().read(message)
    monkeypatch.setattr(wrk._user32, "GetRawInputData", raw_input_says(vk, flags | 1, place))
    up = wrk.Win32RawKeyboard().read(message)

    assert (down, up) == ((named_by_the_hook, True, 4_000_000_000), (named_by_the_hook, False, 4_000_000_000))


@pytest.mark.parametrize("raw", [
    pytest.param((0x10, 0, 0x47), id="the hook has a left Shift that goes up, and just as well a right one"),
    pytest.param((0x10, 1, 0x47), id="and here one that goes down"),
    pytest.param((0x11, 0, 0), id="a program pressed a right Ctrl without its place"),
    pytest.param((0x11, 2, 0), id="or an AltGr"), (0x10, 0, 0), (0x10, 2, 0), (0x12, 0, 0), (0x12, 2, 0),
])
def test_a_shift_ctrl_or_alt_is_left_out_that_could_be_either_one(monkeypatch, raw) -> None:
    monkeypatch.setattr(wrk._user32, "GetRawInputData", raw_input_says(*raw))

    assert wrk.Win32RawKeyboard().read(ctypes.wintypes.MSG()) is None


def test_a_key_that_skryb_pressed_itself_is_left_out(monkeypatch) -> None:
    monkeypatch.setattr(wrk._user32, "GetRawInputData", raw_input_says(0x56, 0, 0, SKRYB_INPUT_TAG))

    assert wrk.Win32RawKeyboard().read(ctypes.wintypes.MSG()) is None


def test_the_log_says_when_windows_gives_no_raw_input(monkeypatch, app_caplog) -> None:
    monkeypatch.setattr(wrk._user32, "CreateWindowExW", lambda *_window: None)
    monkeypatch.setattr(wrk._user32, "RegisterRawInputDevices", lambda *_wanted: 0)

    wrk.Win32RawKeyboard().listen()

    assert "No raw input, so a key can be missed" in app_caplog.text


def test_what_waits_comes_in_order_and_up_to_that_moment_and_the_end_of_the_thread_is_left_alone() -> None:
    came: list[int | None] = []

    def with_messages_of_its_own() -> None:
        user32, kernel32, message = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32"), ctypes.wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 0)  # from now on it can have some
        for number in range(1, 6):
            user32.PostThreadMessageW(kernel32.GetCurrentThreadId(), wrk.WM_INPUT, number, 0)
        user32.PostThreadMessageW(kernel32.GetCurrentThreadId(), 0x0012, 0, 0)
        now, raw_keyboard = kernel32.GetTickCount(), wrk.Win32RawKeyboard()

        came.append(raw_keyboard.next_until((now - 60_000) % (1 << 32)))
        while (first := raw_keyboard.next_until(now % (1 << 32))) is not None:
            came.append(first.wParam)
        came.append(user32.GetMessageW(ctypes.byref(message), None, 0, 0))

    thread = threading.Thread(target=with_messages_of_its_own, daemon=True)
    thread.start()
    thread.join(timeout=10)

    assert came == [None, 1, 2, 3, 4, 5, 0]
