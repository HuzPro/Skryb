import ctypes
import sys
from unittest.mock import MagicMock, patch

import pytest

from skryb.hotkeys import keys
from skryb.hotkeys import win32_keyboard_hook as wkh
from skryb.hotkeys import win32_mouse_hook as wmh
from skryb.hotkeys.win32_mouse_hook import Win32MouseHook

_WM_MOUSEMOVE = 0x0200
_WM_LBUTTONDOWN = 0x0201
_WM_RBUTTONUP = 0x0205
_WM_MOUSEWHEEL = 0x020A


def _lparam(mouse_data: int = 0):
    info = wmh._MSLLHOOKSTRUCT(mouseData=mouse_data)
    return info, ctypes.addressof(info)


@pytest.mark.parametrize(("message", "mouse_data", "expected"), [
    (wmh._WM_MBUTTONDOWN, 0, (True, keys.VK_MBUTTON)),
    (wmh._WM_MBUTTONUP, 0, (False, keys.VK_MBUTTON)),
    (wmh._WM_XBUTTONDOWN, 0x0001 << 16, (True, keys.VK_XBUTTON1)),
    (wmh._WM_XBUTTONUP, 0x0001 << 16, (False, keys.VK_XBUTTON1)),
    (wmh._WM_XBUTTONDOWN, 0x0002 << 16, (True, keys.VK_XBUTTON2)),
    (wmh._WM_XBUTTONUP, 0x0002 << 16, (False, keys.VK_XBUTTON2)),
])
def test_buttons_three_to_five_reach_the_handler_as_keys(message, mouse_data, expected):
    handler = MagicMock(return_value=False)
    info, lparam = _lparam(mouse_data)

    Win32MouseHook(handler)._dispatch(message, lparam)

    handler.assert_called_once_with(*expected, 0.0)


def test_moves_wheel_and_left_right_clicks_never_reach_the_handler():
    handler = MagicMock(return_value=True)
    hook = Win32MouseHook(handler)
    info, lparam = _lparam()

    swallowed = [
        hook._dispatch(message, lparam)
        for message in [_WM_MOUSEMOVE] * 2000 + [_WM_LBUTTONDOWN, _WM_RBUTTONUP, _WM_MOUSEWHEEL]
    ]

    assert not any(swallowed)
    handler.assert_not_called()


@patch.object(wkh, "_user32")
def test_a_button_the_handler_claims_is_swallowed(mock_user32):
    hook = Win32MouseHook(MagicMock(return_value=True))
    info, lparam = _lparam(0x0001 << 16)

    result = hook._hook_proc(wkh._HC_ACTION, wmh._WM_XBUTTONDOWN, lparam)

    assert result == wkh._SUPPRESS
    mock_user32.CallNextHookEx.assert_not_called()


@patch.object(wkh, "_user32")
def test_a_button_the_handler_leaves_is_passed_on(mock_user32):
    mock_user32.CallNextHookEx.return_value = 0
    hook = Win32MouseHook(MagicMock(return_value=False))
    info, lparam = _lparam(0x0002 << 16)

    hook._hook_proc(wkh._HC_ACTION, wmh._WM_XBUTTONUP, lparam)

    mock_user32.CallNextHookEx.assert_called_once()


@patch.object(wkh, "_kernel32")
@patch.object(wkh, "_user32")
def test_start_installs_a_mouse_hook_and_stop_removes_it(mock_user32, mock_kernel32):
    mock_user32.SetWindowsHookExW.return_value = 777
    mock_user32.GetMessageW.return_value = 0
    mock_kernel32.GetCurrentThreadId.return_value = 42
    hook = Win32MouseHook(MagicMock())

    hook.start()
    hook.stop()

    assert mock_user32.SetWindowsHookExW.call_args.args[0] == wmh._WH_MOUSE_LL
    mock_user32.UnhookWindowsHookEx.assert_called_once_with(777)


class TestAMouseHookThatWindowsStoppedCalling:
    @pytest.fixture
    def pointer(self) -> list[tuple[int, int] | None]:
        """Where the pointer is; None while Windows won't say."""
        return [(960, 540)]

    @pytest.fixture
    def user32(self, monkeypatch, pointer) -> MagicMock:
        def where(point) -> int:
            if pointer[0] is None:
                return 0
            point._obj.x, point._obj.y = pointer[0]
            return 1

        user32 = MagicMock()
        user32.GetCursorPos.side_effect = where
        user32.SetWindowsHookExW.side_effect = range(11, 1000)
        monkeypatch.setattr(wkh, "_user32", user32)
        monkeypatch.setattr(wmh, "_user32", user32)
        return user32

    @pytest.fixture
    def hook(self, user32) -> Win32MouseHook:
        hook = Win32MouseHook(MagicMock(return_value=False))
        hook._install_hook()
        hook._look()
        return hook

    def test_it_is_put_back_once_the_pointer_moves_unheard(self, user32, hook, pointer):
        hook._look()
        assert user32.SetWindowsHookExW.call_count == 1

        pointer[0] = (961, 540)
        hook._look()

        assert user32.SetWindowsHookExW.call_count == 2
        user32.UnhookWindowsHookEx.assert_called_once_with(11)

    def test_a_pointer_that_moves_and_is_heard_changes_nothing(self, user32, hook, pointer):
        info, lparam = _lparam()
        for step in range(3000):
            pointer[0] = (step, 540)
            hook._hook_proc(wkh._HC_ACTION, _WM_MOUSEMOVE, lparam)
            hook._look()

        assert user32.SetWindowsHookExW.call_count == 1

    def test_a_pointer_that_moved_behind_the_lock_screen_changes_nothing(self, user32, hook, pointer):
        pointer[0] = None
        hook._look()
        pointer[0] = (3, 4)
        hook._look()

        assert user32.SetWindowsHookExW.call_count == 1

    def test_the_clicks_that_edit_capture_counts_are_left_for_it(self, user32, hook, pointer):
        pointer[0] = (1, 2)
        hook._look()

        user32.GetAsyncKeyState.assert_not_called()


@pytest.mark.parametrize("message", [
    wmh._WM_MBUTTONDOWN, wmh._WM_XBUTTONDOWN, wmh._WM_XBUTTONUP, _WM_MOUSEMOVE,
])
def test_a_button_event_without_its_mouse_data_is_passed_on_unread(monkeypatch, message):
    reported: list[object] = []
    monkeypatch.setattr(sys, "unraisablehook", reported.append)
    user32 = MagicMock()
    user32.CallNextHookEx.return_value = 3
    monkeypatch.setattr(wkh, "_user32", user32)
    handler = MagicMock(return_value=True)
    hook = Win32MouseHook(handler)

    assert hook._proc(wkh._HC_ACTION, message, 0) == 3
    handler.assert_not_called()
    assert reported == []


def test_a_failing_handler_lets_every_button_through_and_is_logged_once(
    monkeypatch, app_caplog,
):
    reported: list[object] = []
    monkeypatch.setattr(sys, "unraisablehook", reported.append)
    user32 = MagicMock()
    user32.CallNextHookEx.return_value = 0
    monkeypatch.setattr(wkh, "_user32", user32)
    hook = Win32MouseHook(MagicMock(side_effect=RuntimeError("strategy broke")))
    info, lparam = _lparam(0x0001 << 16)

    results = [
        hook._proc(wkh._HC_ACTION, message, lparam)
        for _ in range(200)
        for message in (wmh._WM_XBUTTONDOWN, wmh._WM_XBUTTONUP)
    ]

    assert set(results) == {0}
    failures = [r for r in app_caplog.records if "mouse hook failed" in r.getMessage()]
    assert len(failures) == 1
    assert reported == []
