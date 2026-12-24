import ctypes
import itertools
import sys
from unittest.mock import MagicMock, patch

import pytest

from skryb.core.exceptions import HotkeyError
from skryb.hotkeys import win32_keyboard_hook as wkh
from skryb.hotkeys.hold_strategy import HoldStrategy
from skryb.hotkeys.keys import VK_RCONTROL, from_vk
from skryb.hotkeys.win32_hook_adapter import Win32HookAdapter
from skryb.hotkeys.win32_keyboard_hook import Win32KeyboardHook


def _lparam(vk: int, flags: int = 0, extra: int = 0, scan_code: int = 0):
    # Returned struct must stay referenced by the caller so its address
    # remains valid for the duration of the call under test.
    info = wkh._KBDLLHOOKSTRUCT(
        vkCode=vk, scanCode=scan_code, flags=flags, dwExtraInfo=extra,
    )
    return info, ctypes.addressof(info)


_CTRL = 0xA2
_M = 0x4D
_X = 0x58

_LLKHF_LOWER_IL_INJECTED = 0x02
_LLKHF_INJECTED = 0x10
_NEXT_HOOK_RESULT = 7


@pytest.fixture(autouse=True)
def nobody_types_on_this_pc(monkeypatch) -> None:
    monkeypatch.setattr(wkh._user32, "GetAsyncKeyState", lambda _vk: 0)


class TestWin32KeyboardHookDispatch:
    def test_should_report_key_down_to_handler(self):
        handler = MagicMock(return_value=False)
        hook = Win32KeyboardHook(handler)
        info, lparam = _lparam(0x4D)

        hook._dispatch(wkh._WM_KEYDOWN, lparam)

        handler.assert_called_once_with(True, 0x4D)

    def test_should_report_sys_key_down_to_handler(self):
        # Alt chords arrive as WM_SYSKEYDOWN; missing this drops them.
        handler = MagicMock(return_value=False)
        hook = Win32KeyboardHook(handler)
        info, lparam = _lparam(0xA4)

        hook._dispatch(wkh._WM_SYSKEYDOWN, lparam)

        handler.assert_called_once_with(True, 0xA4)

    def test_should_report_key_up_to_handler(self):
        handler = MagicMock(return_value=False)
        hook = Win32KeyboardHook(handler)
        info, lparam = _lparam(0x4D)

        hook._dispatch(wkh._WM_KEYUP, lparam)

        handler.assert_called_once_with(False, 0x4D)

    def test_should_report_sys_key_up_to_handler(self):
        handler = MagicMock(return_value=False)
        hook = Win32KeyboardHook(handler)
        info, lparam = _lparam(0xA4)

        hook._dispatch(wkh._WM_SYSKEYUP, lparam)

        handler.assert_called_once_with(False, 0xA4)


class TestWin32KeyboardHookObserver:
    def test_should_report_key_down_with_flags_and_extra_info(self):
        observer = MagicMock()
        hook = Win32KeyboardHook(MagicMock(return_value=False), observer)
        info, lparam = _lparam(0x4D, flags=0x10, extra=0x56325458)

        hook._dispatch(wkh._WM_KEYDOWN, lparam)

        observer.assert_called_once_with(True, 0x4D, 0x10, 0x56325458)

    def test_should_report_key_up_with_flags_and_extra_info(self):
        observer = MagicMock()
        hook = Win32KeyboardHook(MagicMock(return_value=False), observer)
        info, lparam = _lparam(0x4D, flags=0x90, extra=7)

        hook._dispatch(wkh._WM_KEYUP, lparam)

        observer.assert_called_once_with(False, 0x4D, 0x90, 7)

    def test_should_observe_after_the_handler_has_decided(self):
        calls = []
        handler = MagicMock(side_effect=lambda *_: calls.append("handler") or False)
        observer = MagicMock(side_effect=lambda *_: calls.append("observer"))
        hook = Win32KeyboardHook(handler, observer)
        info, lparam = _lparam(0x4D)

        hook._dispatch(wkh._WM_KEYDOWN, lparam)

        assert calls == ["handler", "observer"]

    def test_should_let_the_key_through_when_the_observer_raises(self):
        observer = MagicMock(side_effect=RuntimeError("observer is broken"))
        hook = Win32KeyboardHook(MagicMock(return_value=False), observer)
        info, lparam = _lparam(0x4D)

        assert hook._dispatch(wkh._WM_KEYDOWN, lparam) is False

    def test_should_not_report_a_key_it_swallowed(self):
        observer = MagicMock()
        hook = Win32KeyboardHook(MagicMock(return_value=True), observer)
        info, lparam = _lparam(0x1B)

        assert hook._dispatch(wkh._WM_KEYDOWN, lparam) is True
        observer.assert_not_called()

    def test_should_not_observe_keys_when_no_observer_was_given(self):
        handler = MagicMock(return_value=False)
        hook = Win32KeyboardHook(handler)
        info, lparam = _lparam(0x4D)

        hook._dispatch(wkh._WM_KEYDOWN, lparam)

        handler.assert_called_once_with(True, 0x4D)


class TestWin32KeyboardHookProc:
    @patch.object(wkh, "_user32")
    def test_should_suppress_when_handler_returns_true(self, mock_user32):
        mock_user32.GetAsyncKeyState.return_value = 0
        hook = Win32KeyboardHook(MagicMock(return_value=True))
        info = wkh._KBDLLHOOKSTRUCT(vkCode=0x4D)

        result = hook._hook_proc(
            wkh._HC_ACTION, wkh._WM_KEYDOWN, ctypes.addressof(info),
        )

        assert result == wkh._SUPPRESS
        mock_user32.CallNextHookEx.assert_not_called()

    @patch.object(wkh, "_user32")
    def test_should_chain_to_next_hook_when_handler_returns_false(self, mock_user32):
        mock_user32.CallNextHookEx.return_value = 0
        hook = Win32KeyboardHook(MagicMock(return_value=False))
        info = wkh._KBDLLHOOKSTRUCT(vkCode=0x4D)

        hook._hook_proc(wkh._HC_ACTION, wkh._WM_KEYDOWN, ctypes.addressof(info))

        mock_user32.CallNextHookEx.assert_called_once()

    @patch.object(wkh, "_user32")
    def test_should_chain_without_dispatch_for_non_action_code(self, mock_user32):
        handler = MagicMock()
        hook = Win32KeyboardHook(handler)

        hook._hook_proc(3, wkh._WM_KEYDOWN, 0)

        handler.assert_not_called()
        mock_user32.CallNextHookEx.assert_called_once()


class TestWin32KeyboardHookLifecycle:
    @patch.object(wkh, "_kernel32")
    @patch.object(wkh, "_user32")
    def test_should_install_then_uninstall_hook_across_start_stop(
        self, mock_user32, mock_kernel32,
    ):
        mock_user32.SetWindowsHookExW.return_value = 4321
        mock_user32.GetMessageW.return_value = 0  # pump exits immediately
        mock_kernel32.GetCurrentThreadId.return_value = 99
        hook = Win32KeyboardHook(MagicMock())

        hook.start()
        hook.stop()

        mock_user32.SetWindowsHookExW.assert_called_once()
        mock_user32.UnhookWindowsHookEx.assert_called_once_with(4321)
        assert hook._thread is None

    @patch.object(wkh, "_kernel32")
    @patch.object(wkh, "_user32")
    def test_should_install_only_once_when_started_twice(
        self, mock_user32, mock_kernel32,
    ):
        mock_user32.SetWindowsHookExW.return_value = 4321
        mock_user32.GetMessageW.return_value = 0
        mock_kernel32.GetCurrentThreadId.return_value = 99
        hook = Win32KeyboardHook(MagicMock())

        hook.start()
        hook.start()
        hook.stop()

        assert mock_user32.SetWindowsHookExW.call_count == 1

    @patch.object(wkh, "_user32")
    def test_should_be_safe_to_stop_when_never_started(self, mock_user32):
        hook = Win32KeyboardHook(MagicMock())

        hook.stop()

        mock_user32.PostThreadMessageW.assert_not_called()

    @patch.object(wkh, "_kernel32")
    @patch.object(wkh, "_user32")
    def test_should_raise_and_not_pump_when_hook_install_fails(
        self, mock_user32, mock_kernel32,
    ):
        mock_user32.SetWindowsHookExW.return_value = 0  # NULL handle == failure
        mock_kernel32.GetCurrentThreadId.return_value = 99
        hook = Win32KeyboardHook(MagicMock())

        with pytest.raises(HotkeyError):
            hook.start()

        assert hook._thread is None
        mock_user32.GetMessageW.assert_not_called()


class FakeWindows:
    """The part of user32 a keyboard hook sees: keys go to the hooks first, then into Windows' own notes."""

    def __init__(self) -> None:
        self.hooks: dict[int, object] = {}
        self.notes: dict[int, int] = {}
        self.window_in_front = 700
        self.refuses_hooks = False
        self._handles = iter(range(100, 10_000))

    def key(self, vk: int, *, down: bool) -> None:
        _info, lparam = _lparam(vk)
        for proc in list(self.hooks.values()):
            if proc(wkh._HC_ACTION, wkh._WM_KEYDOWN if down else wkh._WM_KEYUP, lparam) == wkh._SUPPRESS:
                return
        pressed_since = self.notes.get(vk, 0) & 1
        self.notes[vk] = -0x7FFF if down else pressed_since

    def SetWindowsHookExW(self, _kind, proc, _module, _thread):  # noqa: N802 (Win32 name)
        if self.refuses_hooks:
            return 0
        handle = next(self._handles)
        self.hooks[handle] = proc
        return handle

    def UnhookWindowsHookEx(self, handle):  # noqa: N802
        return self.hooks.pop(handle, None) is not None

    def CallNextHookEx(self, *_args):  # noqa: N802
        return 0

    def GetAsyncKeyState(self, vk):  # noqa: N802
        state = self.notes.get(vk, 0)
        self.notes[vk] = state & ~1
        return state

    def GetForegroundWindow(self):  # noqa: N802
        return self.window_in_front


class TestAKeyThatIsDownBeforeTheHookIsIn:
    def test_it_is_no_press_of_the_shortcut_and_windows_hears_it_come_up(self, monkeypatch):
        windows = FakeWindows()
        monkeypatch.setattr(wkh, "_user32", windows)
        dictation: list[str] = []
        strategy = HoldStrategy((from_vk(VK_RCONTROL),))
        strategy.set_callbacks(lambda: dictation.append("starts"), lambda: dictation.append("ends"))
        listener = Win32HookAdapter([strategy])

        windows.key(VK_RCONTROL, down=True)
        listener._hook._install_hook()
        for _repeat in range(3):
            windows.key(VK_RCONTROL, down=True)
        windows.key(VK_RCONTROL, down=False)

        assert dictation == []
        assert not windows.GetAsyncKeyState(VK_RCONTROL) & 0x8000

        windows.key(VK_RCONTROL, down=True)
        windows.key(VK_RCONTROL, down=False)

        assert dictation == ["starts", "ends"]


class TestAHookThatWindowsStoppedCalling:
    @pytest.fixture
    def windows(self, monkeypatch) -> FakeWindows:
        windows = FakeWindows()
        monkeypatch.setattr(wkh, "_user32", windows)
        monkeypatch.setattr(wkh, "_times_put_back", itertools.count(1))
        monkeypatch.setattr(wkh, "window_in_front_refuses_keys", lambda: False)
        return windows

    @pytest.fixture
    def heard(self) -> list[tuple[bool, int]]:
        return []

    @pytest.fixture
    def hook(self, windows, heard) -> Win32KeyboardHook:
        hook = Win32KeyboardHook(lambda *key: heard.append(key) or False)
        hook._install_hook()
        hook._look()
        return hook

    def test_it_comes_back_after_the_first_key_it_missed(self, windows, hook, heard, app_caplog):
        windows.hooks.clear()
        windows.key(_X, down=True)
        windows.key(_X, down=False)
        hook._look()

        windows.key(_M, down=True)

        assert heard == [(True, _M)]
        assert len(windows.hooks) == 1
        assert app_caplog.messages == [
            "Put the keyboard hook back after missed input (1 so far). "
            "Dropped by Windows: yes. Administrator window in front: no.",
        ]

    def test_each_time_is_counted_with_what_was_wrong_and_what_was_in_front(self, hook, app_caplog, monkeypatch):
        monkeypatch.setattr(wkh, "window_in_front_refuses_keys", lambda: True)
        for _ in range(3):
            hook.put_back()
            hook._look()

        assert app_caplog.messages == [
            f"Put the keyboard hook back after a lock or sleep ({count} so far). "
            "Dropped by Windows: no. Administrator window in front: yes."
            for count in (1, 2, 3)
        ]

    def test_a_shortcut_held_meanwhile_stays_held_and_is_heard_coming_up_once(self, windows, hook, heard):
        windows.key(_CTRL, down=True)
        hook._look()
        hook._look()
        windows.hooks.clear()
        windows.key(_M, down=True)
        hook._look()
        windows.key(_M, down=False)
        windows.key(_CTRL, down=False)

        assert heard == [(True, _CTRL), (False, _M), (False, _CTRL)]

    def test_a_key_let_go_unheard_counts_as_let_go(self, windows, hook, heard):
        windows.key(_CTRL, down=True)
        windows.key(_M, down=True)
        hook._look()
        windows.hooks.clear()
        windows.key(_M, down=False)
        windows.key(_CTRL, down=False)
        hook._look()
        windows.key(_X, down=True)
        hook._look()

        assert sorted(heard[2:]) == [(False, _M), (False, _CTRL)]

    def test_after_an_unlock_it_waits_for_a_held_shortcut_that_windows_was_never_shown(self, windows):
        """A key that completes a shortcut is swallowed, so only the hook knows it is down."""
        hook = Win32KeyboardHook(lambda _is_down, vk: vk == _M)
        hook._install_hook()
        installed = dict(windows.hooks)
        windows.key(_M, down=True)
        hook.put_back()
        for _ in range(10):
            hook._look()
        assert windows.hooks == installed

        windows.key(_M, down=False)
        for _ in range(3):
            hook._look()

        assert windows.hooks != installed

    def test_nothing_changes_while_the_lock_screen_is_up(self, windows, hook):
        installed = dict(windows.hooks)
        windows.window_in_front = 0
        hook.put_back()
        for _ in range(3600):
            hook._look()

        assert windows.hooks == installed

    def test_a_new_hook_that_windows_refuses_leaves_the_old_one_and_is_tried_again(
        self, windows, hook, heard, app_caplog,
    ):
        installed = dict(windows.hooks)
        windows.refuses_hooks = True
        hook.put_back()
        hook._look()
        assert windows.hooks == installed
        assert "Putting the keyboard hook back failed" in app_caplog.text

        windows.refuses_hooks = False
        hook.put_back()
        hook._look()
        windows.key(_M, down=True)

        assert windows.hooks != installed
        assert heard == [(True, _M)]

    @patch.object(wkh, "_kernel32")
    @patch.object(wkh, "_user32")
    def test_the_thread_that_waits_for_keys_looks_every_second(self, mock_user32, mock_kernel32):
        messages = [wkh._WM_TIMER, wkh._WM_KEYDOWN, wkh._WM_TIMER]

        def next_message(message, *_filter) -> int:
            if not messages:
                return 0
            message._obj.message = messages.pop()
            return 1

        mock_user32.GetMessageW.side_effect = next_message
        mock_kernel32.GetCurrentThreadId.return_value = 99
        hook = Win32KeyboardHook(MagicMock())
        looks = []
        hook._look = lambda: looks.append("look")

        hook.start()
        hook.stop()

        mock_user32.SetTimer.assert_called_once_with(None, 0, 1000, None)
        assert looks == ["look"] * 2


@pytest.fixture
def reported(monkeypatch) -> list[object]:
    """Whatever a ctypes callback let escape; Windows would get garbage back."""
    escaped: list[object] = []
    monkeypatch.setattr(sys, "unraisablehook", escaped.append)
    return escaped


@pytest.fixture
def next_hook(monkeypatch) -> MagicMock:
    user32 = MagicMock()
    user32.CallNextHookEx.return_value = _NEXT_HOOK_RESULT
    user32.GetAsyncKeyState.return_value = 0
    monkeypatch.setattr(wkh, "_user32", user32)
    return user32.CallNextHookEx


class TestEventsNoKeyProduces:
    """Driven through the real ctypes thunk Windows calls."""

    @pytest.mark.parametrize(("vk", "scan_code", "flags"), [
        (0xE7, ord("é"), _LLKHF_INJECTED),
        (0xE7, 0xD83D, _LLKHF_INJECTED | _LLKHF_LOWER_IL_INJECTED),
        (0xE7, 0xDE00, _LLKHF_INJECTED | _LLKHF_LOWER_IL_INJECTED),
        (0, 0x1E, _LLKHF_INJECTED),
        (0xFF, 0x73, 0),
    ])
    def test_injected_text_and_scan_code_only_events_pass_by_the_handler_but_are_observed(
        self, reported, next_hook, vk, scan_code, flags,
    ):
        handler = MagicMock(return_value=True)
        observer = MagicMock()
        hook = Win32KeyboardHook(handler, observer)
        info, lparam = _lparam(vk, flags=flags, scan_code=scan_code)

        down = hook._proc(wkh._HC_ACTION, wkh._WM_KEYDOWN, lparam)
        up = hook._proc(wkh._HC_ACTION, wkh._WM_KEYUP, lparam)

        assert (down, up) == (_NEXT_HOOK_RESULT, _NEXT_HOOK_RESULT)
        handler.assert_not_called()
        assert observer.call_args_list == [
            ((True, vk, flags, 0),), ((False, vk, flags, 0),),
        ]
        assert reported == []

    @pytest.mark.parametrize("flags", [
        0, _LLKHF_INJECTED, _LLKHF_INJECTED | _LLKHF_LOWER_IL_INJECTED,
    ])
    def test_a_real_key_reaches_the_handler_whatever_its_injection_flags(
        self, reported, next_hook, flags,
    ):
        handler = MagicMock(return_value=True)
        hook = Win32KeyboardHook(handler)
        info, lparam = _lparam(0x4D, flags=flags)

        assert hook._proc(wkh._HC_ACTION, wkh._WM_SYSKEYDOWN, lparam) == wkh._SUPPRESS
        handler.assert_called_once_with(True, 0x4D)
        assert reported == []

    @pytest.mark.parametrize("message", [
        wkh._WM_KEYDOWN, wkh._WM_KEYUP, wkh._WM_SYSKEYDOWN, wkh._WM_SYSKEYUP, 0x0000,
    ])
    def test_an_event_without_its_key_data_is_passed_on_unread(
        self, reported, next_hook, message,
    ):
        handler = MagicMock(return_value=True)
        observer = MagicMock()
        hook = Win32KeyboardHook(handler, observer)

        assert hook._proc(wkh._HC_ACTION, message, 0) == _NEXT_HOOK_RESULT
        handler.assert_not_called()
        observer.assert_not_called()
        assert reported == []

    def test_a_handler_that_keeps_failing_passes_every_key_on_and_is_logged_once(
        self, reported, next_hook, app_caplog,
    ):
        hook = Win32KeyboardHook(MagicMock(side_effect=KeyError("strategy state")))
        info, lparam = _lparam(0x4D)

        results = {
            hook._proc(wkh._HC_ACTION, message, lparam)
            for _ in range(1500)
            for message in (wkh._WM_KEYDOWN, wkh._WM_KEYUP)
        }

        assert results == {_NEXT_HOOK_RESULT}
        assert next_hook.call_count == 3000
        failures = [r for r in app_caplog.records if "keyboard hook failed" in r.getMessage()]
        assert len(failures) == 1
        assert reported == []
