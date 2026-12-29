import ctypes
import ctypes.wintypes
import functools
import itertools
import random
import sys
from collections import deque
from collections.abc import Callable
from unittest.mock import MagicMock, patch

import pytest

from tests.fakes.hotkeys import FakeTimers, raw_input_says
from skryb.core.exceptions import HotkeyError
from skryb.hotkeys import win32_hook_adapter
from skryb.hotkeys import win32_keyboard_hook as wkh
from skryb.hotkeys import win32_mouse_hook as wmh
from skryb.hotkeys import win32_raw_keyboard as wrk
from skryb.hotkeys.hold_strategy import HoldStrategy
from skryb.hotkeys.keys import VK_LMENU, VK_LSHIFT, VK_LWIN, VK_RCONTROL, VK_RMENU, VK_RSHIFT, VK_SPACE, VK_XBUTTON1, from_vk
from skryb.hotkeys.strategy import HotkeyStrategy
from skryb.hotkeys.toggle_strategy import ToggleStrategy
from skryb.hotkeys.win32_hook_adapter import Win32HookAdapter
from skryb.hotkeys.win32_keyboard_hook import Win32KeyboardHook
from skryb.hotkeys.win32_raw_keyboard import Stroke
from skryb.settings.win32_capture_bridge import Win32CaptureBridge
from skryb.tray.app import SystemTrayApp
from skryb.ui.api_handlers import ShortcutCapture


def _lparam(vk: int, flags: int = 0, extra: int = 0, scan_code: int = 0, time: int = 0):
    # Returned struct must stay referenced by the caller so its address
    # remains valid for the duration of the call under test.
    info = wkh._KBDLLHOOKSTRUCT(
        vkCode=vk, scanCode=scan_code, flags=flags, dwExtraInfo=extra, time=time,
    )
    return info, ctypes.addressof(info)


_CAPS_LOCK = 0x14
_CTRL = 0xA2
_F9 = 0x78
_F10 = 0x79
_F23 = 0x86
_M = 0x4D
_Q = 0x51
_X = 0x58

_LLKHF_LOWER_IL_INJECTED = 0x02
_LLKHF_INJECTED = 0x10
_NEXT_HOOK_RESULT = 7
_ACCESS_DENIED = 5


@pytest.fixture(autouse=True)
def nobody_types_on_this_pc_and_its_clock_stands_still(monkeypatch) -> None:
    monkeypatch.setattr(wkh._user32, "GetAsyncKeyState", lambda _vk: 0)
    monkeypatch.setattr(wkh._kernel32, "GetTickCount", lambda: 0)


class TestWin32KeyboardHookDispatch:
    def test_should_report_key_down_to_handler(self):
        handler = MagicMock(return_value=False)
        hook = Win32KeyboardHook(handler)
        info, lparam = _lparam(0x4D)

        hook._dispatch(wkh._WM_KEYDOWN, lparam)

        handler.assert_called_once_with(True, 0x4D, 0.0)

    def test_should_report_sys_key_down_to_handler(self):
        # Alt chords arrive as WM_SYSKEYDOWN; missing this drops them.
        handler = MagicMock(return_value=False)
        hook = Win32KeyboardHook(handler)
        info, lparam = _lparam(0xA4)

        hook._dispatch(wkh._WM_SYSKEYDOWN, lparam)

        handler.assert_called_once_with(True, 0xA4, 0.0)

    def test_should_report_key_up_to_handler(self):
        handler = MagicMock(return_value=False)
        hook = Win32KeyboardHook(handler)
        info, lparam = _lparam(0x4D)

        hook._dispatch(wkh._WM_KEYUP, lparam)

        handler.assert_called_once_with(False, 0x4D, 0.0)

    def test_should_report_sys_key_up_to_handler(self):
        handler = MagicMock(return_value=False)
        hook = Win32KeyboardHook(handler)
        info, lparam = _lparam(0xA4)

        hook._dispatch(wkh._WM_SYSKEYUP, lparam)

        handler.assert_called_once_with(False, 0xA4, 0.0)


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

        handler.assert_called_once_with(True, 0x4D, 0.0)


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
    """The part of user32 a keyboard hook sees: keys go to the hooks first, then into Windows' own notes and on."""

    def __init__(self) -> None:
        self.hooks: dict[int, object] = {}
        self.notes: dict[int, int] = {}
        self.window_in_front = 700
        self.an_administrator_window_is_in_front = False
        self.refuses_hooks = False
        self.refuses_hooks_of_kind = 0
        self.now = (1 << 32) - 300  # its clock begins again at 0 after 49.7 days
        self.seconds_passed = 0.0
        self.raw_input: list[Stroke] = []
        self.typed: list[tuple[int, bool]] = []
        self.taken_back: list[Stroke] = []
        # What Windows itself does something with when it goes down. It tells the hooks of it, but not raw input.
        self.does_something_with: set[int] = set()
        self._waits_for_the_thread: Callable[[], None] | None = None
        self._goes_on_with: Stroke | None = None
        self._handles = iter(range(100, 10_000))

    def stand_in(self, monkeypatch: pytest.MonkeyPatch) -> "FakeWindows":
        monkeypatch.setattr(wkh, "_user32", self)
        monkeypatch.setattr(wkh, "_kernel32", MagicMock(GetTickCount=lambda: self.now))
        return self

    def key(self, vk: int, *, down: bool, answered_after_ms: int = 0) -> None:
        self._pass_time(20)
        stroke = (vk, down, self.now)
        self._pass_time(answered_after_ms)
        if not self._a_hook_keeps(stroke):
            self._hand_on(stroke)

    def key_answered_too_late(self, vk: int, *, down: bool) -> None:
        self._pass_time(20)
        stroke = (vk, down, self.now)
        self._hand_on(stroke)
        self._pass_time(400)
        self._a_hook_keeps(stroke)

    def key_answered_too_late_by_a_hook_held_up_half_way(self, vk: int, *, down: bool) -> None:
        self._pass_time(20)
        self._goes_on_with = (vk, down, self.now)
        self._a_hook_keeps(self._goes_on_with)

    def key_no_hook_is_asked_about(self, vk: int, *, down: bool, waits_ms: int = 300) -> None:
        self._pass_time(20)
        stroke = (vk, down, self.now)
        self._pass_time(waits_ms)
        self._hand_on(stroke)

    def key_the_thread_stands_still_with(
        self, vk: int, *, down: bool, meanwhile: list[tuple[int, bool]], then: tuple[int, bool] | None = None, waits_ms: int = 300,
    ) -> None:
        """It is asked about that key, and Windows goes on without it. When it comes back, Windows asks it about one more."""
        self._pass_time(20)
        stroke = (vk, down, self.now)
        self._pass_time(waits_ms)
        self._hand_on(stroke)
        for other, goes_down in meanwhile:
            self.key_no_hook_is_asked_about(other, down=goes_down, waits_ms=waits_ms)
        if then is not None:
            self._waits_for_the_thread = functools.partial(self.key, then[0], down=then[1])
        self._a_hook_keeps(stroke)
        self.the_thread_looks_for_messages()

    def side_button(self, *, down: bool) -> bool:
        """Whether a hook keeps it."""
        info = wmh._MSLLHOOKSTRUCT(mouseData=wmh._XBUTTON1 << 16)
        return self._newest_first(wmh._WM_XBUTTONDOWN if down else wmh._WM_XBUTTONUP, ctypes.addressof(info))

    def the_thread_looks_for_messages(self) -> None:
        """Whichever kind it looks for, a hook that Windows waits for is called first."""
        call, self._waits_for_the_thread = self._waits_for_the_thread, None
        if call is not None:
            call()

    def _pass_time(self, ms: int) -> None:
        self.now = (self.now + ms) % (1 << 32)
        self.seconds_passed += ms / 1000

    def _a_hook_keeps(self, stroke: Stroke) -> bool:
        vk, down, time = stroke
        _info, lparam = _lparam(vk, time=time)
        return self._newest_first(wkh._WM_KEYDOWN if down else wkh._WM_KEYUP, lparam)

    def _newest_first(self, message: int, lparam: int) -> bool:
        newest_first = reversed(list(self.hooks.values()))
        return any(proc(wkh._HC_ACTION, message, lparam) == wkh._SUPPRESS for proc in newest_first)

    def _hand_on(self, stroke: Stroke) -> None:
        vk, down, _time = stroke
        pressed_since = self.notes.get(vk, 0) & 1
        self.notes[vk] = -0x7FFF if down else pressed_since
        if down and vk in self.does_something_with:
            return
        self.raw_input.append(stroke)
        self.typed.append((vk, down))

    def SetWindowsHookExW(self, kind, proc, _module, _thread):  # noqa: N802 (Win32 name)
        if self.refuses_hooks or kind == self.refuses_hooks_of_kind:
            return 0
        handle = next(self._handles)
        self.hooks[handle] = proc
        return handle

    def UnhookWindowsHookEx(self, handle):  # noqa: N802
        return self.hooks.pop(handle, None) is not None

    def CallNextHookEx(self, *_args):  # noqa: N802
        return 0

    def GetAsyncKeyState(self, vk):  # noqa: N802
        if self._goes_on_with is not None:
            self._pass_time(400)
            self._hand_on(self._goes_on_with)
            self._goes_on_with = None
        if self.an_administrator_window_is_in_front:
            ctypes.set_last_error(_ACCESS_DENIED)
            return 0
        state = self.notes.get(vk, 0)
        self.notes[vk] = state & ~1
        return state

    def GetForegroundWindow(self):  # noqa: N802
        return self.window_in_front

    def DispatchMessageW(self, message):  # noqa: N802
        self.taken_back.append(message)
        return 0


class RawKeyboard:
    """Raw input as Windows gives it: whatever no hook kept to itself, in order."""

    def __init__(self, windows: FakeWindows) -> None:
        self._windows = windows
        self.has_another_name_for: dict[int, int | None] = {}

    def next_until(self, time: int) -> Stroke | None:
        self._windows.the_thread_looks_for_messages()
        waiting = self._windows.raw_input
        return waiting.pop(0) if waiting and (time - waiting[0][2]) % (1 << 32) < 1 << 31 else None

    def read(self, message: Stroke) -> Stroke | None:
        vk, down, time = message
        name = self.has_another_name_for.get(vk, vk)
        return None if name is None else (name, down, time)


class Listener:
    """The whole way from Windows to a dictation, where something keeps the hook waiting now and then."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, shortcut: HotkeyStrategy) -> None:
        monkeypatch.setattr(wkh, "window_in_front_refuses_keys", lambda: False)
        self.windows, self.dictation = FakeWindows().stand_in(monkeypatch), []
        shortcut.set_callbacks(lambda: self.dictation.append("starts"), lambda: self.dictation.append("ends"))
        self.adapter = Win32HookAdapter([shortcut])
        self.hook = self.adapter._hook
        self.hook._raw_keyboard = RawKeyboard(self.windows)
        self.hook._install_hook()

    def tap(self, *vks: int, held_up: Callable[..., None] | None = None, at: tuple[int, bool] | None = None) -> None:
        for vk, down in [*((vk, True) for vk in vks), *((vk, False) for vk in reversed(vks))]:
            (held_up if (vk, down) == at else self.windows.key)(vk, down=down)
        self.its_thread_goes_on()

    def tap_while_its_thread_answers(self, *vks: int, how: Callable[..., None] = FakeWindows.key) -> None:
        for vk, down in [*((vk, True) for vk in vks), *((vk, False) for vk in reversed(vks))]:
            how(self.windows, vk, down=down)
            self.its_thread_goes_on()

    def its_thread_goes_on(self) -> None:
        while self.windows.raw_input:
            self.hook._raw_input_came(self.windows.raw_input.pop(0))


class Settings:
    """Where a shortcut is recorded. Skryb's own code does that here, only without its threads."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, listener: Listener) -> None:
        monkeypatch.setattr(wkh.Win32LowLevelHook, "start", lambda hook, _take_over=tuple: hook._install_hook())
        monkeypatch.setattr(wkh.Win32LowLevelHook, "stop", lambda hook: hook._uninstall_hook())
        monkeypatch.setattr(win32_hook_adapter, "_pressed_while_paused", {})
        self.app = SystemTrayApp(MagicMock(), MagicMock(), MagicMock(), listener.adapter, MagicMock())
        self.shown: list[str] = []
        self._soon: list[Callable[[], None]] = []
        self._capture = ShortcutCapture(
            Win32CaptureBridge(self.app.heard_while_paused), lambda event: self.shown.append(event["keys"]),
            pause=self.app.pause_listener, resume=self.app.resume_listener, run_in_background=self._soon.append,
        )
        self.records = self._capture.start

    def is_done(self) -> None:
        self._capture.stop()
        while self._soon:
            self._soon.pop()()


_SHORTCUT = (_CTRL, VK_LMENU, _M)


def _toggle() -> ToggleStrategy:
    return ToggleStrategy(tuple(map(from_vk, _SHORTCUT)))


class TestAKeyThatWindowsDidNotWaitFor:
    """It waits 0.3 s for a hook, 1 s before Windows 11, and then the key goes to the program in front."""

    @pytest.mark.parametrize("how", [
        FakeWindows.key_answered_too_late,
        FakeWindows.key_answered_too_late_by_a_hook_held_up_half_way,
        FakeWindows.key_no_hook_is_asked_about,
    ])
    @pytest.mark.parametrize("key", list(itertools.product(_SHORTCUT, (True, False))))
    def test_every_tap_counts_and_no_key_stays_down_whichever_key_it_was(self, monkeypatch, how, key):
        listener = Listener(monkeypatch, _toggle())

        for tap in range(300):
            listener.tap(*_SHORTCUT, held_up=functools.partial(how, listener.windows), at=key if tap % 3 == 1 else None)
            assert not any(listener.windows.GetAsyncKeyState(vk) & 0x8000 for vk in _SHORTCUT)

        assert listener.dictation == ["starts"] * 300

    def test_the_program_in_front_hears_a_key_come_up_that_it_heard_go_down_and_none_of_its_repeats(self, monkeypatch):
        listener = Listener(monkeypatch, _toggle())

        listener.windows.key(_CTRL, down=True)
        listener.windows.key(VK_LMENU, down=True)
        listener.windows.key_answered_too_late(_M, down=True)
        listener.its_thread_goes_on()
        for _repeat in range(40):
            listener.windows.key(_M, down=True)
        listener.windows.key(_M, down=False)

        assert [is_down for vk, is_down in listener.windows.typed if vk == _M] == [True, False]
        assert not listener.windows.GetAsyncKeyState(_M) & 0x8000

    def test_a_tap_counts_that_the_hook_never_heard_of(self, monkeypatch):
        listener = Listener(monkeypatch, _toggle())

        for vk in _SHORTCUT:
            listener.windows.key_no_hook_is_asked_about(vk, down=True)
        for vk in reversed(_SHORTCUT):
            listener.windows.key_no_hook_is_asked_about(vk, down=False)
        listener.windows._pass_time(1500)
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts"]

    def test_letting_go_ends_the_recording_when_the_hook_never_heard_of_it(self, monkeypatch):
        listener = Listener(monkeypatch, HoldStrategy((from_vk(VK_RCONTROL),)))

        listener.windows.key(VK_RCONTROL, down=True)
        listener.windows.key_no_hook_is_asked_about(VK_RCONTROL, down=False)
        listener.windows._pass_time(1500)
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts", "ends"]

    def test_two_holds_in_a_long_hang_are_no_double_tap_that_leaves_the_recording_on(self, monkeypatch):
        timers = FakeTimers()
        shortcut = HoldStrategy(
            (from_vk(VK_RCONTROL),), double_tap_locks=True,
            clock=lambda: 100.0, make_timer=timers.make,
        )
        listener = Listener(monkeypatch, shortcut)

        for _hold in range(2):
            listener.windows.key_no_hook_is_asked_about(VK_RCONTROL, down=True)
            listener.windows._pass_time(300)
            listener.windows.key_no_hook_is_asked_about(VK_RCONTROL, down=False)
            listener.windows._pass_time(900)
        listener.its_thread_goes_on()
        timers.fire_all()

        assert listener.dictation == ["starts", "ends"] * 2

    @pytest.mark.parametrize(("first_ms_late", "second_ms_late", "ms_apart", "goes_on_by_itself"), [(0, 95, 340, True), (95, 0, 450, False)])
    def test_two_presses_are_as_far_apart_as_windows_says_and_not_as_skryb_hears_of_them(
        self, monkeypatch, first_ms_late, second_ms_late, ms_apart, goes_on_by_itself,
    ):
        timers = FakeTimers()
        shortcut = HoldStrategy(
            (from_vk(VK_RCONTROL),), double_tap_locks=True,
            clock=lambda: listener.windows.seconds_passed, make_timer=timers.make,
        )
        listener = Listener(monkeypatch, shortcut)

        listener.windows.key(VK_RCONTROL, down=True, answered_after_ms=first_ms_late)
        listener.windows.key(VK_RCONTROL, down=False)
        listener.windows._pass_time(ms_apart - first_ms_late - 40)
        listener.windows.key(VK_RCONTROL, down=True, answered_after_ms=second_ms_late)
        listener.windows.key(VK_RCONTROL, down=False)
        timers.fire_all()

        assert listener.dictation == (["starts"] if goes_on_by_itself else ["starts", "ends"] * 2)

    def test_what_it_never_heard_of_counts_before_the_next_key_it_is_asked_about(self, monkeypatch):
        listener = Listener(monkeypatch, _toggle())

        listener.windows.key_no_hook_is_asked_about(_CTRL, down=True)
        listener.windows.key_no_hook_is_asked_about(VK_LMENU, down=True)
        listener.windows._pass_time(250)
        listener.windows.key(_M, down=True)
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts"]
        assert (_M, True) not in listener.windows.typed

    def test_a_key_the_hook_heard_does_not_count_again_however_late_raw_input_has_it(self, monkeypatch):
        listener = Listener(monkeypatch, HoldStrategy(tuple(map(from_vk, _SHORTCUT))))

        listener.tap(*_SHORTCUT)
        listener.windows.key(_CTRL, down=True)
        listener.windows.key(VK_LMENU, down=True)
        listener.windows._pass_time(2000)
        listener.windows.key(_M, down=True)
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts", "ends", "starts"]

    @pytest.mark.parametrize("seconds", [pytest.param(61, id="a minute"), pytest.param(9 * 3600, id="a night asleep")])
    def test_which_keys_were_typed_is_forgotten_after_a_minute_and_never_logged(self, monkeypatch, app_caplog, seconds):
        def left_behind_by(word: bytes) -> dict[str, object]:
            listener = Listener(monkeypatch, _toggle())
            for number, vk in enumerate(word):
                listener.tap(vk, held_up=listener.windows.key_no_hook_is_asked_about, at=(vk, True) if number % 3 == 1 else None)
            listener.windows._pass_time(seconds * 1000)
            listener.hook._look()
            return {name: kept for name, kept in vars(listener.hook).items() if isinstance(kept, (deque, list, set, int))}

        assert left_behind_by(b"CORRECT9HORSE") == left_behind_by(b"STAPLER2PLANE")
        assert app_caplog.text == ""

    def test_windows_gets_all_raw_input_back_that_was_read(self, monkeypatch):
        """Microsoft asks for that, so that Windows can clear it away."""
        listener = Listener(monkeypatch, _toggle())
        for number in range(300):
            listener.windows.key_no_hook_is_asked_about(_X, down=number % 2 == 0)
        waiting = list(listener.windows.raw_input)

        listener.windows.key(_Q, down=True)

        assert listener.windows.taken_back == waiting

    @pytest.mark.parametrize("time_given", [
        pytest.param(lambda now, down: now + (not down), id="a release just ahead of Windows' clock"),
        pytest.param(lambda now, down: now + 5000 * down, id="a press ahead of it"),
        pytest.param(lambda now, down: now + (1 << 31) * (not down), id="far off"), pytest.param(lambda _now, _down: 1 << 30, id="always the same"),
    ])
    @pytest.mark.parametrize("told", [FakeWindows._a_hook_keeps, FakeWindows._hand_on])
    def test_holds_end_when_the_key_comes_up_whatever_time_a_program_gives_to_the_keys_it_presses(self, monkeypatch, told, time_given):
        timers = FakeTimers()
        shortcut = HoldStrategy(
            (from_vk(VK_RCONTROL),), double_tap_locks=True,
            clock=lambda: listener.windows.seconds_passed, make_timer=timers.make,
        )
        listener = Listener(monkeypatch, shortcut)

        for _hold in range(3):
            for down in (True, False):
                listener.windows._pass_time(1500)
                told(listener.windows, (VK_RCONTROL, down, time_given(listener.windows.now, down) % (1 << 32)))
                listener.its_thread_goes_on()

        assert listener.dictation == ["starts", "ends"] * 3

    def test_a_failure_with_one_such_key_does_not_end_the_thread_that_hears_the_next(self, monkeypatch, app_caplog):
        listener = Listener(monkeypatch, _toggle())
        monkeypatch.setattr(listener.hook._raw_keyboard, "read", MagicMock(side_effect=OSError("invalid handle")))

        listener.hook._raw_input_came(object())
        listener.tap(*_SHORTCUT)

        assert listener.dictation == ["starts"]
        assert "The keyboard hook failed on an event" in app_caplog.text

    @pytest.mark.parametrize("waits_ms", [pytest.param(300, id="as long as Windows waits"), pytest.param(20, id="as long as it may one day")])
    def test_all_that_is_typed_counts_once_and_in_order_whenever_its_thread_stands_still(self, monkeypatch, waits_ms):
        monkeypatch.setattr(wkh, "window_in_front_refuses_keys", lambda: False)
        for seed in range(500):
            chance, windows, heard = random.Random(seed), FakeWindows().stand_in(monkeypatch), []
            hook = Win32KeyboardHook(lambda down, vk, _late_by: heard.append((vk, down)) or vk == _M, raw_keyboard=RawKeyboard(windows))
            hook._install_hook()
            typed = _something_typed(chance)
            strokes = list(typed)

            while strokes:
                (vk, down), how, more = strokes.pop(0), chance.random(), chance.randrange(4)
                if how < 0.6:
                    windows.key(vk, down=down)
                elif how < 0.75:
                    windows.key_no_hook_is_asked_about(vk, down=down, waits_ms=waits_ms)
                else:
                    meanwhile, strokes = strokes[:more], strokes[more:]
                    then = strokes.pop(0) if strokes and chance.random() < 0.5 else None
                    windows.key_the_thread_stands_still_with(vk, down=down, meanwhile=meanwhile, then=then, waits_ms=waits_ms)
                while windows.raw_input and chance.random() < 0.7:
                    hook._raw_input_came(windows.raw_input.pop(0))
            while windows.raw_input:
                hook._raw_input_came(windows.raw_input.pop(0))

            assert heard == typed, seed
            assert hook._down == set(), seed

    @pytest.mark.parametrize("one_more_waits", [False, True])
    @pytest.mark.parametrize("meanwhile", range(4))
    def test_a_shortcut_that_windows_does_something_with_itself_counts_when_the_hook_was_asked_about_it(self, monkeypatch, meanwhile, one_more_waits):
        """Such as the Copilot key, which is Win, Shift and F23. Raw input is never told that F23 went down."""
        shortcut = (VK_LWIN, VK_LSHIFT, _F23)
        listener = Listener(monkeypatch, HoldStrategy(tuple(map(from_vk, shortcut))))
        listener.windows.does_something_with = {_F23}
        strokes = [*((vk, False) for vk in reversed(shortcut)), (_X, True)]
        then = strokes[meanwhile] if one_more_waits else None

        listener.windows.key(VK_LWIN, down=True)
        listener.windows.key(VK_LSHIFT, down=True)
        listener.windows.key_the_thread_stands_still_with(_F23, down=True, meanwhile=strokes[:meanwhile], then=then)
        for vk, down in strokes[meanwhile + one_more_waits:]:
            listener.windows.key(vk, down=down)
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts", "ends"]
        assert listener.hook._down == {_X}

    _AS_RIGHT_CTRL = [
        *((vk, True) for vk in (VK_LWIN, VK_LSHIFT, _F23)), *((vk, False) for vk in (VK_LWIN, VK_LSHIFT, _F23)),
        (VK_RCONTROL, True), (VK_RCONTROL, False), *((vk, False) for vk in (_F23, VK_LSHIFT, VK_LWIN)),
    ]

    @pytest.mark.parametrize("meanwhile", [None, 0, 1, 2])
    @pytest.mark.parametrize("held_up_at", range(len(_AS_RIGHT_CTRL)))
    def test_the_copilot_key_works_as_the_right_ctrl_that_windows_can_make_of_it(self, monkeypatch, held_up_at, meanwhile):
        """It comes as Win, Shift and F23. Windows then lets go of the three and holds the right Ctrl until F23 comes up."""
        listener, strokes = Listener(monkeypatch, HoldStrategy((from_vk(VK_RCONTROL),))), list(self._AS_RIGHT_CTRL)
        listener.windows.does_something_with = {_F23}

        while strokes:
            (vk, down), here = strokes.pop(0), len(strokes) + held_up_at == len(self._AS_RIGHT_CTRL) - 1
            if not here:
                listener.windows.key(vk, down=down)
            elif meanwhile is None:
                listener.windows.key_no_hook_is_asked_about(vk, down=down)
            else:
                during, strokes = strokes[:meanwhile], strokes[meanwhile:]
                listener.windows.key_the_thread_stands_still_with(vk, down=down, meanwhile=during, then=strokes.pop(0) if strokes else None)
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts", "ends"]
        assert listener.hook._down == set()


def _something_typed(chance: random.Random) -> list[tuple[int, bool]]:
    """The way people type, with the next key often down before the last one is up."""
    held, typed = [], []
    for _ in range(40):
        free = [vk for vk in (*_SHORTCUT, _Q, _X, VK_RSHIFT) if vk not in held]
        if held and (len(held) > 3 or chance.random() < 0.5):
            typed.append((held.pop(chance.randrange(len(held))), False))
        else:
            held.append(chance.choice(free))
            typed.append((held[-1], True))
    return typed + [(vk, False) for vk in held]


class TestAHookThatIsNoLongerAsked:
    """Windows takes one out that answered too late, or another program's hook doesn't pass the keys on, and nobody is told."""

    @pytest.mark.parametrize("ms_after_the_last_key", [0, 400])
    @pytest.mark.parametrize("keys_heard_first", range(2 * len(_SHORTCUT)))
    def test_a_tap_right_then_counts_once_and_the_hook_is_back_for_its_next_key(
        self, monkeypatch, app_caplog, keys_heard_first, ms_after_the_last_key,
    ):
        listener = Listener(monkeypatch, _toggle())
        listener.tap(*_SHORTCUT)
        listener.windows._pass_time(4000)
        strokes = [*((vk, True) for vk in _SHORTCUT), *((vk, False) for vk in reversed(_SHORTCUT))]

        for number, (vk, down) in enumerate(strokes):
            if number == keys_heard_first:
                listener.windows._pass_time(ms_after_the_last_key)
                listener.windows.hooks.clear()
            listener.windows.key(vk, down=down)
            listener.its_thread_goes_on()
            assert len(listener.windows.hooks) == 1

        assert listener.dictation == ["starts"] * 2
        assert app_caplog.text.count("Put the keyboard hook back after missed input") == 1
        assert not any(listener.windows.GetAsyncKeyState(vk) & 0x8000 for vk in _SHORTCUT)

    def test_letting_go_right_then_ends_the_recording(self, monkeypatch):
        listener = Listener(monkeypatch, HoldStrategy((from_vk(VK_RCONTROL),)))
        listener.windows.key(VK_RCONTROL, down=True)
        listener.its_thread_goes_on()
        listener.windows._pass_time(3000)
        listener.windows.hooks.clear()

        listener.windows.key(VK_RCONTROL, down=False)
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts", "ends"]

    def test_while_a_new_one_is_not_asked_either_every_tap_counts_and_it_is_not_put_in_at_every_key(self, monkeypatch, app_caplog):
        listener = Listener(monkeypatch, _toggle())
        monkeypatch.setattr(listener.hook._watch, "_clock", lambda: 100.0)
        monkeypatch.setattr(listener.windows, "_a_hook_keeps", lambda _stroke: False)

        for _tap in range(500):
            listener.tap_while_its_thread_answers(*_SHORTCUT)

        assert listener.dictation == ["starts"] * 500
        assert app_caplog.text.count("Put the keyboard hook back after missed input") == 1

    @pytest.mark.parametrize("keys_heard", [1, 2])
    def test_a_tap_whose_keys_all_go_down_in_one_moment_counts_if_it_was_asked_about_some_of_them(self, monkeypatch, keys_heard):
        listener = Listener(monkeypatch, _toggle())
        monkeypatch.setattr(listener.windows, "_pass_time", lambda _ms: None)

        for number, vk in enumerate(_SHORTCUT):
            if number == keys_heard:
                listener.windows.hooks.clear()
            listener.windows.key(vk, down=True)
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts"]

    @pytest.mark.parametrize("keys_unasked", range(1, 2 * len(_SHORTCUT)))
    def test_keys_of_one_moment_count_once_and_in_order_when_it_comes_back_in_the_middle_of_them(self, monkeypatch, keys_unasked):
        listener, heard = Listener(monkeypatch, _toggle()), []
        monkeypatch.setattr(listener.windows, "_pass_time", lambda _ms: None)
        monkeypatch.setattr(listener.hook, "_handler", lambda is_down, vk, *_late_by: heard.append((vk, is_down)) or False)
        strokes = [*((vk, True) for vk in _SHORTCUT), *((vk, False) for vk in reversed(_SHORTCUT))]

        listener.windows.hooks.clear()
        for number, (vk, down) in enumerate(strokes, 1):
            listener.windows.key(vk, down=down)
            if number == keys_unasked:
                listener.its_thread_goes_on()
        listener.its_thread_goes_on()

        assert heard == strokes

    @pytest.mark.parametrize(("shortcut", "keys_missed"), [
        (shortcut, missed)
        for shortcut in [(_CTRL, VK_LWIN), (VK_LWIN, _CTRL), (_CTRL, VK_RMENU), (VK_LWIN, VK_LSHIFT, _F23), _SHORTCUT, (_F9, _F10)]
        for missed in range(1, len(shortcut))
    ])
    def test_the_one_it_is_back_for_is_not_taken_for_one_that_it_missed_in_the_same_moment(self, monkeypatch, shortcut, keys_missed):
        """Windows' clock moves in steps of 16 ms, so keys that go down together have the same time."""
        listener = Listener(monkeypatch, HoldStrategy(tuple(map(from_vk, shortcut))))
        listener.windows.does_something_with = {_F23}
        monkeypatch.setattr(listener.windows, "_pass_time", lambda _ms: None)

        listener.windows.hooks.clear()
        for number, vk in enumerate(shortcut, 1):
            listener.windows.key(vk, down=True)
            if number == keys_missed:
                listener.its_thread_goes_on()
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts"]
        assert [vk for vk, _down in listener.windows.typed] == list(shortcut[:-1])

    @pytest.mark.parametrize(("asked_about", "shortcut"), [
        pytest.param([(vk, down) for down in (True, False) for vk in (VK_LWIN, VK_LSHIFT, _F23)], VK_RCONTROL, id="the Copilot key as a right Ctrl"),
        pytest.param([(_CAPS_LOCK, True)], VK_RCONTROL, id="Caps Lock as a right Ctrl"), pytest.param([(_CAPS_LOCK, True)], _F9, id="or as another key"),
    ])
    def test_a_key_that_raw_input_is_never_told_of_does_not_pass_for_the_one_that_is_made_of_it(self, monkeypatch, asked_about, shortcut):
        """Windows or another program keeps the first one to itself and presses the other one in the same moment."""
        listener = Listener(monkeypatch, HoldStrategy((from_vk(shortcut),)))
        listener.windows.does_something_with = {_F23, _CAPS_LOCK}
        monkeypatch.setattr(listener.windows, "_pass_time", lambda _ms: None)

        for vk, down in asked_about:
            listener.windows.key(vk, down=down)
        listener.windows.key_no_hook_is_asked_about(shortcut, down=True)
        listener.its_thread_goes_on()
        assert listener.dictation == ["starts"]

        listener.windows.key(shortcut, down=False)
        assert listener.dictation == ["starts", "ends"]

    def test_a_tap_counts_once_though_another_program_passes_it_on_only_after_a_long_text_was_typed(self, monkeypatch):
        listener = Listener(monkeypatch, ToggleStrategy((from_vk(_F9),)))

        listener.windows.key_no_hook_is_asked_about(_F9, down=True)
        listener.windows.key_no_hook_is_asked_about(_F9, down=False)
        passed_on_later = list(listener.windows.raw_input)
        for number in range(900):
            listener.windows.key_no_hook_is_asked_about(_X, down=number % 2 == 0, waits_ms=0)
        listener.its_thread_goes_on()
        for stroke in passed_on_later:
            listener.windows._a_hook_keeps(stroke)

        assert listener.dictation == ["starts"]

    @pytest.mark.parametrize("held_up_from", range(2 * len(_SHORTCUT)))
    def test_one_that_is_asked_only_after_another_programs_hook_has_stood_still_counts_no_key_again(self, monkeypatch, held_up_from):
        """Windows went on without that hook, so raw input has had the keys. Then it passes them on after all."""
        listener = Listener(monkeypatch, _toggle())
        strokes = [*((vk, True) for vk in _SHORTCUT), *((vk, False) for vk in reversed(_SHORTCUT))]

        for vk, down in strokes[:held_up_from]:
            listener.windows.key(vk, down=down)
            listener.its_thread_goes_on()
        passed_on_later = []
        for vk, down in strokes[held_up_from:]:
            listener.windows.key_no_hook_is_asked_about(vk, down=down)
            passed_on_later += listener.windows.raw_input
            listener.its_thread_goes_on()
        for stroke in passed_on_later:
            listener.windows._a_hook_keeps(stroke)
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts"]
        listener.windows._pass_time(1000)
        listener.tap(*_SHORTCUT)
        assert listener.dictation == ["starts"] * 2


class TestAltGr:
    """A left Ctrl and a right Alt in one for Windows, and raw input has both at the place of the right Alt."""

    @pytest.mark.parametrize("held_up", [(), ("down",), ("up",), ("down", "up")])
    @pytest.mark.parametrize(("shortcut", "dictated"), [
        ((VK_RCONTROL,), []), ((VK_RMENU,), ["starts", "ends"]), ((_CTRL, VK_RMENU, _Q), ["starts", "ends"]),
    ])
    def test_an_at_sign_typed_with_it_counts_the_same_whether_skryb_is_held_up_or_not(self, monkeypatch, shortcut, dictated, held_up):
        listener = Listener(monkeypatch, HoldStrategy(tuple(map(from_vk, shortcut))))
        in_raw_input = {_CTRL: (0x11, 2, 0x38), VK_RMENU: (0x12, 2, 0x38), _Q: (_Q, 0, 0x10)}

        def read(stroke: Stroke) -> Stroke | None:
            vk, down, time = stroke
            name, flags, place = in_raw_input[vk]
            monkeypatch.setattr(wrk._user32, "GetRawInputData", raw_input_says(name, flags | (not down), place))
            return wrk.Win32RawKeyboard().read(ctypes.wintypes.MSG(time=time))

        monkeypatch.setattr(listener.hook._raw_keyboard, "read", read)
        for way, strokes in (("down", [(_CTRL, True), (VK_RMENU, True), (_Q, True)]), ("up", [(_Q, False), (_CTRL, False), (VK_RMENU, False)])):
            for vk, down in strokes:
                (listener.windows.key_no_hook_is_asked_about if way in held_up else listener.windows.key)(vk, down=down)
            listener.its_thread_goes_on()

        assert listener.dictation == dictated
        assert listener.hook._down == set()


class TestAKeyWithTwoNames:
    """A program can press the right Ctrl, Alt or Shift so that raw input takes it for the left one, or can't tell which it is."""

    @pytest.fixture
    def listener(self, monkeypatch) -> Listener:
        listener = Listener(monkeypatch, HoldStrategy((from_vk(VK_LSHIFT),)))
        listener.hook._raw_keyboard.has_another_name_for = {VK_RSHIFT: VK_LSHIFT}
        return listener

    @pytest.mark.parametrize("ms_until_raw_input_is_read", [0, 90, 500, 3000])
    def test_it_counts_once_and_by_the_name_the_hook_has(self, listener, app_caplog, ms_until_raw_input_is_read):
        for _ in range(2000):
            for down in (True, False):
                listener.windows.key(VK_RSHIFT, down=down)
                listener.windows._pass_time(ms_until_raw_input_is_read)
                listener.its_thread_goes_on()

        assert listener.dictation == []
        assert "Put the keyboard hook back" not in app_caplog.text

    def test_a_japanese_language_key_counts_once_though_raw_input_has_two_going_down(self, monkeypatch, listener, app_caplog):
        """Windows lets go of the one that was on until now, and for raw input that one goes down as well."""
        heard = []
        monkeypatch.setattr(listener.hook, "_handler", lambda *key: heard.append(key[:2]) or False)

        for on_until_now, on_from_now in [(0xF3, 0xF4), (0xF4, 0xF3)] * 1000:
            listener.windows._pass_time(700)
            for stroke in [(on_until_now, False, listener.windows.now), (on_from_now, True, listener.windows.now)]:
                listener.windows._a_hook_keeps(stroke)
                listener.windows.raw_input.append((stroke[0], True, stroke[2]))
            listener.its_thread_goes_on()

        assert heard == [(False, 0xF3), (True, 0xF4), (False, 0xF4), (True, 0xF3)] * 1000
        assert "Put the keyboard hook back" not in app_caplog.text

    def test_an_arrow_of_an_old_keyboard_counts_once_though_raw_input_has_something_else_with_it(self, monkeypatch, listener, app_caplog):
        """With NumLock on, it lets go of Shift around an arrow and presses it again. Raw input has that as no key at all."""
        heard, right = [], 0x27
        monkeypatch.setattr(listener.hook, "_handler", lambda *key: heard.append(key[:2]) or False)

        for down in [True, False] * 1000:
            listener.windows._pass_time(60)
            around, stroke = (0xFF, down, listener.windows.now), (right, down, listener.windows.now)
            listener.windows._a_hook_keeps(stroke)
            listener.windows.raw_input += [around, stroke] if down else [stroke, around]
            listener.its_thread_goes_on()

        assert heard == [(True, right), (False, right)] * 1000
        assert "Put the keyboard hook back" not in app_caplog.text

    def test_a_recording_that_began_by_the_wrong_one_ends_when_the_key_comes_up(self, listener):
        listener.windows.key_no_hook_is_asked_about(VK_RSHIFT, down=True)
        listener.its_thread_goes_on()
        listener.windows._pass_time(800)

        listener.windows.key(VK_RSHIFT, down=False)
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts", "ends"]

    @pytest.mark.parametrize("name", [VK_LSHIFT, None])
    def test_a_recording_ends_with_the_key_that_began_it_even_if_its_thread_stood_still_then(self, monkeypatch, name):
        listener = Listener(monkeypatch, HoldStrategy((from_vk(VK_RSHIFT),)))
        listener.hook._raw_keyboard.has_another_name_for = {VK_RSHIFT: name}

        listener.windows.key(VK_RSHIFT, down=True)
        listener.its_thread_goes_on()
        listener.windows.key_the_thread_stands_still_with(VK_RSHIFT, down=False, meanwhile=[(_X, True), (_X, False)])
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts", "ends"]
        assert listener.hook._down == set()


class TestAKeyThatIsDownBeforeTheHookIsIn:
    def test_it_is_no_press_of_the_shortcut_and_windows_hears_it_come_up(self, monkeypatch):
        windows = FakeWindows().stand_in(monkeypatch)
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

    _WAYS_TO_HEAR_IT = {
        "in time": FakeWindows.key,
        **{f"{ms} ms late": functools.partial(FakeWindows.key, answered_after_ms=ms) for ms in (120, 245, 299)},
        "too late": FakeWindows.key_answered_too_late,
        "never, for the hook is gone": functools.partial(FakeWindows.key_no_hook_is_asked_about, waits_ms=0),
        "never, for its thread stands still": FakeWindows.key_no_hook_is_asked_about,
    }

    @pytest.fixture
    def listener(self, monkeypatch) -> Listener:
        return Listener(monkeypatch, HoldStrategy((from_vk(VK_RCONTROL),)))

    @staticmethod
    def _repeats_and_then_a_press(listener: Listener, how: Callable[..., None]) -> None:
        for _repeat in range(30):
            how(listener.windows, VK_RCONTROL, down=True)
            listener.its_thread_goes_on()
        assert listener.dictation == []

        for down in (False, True, False):
            how(listener.windows, VK_RCONTROL, down=down)
            listener.its_thread_goes_on()
        assert listener.dictation == ["starts", "ends"]

    @pytest.mark.parametrize("how", _WAYS_TO_HEAR_IT.values(), ids=_WAYS_TO_HEAR_IT)
    def test_its_repeats_are_no_press_however_skryb_hears_of_them_and_the_next_press_is_one(self, listener, how):
        listener.windows.hooks.clear()
        listener.hook._hook = None
        listener.windows.key(VK_RCONTROL, down=True)
        listener.windows.raw_input.clear()
        listener.hook._install_hook()

        self._repeats_and_then_a_press(listener, how)

    @pytest.mark.parametrize("how", _WAYS_TO_HEAR_IT.values(), ids=_WAYS_TO_HEAR_IT)
    def test_nor_are_those_of_one_that_went_down_over_an_administrator_window(self, listener, how):
        listener.windows.notes[VK_RCONTROL] = -0x7FFF
        listener.windows.key(VK_RCONTROL, down=True)

        self._repeats_and_then_a_press(listener, how)

    @pytest.mark.parametrize("repeats_meanwhile", [0, 3])
    @pytest.mark.parametrize("how", _WAYS_TO_HEAR_IT.values(), ids=_WAYS_TO_HEAR_IT)
    def test_nor_are_those_of_one_that_settings_has_recorded(self, monkeypatch, listener, how, repeats_meanwhile):
        settings = Settings(monkeypatch, listener)
        settings.records()
        for _press_or_repeat in range(1 + repeats_meanwhile):
            listener.windows.key(VK_RCONTROL, down=True)
        settings.is_done()

        assert settings.shown == ["ctrl_r"]
        self._repeats_and_then_a_press(listener, how)

    @pytest.mark.parametrize("how", _WAYS_TO_HEAR_IT.values(), ids=_WAYS_TO_HEAR_IT)
    def test_the_next_press_counts_of_one_that_came_up_over_an_administrator_window(self, listener, how):
        listener.windows.notes[VK_RCONTROL] = -0x7FFF
        listener.windows.key(VK_RCONTROL, down=True)
        listener.its_thread_goes_on()
        listener.windows.notes[VK_RCONTROL] = 0
        listener.hook._look()

        how(listener.windows, VK_RCONTROL, down=True)
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts"]

    @pytest.mark.parametrize("how", _WAYS_TO_HEAR_IT.values(), ids=_WAYS_TO_HEAR_IT)
    def test_a_press_right_after_an_administrator_window_counts_though_it_may_have_begun_over_it(self, listener, how):
        """Heard late, the two look the same, and a press that is lost is worse than a repeat that counts."""
        listener.windows.an_administrator_window_is_in_front = True
        listener.hook._look()
        listener.windows.an_administrator_window_is_in_front = False

        how(listener.windows, VK_RCONTROL, down=True)
        listener.its_thread_goes_on()

        assert listener.dictation == ["starts"]


class TestAShortcutThatSettingsHasRecorded:
    @pytest.mark.parametrize("let_go_first", [False, True])
    @pytest.mark.parametrize("shortcut", [(_F9,), (_CTRL, VK_SPACE), (_CTRL, VK_LWIN), _SHORTCUT], ids=["F9", "Ctrl+Space", "Ctrl+Win", "Ctrl+Alt+M"])
    def test_held_on_it_begins_nothing_and_stays_out_of_the_window_and_its_next_press_counts(self, monkeypatch, shortcut, let_go_first):
        listener = Listener(monkeypatch, ToggleStrategy(tuple(map(from_vk, shortcut))))
        settings = Settings(monkeypatch, listener)
        *others, last = shortcut
        settings.records()
        for vk in shortcut:
            listener.windows.key(vk, down=True)
        if let_go_first:
            for vk in others:
                listener.windows.key(vk, down=False)
        settings.is_done()
        for _repeat in range(30):
            listener.windows.key(last, down=True)
        for vk in shortcut if not let_go_first else (last,):
            listener.windows.key(vk, down=False)
        listener.its_thread_goes_on()

        assert listener.dictation == []
        assert not any(goes_down for _vk, goes_down in listener.windows.typed)

        listener.tap(*shortcut)
        assert listener.dictation == ["starts"]

    def test_saved_while_it_is_still_held_it_begins_nothing_either(self, monkeypatch):
        listener = Listener(monkeypatch, _toggle())
        settings = Settings(monkeypatch, listener)
        settings.records()
        listener.windows.key(_F9, down=True)
        settings.is_done()
        listener.windows.key(_F9, down=True)
        f9 = ToggleStrategy((from_vk(_F9),))
        f9.set_callbacks(lambda: listener.dictation.append("starts"), lambda: None)
        with_the_new_one = Win32HookAdapter([f9])
        with_the_new_one._hook._raw_keyboard = RawKeyboard(listener.windows)
        settings.app.set_hotkey_listener(with_the_new_one)

        for is_down in (True, True, False):
            listener.windows.key(_F9, down=is_down)
        assert listener.dictation == []

        listener.windows.key(_F9, down=True)
        assert listener.dictation == ["starts"]

    @pytest.fixture
    def recorded(self, monkeypatch) -> Listener:
        """Ctrl+Alt+M, and it is still down."""
        listener = Listener(monkeypatch, _toggle())
        monkeypatch.setattr(win32_hook_adapter, "time", MagicMock(monotonic=lambda: listener.windows.seconds_passed))
        settings = Settings(monkeypatch, listener)
        settings.records()
        for vk in _SHORTCUT:
            listener.windows.key(vk, down=True)
        settings.is_done()
        return listener

    def test_its_next_press_counts_though_nobody_heard_it_come_up(self, recorded):
        """As over an administrator window, or in the moment in which a new listener takes over."""
        recorded.windows.seconds_passed += 3

        recorded.tap(*_SHORTCUT)

        assert recorded.dictation == ["starts"]
        assert (_M, True) not in recorded.windows.typed

    def test_held_on_it_begins_nothing_however_slowly_windows_repeats_it(self, recorded):
        for _repeat in range(5):
            recorded.windows.seconds_passed += 2
            recorded.windows.key(_M, down=True)

        assert recorded.dictation == []
        assert recorded.windows.typed == []


class TestWhileSettingsRecordsAShortcut:
    def test_ctrl_and_alt_let_go_meanwhile_are_not_held_any_more_afterwards(self, monkeypatch):
        listener = Listener(monkeypatch, _toggle())
        settings = Settings(monkeypatch, listener)
        for vk in (_CTRL, VK_LMENU):
            listener.windows.key(vk, down=True)
        settings.records()
        for vk in (_CTRL, VK_LMENU):
            listener.windows.key(vk, down=False)
        listener.tap(_F9)
        settings.is_done()

        listener.tap(_M)
        assert listener.dictation == []
        assert listener.windows.typed[-2:] == [(_M, True), (_M, False)]

        listener.tap(*_SHORTCUT)
        assert listener.dictation == ["starts"]

    def test_a_shortcut_that_was_held_already_ends_its_recording_when_it_is_let_go(self, monkeypatch):
        listener = Listener(monkeypatch, HoldStrategy((from_vk(_F9),)))
        settings = Settings(monkeypatch, listener)
        listener.windows.key(_F9, down=True)
        settings.records()
        for is_down in (True, True, False):
            listener.windows.key(_F9, down=is_down)

        assert listener.dictation == ["starts", "ends"]

    def test_so_does_a_mouse_button_and_its_next_press_begins_one(self, monkeypatch):
        listener = Listener(monkeypatch, HoldStrategy((from_vk(VK_XBUTTON1),)))
        listener.adapter = Win32HookAdapter(listener.adapter._strategies, listen_to_mouse=True)
        settings = Settings(monkeypatch, listener)
        listener.adapter._mouse_hook.start()

        listener.windows.side_button(down=True)
        settings.records()
        listener.windows.side_button(down=False)
        assert listener.dictation == ["starts", "ends"]

        settings.is_done()
        assert listener.windows.side_button(down=True) and listener.windows.side_button(down=False)
        assert listener.dictation == ["starts", "ends"] * 2

    @pytest.mark.parametrize("kind", [wkh._WH_KEYBOARD_LL, wmh._WH_MOUSE_LL], ids=["keyboard", "mouse"])
    def test_when_windows_refuses_one_of_its_hooks_all_that_is_typed_arrives_and_the_next_try_records(self, monkeypatch, kind):
        listener = Listener(monkeypatch, _toggle())
        settings = Settings(monkeypatch, listener)
        listener.windows.refuses_hooks_of_kind = kind

        with pytest.raises(HotkeyError):
            settings.records()
        listener.tap(_X)
        assert listener.windows.typed == [(_X, True), (_X, False)]

        listener.windows.refuses_hooks_of_kind = 0
        settings.records()
        listener.windows.key(_F9, down=True)
        assert settings.shown == ["f9"]

    def test_only_what_goes_down_before_or_after_it_is_a_press_whatever_is_typed_and_however_it_is_heard(self, monkeypatch):
        listener = Listener(monkeypatch, ToggleStrategy((from_vk(_F9),)))
        settings = Settings(monkeypatch, listener)
        chance = random.Random(24)
        ways_to_hear_it = list(TestAKeyThatIsDownBeforeTheHookIsIn._WAYS_TO_HEAR_IT.values())
        held: list[int] = []
        settings_records, presses = False, 0

        for _event in range(6000):
            if chance.random() < 0.1:
                (settings.is_done if settings_records else settings.records)()
                settings_records = not settings_records
            vk = chance.choice((_F9, _X, _CTRL))
            goes_down = vk not in held or vk == held[-1] and chance.random() < 0.6  # only the last one repeats
            presses += vk == _F9 and vk not in held and not settings_records
            held = [other for other in held if other != vk] + [vk] * goes_down
            chance.choice(ways_to_hear_it)(listener.windows, vk, down=goes_down)
            listener.its_thread_goes_on()
        for vk in held:
            listener.windows.key(vk, down=False)

        assert listener.dictation == ["starts"] * presses
        assert not any(listener.windows.GetAsyncKeyState(vk) & 0x8000 for vk in (_F9, _X, _CTRL))
        assert presses > 400


class TestAHookThatWindowsStoppedCalling:
    @pytest.fixture
    def windows(self, monkeypatch) -> FakeWindows:
        windows = FakeWindows().stand_in(monkeypatch)
        monkeypatch.setattr(wkh, "_times_put_back", itertools.count(1))
        monkeypatch.setattr(wkh, "window_in_front_refuses_keys", lambda: False)
        return windows

    @pytest.fixture
    def heard(self) -> list[tuple[bool, int]]:
        return []

    @pytest.fixture
    def hook(self, windows, heard) -> Win32KeyboardHook:
        hook = Win32KeyboardHook(lambda *key: heard.append(key[:2]) or False)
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
        hook = Win32KeyboardHook(lambda _is_down, vk, _late_by: vk == _M)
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
        handler.assert_called_once_with(True, 0x4D, 0.0)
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
