import ctypes
import ctypes.wintypes as _wt
import itertools
import logging
import threading
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from skryb.core.exceptions import HotkeyError
from skryb.hotkeys.hook_watch import HookWatch
from skryb.hotkeys.keys import VK_LCONTROL, VK_LMENU, VK_LSHIFT, VK_RCONTROL, VK_RMENU, VK_RSHIFT
from skryb.hotkeys.win32_raw_keyboard import WM_INPUT, Stroke, Win32RawKeyboard
from skryb.output.win32_key_sender import SKRYB_INPUT_TAG, window_in_front_refuses_keys


_logger = logging.getLogger(__name__)

_user32 = ctypes.windll.user32
_kernel32 = ctypes.windll.kernel32

_WH_KEYBOARD_LL = 13
_HC_ACTION = 0
_WM_KEYDOWN = 0x0100
_WM_KEYUP = 0x0101
_WM_SYSKEYDOWN = 0x0104
_WM_SYSKEYUP = 0x0105
_WM_QUIT = 0x0012
_WM_TIMER = 0x0113
_SUPPRESS = 1

_KEY_DOWN_MESSAGES = frozenset({_WM_KEYDOWN, _WM_SYSKEYDOWN})
_KEY_UP_MESSAGES = frozenset({_WM_KEYUP, _WM_SYSKEYUP})
_KEY_MESSAGES = _KEY_DOWN_MESSAGES | _KEY_UP_MESSAGES

# Codes no key on a keyboard produces: 0 and 0xFF come from scan codes with
# no virtual key, and VK_PACKET carries a character injected as text. None
# can be part of a shortcut, so they only ever go past the handler.
_VK_PACKET = 0xE7
_VK_NONE = 0xFF
_NOT_KEYS = frozenset({0, _VK_PACKET, _VK_NONE})
# The codes below 8 are mouse buttons.
_KEYBOARD = range(0x08, _VK_NONE)
_DOWN_NOW = 0x8000
# Raw input can take a right one for the left one.
_LEFT_ONE = {VK_RSHIFT: VK_LSHIFT, VK_RCONTROL: VK_LCONTROL, VK_RMENU: VK_LMENU}

# Until then Windows still waits for the hook: it goes on without it after 300 ms at the earliest.
_LATE_MS = 250
_PROFILE_LATE_HOOK_MS = 50
_MINUTE_MS = 60_000
_HOUR_MS = 60 * _MINUTE_MS

_READY_TIMEOUT_SECONDS = 2.0
_JOIN_TIMEOUT_SECONDS = 2.0
_LOOK_EVERY_MS = 1000
_THREAD_PRIORITY_HIGHEST = 2

_ULONG_PTR = ctypes.c_size_t
_LRESULT = ctypes.c_ssize_t


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", _wt.DWORD),
        ("scanCode", _wt.DWORD),
        ("flags", _wt.DWORD),
        ("time", _wt.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


_HOOKPROC = ctypes.WINFUNCTYPE(_LRESULT, ctypes.c_int, _wt.WPARAM, _wt.LPARAM)

_user32.SetWindowsHookExW.argtypes = [
    ctypes.c_int, _HOOKPROC, _wt.HMODULE, _wt.DWORD,
]
_user32.SetWindowsHookExW.restype = ctypes.c_void_p
_user32.CallNextHookEx.argtypes = [
    ctypes.c_void_p, ctypes.c_int, _wt.WPARAM, _wt.LPARAM,
]
_user32.CallNextHookEx.restype = _LRESULT
_user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
_user32.UnhookWindowsHookEx.restype = _wt.BOOL
_user32.GetMessageW.argtypes = [
    ctypes.POINTER(_wt.MSG), _wt.HWND, _wt.UINT, _wt.UINT,
]
_user32.GetMessageW.restype = ctypes.c_int
_user32.TranslateMessage.argtypes = [ctypes.POINTER(_wt.MSG)]
_user32.TranslateMessage.restype = _wt.BOOL
_user32.DispatchMessageW.argtypes = [ctypes.POINTER(_wt.MSG)]
_user32.DispatchMessageW.restype = _LRESULT
_user32.PostThreadMessageW.argtypes = [
    _wt.DWORD, _wt.UINT, _wt.WPARAM, _wt.LPARAM,
]
_user32.PostThreadMessageW.restype = _wt.BOOL
_user32.SetTimer.argtypes = [_wt.HWND, ctypes.c_size_t, _wt.UINT, ctypes.c_void_p]
_user32.SetTimer.restype = ctypes.c_size_t
_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
_user32.GetAsyncKeyState.restype = ctypes.c_short
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = _wt.HWND
_kernel32.GetModuleHandleW.argtypes = [_wt.LPCWSTR]
_kernel32.GetModuleHandleW.restype = _wt.HMODULE
_kernel32.GetCurrentThreadId.restype = _wt.DWORD
_kernel32.GetCurrentThread.argtypes = []
_kernel32.GetCurrentThread.restype = _wt.HANDLE
_kernel32.SetThreadPriority.argtypes = [_wt.HANDLE, ctypes.c_int]
_kernel32.SetThreadPriority.restype = _wt.BOOL
_kernel32.GetTickCount.restype = _wt.DWORD


# Decides what to do with each key or mouse-button event. Receives
# ``(is_key_down, vk, late_by)`` and returns True to SUPPRESS it (stop it
# reaching other applications). ``late_by`` is how many seconds ago a key was
# pressed or let go: something can hold Skryb up before it hears of it.
KeyEventHandler = Callable[[bool, int, float], bool]

# Watches key events without a say in suppression. Receives
# ``(is_key_down, vk, flags, extra)``, the last two straight off
# ``KBDLLHOOKSTRUCT``. A second consumer rides this hook rather than
# installing its own: two Python hook procs per keystroke double the odds
# Windows silently drops one for exceeding ``LowLevelHooksTimeout``.
KeyObserver = Callable[[bool, int, int, int], None]


def ignore_key_event(is_key_down: bool, vk: int, flags: int, extra: int) -> None:
    return None


# Over the whole run of the app: every saved shortcut change builds new hooks.
_times_put_back = itertools.count(1)


def _ms_since(time: int) -> int:
    """0 for one that is still to come or long gone: a program can give any time to the keys it presses."""
    ms = (_kernel32.GetTickCount() - time) % (1 << 32)
    return ms if ms < _HOUR_MS else 0


class Win32LowLevelHook(ABC):
    """A low-level input hook running on its own message-pump thread.

    A ``WH_KEYBOARD_LL``/``WH_MOUSE_LL`` hook only fires on a thread that
    pumps messages, so ``start`` spawns a daemon thread that installs the
    hook and runs a ``GetMessage`` loop; ``stop`` posts ``WM_QUIT`` to break
    it and unhooks.

    ``start`` blocks on a readiness event until the worker has published its
    thread id AND created its message queue (via ``SetWindowsHookExW``), so
    ``stop`` can never race ahead and drop the ``WM_QUIT`` that frees the
    thread. The hook proc is pinned on the instance - a ``WINFUNCTYPE`` the
    GC collects mid-flight would crash the interpreter.

    Nothing raised while handling an event leaves the hook proc: the first
    failure is logged and every failing event is passed on unchanged.

    Windows can stop calling a hook without a word, so once a second the pump
    thread asks a :class:`HookWatch` and puts in a new one when it has to.
    """

    _hook_type: int
    _device: str

    def __init__(
        self,
        handler: KeyEventHandler,
        on_anomaly: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self._handler = handler
        self._on_anomaly = on_anomaly
        self._proc = _HOOKPROC(self._hook_proc)
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._hook: int | None = None
        self._ready = threading.Event()
        self._start_error: Exception | None = None
        self._failure_logged = False
        self._watch = HookWatch(self._noted_by_windows)
        # The keys the handler was told are down.
        self._down: set[int] = set()

    def start(self, take_over: Callable[[], Iterable[int]] = tuple) -> None:
        if self._thread is not None:
            return
        self._ready.clear()
        self._start_error = None
        self._thread = threading.Thread(target=self._run, args=(take_over,), daemon=True)
        self._thread.start()
        self._ready.wait(timeout=_READY_TIMEOUT_SECONDS)
        self._raise_if_start_failed()

    def _raise_if_start_failed(self) -> None:
        if self._start_error is None:
            return
        error = self._start_error
        self._thread = None
        self._thread_id = 0
        self._start_error = None
        raise error

    def stop(self) -> None:
        if self._thread is None:
            return
        _user32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)
        self._thread.join(timeout=_JOIN_TIMEOUT_SECONDS)
        if self._thread.is_alive():
            raise HotkeyError(
                f"The {self._device} hook thread did not exit; "
                "the hook may still be installed."
            )
        self._thread = None
        self._thread_id = 0

    def put_back(self) -> None:
        """Put in a new hook at the next quiet moment, in case Windows dropped this one."""
        self._watch.fresh_hook_wanted = True

    def heard_elsewhere(self, is_key_down: bool, vks: Iterable[int]) -> None:
        """Tell the handler about keys that another hook heard in place of this one."""
        for vk in vks:
            self._hand_over(is_key_down, vk)

    def let_go_of_keys(self) -> None:
        """Tell the handler that every key came up, because nobody will hear it."""
        for vk in tuple(self._down):
            self._hand_over(False, vk)

    def _run(self, take_over: Callable[[], Iterable[int]]) -> None:
        self._thread_id = _kernel32.GetCurrentThreadId()
        _kernel32.SetThreadPriority(_kernel32.GetCurrentThread(), _THREAD_PRIORITY_HIGHEST)
        if not self._install_hook_and_signal_ready(take_over):
            return
        try:
            self._pump()
        finally:
            self._uninstall_hook()

    def _install_hook_and_signal_ready(self, take_over: Callable[[], Iterable[int]]) -> bool:
        # Publish readiness in a finally so a failed install still releases
        # ``start``; the stored error is then re-raised there.
        try:
            self._install_hook_and_take_over(take_over)
            return True
        except Exception as exc:  # surfaced to start() via _start_error
            self._start_error = exc
            return False
        finally:
            self._ready.set()

    def _install_hook_and_take_over(self, take_over: Callable[[], Iterable[int]]) -> None:
        self._install_hook()
        # Windows waits with the next key until this thread looks for messages.
        self.heard_elsewhere(True, take_over())

    def _install_hook(self) -> None:
        hook = _user32.SetWindowsHookExW(
            self._hook_type, self._proc, _kernel32.GetModuleHandleW(None), 0,
        )
        if not hook:
            raise HotkeyError(
                f"Windows didn't let Skryb listen to the {self._device}, so shortcuts won't work. "
                "Try restarting Skryb."
            )
        self._hook = hook

    def _uninstall_hook(self) -> None:
        if self._hook:
            _user32.UnhookWindowsHookEx(self._hook)
            self._hook = None

    def _pump(self) -> None:
        _user32.SetTimer(None, 0, _LOOK_EVERY_MS, None)
        message = _wt.MSG()
        while _user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            if message.message == _WM_TIMER:
                self._look()
            elif message.message == WM_INPUT:
                self._raw_input_came(message)
            _user32.TranslateMessage(ctypes.byref(message))
            _user32.DispatchMessageW(ctypes.byref(message))

    def _look(self) -> None:
        reason = self._watch.look(holding=bool(self._down))
        if reason:
            self._put_in_a_new_hook(reason)
            self._let_go_of_keys_that_came_up_unheard()

    def _put_in_a_new_hook(self, reason: str) -> None:
        try:
            self._replace_hook(reason)
        except Exception:
            _logger.exception("Putting the %s hook back failed; the old one stays.", self._device)

    def _replace_hook(self, reason: str) -> None:
        # The new one goes in first, so no key falls between the two.
        old = self._hook
        self._install_hook()
        dropped = not _user32.UnhookWindowsHookEx(old)
        elevated = window_in_front_refuses_keys()
        _logger.info(
            "Put the %s hook back %s (%d so far). Dropped by Windows: %s. Administrator window in front: %s.",
            self._device, reason, next(_times_put_back),
            "yes" if dropped else "no", "yes" if elevated else "no",
        )
        self._report_anomaly(
            "hook_reinstalled",
            device=self._device, reason=reason, dropped_by_windows=dropped, elevated_window=elevated,
        )

    def _report_anomaly(self, kind: str, **details: object) -> None:
        if self._on_anomaly is not None:
            self._on_anomaly(kind, details)

    def _let_go_of_keys_that_came_up_unheard(self) -> None:
        for vk in tuple(self._down):
            if not _user32.GetAsyncKeyState(vk) & _DOWN_NOW:
                self._hand_over(False, vk)

    def _hand_over(self, is_key_down: bool, vk: int, late_by: float = 0.0) -> bool:
        if is_key_down:
            self._down.add(vk)
        else:
            self._down.discard(vk)
        return self._handler(is_key_down, vk, late_by)

    def _hook_proc(self, n_code: int, w_param: int, l_param: int) -> int:
        self._watch.heard = True
        if n_code == _HC_ACTION and l_param and self._swallows(w_param, l_param):
            return _SUPPRESS
        return _user32.CallNextHookEx(None, n_code, w_param, l_param)

    def _swallows(self, message: int, l_param: int) -> bool:
        try:
            return self._dispatch(message, l_param)
        except Exception:
            self._log_first_failure()
            return False

    def _log_first_failure(self) -> None:
        if self._failure_logged:
            return
        self._failure_logged = True
        _logger.exception(
            "The %s hook failed on an event; passing events on.", self._device,
        )

    def _raw_input_came(self, message: _wt.MSG) -> None:
        """Only for a hook that listens to raw input as well."""

    @abstractmethod
    def _dispatch(self, message: int, l_param: int) -> bool:
        """Hand one hook message to the handler; True to swallow it."""

    @abstractmethod
    def _noted_by_windows(self) -> dict[int, int] | None:
        """What this hook should have heard since the last look; see :class:`HookWatch`."""


@dataclass(eq=False)
class _Asked:
    """A key this hook is being asked about right now, and in the end whether it keeps it to itself."""

    is_key_down: bool
    info: _KBDLLHOOKSTRUCT
    swallowed: bool = False


class Win32KeyboardHook(Win32LowLevelHook):
    """Every key down and up, for a handler that may swallow it and an
    observer that watches whatever the handler let through.

    Windows goes on without this hook when something keeps its thread, or
    Python's lock, for too long, and may never ask it again. The handler
    gets those keys from a ``raw_keyboard``, and all of them in the order
    they came. Windows tells the hook of a key and then raw input, both with
    the same time, and only the first of the two counts.
    """

    _hook_type = _WH_KEYBOARD_LL
    _device = "keyboard"

    def __init__(
        self,
        handler: KeyEventHandler,
        observer: KeyObserver = ignore_key_event,
        raw_keyboard: Win32RawKeyboard | None = None,
        on_anomaly: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        super().__init__(handler, on_anomaly=on_anomaly)
        self._observer = observer
        self._raw_keyboard = raw_keyboard
        self._asked: list[_Asked] = []
        # When a key came that only one of the two has told of so far, which one it is, and whether that was the hook.
        self._told_once: deque[tuple[int, int, bool]] = deque(maxlen=1000)
        # Keys that were down before Skryb could hear of it. Until they come up they only repeat.
        self._down_before: set[int] = set()

    def _pump(self) -> None:
        if self._raw_keyboard is not None:
            self._raw_keyboard.listen()
        super()._pump()

    def _install_hook(self) -> None:
        if self._hook is None:
            self._down_before = {vk for vk in _KEYBOARD if _user32.GetAsyncKeyState(vk) & _DOWN_NOW}
        super()._install_hook()

    def _look(self) -> None:
        super()._look()
        # One may have come up where Skryb hears nothing, such as over an administrator window.
        self._down_before = {vk for vk in self._down_before if _user32.GetAsyncKeyState(vk) & _DOWN_NOW}
        # Another program's hook may still pass a key on, but what was typed is not to be kept for long.
        now = _kernel32.GetTickCount()
        lately = (told for told in self._told_once if (now - told[0]) % (1 << 32) < _MINUTE_MS)
        self._told_once = deque(lately, self._told_once.maxlen)

    def _dispatch(self, message: int, l_param: int) -> bool:
        if message not in _KEY_MESSAGES:
            return False
        info = ctypes.cast(
            l_param, ctypes.POINTER(_KBDLLHOOKSTRUCT),
        ).contents
        is_key_down = message in _KEY_DOWN_MESSAGES
        # What Skryb presses itself, to paste, is never the shortcut.
        if info.vkCode in _NOT_KEYS or info.dwExtraInfo == SKRYB_INPUT_TAG:
            self._observe(is_key_down, info)
            return False
        asked = _Asked(is_key_down, info)
        self._asked.append(asked)
        try:
            while asked in self._asked:
                self._go_on_with_the_first_key()
        finally:
            if asked in self._asked:  # something failed on the way
                self._asked.remove(asked)
        return asked.swallowed

    def _go_on_with_the_first_key(self) -> None:
        """Raw input still has it, or it is one this hook is being asked about.

        To look into raw input lets the next call of this hook in, and that one goes on from here in the same way.
        """
        first = self._asked[0]
        message = self._raw_keyboard.next_until(first.info.time) if self._raw_keyboard is not None else None
        if message is not None:
            self._raw_input_came(message)
            _user32.DispatchMessageW(message)
        elif first in self._asked:
            self._asked.remove(first)
            first.swallowed = self._handle_then_observe(first.is_key_down, first.info)

    def _raw_input_came(self, message: _wt.MSG) -> None:
        try:
            self._hear_from_raw_input(self._raw_keyboard.read(message))
        except Exception:
            self._log_first_failure()

    def _hear_from_raw_input(self, stroke: Stroke | None) -> None:
        if stroke is None or stroke[0] in _NOT_KEYS or not self._counts(*stroke, by_hook=False):
            return
        vk, is_key_down, time = stroke
        late_by = _ms_since(time)
        self._report_anomaly("raw_input_fallback", late_by_ms=late_by)
        self._hand_over(is_key_down, vk, late_by / 1000)
        no_longer_asked = late_by < _LATE_MS and not self._asked
        if no_longer_asked and self._watch.may_try_again():
            self._put_in_a_new_hook("after missed input")

    def _counts(self, vk: int, is_key_down: bool, time: int, *, by_hook: bool) -> bool:
        """The first of the two to tell of a key does, unless that one was down before and only repeats."""
        if not is_key_down:
            self._down_before.discard(vk)
        key = _LEFT_ONE.get(vk, vk)
        told_before = (time, key, not by_hook) in self._told_once
        if told_before:
            self._told_once.remove((time, key, not by_hook))
        # What went down by this name has to come up by it, or it would stay down.
        counts = not told_before or (not is_key_down and vk in self._down)
        if counts:
            self._told_once.append((time, key, by_hook))
        only_repeats = is_key_down and vk in self._down_before and vk not in self._down
        return counts and not only_repeats

    def _noted_by_windows(self) -> dict[int, int] | None:
        # No window has the focus while the lock screen or a Windows prompt is up. Over an
        # administrator window every key reads as up, just as this hook hears none of them.
        if not _user32.GetForegroundWindow():
            return None
        return {vk: state for vk in _KEYBOARD if (state := _user32.GetAsyncKeyState(vk))}

    def _handle_then_observe(
        self, is_key_down: bool, info: _KBDLLHOOKSTRUCT,
    ) -> bool:
        windows_has_it_down = bool(_user32.GetAsyncKeyState(info.vkCode) & _DOWN_NOW)
        late_by = _ms_since(info.time)
        if late_by >= _PROFILE_LATE_HOOK_MS:
            self._report_anomaly("late_hook", late_by_ms=late_by)
        if is_key_down and late_by < _LATE_MS:  # once the answer is late, it is this very press that Windows has down
            (self._down_before.add if windows_has_it_down else self._down_before.discard)(info.vkCode)
        counts = self._counts(info.vkCode, is_key_down, info.time, by_hook=True)
        suppress = counts and self._hand_over(is_key_down, info.vkCode, late_by / 1000)
        # The program in front has the press if the answer came too late. Without the release the key would stay down.
        if windows_has_it_down and not is_key_down:
            suppress = False
        # A swallowed key never reached the focused app, so watchers of
        # what the user typed there must not see it either.
        if not suppress:
            self._observe(is_key_down, info)
        return suppress

    def _observe(self, is_key_down: bool, info: _KBDLLHOOKSTRUCT) -> None:
        # An observer fault must not reach the hook proc: an exception there
        # escapes into a Windows callback, and the hotkeys it breaks are the
        # only way to start recording.
        try:
            self._notify_observer(is_key_down, info)
        except Exception:
            _logger.exception("Keyboard hook observer raised; ignored.")

    def _notify_observer(
        self, is_key_down: bool, info: _KBDLLHOOKSTRUCT,
    ) -> None:
        self._observer(is_key_down, info.vkCode, info.flags, info.dwExtraInfo)
