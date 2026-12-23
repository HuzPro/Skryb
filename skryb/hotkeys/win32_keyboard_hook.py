import ctypes
import ctypes.wintypes as _wt
import itertools
import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable

from skryb.core.exceptions import HotkeyError
from skryb.hotkeys.hook_watch import HookWatch
from skryb.output.win32_key_sender import SKRYB_INPUT_TAG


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

_READY_TIMEOUT_SECONDS = 2.0
_JOIN_TIMEOUT_SECONDS = 2.0
_LOOK_EVERY_MS = 1000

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
_user32.RegisterWindowMessageW.argtypes = [_wt.LPCWSTR]
_user32.RegisterWindowMessageW.restype = _wt.UINT
_user32.PostMessageW.argtypes = [_wt.HWND, _wt.UINT, _wt.WPARAM, _wt.LPARAM]
_user32.PostMessageW.restype = _wt.BOOL
_kernel32.GetModuleHandleW.argtypes = [_wt.LPCWSTR]
_kernel32.GetModuleHandleW.restype = _wt.HMODULE
_kernel32.GetCurrentThreadId.restype = _wt.DWORD


# Decides what to do with each key or mouse-button event. Receives
# ``(is_key_down, vk)`` and returns True to SUPPRESS it (stop it reaching
# other applications).
KeyEventHandler = Callable[[bool, int], bool]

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


def _administrator_in_front() -> bool:
    """Whether Windows keeps messages, and so keys too, between Skryb and the window in front.

    The message is registered under Skryb's own name, so no program acts on it.
    """
    window = _user32.GetForegroundWindow()
    question = _user32.RegisterWindowMessageW("SkrybAsksIfKeysArrive")
    return bool(window) and not _user32.PostMessageW(window, question, 0, 0)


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

    def __init__(self, handler: KeyEventHandler) -> None:
        self._handler = handler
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

    def start(self) -> None:
        if self._thread is not None:
            return
        self._ready.clear()
        self._start_error = None
        self._thread = threading.Thread(target=self._run, daemon=True)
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

    def let_go_of_keys(self) -> None:
        """Tell the handler that every key came up, because nobody will hear it."""
        for vk in tuple(self._down):
            self._hand_over(False, vk)

    def _run(self) -> None:
        self._thread_id = _kernel32.GetCurrentThreadId()
        if not self._install_hook_and_signal_ready():
            return
        try:
            self._pump()
        finally:
            self._uninstall_hook()

    def _install_hook_and_signal_ready(self) -> bool:
        # Publish readiness in a finally so a failed install still releases
        # ``start``; the stored error is then re-raised there.
        try:
            self._install_hook()
            return True
        except Exception as exc:  # surfaced to start() via _start_error
            self._start_error = exc
            return False
        finally:
            self._ready.set()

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
            _user32.TranslateMessage(ctypes.byref(message))
            _user32.DispatchMessageW(ctypes.byref(message))

    def _look(self) -> None:
        reason = self._watch.look(holding=bool(self._down))
        if not reason:
            return
        try:
            self._replace_hook(reason)
        except Exception:
            _logger.exception("Putting the %s hook back failed; the old one stays.", self._device)

    def _replace_hook(self, reason: str) -> None:
        # The new one goes in first, so no key falls between the two.
        old = self._hook
        self._install_hook()
        dropped = not _user32.UnhookWindowsHookEx(old)
        _logger.info(
            "Put the %s hook back %s (%d so far). Dropped by Windows: %s. Administrator window in front: %s.",
            self._device, reason, next(_times_put_back),
            "yes" if dropped else "no", "yes" if _administrator_in_front() else "no",
        )
        self._let_go_of_keys_that_came_up_unheard()

    def _let_go_of_keys_that_came_up_unheard(self) -> None:
        for vk in tuple(self._down):
            if not _user32.GetAsyncKeyState(vk) & _DOWN_NOW:
                self._hand_over(False, vk)

    def _hand_over(self, is_key_down: bool, vk: int) -> bool:
        if is_key_down:
            self._down.add(vk)
        else:
            self._down.discard(vk)
        return self._handler(is_key_down, vk)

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

    @abstractmethod
    def _dispatch(self, message: int, l_param: int) -> bool:
        """Hand one hook message to the handler; True to swallow it."""

    @abstractmethod
    def _noted_by_windows(self) -> dict[int, int] | None:
        """What this hook should have heard since the last look; see :class:`HookWatch`."""


class Win32KeyboardHook(Win32LowLevelHook):
    """Every key down and up, for a handler that may swallow it and an
    observer that watches whatever the handler let through."""

    _hook_type = _WH_KEYBOARD_LL
    _device = "keyboard"

    def __init__(
        self,
        handler: KeyEventHandler,
        observer: KeyObserver = ignore_key_event,
    ) -> None:
        super().__init__(handler)
        self._observer = observer

    def _dispatch(self, message: int, l_param: int) -> bool:
        if message not in _KEY_MESSAGES:
            return False
        info = ctypes.cast(
            l_param, ctypes.POINTER(_KBDLLHOOKSTRUCT),
        ).contents
        return self._handle_then_observe(message in _KEY_DOWN_MESSAGES, info)

    def _noted_by_windows(self) -> dict[int, int] | None:
        # No window has the focus while the lock screen or a Windows prompt is up. Over an
        # administrator window every key reads as up, just as this hook hears none of them.
        if not _user32.GetForegroundWindow():
            return None
        return {vk: state for vk in _KEYBOARD if (state := _user32.GetAsyncKeyState(vk))}

    def _handle_then_observe(
        self, is_key_down: bool, info: _KBDLLHOOKSTRUCT,
    ) -> bool:
        # What Skryb presses itself, to paste, is never the shortcut.
        may_be_shortcut = info.vkCode not in _NOT_KEYS and info.dwExtraInfo != SKRYB_INPUT_TAG
        suppress = may_be_shortcut and self._hand_over(is_key_down, info.vkCode)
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
