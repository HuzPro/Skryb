"""Pure Win32 message loop and timer scheduler, replacing ``tkinter.Tk()`` at startup.

Skryb draws its tray icon, recording pill and notices through native Win32 APIs
(``Shell_NotifyIconW`` and ``UpdateLayeredWindow``), never Tk widgets. Replacing
``tkinter.Tk()`` with a small Win32 loop avoids loading Tcl/Tk DLLs and scripts
on startup while keeping the exact ``after`` / ``after_cancel`` / ``mainloop`` /
``quit`` interface every collaborator expects.
"""

from __future__ import annotations

import ctypes
import heapq
import logging
import sys
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import ctypes.wintypes as _wt

_logger = logging.getLogger(__name__)

_WM_QUIT = 0x0012
_WM_APP_WAKE = 0x8000 + 42
_PM_REMOVE = 0x0001
_QS_ALLINPUT = 0x04FF
_INFINITE = 0xFFFFFFFF
_MAX_WAIT_MS = 1000


class _Win32LoopApi:
    """Thin ctypes bindings for the Win32 message pump."""

    def __init__(self) -> None:
        import ctypes.wintypes as _wt

        self._wt = _wt
        self._user32 = ctypes.windll.user32
        self._kernel32 = ctypes.windll.kernel32
        self._user32.PeekMessageW.argtypes = [
            ctypes.POINTER(_wt.MSG), _wt.HWND, _wt.UINT, _wt.UINT, _wt.UINT,
        ]
        self._user32.PeekMessageW.restype = _wt.BOOL
        self._user32.TranslateMessage.argtypes = [ctypes.POINTER(_wt.MSG)]
        self._user32.TranslateMessage.restype = _wt.BOOL
        self._user32.DispatchMessageW.argtypes = [ctypes.POINTER(_wt.MSG)]
        self._user32.DispatchMessageW.restype = ctypes.c_ssize_t
        self._user32.PostThreadMessageW.argtypes = [
            _wt.DWORD, _wt.UINT, _wt.WPARAM, _wt.LPARAM,
        ]
        self._user32.PostThreadMessageW.restype = _wt.BOOL
        self._user32.MsgWaitForMultipleObjects.argtypes = [
            _wt.DWORD, ctypes.c_void_p, _wt.BOOL, _wt.DWORD, _wt.DWORD,
        ]
        self._user32.MsgWaitForMultipleObjects.restype = _wt.DWORD
        self._kernel32.GetCurrentThreadId.argtypes = []
        self._kernel32.GetCurrentThreadId.restype = _wt.DWORD

    def current_thread_id(self) -> int:
        return int(self._kernel32.GetCurrentThreadId())

    def ensure_message_queue(self) -> None:
        msg = self._wt.MSG()
        self._user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

    def peek_message(self) -> Any:
        msg = self._wt.MSG()
        if self._user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, _PM_REMOVE):
            return msg
        return None

    def dispatch_message(self, msg: Any) -> None:
        self._user32.TranslateMessage(ctypes.byref(msg))
        self._user32.DispatchMessageW(ctypes.byref(msg))

    def wait_for_message(self, timeout_ms: int) -> None:
        self._user32.MsgWaitForMultipleObjects(
            0, None, False, max(0, min(timeout_ms, _MAX_WAIT_MS)), _QS_ALLINPUT,
        )

    def post_thread_message(self, thread_id: int, message: int) -> None:
        if thread_id:
            self._user32.PostThreadMessageW(thread_id, message, 0, 0)


class Win32EventLoop:
    """Tk-compatible Win32 event loop and monotonic timer scheduler."""

    def __init__(self, api: _Win32LoopApi | None = None) -> None:
        self._api = api or _Win32LoopApi()
        self._thread_id = self._api.current_thread_id()
        self._api.ensure_message_queue()
        self._lock = threading.Lock()
        self._timers: list[tuple[float, int, Callable[..., object], tuple[object, ...]]] = []
        self._cancelled: set[int] = set()
        self._next_id = 1
        self._running = False
        self._quit_requested = False
        self._wake_callback: Callable[[], None] | None = None
        self._woken = False

    def set_wake_callback(self, callback: Callable[[], None] | None) -> None:
        """Run *callback* on the loop thread whenever :meth:`wake` is signalled."""
        self._wake_callback = callback

    def update(self) -> None:
        """Process currently pending messages and due timers without blocking."""
        self._drain_messages()
        self._run_wake_callback()
        self._fire_all_due_timers()

    def withdraw(self) -> None:
        """Compatibility no-op: this loop has no visible root window."""

    def destroy(self) -> None:
        self.quit()

    def quit(self) -> None:
        self._quit_requested = True
        if self._api.current_thread_id() != self._thread_id:
            self.wake()

    def wake(self) -> None:
        """Wake the message loop immediately from any thread."""
        self._woken = True
        self._api.post_thread_message(self._thread_id, _WM_APP_WAKE)

    def after(self, ms: int, func: Callable[..., object], *args: object) -> str:
        due = time.monotonic() + max(0, int(ms)) / 1000.0
        with self._lock:
            token = self._next_id
            self._next_id += 1
            heapq.heappush(self._timers, (due, token, func, args))
        if self._api.current_thread_id() != self._thread_id:
            self.wake()
        return f"after#{token}"

    def after_cancel(self, after_id: str) -> None:
        if not isinstance(after_id, str) or not after_id.startswith("after#"):
            return
        try:
            token = int(after_id[6:])
        except ValueError:
            return
        with self._lock:
            self._cancelled.add(token)

    def pump_once(self, wait_ms: int = 0) -> bool:
        """Process one pending Win32 message or one due timer. Returns True if work ran."""
        msg = self._api.peek_message()
        if msg is not None:
            if msg.message == _WM_QUIT:
                self._quit_requested = True
                return True
            if msg.message != _WM_APP_WAKE:
                self._api.dispatch_message(msg)
            return True
        if self._fire_one_due_timer():
            return True
        if wait_ms > 0 and not self._quit_requested:
            next_ms = self._next_timer_wait_ms()
            timeout = min(wait_ms, next_ms) if next_ms is not None else wait_ms
            if timeout > 0:
                self._api.wait_for_message(timeout)
        return False

    def mainloop(self) -> None:
        self._running = True
        try:
            self._run_loop()
        finally:
            self._running = False

    def _run_loop(self) -> None:
        while not self._quit_requested:
            if self._drain_messages():
                break
            self._run_wake_callback()
            self._fire_all_due_timers()
            if self._quit_requested:
                break
            timeout = self._next_timer_wait_ms()
            if timeout is None or timeout > 0:
                self._api.wait_for_message(timeout if timeout is not None else _MAX_WAIT_MS)

    def _run_wake_callback(self) -> None:
        if not self._woken:
            return
        self._woken = False
        callback = self._wake_callback
        if callback is not None:
            self._invoke(callback, ())

    def _drain_messages(self) -> bool:
        while True:
            msg = self._api.peek_message()
            if msg is None:
                return False
            if msg.message == _WM_QUIT:
                self._quit_requested = True
                return True
            if msg.message == _WM_APP_WAKE:
                self._woken = True
            else:
                self._api.dispatch_message(msg)

    def _fire_one_due_timer(self) -> bool:
        now = time.monotonic()
        entry = self._pop_due(now)
        if entry is None:
            return False
        func, args = entry
        self._invoke(func, args)
        return True

    def _fire_all_due_timers(self) -> None:
        now = time.monotonic()
        while not self._quit_requested:
            entry = self._pop_due(now)
            if entry is None:
                return
            func, args = entry
            self._invoke(func, args)

    def _pop_due(self, now: float) -> tuple[Callable[..., object], tuple[object, ...]] | None:
        with self._lock:
            while self._timers and self._timers[0][0] <= now:
                _due, token, func, args = heapq.heappop(self._timers)
                if token in self._cancelled:
                    self._cancelled.discard(token)
                    continue
                return func, args
            return None

    def _next_timer_wait_ms(self) -> int | None:
        now = time.monotonic()
        with self._lock:
            while self._timers and self._timers[0][1] in self._cancelled:
                _due, token, _func, _args = heapq.heappop(self._timers)
                self._cancelled.discard(token)
            if not self._timers:
                return None
            remaining = (self._timers[0][0] - now) * 1000.0
        return max(0, int(remaining) + (1 if remaining > int(remaining) else 0))

    @staticmethod
    def _invoke(func: Callable[..., object], args: tuple[object, ...]) -> None:
        try:
            func(*args)
        except Exception:
            _logger.exception("Win32EventLoop timer callback failed.")


def create_gui_loop() -> object:
    """Create the lightweight Win32 event loop on Windows, falling back to Tk elsewhere."""
    if sys.platform == "win32":
        return Win32EventLoop()
    import tkinter

    root = tkinter.Tk()
    root.withdraw()
    return root
