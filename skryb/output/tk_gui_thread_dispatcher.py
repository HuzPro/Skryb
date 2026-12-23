from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from skryb.output.gui_thread_dispatcher import GuiThreadDispatcher

if TYPE_CHECKING:
    import tkinter


_logger = logging.getLogger(__name__)
_DRAIN_INTERVAL_MS = 15
# Short enough that the pill's frame loop keeps every refresh while a paste
# waits on this thread; the overlay holds the 1 ms timer resolution then.
_PUMP_INTERVAL_SECONDS = 0.001


class TkGuiThreadDispatcher(GuiThreadDispatcher):
    """Tk-backed dispatcher: a thread-safe queue drained on the GUI thread.

    ``dispatch`` enqueues from any thread; a periodic ``after`` poller on
    the Tk root drains the queue and runs each action on the main (GUI)
    thread, where Win32 clipboard / SendInput calls are safe. ``after``
    callbacks are not assumed thread-safe, so producers only touch the
    queue - never the widget tree.
    """

    def __init__(self, root: Any) -> None:
        self._root = root
        self._queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._wake = getattr(root, "wake", None)
        self._pump_once = getattr(root, "pump_once", None)
        self._set_wake_callback = getattr(root, "set_wake_callback", None)
        self._draining = False
        self._after_id: str | None = None
        if self._set_wake_callback is not None:
            self._set_wake_callback(self._drain_queue)
        else:
            self._after_id = self._root.after(_DRAIN_INTERVAL_MS, self._drain)

    def dispatch(self, action: Callable[[], None]) -> None:
        self._queue.put(action)
        if self._wake is not None:
            self._wake()

    def dispatch_after(self, seconds: float, action: Callable[[], None]) -> None:
        self._root.after(round(seconds * 1000), self.dispatch, action)

    def sleep(self, seconds: float) -> None:
        """Wait while the GUI loop keeps handling events. GUI thread only.

        Our own settings window reads an injected Ctrl+V from this thread, so
        blocking it would leave the paste queued until after the clipboard is
        restored. No drain is scheduled while an action runs, so pumping here
        cannot start another queued action.

        One event at a time, never ``update()``: the pill's frame loop keeps
        a timer due at all times, so ``update()`` can run it forever, and the
        pill only stops once the drain delivers the state it is waiting for.
        """
        if threading.current_thread() is not threading.main_thread():
            time.sleep(seconds)
            return
        # Not ``monotonic``: on Windows it moves in 16 ms steps before Python 3.13,
        # which made every 5 ms poll of a paste three times as long.
        deadline = time.perf_counter() + seconds
        if self._pump_once is not None:
            self._sleep_win32(deadline)
            return
        self._sleep_tk(deadline)

    def _sleep_win32(self, deadline: float) -> None:
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                return
            handled = self._pump_once(0)
            if not handled:
                time.sleep(min(_PUMP_INTERVAL_SECONDS, remaining))

    def _sleep_tk(self, deadline: float) -> None:
        import _tkinter
        import tkinter

        while time.perf_counter() < deadline:
            try:
                handled = self._root.tk.dooneevent(_tkinter.DONT_WAIT)
            except tkinter.TclError:
                time.sleep(max(0.0, deadline - time.perf_counter()))
                return
            if not handled:
                time.sleep(_PUMP_INTERVAL_SECONDS)

    def cancel(self) -> None:
        """Stop the drain poller (idempotent). Used on shutdown/teardown."""
        if self._set_wake_callback is not None:
            self._set_wake_callback(None)
        if self._after_id is not None:
            self._root.after_cancel(self._after_id)
            self._after_id = None

    def _drain_queue(self) -> None:
        if self._draining:
            return
        self._draining = True
        try:
            self._run_pending_actions()
        finally:
            self._draining = False

    def _run_pending_actions(self) -> None:
        while True:
            try:
                action = self._queue.get_nowait()
            except queue.Empty:
                return
            self._invoke(action)

    def _drain(self) -> None:
        self._drain_queue()
        self._after_id = self._root.after(_DRAIN_INTERVAL_MS, self._drain)

    def _invoke(self, action: Callable[[], None]) -> None:
        try:
            action()
        except Exception:
            _logger.exception("GUI-thread action raised; swallowed.")
