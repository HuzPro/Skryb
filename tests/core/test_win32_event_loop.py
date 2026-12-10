import sys
import threading
import time
from collections import deque
from types import SimpleNamespace

import pytest

from skryb.core.win32_event_loop import Win32EventLoop, _WM_APP_WAKE, _WM_QUIT
from skryb.output.tk_gui_thread_dispatcher import TkGuiThreadDispatcher


class _FakeLoopApi:
    """In-memory message queue so Win32EventLoop logic is tested on every OS."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: deque[SimpleNamespace] = deque()
        self._event = threading.Event()
        self.dispatched: list[int] = []
        self._main_tid = threading.get_ident()

    def current_thread_id(self) -> int:
        return threading.get_ident()

    def ensure_message_queue(self) -> None:
        return None

    def peek_message(self) -> SimpleNamespace | None:
        with self._lock:
            if not self._queue:
                return None
            return self._queue.popleft()

    def dispatch_message(self, msg: SimpleNamespace) -> None:
        self.dispatched.append(msg.message)

    def wait_for_message(self, timeout_ms: int) -> None:
        self._event.wait(timeout_ms / 1000.0)
        self._event.clear()

    def post_thread_message(self, _thread_id: int, message: int) -> None:
        with self._lock:
            self._queue.append(SimpleNamespace(message=message))
        self._event.set()


def test_timers_fire_in_order_and_cancelled_timers_never_run() -> None:
    loop = Win32EventLoop(api=_FakeLoopApi())
    seen: list[str] = []

    cancelled = loop.after(5, lambda: seen.append("cancelled"))
    loop.after(20, lambda: seen.append("second"))
    loop.after(5, lambda: seen.append("first"))
    loop.after(35, loop.quit)
    loop.after_cancel(cancelled)

    loop.mainloop()

    assert seen == ["first", "second"]


def test_cross_thread_wake_runs_wake_callback_immediately() -> None:
    api = _FakeLoopApi()
    loop = Win32EventLoop(api=api)
    ran = threading.Event()
    dispatcher = TkGuiThreadDispatcher(loop)

    def worker() -> None:
        time.sleep(0.01)
        dispatcher.dispatch(ran.set)
        dispatcher.dispatch(loop.quit)

    started = time.monotonic()
    threading.Thread(target=worker, daemon=True).start()
    loop.mainloop()
    elapsed = time.monotonic() - started
    dispatcher.cancel()

    assert ran.is_set()
    assert elapsed < 0.5


def test_pump_once_runs_timers_without_reentering_queued_dispatcher_actions() -> None:
    api = _FakeLoopApi()
    loop = Win32EventLoop(api=api)
    dispatcher = TkGuiThreadDispatcher(loop)
    order: list[str] = []

    def outer() -> None:
        order.append("outer-start")
        loop.after(5, lambda: order.append("frame-tick"))
        dispatcher.dispatch(lambda: order.append("inner-queued"))
        dispatcher.sleep(0.03)
        order.append("outer-end")
        dispatcher.dispatch(loop.quit)

    dispatcher.dispatch(outer)
    loop.mainloop()
    dispatcher.cancel()

    assert order == ["outer-start", "frame-tick", "outer-end", "inner-queued"]


def test_timer_callback_exception_does_not_abort_the_loop() -> None:
    loop = Win32EventLoop(api=_FakeLoopApi())
    after_ran = False

    def boom() -> None:
        raise RuntimeError("simulated callback error")

    def mark() -> None:
        nonlocal after_ran
        after_ran = True
        loop.quit()

    loop.after(1, boom)
    loop.after(5, mark)
    loop.mainloop()

    assert after_ran is True


@pytest.mark.skipif(sys.platform != "win32", reason="exercises live Win32 message queue")
def test_real_win32_event_loop_wakes_and_exits_cleanly() -> None:
    loop = Win32EventLoop()
    dispatcher = TkGuiThreadDispatcher(loop)
    seen: list[int] = []

    def worker() -> None:
        for i in range(5):
            dispatcher.dispatch(lambda v=i: seen.append(v))
        dispatcher.dispatch(loop.quit)

    threading.Thread(target=worker, daemon=True).start()
    loop.mainloop()
    dispatcher.cancel()

    assert seen == [0, 1, 2, 3, 4]
    assert _WM_APP_WAKE > 0 and _WM_QUIT > 0
