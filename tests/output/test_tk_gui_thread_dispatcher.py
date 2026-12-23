"""Tests for :class:`TkGuiThreadDispatcher`.

Verifies that actions enqueued from any thread run on the Tk main thread
(where Win32 clipboard / SendInput calls are safe), in order, and that a
failing action is logged and swallowed without stopping the drain.
"""

import logging
import threading
import time
from types import SimpleNamespace

import pytest

from skryb.output.gui_thread_dispatcher import GuiThreadDispatcher
from skryb.output.tk_gui_thread_dispatcher import TkGuiThreadDispatcher


_DISPATCHER_LOGGER = "skryb.output.tk_gui_thread_dispatcher"


@pytest.fixture
def root(tk_root):
    # Reuse the session-scoped root from conftest. Repeatedly creating and
    # destroying Tk() in a process that also runs the Qt suite corrupts
    # tkinter's tcl/tk library path; one long-lived root sidesteps it.
    return tk_root


@pytest.fixture
def dispatcher(root):
    dispatcher = TkGuiThreadDispatcher(root)
    yield dispatcher
    dispatcher.cancel()


def _pump_until(root, predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        root.update()
        time.sleep(0.005)
    root.update()


class TestTkGuiThreadDispatcherInterface:
    def test_should_implement_gui_thread_dispatcher(self, dispatcher) -> None:
        assert isinstance(dispatcher, GuiThreadDispatcher)


class TestTkGuiThreadDispatcherDrain:
    def test_should_invoke_action_dispatched_from_main_thread(
        self, root, dispatcher,
    ) -> None:
        ran = threading.Event()

        dispatcher.dispatch(ran.set)
        _pump_until(root, ran.is_set)

        assert ran.is_set() is True

    def test_should_invoke_action_on_main_thread_when_dispatched_from_worker(
        self, root, dispatcher,
    ) -> None:
        main_thread = threading.current_thread()
        observed: list[threading.Thread] = []
        invoked = threading.Event()

        def action() -> None:
            observed.append(threading.current_thread())
            invoked.set()

        threading.Thread(
            target=lambda: dispatcher.dispatch(action), daemon=True,
        ).start()
        _pump_until(root, invoked.is_set)

        assert observed == [main_thread]

    def test_should_run_actions_in_dispatch_order(self, root, dispatcher) -> None:
        results: list[int] = []
        done = threading.Event()

        def worker() -> None:
            for value in range(5):
                dispatcher.dispatch(lambda v=value: results.append(v))
            dispatcher.dispatch(done.set)

        threading.Thread(target=worker, daemon=True).start()
        _pump_until(root, done.is_set)

        assert results == [0, 1, 2, 3, 4]


class TestTkGuiThreadDispatcherLater:
    def test_an_action_for_later_runs_when_its_time_has_come_and_holds_nothing_up(self, root, dispatcher) -> None:
        ran: list[str] = []

        dispatcher.dispatch_after(0.3, lambda: ran.append("later"))
        dispatcher.dispatch(lambda: ran.append("at once"))
        _pump_until(root, lambda: ran == ["at once"], timeout=0.05)
        assert ran == ["at once"]
        _pump_until(root, lambda: len(ran) == 2)

        assert ran == ["at once", "later"]

    def test_an_action_that_comes_due_while_another_one_waits_runs_after_it(self, root, dispatcher) -> None:
        # A restore due in the middle of the next paste would take that paste's text away.
        ran: list[str] = []

        def waits() -> None:
            dispatcher.dispatch_after(0.01, lambda: ran.append("came due"))
            dispatcher.sleep(0.1)
            ran.append("waited")

        dispatcher.dispatch(waits)
        _pump_until(root, lambda: len(ran) == 2)

        assert ran == ["waited", "came due"]


class TestTkGuiThreadDispatcherSleep:
    def test_sleep_returns_on_time_while_a_frame_loop_keeps_a_timer_always_due(
        self, root, dispatcher,
    ) -> None:
        # Like the pill: each frame reschedules itself and is due again at
        # once. The loop gives up after 1.5 s so a regression fails, not hangs.
        give_up_at = time.monotonic() + 1.5

        def frame() -> None:
            time.sleep(0.002)
            if time.monotonic() < give_up_at:
                root.after(0, frame)

        root.after(0, frame)
        started = time.monotonic()
        dispatcher.sleep(0.05)
        took = time.monotonic() - started
        while time.monotonic() < give_up_at + 0.1:
            root.update()

        assert took < 0.5

    def test_many_short_waits_take_about_as_long_as_they_ask_for(self) -> None:
        # Waiting for a busy clipboard is a hundred waits of 5 ms. Rounded up to
        # the 16 ms steps of a coarse clock, half a second became one and a half.
        dispatcher = TkGuiThreadDispatcher(SimpleNamespace(
            wake=lambda: None, pump_once=lambda _wait: False, set_wake_callback=lambda _callback: None,
        ))

        started = time.perf_counter()
        for _ in range(40):
            dispatcher.sleep(0.005)
        took = time.perf_counter() - started

        assert 0.2 <= took < 0.4

    def test_a_frame_loop_keeps_drawing_every_few_milliseconds_while_a_paste_waits(
        self, root, dispatcher,
    ) -> None:
        # The pill reschedules itself 1 ms out after each frame. A 100 ms
        # clipboard settle that dozed 10 ms between events let it draw only
        # every 10 ms or so, which showed as a stutter on every dictation.
        drawn: list[float] = []
        stopped = False

        def frame() -> None:
            drawn.append(time.monotonic())
            if not stopped:
                root.after(1, frame)

        root.after(1, frame)
        dispatcher.sleep(0.1)
        # The root is shared: a loop left running would starve later tests.
        stopped = True
        root.update()
        gaps = [after - before for before, after in zip(drawn, drawn[1:])]

        assert len(drawn) > 25
        assert sorted(gaps)[len(gaps) // 2] < 0.006

    def test_waiting_off_the_gui_thread_never_touches_tk(self, dispatcher) -> None:
        failures: list[BaseException] = []

        def wait() -> None:
            try:
                dispatcher.sleep(0.02)
            except BaseException as exc:  # noqa: BLE001
                failures.append(exc)

        worker = threading.Thread(target=wait)
        worker.start()
        worker.join(timeout=2)

        assert failures == []
        assert not worker.is_alive()


class TestTkGuiThreadDispatcherExceptionSafety:
    @pytest.fixture()
    def log_capture(self, caplog: pytest.LogCaptureFixture):
        logger = logging.getLogger(_DISPATCHER_LOGGER)
        logger.addHandler(caplog.handler)
        caplog.handler.setLevel(logging.DEBUG)
        yield caplog
        logger.removeHandler(caplog.handler)

    def test_should_log_and_swallow_action_exception(
        self, root, dispatcher, log_capture,
    ) -> None:
        def boom() -> None:
            raise RuntimeError("simulated paste failure")

        dispatcher.dispatch(boom)
        _pump_until(root, lambda: "simulated paste failure" in log_capture.text)

        assert "simulated paste failure" in log_capture.text

    def test_should_still_invoke_subsequent_actions_after_exception(
        self, root, dispatcher,
    ) -> None:
        ran_after = threading.Event()

        dispatcher.dispatch(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        dispatcher.dispatch(ran_after.set)
        _pump_until(root, ran_after.is_set)

        assert ran_after.is_set() is True
