import heapq
import itertools
import logging
import threading
from collections.abc import Callable
from unittest.mock import MagicMock

import pytest

from skryb.core.exceptions import OutputError
from skryb.output.clipboard_preserver import ClipboardPreserver
from skryb.output.clipboard_preserving_decorator import (
    PASTE_CONSUME_DELAY_SECONDS,
    ClipboardPreservingDecorator,
)
from skryb.output.gui_thread_dispatcher import GuiThreadDispatcher
from skryb.output.handler import TextOutputHandler


_MODULE = "skryb.output.clipboard_preserving_decorator"
_START = 100.0


@pytest.fixture()
def log_capture(caplog):
    """Attach caplog handler to the module logger (propagate=False in this project)."""
    logger = logging.getLogger(_MODULE)
    logger.addHandler(caplog.handler)
    caplog.handler.setLevel(logging.DEBUG)
    yield caplog
    logger.removeHandler(caplog.handler)


class _Gui(GuiThreadDispatcher):
    """The GUI thread on a clock of its own. What comes due during an action runs after it, as in the app."""

    def __init__(self) -> None:
        self.now = _START
        self.slept = 0.0
        self._order = itertools.count()
        self._later: list[tuple[float, int, Callable[[], None]]] = []

    def dispatch(self, action: Callable[[], None]) -> None:
        action()

    def dispatch_after(self, seconds: float, action: Callable[[], None]) -> None:
        heapq.heappush(self._later, (self.now + seconds, next(self._order), action))

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        self.slept += seconds

    def time_passes(self, seconds: float) -> None:
        until = self.now + seconds
        while self._later and self._later[0][0] <= until:
            due, _, action = heapq.heappop(self._later)
            self.now = max(self.now, due)
            action()
        self.now = max(self.now, until)


class _Rig:
    """A paste that takes no time, and a note of what happened when, in seconds from the start."""

    def __init__(self) -> None:
        self.gui = _Gui()
        self.happened: list[tuple[float, str]] = []
        self.inner = MagicMock(spec=TextOutputHandler)
        self.inner.output.side_effect = lambda text: self._note(f"paste {text}")
        self.preserver = MagicMock(spec=ClipboardPreserver)
        self.preserver.save.side_effect = lambda: self._note("save")
        self.preserver.mark_as_ours.side_effect = lambda: self._note("ours")
        self.preserver.restore.side_effect = lambda: self._note("restore")
        self.decorator = ClipboardPreservingDecorator(
            inner=self.inner, preserver=self.preserver, gui=self.gui, clock=lambda: self.gui.now,
            run_elsewhere=lambda action, _sleeper: action(),
        )

    def _note(self, what: str) -> None:
        self.happened.append((round(self.gui.now - _START, 3), what))


class TestThePersonsOwnClipboard:
    def test_it_comes_back_half_a_second_after_the_paste_and_not_before(self) -> None:
        rig = _Rig()

        rig.decorator.output("hello world")
        rig.gui.time_passes(0.49)
        assert rig.happened == [(0.0, "save"), (0.0, "paste hello world"), (0.0, "ours")]
        rig.gui.time_passes(5.0)

        assert rig.happened[3:] == [(0.5, "restore")]

    def test_waiting_for_a_slow_app_holds_nothing_else_up(self) -> None:
        rig = _Rig()

        rig.decorator.output("hello world")

        assert rig.gui.slept == 0.0

    def test_a_dictation_straight_after_another_waits_until_the_first_was_read_and_saves_the_persons_own_copy(
        self,
    ) -> None:
        rig = _Rig()

        rig.decorator.output("first")
        rig.gui.time_passes(0.2)
        rig.decorator.output("second")
        rig.gui.time_passes(5.0)

        assert rig.happened == [
            (0.0, "save"), (0.0, "paste first"), (0.0, "ours"), (0.5, "restore"),
            (0.5, "save"), (0.5, "paste second"), (0.5, "ours"), (1.0, "restore"),
        ]

    def test_live_text_pasted_every_six_tenths_of_a_second_never_waits(self) -> None:
        rig = _Rig()

        for index in range(200):
            rig.decorator.output(f"fragment {index}")
            rig.gui.time_passes(0.6)

        assert rig.gui.slept == 0.0
        assert rig.preserver.restore.call_count == 200

    def test_a_paste_that_failed_keeps_the_text_on_the_clipboard_and_is_reported_at_once(self) -> None:
        rig = _Rig()
        rig.inner.output.side_effect = OutputError("SendInput injected 0 of 4 paste key events.")

        with pytest.raises(OutputError):
            rig.decorator.output("text")
        rig.gui.time_passes(5.0)

        rig.preserver.restore.assert_not_called()
        assert rig.gui.slept == 0.0

    def test_a_paste_that_failed_behind_a_good_one_keeps_its_text_when_the_first_ones_time_is_up(self) -> None:
        rig = _Rig()
        rig.decorator.output("first")
        rig.inner.output.side_effect = OutputError("SendInput injected 0 of 4 paste key events.")

        with pytest.raises(OutputError):
            rig.decorator.output("second")
        rig.gui.time_passes(5.0)

        rig.preserver.restore.assert_called_once_with()

    def test_a_clipboard_that_cannot_be_saved_does_not_hold_the_dictation_back(self, log_capture) -> None:
        rig = _Rig()
        rig.preserver.save.side_effect = OSError("clipboard locked")

        rig.decorator.output("text")

        rig.inner.output.assert_called_once_with("text")
        assert "save failed" in log_capture.text.lower()

    def test_an_app_that_is_slow_to_hand_over_what_it_copied_freezes_none_of_skrybs_windows(self) -> None:
        a_window_was_drawn = threading.Event()
        order: list[str] = []

        class _GuiThread(_Gui):
            def sleep(self, seconds: float) -> None:
                a_window_was_drawn.set()

        inner, preserver = MagicMock(spec=TextOutputHandler), MagicMock(spec=ClipboardPreserver)
        preserver.save.side_effect = lambda: order.append(f"saved, windows alive: {a_window_was_drawn.wait(5)}")
        inner.output.side_effect = lambda text: order.append(f"pasted {text}")

        ClipboardPreservingDecorator(inner=inner, preserver=preserver, gui=_GuiThread()).output("the figures")

        assert order == ["saved, windows alive: True", "pasted the figures"]

    def test_a_clipboard_that_cannot_be_restored_is_logged_and_the_next_paste_still_works(self, log_capture) -> None:
        rig = _Rig()
        rig.preserver.restore.side_effect = OSError("clipboard locked")

        rig.decorator.output("first")
        rig.gui.time_passes(PASTE_CONSUME_DELAY_SECONDS)
        rig.decorator.output("second")

        assert "restore failed" in log_capture.text.lower()
        assert rig.inner.output.call_count == 2


class TestClipboardPreservingDecoratorIsATextOutputHandler:
    def test_should_implement_text_output_handler_interface(self) -> None:
        assert isinstance(_Rig().decorator, TextOutputHandler)
