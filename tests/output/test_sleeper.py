import threading
from unittest.mock import patch

import pytest

from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.sleeper import Sleeper, TimeSleeper, run_on_its_own_thread


class TestTimeSleeperIsASleeper:
    def test_should_implement_sleeper_interface(self):
        sleeper = TimeSleeper()

        assert isinstance(sleeper, Sleeper)


class TestTimeSleeperDelegatesToTimeModule:
    @patch("skryb.output.sleeper.time")
    def test_should_call_time_sleep_with_given_duration(self, mock_time):
        sleeper = TimeSleeper()

        sleeper.sleep(0.25)

        mock_time.sleep.assert_called_once_with(0.25)


class TestWaitingForAnotherProgram:
    def test_the_windows_of_the_waiting_thread_stay_alive_meanwhile(self) -> None:
        a_window_was_drawn = threading.Event()

        class _Windows(Sleeper):
            def sleep(self, seconds: float) -> None:
                a_window_was_drawn.set()

        drawn_before_the_program_answered: list[bool] = []

        run_on_its_own_thread(lambda: drawn_before_the_program_answered.append(a_window_was_drawn.wait(5)), _Windows())

        assert drawn_before_the_program_answered == [True]

    def test_what_goes_wrong_there_is_raised_here(self) -> None:
        def windows_refuses() -> None:
            raise ClipboardWriteError("SetClipboardData returned NULL.")

        with pytest.raises(ClipboardWriteError, match="returned NULL"):
            run_on_its_own_thread(windows_refuses, TimeSleeper())

    def test_a_program_that_never_answers_is_given_up_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("skryb.output.sleeper._LONGEST_WAIT_SECONDS", 0.05)
        program_closed = threading.Event()

        with pytest.raises(TimeoutError):
            run_on_its_own_thread(lambda: program_closed.wait(5), TimeSleeper())
        program_closed.set()
