"""When Skryb restarts for a graphics card that has stopped answering, and when it leaves that to somebody else."""

import os
import time
from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

from skryb.transcription.lost_card import LostCard

RESTARTING = "Your graphics card stopped answering, so Skryb is restarting."
WHEN_YOU_CAN = "Your graphics card stopped answering. Restart Skryb when you can."
SAVED = " Your recording is saved."


def _a_start_of_skryb(folder: Path, *busy: bool) -> tuple[LostCard, MagicMock]:
    """*busy* says what is found each time somebody looks."""
    app = MagicMock()
    app.is_busy.side_effect = busy
    return LostCard(
        folder / "restarted", is_busy=app.is_busy, restart=app.restart, use_the_processor=app.use_the_processor, tell=app.tell,
        on_gui_thread=lambda action: action(), sleep=app.sleep,
    ), app


@pytest.mark.parametrize(("saved", "said"), [(True, RESTARTING + SAVED), (False, RESTARTING)])
def test_it_says_so_leaves_time_to_read_that_and_restarts(tmp_path: Path, saved: bool, said: str) -> None:
    card, app = _a_start_of_skryb(tmp_path, False, False)

    card.restart_soon(saved)

    assert app.mock_calls == [call.is_busy(), call.tell(said), call.sleep(4.0), call.is_busy(), call.restart()]


@pytest.mark.parametrize(("saved", "said"), [(True, WHEN_YOU_CAN + SAVED), (False, WHEN_YOU_CAN)])
def test_while_something_goes_on_the_restart_is_left_to_the_user(tmp_path: Path, saved: bool, said: str) -> None:
    card, app = _a_start_of_skryb(tmp_path, True)

    card.restart_soon(saved)

    assert app.mock_calls == [call.is_busy(), call.tell(said)]


def test_what_begins_while_the_notice_is_read_is_not_cut_off_and_no_restart_is_noted(tmp_path: Path) -> None:
    card, app = _a_start_of_skryb(tmp_path, False, True)

    card.restart_soon(True)

    app.restart.assert_not_called()
    assert card.a_restart_helps()


def test_a_card_that_goes_again_within_ten_minutes_of_a_restart_leaves_its_work_to_the_processor(tmp_path: Path) -> None:
    before, app = _a_start_of_skryb(tmp_path, False, False)
    assert before.a_restart_helps()
    app.use_the_processor.assert_not_called()
    before.restart_soon(True)

    after, app = _a_start_of_skryb(tmp_path)

    assert not after.a_restart_helps()
    app.use_the_processor.assert_called_once_with()


@pytest.mark.parametrize(("seconds_ago", "helps"), [(5, False), (595, False), (605, True), (86_400, True)])
def test_a_restart_counts_for_ten_minutes(tmp_path: Path, seconds_ago: float, helps: bool) -> None:
    card, _app = _a_start_of_skryb(tmp_path)
    (tmp_path / "restarted").touch()
    then = time.time() - seconds_ago
    os.utime(tmp_path / "restarted", (then, then))

    assert card.a_restart_helps() is helps
