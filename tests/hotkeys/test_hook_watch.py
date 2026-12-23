import pytest

from skryb.hotkeys.hook_watch import HookWatch
from tests.fakes.hotkeys import FakeClock

_M = 0x4D
_CTRL = 0xA2
# What GetAsyncKeyState answers: held down, pressed since the last call, or both.
_DOWN = -0x8000
_PRESSED = 0x0001


class Windows:
    """The keys Windows has noted down since the last look; None behind the lock screen."""

    def __init__(self) -> None:
        self.notes: dict[int, int] | None = {}

    def look(self) -> dict[int, int] | None:
        return self.notes


@pytest.fixture
def windows() -> Windows:
    return Windows()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def watch(windows, clock) -> HookWatch:
    return HookWatch(windows.look, clock)


def _looks(watch: HookWatch, clock: FakeClock, seconds: int, *, holding: bool = False) -> list[int]:
    """The seconds in which the hook was to be put in afresh."""
    asked = []
    for second in range(seconds):
        if watch.look(holding=holding):
            asked.append(second)
        clock.now += 1.0
    return asked


def test_a_key_that_windows_noted_and_the_hook_never_heard_asks_for_a_fresh_hook(watch, windows, clock):
    _looks(watch, clock, 1)
    windows.notes = {_M: _PRESSED}

    assert watch.look(holding=False) == "after missed input"


def test_an_afternoon_without_a_key_asks_for_nothing(watch, clock):
    assert _looks(watch, clock, 4 * 3600) == []


def test_typing_that_the_hook_hears_asks_for_nothing(watch, windows, clock):
    asked = 0
    for second in range(5000):
        watch.heard = second % 3 != 0
        windows.notes = {_M: _PRESSED} if watch.heard else {}
        asked += bool(watch.look(holding=False))

    assert asked == 0


def test_the_keys_the_hook_did_hear_are_still_noted_at_the_next_look_and_do_not_count(watch, windows):
    watch.heard = True
    windows.notes = {_M: _PRESSED, _CTRL: _DOWN | _PRESSED}

    assert watch.look(holding=True) == ""
    assert watch.look(holding=True) == ""


def test_the_same_shortcut_pressed_again_and_again_is_noticed(watch, windows, clock):
    windows.notes = {_CTRL: _PRESSED, _M: _PRESSED}

    assert _looks(watch, clock, 2) == [1]


def test_a_key_held_in_silence_is_not_a_missed_one(watch, windows, clock):
    windows.notes = {_CTRL: _DOWN}

    assert _looks(watch, clock, 60) == []


def test_a_key_that_went_down_counts_even_when_another_program_took_the_note(watch, windows, clock):
    _looks(watch, clock, 3)
    windows.notes = {_CTRL: _DOWN}

    assert watch.look(holding=False) == "after missed input"


def test_a_pin_typed_on_the_lock_screen_is_not_a_missed_key(watch, windows, clock):
    _looks(watch, clock, 2)
    windows.notes = None
    _looks(watch, clock, 30)
    windows.notes = {digit: _PRESSED for digit in range(0x30, 0x3A)}

    assert watch.look(holding=False) == ""


def test_while_it_does_not_help_it_tries_less_and_less_often_but_once_a_minute(watch, windows, clock):
    windows.notes = {_M: _PRESSED}

    assert _looks(watch, clock, 300) == [1, 2, 4, 8, 16, 32, 64, 124, 184, 244]


def test_once_the_hook_hears_again_the_next_miss_is_put_right_at_once(watch, windows, clock):
    windows.notes = {_M: _PRESSED}
    _looks(watch, clock, 200)
    watch.heard = True

    assert _looks(watch, clock, 3) == [2]


def test_after_an_unlock_a_fresh_hook_goes_in_once_in_the_first_quiet_second(watch, windows, clock):
    watch.fresh_hook_wanted = True
    windows.notes = {_CTRL: _DOWN}
    assert _looks(watch, clock, 5) == []

    windows.notes = {}

    assert watch.look(holding=False) == "after a lock or sleep"
    assert _looks(watch, clock, 100) == []


def test_after_an_unlock_a_fresh_hook_waits_for_a_held_shortcut_to_be_let_go(watch, clock):
    watch.fresh_hook_wanted = True

    assert _looks(watch, clock, 30, holding=True) == []
    assert _looks(watch, clock, 2) == [0]


def test_a_missed_key_does_not_wait_for_a_held_shortcut(watch, windows, clock):
    """A hook that hears nothing would never hear the shortcut being let go either."""
    windows.notes = {_M: _DOWN | _PRESSED}

    assert _looks(watch, clock, 2, holding=True) == [1]
