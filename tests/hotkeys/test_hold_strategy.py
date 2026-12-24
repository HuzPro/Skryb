import itertools
import threading
import time
from unittest.mock import MagicMock

import pytest

from tests.fakes.hotkeys import FakeClock, FakeTimers
from skryb.core.action_dispatcher import ThreadedActionDispatcher
from skryb.hotkeys import keys
from skryb.hotkeys.hold_strategy import DOUBLE_TAP_SECONDS, HoldStrategy


CTRL = keys.HotkeyKey(keys.VK_LCONTROL)
ALT = keys.HotkeyKey(keys.VK_LMENU)
RIGHT_ALT = keys.HotkeyKey(keys.VK_RMENU)
SHIFT = keys.HotkeyKey(keys.VK_LSHIFT)
WIN = keys.HotkeyKey(keys.VK_LWIN)
M = keys.from_char("m")
X = keys.from_char("x")
W = keys.from_char("w")
F12 = keys.HotkeyKey(0x7B)
SIDE_BUTTON = keys.HotkeyKey(keys.VK_XBUTTON1)


def _make_strategy(*combo):
    strategy = HoldStrategy(keys=combo)
    on_activate = MagicMock()
    on_deactivate = MagicMock()
    strategy.set_callbacks(on_activate, on_deactivate)
    return strategy, on_activate, on_deactivate


class TestHoldActivation:
    def test_should_fire_activate_when_all_keys_pressed_in_order(self):
        strategy, on_activate, _ = _make_strategy(CTRL, M)

        strategy.on_key_press(CTRL)
        strategy.on_key_press(M)

        on_activate.assert_called_once()

    def test_should_fire_deactivate_when_any_key_released(self):
        strategy, _, on_deactivate = _make_strategy(CTRL, M)

        strategy.on_key_press(CTRL)
        strategy.on_key_press(M)
        strategy.on_key_release(M)

        on_deactivate.assert_called_once()

    def test_should_support_rapid_press_release_cycles(self):
        strategy, on_activate, on_deactivate = _make_strategy(F12)

        for _ in range(3):
            strategy.on_key_press(F12)
            strategy.on_key_release(F12)

        assert on_activate.call_count == 3
        assert on_deactivate.call_count == 3


class TestHoldMatchesHookVkEvents:
    def test_should_match_when_target_is_from_char_and_event_is_from_vk(self):
        strategy, on_activate, _ = _make_strategy(CTRL, ALT, M)

        strategy.on_key_press(keys.from_vk(keys.VK_LCONTROL))
        strategy.on_key_press(keys.from_vk(keys.VK_LMENU))
        strategy.on_key_press(keys.from_vk(0x4D))

        on_activate.assert_called_once()

    def test_should_deactivate_when_vk_key_released(self):
        strategy, _, on_deactivate = _make_strategy(CTRL, ALT, M)

        strategy.on_key_press(CTRL)
        strategy.on_key_press(ALT)
        strategy.on_key_press(keys.from_vk(0x4D))
        strategy.on_key_release(keys.from_vk(0x4D))

        on_deactivate.assert_called_once()


class TestModifiersInAnyOrder:
    @pytest.mark.parametrize("order", list(itertools.permutations((CTRL, ALT, SHIFT))))
    def test_the_shortcut_fires_whichever_modifier_goes_down_first(self, order):
        strategy, on_activate, on_deactivate = _make_strategy(CTRL, ALT, SHIFT, M)

        for key in (*order, M):
            strategy.on_key_press(key)
        on_activate.assert_called_once()

        strategy.on_key_release(M)
        on_deactivate.assert_called_once()

    @pytest.mark.parametrize("released", (CTRL, ALT, M))
    def test_letting_go_of_any_one_key_ends_the_hold_and_pressing_it_again_starts_a_new_one(self, released):
        strategy, on_activate, on_deactivate = _make_strategy(CTRL, ALT, M)
        for key in (ALT, CTRL, M):
            strategy.on_key_press(key)

        strategy.on_key_release(released)
        on_deactivate.assert_called_once()

        strategy.on_key_press(released)
        if released is not M:
            strategy.on_key_release(M)
            strategy.on_key_press(M)
        assert on_activate.call_count == 2

    def test_a_shortcut_of_modifiers_alone_fires_in_either_order(self):
        for order in ((CTRL, WIN), (WIN, CTRL)):
            strategy, on_activate, _ = _make_strategy(CTRL, WIN)
            for key in order:
                strategy.on_key_press(key)
            on_activate.assert_called_once()

    def test_altgr_and_m_does_not_fire_a_left_alt_shortcut(self):
        """Windows reports AltGr as Left Ctrl and Right Alt together."""
        strategy, on_activate, _ = _make_strategy(CTRL, ALT, M)

        for key in (CTRL, RIGHT_ALT, M):
            strategy.on_key_press(key)

        on_activate.assert_not_called()

    def test_a_modifier_after_the_first_letter_keeps_its_place(self):
        strategy, on_activate, _ = _make_strategy(CTRL, X, SHIFT, M)

        for key in (CTRL, SHIFT, X, M):
            strategy.on_key_press(key)
        on_activate.assert_not_called()


class TestHoldExactSequence:
    def test_should_not_activate_when_keys_pressed_in_wrong_order(self):
        strategy, on_activate, _ = _make_strategy(CTRL, M)

        strategy.on_key_press(M)
        strategy.on_key_press(CTRL)

        on_activate.assert_not_called()

    def test_should_not_activate_when_extra_key_interleaved(self):
        strategy, on_activate, _ = _make_strategy(CTRL, M)

        strategy.on_key_press(CTRL)
        strategy.on_key_press(X)
        strategy.on_key_press(M)

        on_activate.assert_not_called()

    def test_should_activate_five_key_sequence_in_exact_order(self):
        digits = tuple(keys.from_char(d) for d in "12345")
        strategy, on_activate, _ = _make_strategy(ALT, *digits)

        strategy.on_key_press(ALT)
        for digit in digits:
            strategy.on_key_press(digit)

        on_activate.assert_called_once()

    def test_should_not_activate_five_key_sequence_with_interleave(self):
        digits = tuple(keys.from_char(d) for d in "12345")
        strategy, on_activate, _ = _make_strategy(ALT, *digits)

        strategy.on_key_press(ALT)
        strategy.on_key_press(digits[0])
        strategy.on_key_press(digits[1])
        strategy.on_key_press(W)
        for digit in digits[2:]:
            strategy.on_key_press(digit)

        on_activate.assert_not_called()

    def test_should_allow_retry_after_interleaved_key_resets_sequence(self):
        strategy, on_activate, _ = _make_strategy(CTRL, M)

        strategy.on_key_press(CTRL)
        strategy.on_key_press(X)
        strategy.on_key_release(X)
        strategy.on_key_release(CTRL)

        strategy.on_key_press(CTRL)
        strategy.on_key_press(M)

        on_activate.assert_called_once()


class TestHoldIgnoresNonMatchingKeys:
    def test_should_not_fire_for_partial_combo(self):
        strategy, on_activate, _ = _make_strategy(CTRL, M)

        strategy.on_key_press(CTRL)
        strategy.on_key_release(CTRL)

        on_activate.assert_not_called()

    def test_should_not_fire_deactivate_if_never_activated(self):
        strategy, _, on_deactivate = _make_strategy(F12)

        strategy.on_key_release(F12)

        on_deactivate.assert_not_called()


class TestHoldIsNotFooledByOtherKeys:
    def test_two_thousand_autorepeat_key_downs_never_retrigger_a_hold(self):
        strategy, on_activate, on_deactivate = _make_strategy(CTRL, ALT, M)

        strategy.on_key_press(CTRL)
        strategy.on_key_press(ALT)
        for _ in range(2000):
            strategy.on_key_press(M)
            strategy.on_key_press(CTRL)
        strategy.on_key_release(M)

        on_activate.assert_called_once()
        on_deactivate.assert_called_once()

    @pytest.mark.parametrize("order", list(itertools.permutations((CTRL, ALT, M))))
    def test_every_release_order_of_a_three_key_hold_releases_exactly_once(self, order):
        strategy, on_activate, on_deactivate = _make_strategy(CTRL, ALT, M)

        for key in (CTRL, ALT, M):
            strategy.on_key_press(key)
        for key in order:
            strategy.on_key_release(key)

        on_activate.assert_called_once()
        on_deactivate.assert_called_once()

    def test_typing_while_holding_does_not_let_go(self):
        strategy, _, on_deactivate = _make_strategy(CTRL, W)

        strategy.on_key_press(CTRL)
        strategy.on_key_press(W)
        for letter in "hello there 42":
            key = keys.HotkeyKey(keys.VK_SPACE) if letter == " " else keys.from_char(letter)
            strategy.on_key_press(key)
            strategy.on_key_release(key)

        on_deactivate.assert_not_called()


def _lockable(*combo):
    clock, timers = FakeClock(), FakeTimers()
    strategy = HoldStrategy(
        combo, double_tap_locks=True, clock=clock, make_timer=timers.make,
    )
    on_activate, on_deactivate = MagicMock(), MagicMock()
    strategy.set_callbacks(on_activate, on_deactivate)
    return strategy, clock, timers, on_activate, on_deactivate


def _press_and_release(strategy, clock, held_for, *combo):
    for key in combo:
        strategy.on_key_press(key)
    clock.now += held_for
    for key in reversed(combo):
        strategy.on_key_release(key)


class TestDoubleTapLocksAHoldOn:
    def test_a_double_tap_within_the_window_locks_and_the_next_press_toggles_off(self):
        strategy, clock, timers, on_activate, on_deactivate = _lockable(CTRL, M)

        _press_and_release(strategy, clock, 0.12, CTRL, M)
        clock.now += 0.15
        _press_and_release(strategy, clock, 0.10, CTRL, M)
        timers.fire_all()
        clock.now += 30.0

        on_activate.assert_called_once()
        on_deactivate.assert_not_called()

        _press_and_release(strategy, clock, 0.10, CTRL, M)
        timers.fire_all()

        assert on_activate.call_count == 2
        on_deactivate.assert_not_called()

        _press_and_release(strategy, clock, 1.0, CTRL, M)

        assert on_activate.call_count == 3
        on_deactivate.assert_called_once()

    def test_a_second_press_after_the_window_does_not_lock(self):
        strategy, clock, timers, on_activate, on_deactivate = _lockable(F12)

        _press_and_release(strategy, clock, 0.1, F12)
        clock.now += 0.5
        timers.fire_all()
        strategy.on_key_press(F12)
        clock.now += 2.0
        strategy.on_key_release(F12)

        assert on_activate.call_count == 2
        assert on_deactivate.call_count == 2

    def test_a_press_held_past_the_window_is_an_ordinary_hold(self):
        strategy, clock, timers, _, on_deactivate = _lockable(CTRL, M)

        _press_and_release(strategy, clock, 0.41, CTRL, M)

        on_deactivate.assert_called_once()
        assert timers.pending == []

    def test_a_single_quick_tap_stops_when_the_window_closes(self):
        strategy, clock, timers, _, on_deactivate = _lockable(F12)

        _press_and_release(strategy, clock, 0.1, F12)
        on_deactivate.assert_not_called()
        assert timers.pending[0][0] == pytest.approx(0.3)

        timers.fire_all()

        on_deactivate.assert_called_once()

    def test_holding_the_modifier_and_double_tapping_the_last_key_also_locks(self):
        strategy, clock, timers, on_activate, on_deactivate = _lockable(CTRL, M)

        strategy.on_key_press(CTRL)
        strategy.on_key_press(M)
        clock.now += 0.08
        strategy.on_key_release(M)
        clock.now += 0.08
        strategy.on_key_press(M)
        strategy.on_key_release(M)
        strategy.on_key_release(CTRL)
        timers.fire_all()

        on_activate.assert_called_once()
        on_deactivate.assert_not_called()

    @pytest.mark.parametrize("seconds_ago", [
        (3.0, 2.7, 1.2, 0.2),
        (2.0, 1.9, 1.5, 1.4),
        (1.4, 1.1, 0.0, 0.0),
    ])
    def test_two_taps_that_came_too_far_apart_do_not_lock_when_both_are_heard_late_and_at_once(self, seconds_ago):
        strategy, _clock, timers, on_activate, on_deactivate = _lockable(F12)

        for hear, late_by in zip((strategy.on_key_press, strategy.on_key_release) * 2, seconds_ago, strict=True):
            hear(keys.from_vk(F12.vk, late_by))
        timers.fire_all()

        assert (on_activate.call_count, on_deactivate.call_count) == (2, 2)

    def test_a_double_tap_that_is_heard_late_and_at_once_still_locks(self):
        strategy, _clock, timers, on_activate, on_deactivate = _lockable(CTRL, M)

        strategy.on_key_press(keys.from_vk(CTRL.vk, 3.0))
        for hear, late_by in zip((strategy.on_key_press, strategy.on_key_release) * 2, (2.95, 2.85, 2.7, 2.6), strict=True):
            hear(keys.from_vk(M.vk, late_by))
        timers.fire_all()

        on_activate.assert_called_once()
        on_deactivate.assert_not_called()

    def test_with_the_timer_and_the_threads_of_the_app_a_double_tap_that_is_heard_late_locks_every_time(self):
        """Windows hands over the four strokes of a hang one after the other, some milliseconds apart."""
        dispatcher, taps = ThreadedActionDispatcher(), []
        for _ in range(40):
            strategy, happened = HoldStrategy((CTRL, M), double_tap_locks=True), []
            strategy.set_callbacks(
                lambda said=happened: dispatcher.dispatch(lambda: said.append("starts")),
                lambda said=happened: dispatcher.dispatch(lambda: said.append("ends")),
            )
            taps.append(happened)
            strategy.on_key_press(keys.from_vk(CTRL.vk, 0.65))
            for hear, late_by in zip((strategy.on_key_press, strategy.on_key_release) * 2, (0.60, 0.52, 0.44, 0.36), strict=True):
                hear(keys.from_vk(M.vk, late_by))
                time.sleep(0.003)
        time.sleep(0.6)

        assert {happened[-1] for happened in taps} == {"starts"}
        assert taps.count(["starts"]) > 35  # this machine may stand still once itself

    @pytest.mark.parametrize("late_by", [0.0, 0.9])
    def test_a_single_quick_tap_ends_with_the_timer_of_the_app_however_late_it_is_heard(self, late_by):
        strategy, stopped = HoldStrategy((F12,), double_tap_locks=True), threading.Event()
        strategy.set_callbacks(MagicMock(), stopped.set)

        strategy.on_key_press(keys.from_vk(F12.vk, late_by))
        strategy.on_key_release(keys.from_vk(F12.vk, max(0.0, late_by - 0.08)))

        assert stopped.wait(timeout=10)

    def test_a_second_tap_that_is_heard_after_the_wait_for_it_is_over_still_locks(self):
        strategy, clock, timers, on_activate, on_deactivate = _lockable(CTRL, M)
        _press_and_release(strategy, clock, 0.1, CTRL, M)
        clock.now += 1.4
        timers.fire_all()

        strategy.on_key_press(keys.from_vk(CTRL.vk, 1.3))
        strategy.on_key_press(keys.from_vk(M.vk, 1.28))
        strategy.on_key_release(keys.from_vk(M.vk, 1.2))
        strategy.on_key_release(keys.from_vk(CTRL.vk, 1.18))
        clock.now += 20.0
        timers.fire_all()

        assert (on_activate.call_count, on_deactivate.call_count) == (2, 1)

        _press_and_release(strategy, clock, 0.1, CTRL, M)
        clock.now += 1.0
        timers.fire_all()

        assert (on_activate.call_count, on_deactivate.call_count) == (3, 1)

    def test_a_key_that_seems_to_come_up_before_the_mouse_button_went_down_waits_no_longer_for_a_second_tap(self):
        """Nobody knows how late a mouse button is heard, so after a hang it seems to go down only now."""
        strategy, _clock, timers, _on_activate, _on_deactivate = _lockable(CTRL, SIDE_BUTTON)

        strategy.on_key_press(keys.from_vk(CTRL.vk, 2.0))
        strategy.on_key_press(SIDE_BUTTON)
        strategy.on_key_release(keys.from_vk(CTRL.vk, 1.5))

        [(seconds, _cancelled, _stop)] = timers.pending
        assert seconds == pytest.approx(DOUBLE_TAP_SECONDS)

    def test_without_the_setting_quick_taps_never_lock_however_late_they_are_heard(self):
        strategy, on_activate, on_deactivate = _make_strategy(F12)

        for late_by in (0.6, 0.5, 0.4, 0.3):
            strategy.on_key_press(keys.from_vk(F12.vk, late_by))
            strategy.on_key_release(keys.from_vk(F12.vk, late_by - 0.05))

        assert (on_activate.call_count, on_deactivate.call_count) == (4, 4)

    def test_a_quick_tap_is_answered_before_any_new_thread_has_begun(self, monkeypatch):
        """On a busy PC a thread can take longer to begin than Windows waits for the keyboard hook."""
        monkeypatch.setattr(threading.Thread, "start", MagicMock(side_effect=AssertionError("the key waits for it")))
        strategy, stopped = HoldStrategy((F12,), double_tap_locks=True), threading.Event()
        strategy.set_callbacks(MagicMock(), stopped.set)

        strategy.on_key_press(F12)
        strategy.on_key_release(F12)

        assert stopped.wait(timeout=10)

    def test_without_the_setting_a_quick_tap_stops_at_once(self):
        strategy, on_activate, on_deactivate = _make_strategy(F12)

        strategy.on_key_press(F12)
        strategy.on_key_release(F12)

        on_activate.assert_called_once()
        on_deactivate.assert_called_once()
