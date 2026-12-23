import itertools
from collections.abc import Iterator

import pytest

from skryb.settings.signal import Signal
from skryb.ui.api_handlers import ShortcutCapture


class FakeBridge:
    def __init__(self) -> None:
        self.key_pressed = Signal()
        self.key_released = Signal()
        self.running = False

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def press(self, *names: str) -> None:
        for name in names:
            self.key_pressed.emit(name)

    def let_go(self, *names: str) -> None:
        for name in names:
            self.key_released.emit(name)


def _recorder(answers: Iterator[bool]) -> tuple[FakeBridge, ShortcutCapture, list[str]]:
    bridge = FakeBridge()
    recorded: list[str] = []
    capture = ShortcutCapture(
        bridge,
        lambda event: recorded.append(str(event["keys"]) + (" saved" if event.get("done") else "")),
        run_in_background=lambda action: action(),
        copilot_acts_as_right_ctrl=lambda: next(answers),
    )
    return bridge, capture, recorded


# What the recorder's hook receives for the Copilot key: Windows only swaps in
# Right Ctrl when the keys get through, and the recorder swallows them.
_COPILOT = ("cmd", "shift", "f23")


class TestRecordingTheCopilotKey:
    def test_with_the_key_acting_as_right_ctrl_copilot_then_quote_records_right_ctrl_quote(self):
        bridge, capture, recorded = _recorder(iter([True]))
        capture.start()

        bridge.press(*_COPILOT, *["f23"] * 30, "quote")

        assert recorded == ["cmd", "cmd+shift", "ctrl_r", "ctrl_r+quote"]

    def test_without_the_swap_copilot_then_quote_records_the_keys_as_sent(self):
        bridge, capture, recorded = _recorder(iter([False]))
        capture.start()

        bridge.press(*_COPILOT, "quote")

        assert recorded[-1] == "cmd+shift+f23+quote"

    def test_win_shift_and_another_key_is_not_taken_for_the_copilot_key(self):
        bridge, capture, recorded = _recorder(iter([True]))
        capture.start()

        bridge.press("cmd", "shift", "s")

        assert recorded[-1] == "cmd+shift+s"

    def test_the_windows_setting_is_read_again_for_each_recording(self):
        bridge, capture, recorded = _recorder(iter([False, True]))

        capture.start()
        bridge.press(*_COPILOT, "quote")
        capture.stop()
        capture.start()
        bridge.press(*_COPILOT, "quote")

        assert [recorded[3], recorded[-1]] == ["cmd+shift+f23+quote", "ctrl_r+quote"]

    def test_a_held_key_repeating_is_recorded_once(self):
        bridge, capture, recorded = _recorder(iter([False]))
        capture.start()

        bridge.press("ctrl", "ctrl", "ctrl", "shift", "shift", "m", "m")

        assert recorded == ["ctrl", "ctrl+shift", "ctrl+shift+m"]

    @pytest.mark.parametrize(("swapped", "saved"), [(True, "ctrl_r+quote"), (False, "cmd+shift+f23+quote")])
    def test_letting_go_of_the_copilot_key_still_waits_for_the_key_after_it(self, swapped, saved):
        bridge, capture, recorded = _recorder(iter([swapped]))
        capture.start()

        bridge.press(*_COPILOT)
        bridge.let_go("f23", "shift", "cmd")
        bridge.press("quote")

        assert recorded[-1] == saved
        assert not any(entry.endswith(" saved") for entry in recorded)


class TestRecordingOnlyCtrlAltShiftAndWin:
    @pytest.mark.parametrize("first_let_go", ["ctrl", "cmd"])
    def test_ctrl_and_win_are_saved_when_either_is_let_go(self, first_let_go):
        bridge, capture, recorded = _recorder(iter([False]))
        capture.start()

        bridge.press("ctrl", "cmd", *["cmd"] * 30)
        bridge.let_go(first_let_go)

        assert recorded == ["ctrl", "ctrl+cmd", "ctrl+cmd saved"]
        assert not bridge.running

    def test_every_pair_of_them_left_and_right_can_be_a_shortcut(self):
        names = ["ctrl", "ctrl_r", "alt", "alt_r", "shift", "shift_r", "cmd", "cmd_r"]
        for first, second in itertools.permutations(names, 2):
            bridge, capture, recorded = _recorder(iter([False]))
            capture.start()

            bridge.press(first, second)
            bridge.let_go(second, first)

            assert recorded == [first, f"{first}+{second}", f"{first}+{second} saved"]

    def test_all_that_were_down_together_are_saved_not_the_ones_still_down(self):
        bridge, capture, recorded = _recorder(iter([False]))
        capture.start()

        bridge.press("ctrl", "alt", "shift", "cmd")
        bridge.let_go("alt", "cmd", "shift", "ctrl")

        assert recorded[-1] == "ctrl+alt+shift+cmd saved"
        assert len(recorded) == 5

    def test_keys_pressed_after_it_is_saved_are_ignored(self):
        bridge, capture, recorded = _recorder(iter([False]))
        capture.start()

        bridge.press("ctrl", "cmd")
        bridge.let_go("ctrl")
        bridge.press("cmd", "cmd", "m")
        bridge.let_go("m", "cmd")

        assert recorded == ["ctrl", "ctrl+cmd", "ctrl+cmd saved"]

    def test_one_let_go_on_its_own_is_forgotten(self):
        bridge, capture, recorded = _recorder(iter([False]))
        capture.start()

        bridge.press("ctrl")
        bridge.let_go("ctrl")
        bridge.press("ctrl")
        bridge.let_go("ctrl")
        bridge.press("alt", "m")

        assert recorded == ["ctrl", "ctrl", "alt", "alt+m"]
        assert bridge.running

    def test_letting_go_of_a_shortcut_with_a_normal_key_or_a_mouse_button_saves_nothing_new(self):
        bridge, capture, recorded = _recorder(iter([False, False]))

        capture.start()
        bridge.press("ctrl", "m")
        bridge.let_go("m", "ctrl")
        capture.stop()
        capture.start()
        bridge.press("ctrl", "mouse4")
        bridge.let_go("ctrl", "mouse4")

        assert recorded == ["ctrl", "ctrl+m", "ctrl", "ctrl+mouse4"]

    def test_keys_already_down_when_recording_starts_are_not_saved_when_let_go(self):
        bridge, capture, recorded = _recorder(iter([False]))
        capture.start()

        bridge.let_go("shift", "ctrl")

        assert recorded == []
        assert bridge.running

    def test_the_apps_own_shortcuts_come_back_and_another_can_be_recorded(self):
        bridge = FakeBridge()
        happened: list[str] = []
        capture = ShortcutCapture(
            bridge,
            lambda event: happened.append(str(event["keys"])) if event.get("done") else None,
            pause=lambda: happened.append("paused"),
            resume=lambda: happened.append("resumed"),
            run_in_background=lambda action: action(),
        )

        for _ in range(2):
            capture.start()
            bridge.press("ctrl", "cmd")
            bridge.let_go("cmd", "ctrl")
            capture.stop()  # the window's own stop, once it has the keys

        assert happened == ["paused", "ctrl+cmd", "resumed"] * 2
