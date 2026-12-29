"""The dictation shortcut goes down before Skryb's own listener is up: from the keyboard to the microphone.

Skryb.exe listens alone while everything else still loads, and hands over once the icon is there.
No hook is put into Windows here: ``Desk`` passes each key on the way Windows does.
"""

import functools
import itertools
from collections.abc import Callable
from unittest.mock import MagicMock

import pytest

from skryb.core import host_bridge
from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import SessionChange
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.hotkeys.bindings import Binding, BindingAction, BindingMode
from skryb.hotkeys.hold_strategy import HoldStrategy
from skryb.hotkeys.keys import VK_LCONTROL
from skryb.hotkeys.toggle_strategy import ToggleStrategy
from skryb.hotkeys.win32_hook_adapter import Win32HookAdapter
from skryb.hotkeys import win32_keyboard_hook
from skryb.hotkeys.win32_keyboard_hook import Win32KeyboardHook, Win32LowLevelHook
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from skryb.tray.app import SystemTrayApp
from tests.fakes import FakeAudioRecorder, FakeTranscriptionEngine, InlineActionDispatcher
from tests.fakes.hotkeys import FakeClock, FakeTimers

BEFORE = "while only Skryb.exe listens"
AS_IT_STARTS = "just before the hook of the listener is in"
AS_IT_TAKES_OVER = "just before Skryb.exe stops listening"
AFTER = "once only the listener is there"
MOMENTS = (BEFORE, AS_IT_STARTS, AS_IT_TAKES_OVER, AFTER)
DOWN_AND_UP = [
    (BEFORE, BEFORE),
    (BEFORE, AS_IT_TAKES_OVER),
    (BEFORE, AFTER),
    (AS_IT_STARTS, AFTER),
    (AS_IT_TAKES_OVER, AFTER),
]

HELD = [("ctrl+cmd", BindingMode.HOLD)]
TAPPED = [("ctrl+alt+m", BindingMode.TOGGLE)]
IN_PARTS = [
    pytest.param(combo, mode, downs, id=f"{combo} to {mode.value}: {', '.join(downs)}")
    for combo, mode in HELD + TAPPED for downs in itertools.combinations_with_replacement(MOMENTS, combo.count("+") + 1)
]


class SkrybExe:
    """What native/host/skryb_host.c does with each key, and what it tells Python."""

    def __init__(self, binding: Binding, already_down: set[int]) -> None:
        self._vks = [key.vk for key in binding.keys]
        self._holds = binding.mode is BindingMode.HOLD
        self._active = False
        self._down = already_down
        self._swallowed: set[int] = set()
        self._presses = self._ends = 0
        self.listens = True
        self.last_words: Callable[[], None] = lambda: None

    def swallows(self, is_down: bool, vk: int) -> bool:
        if is_down:
            repeats = vk in self._down
            self._down.add(vk)
            if not repeats and vk in self._vks and self._down.issuperset(self._vks):
                self._swallowed.add(vk)
                self._completed()
            return vk in self._swallowed
        self._down.discard(vk)
        if self._holds and self._active and vk in self._vks:
            self._active = False
            self._ends += 1
        swallowed = vk in self._swallowed
        self._swallowed.discard(vk)
        return swallowed

    def _completed(self) -> None:
        if not self._active:
            self._active = True
            self._presses += 1
        elif not self._holds:
            self._active = False
            self._ends += 1

    def skryb_host_handoff_tray(self) -> None:
        pass

    def skryb_host_handoff_keys(self, vks) -> int:
        self.last_words()
        self.listens = False
        down = sorted(self._down.intersection(self._vks), key=lambda vk: (vk in self._swallowed, self._vks.index(vk)))
        if len(down) == len(self._vks):
            if not self._active:
                return 0
            self._presses = 0
        for at, vk in enumerate(down):
            vks[at] = vk
        return len(down)

    def skryb_host_handoff_hotkey(self, presses, ends, open_settings) -> int:
        self._ends += self._holds and self._active
        self._active = False
        presses._obj.value, ends._obj.value, open_settings._obj.value = self._presses, self._ends, 0
        return 1


class Desk:
    """Skryb starting up, with one dictation shortcut, somebody at the keyboard and a window in front."""

    def __init__(
        self, monkeypatch, combo: str, mode: BindingMode, state: AppState = AppState.LOADING, already_down: int = 0,
    ) -> None:
        binding = Binding(combo, mode, BindingAction.DICTATE)
        self.vks = [key.vk for key in binding.keys]
        self.microphone, self.timers, self.clock = FakeAudioRecorder(), FakeTimers(), FakeClock()
        self.window_saw: list[tuple[bool, int]] = [(True, vk) for vk in self.vks[:already_down]]
        self.meanwhile: dict[str, list[Callable[[], None]]] = {moment: [] for moment in MOMENTS}
        self.exe = SkrybExe(binding, self.keys_stuck_in_the_window())
        self.exe.last_words = lambda: self._now(AS_IT_TAKES_OVER)
        monkeypatch.setattr(host_bridge, "_host_module", lambda: self.exe)
        monkeypatch.setattr(Win32LowLevelHook, "start", lambda hook, take_over: hook._run(take_over))
        monkeypatch.setattr(Win32LowLevelHook, "_install_hook", lambda _hook: self._hook_goes_in())
        monkeypatch.setattr(Win32LowLevelHook, "_uninstall_hook", lambda _hook: None)
        monkeypatch.setattr(Win32KeyboardHook, "_pump", lambda _hook: self._listener_looks_for_messages())
        # Windows only knows of the keys that no hook kept from it.
        monkeypatch.setattr(
            win32_keyboard_hook._user32, "GetAsyncKeyState",
            lambda vk: -0x8000 if vk in self.keys_stuck_in_the_window() else 0,
        )
        events = SimpleEventBus()
        states = AppStateMachine(events, initial_state=state)
        skryb = RecordAndTranscribeUseCase(
            recorder=self.microphone, engine=FakeTranscriptionEngine(), output=MagicMock(),
            state_machine=states, event_bus=events, action_dispatcher=InlineActionDispatcher(),
            diagnostics=MagicMock(spec=SessionDiagnostics),
        )
        # As with the settings Skryb comes with: two quick taps lock a held shortcut.
        strategy = (
            HoldStrategy(binding.keys, True, self.clock, self.timers.make)
            if mode is BindingMode.HOLD else ToggleStrategy(binding.keys)
        )
        strategy.set_callbacks(skryb.on_hotkey_activated, skryb.on_hotkey_deactivated)
        self.listener = Win32HookAdapter([strategy])
        self.listens = False
        self.waiting: list[tuple[bool, int]] | None = None
        icon = MagicMock()
        icon.run.side_effect = lambda setup: setup(icon)
        self.app = SystemTrayApp(
            use_case=skryb, state_machine=states, event_bus=events, hotkey_listener=self.listener,
            tray_factory=lambda **_kwargs: icon,
        )

    def start_skryb(self) -> None:
        self._now(BEFORE)
        self.app.run()
        self.clock.now += 5
        self._now(AFTER)
        self.clock.now += 5
        self.timers.fire_all()

    def key(self, is_down: bool, vk: int) -> None:
        """The newest hook hears a key first, and the window only gets what no hook keeps."""
        if self.waiting is not None:
            self.waiting.append((is_down, vk))
            return
        event = win32_keyboard_hook._KBDLLHOOKSTRUCT(vkCode=vk, time=win32_keyboard_hook._kernel32.GetTickCount())
        if self.listens and self.listener._hook._handle_then_observe(is_down, event):
            return
        if self.exe.listens and self.exe.swallows(is_down, vk):
            return
        self.window_saw.append((is_down, vk))

    def press(self) -> None:
        for vk in self.vks:
            self.key(True, vk)

    def hold_on(self) -> None:
        """Windows repeats the last key for as long as it is down."""
        for _ in range(3):
            self.key(True, self.vks[-1])

    def press_in_parts(self, downs: tuple[str, ...]) -> None:
        """Each key goes down at its own one of the MOMENTS, and repeats until the next one does."""
        for moment in MOMENTS:
            down = [vk for vk, its_moment in zip(self.vks, downs, strict=True) if MOMENTS.index(its_moment) <= MOMENTS.index(moment)]
            goes_down = down[len(down) - downs.count(moment):]
            self.meanwhile[moment] = [functools.partial(self.key, True, vk) for vk in goes_down + down[-1:] * 3]

    def let_go(self, vks: list[int]) -> None:
        self.hold_on()
        for vk in vks:
            self.key(False, vk)

    def start_skryb_with_the_shortcut_down(self, down: str = BEFORE, up: str = AFTER, first_up: int = -1) -> None:
        """The keys go down at one of the MOMENTS, repeat all the time and come up at the same one or a later one."""
        ups = [self.vks[first_up], *(vk for vk in self.vks if vk != self.vks[first_up])]
        for moment in MOMENTS[MOMENTS.index(down):MOMENTS.index(up)]:
            self.meanwhile[moment].append(self.hold_on)
        self.meanwhile[down].insert(0, self.press)
        self.meanwhile[up].append(lambda: self.let_go(ups))
        self.start_skryb()

    def keys_stuck_in_the_window(self) -> set[int]:
        down: set[int] = set()
        for is_down, vk in self.window_saw:
            (down.add if is_down else down.discard)(vk)
        return down

    def _hook_goes_in(self) -> None:
        self._now(AS_IT_STARTS)
        self.listens, self.waiting = True, []

    def _listener_looks_for_messages(self) -> None:
        """Until then Windows waits with every key for the newest hook."""
        waited, self.waiting = self.waiting, None
        for is_down, vk in waited:
            self.key(is_down, vk)

    def _now(self, moment: str) -> None:
        for happens in self.meanwhile[moment]:
            happens()


@pytest.fixture(params=[AppState.LOADING, AppState.IDLE], ids=["the model still loads", "the model is there"])
def state(request) -> AppState:
    return request.param


@pytest.mark.parametrize("first_up", [-1, 0], ids=["the last key up first", "the first key up first"])
@pytest.mark.parametrize(("down", "up"), DOWN_AND_UP)
@pytest.mark.parametrize(("combo", "mode"), HELD, ids=str)
def test_a_held_shortcut_never_records_on_after_it_is_let_go(monkeypatch, state, combo, mode, down, up, first_up) -> None:
    desk = Desk(monkeypatch, combo, mode, state)

    desk.start_skryb_with_the_shortcut_down(down, up, first_up)

    assert not desk.microphone.is_recording()
    assert desk.microphone.start_calls == (0 if up in (BEFORE, AS_IT_STARTS) else 1)


@pytest.mark.parametrize(("combo", "mode"), HELD, ids=str)
def test_a_shortcut_still_held_when_the_listener_is_up_records_until_it_is_let_go(monkeypatch, state, combo, mode) -> None:
    desk = Desk(monkeypatch, combo, mode, state)
    desk.press()
    desk.meanwhile = dict.fromkeys(MOMENTS, [desk.hold_on])

    desk.start_skryb()

    assert desk.microphone.is_recording()
    assert desk.microphone.start_calls == 1

    desk.let_go(desk.vks)

    assert not desk.microphone.is_recording()
    assert desk.microphone.start_calls == 1


@pytest.mark.parametrize(("combo", "mode", "downs"), IN_PARTS)
def test_a_press_counts_once_whatever_happens_between_two_of_its_keys(monkeypatch, state, combo, mode, downs) -> None:
    desk = Desk(monkeypatch, combo, mode, state)
    desk.press_in_parts(downs)

    desk.start_skryb()

    assert desk.microphone.is_recording()
    assert desk.microphone.start_calls == 1

    desk.let_go(desk.vks)

    assert desk.microphone.is_recording() == (mode is BindingMode.TOGGLE)
    assert desk.microphone.start_calls == 1
    assert (True, desk.vks[-1]) not in desk.window_saw
    assert desk.keys_stuck_in_the_window() == set()


@pytest.mark.parametrize("up", MOMENTS)
@pytest.mark.parametrize(("combo", "mode"), [one for one in HELD + TAPPED if one[0] != "f9"], ids=str)
def test_the_other_keys_begin_nothing_once_the_first_one_has_come_up_again(monkeypatch, combo, mode, up) -> None:
    desk = Desk(monkeypatch, combo, mode)
    ctrl, *others = desk.vks
    desk.key(True, ctrl)
    desk.meanwhile[up].append(lambda: desk.key(False, ctrl))

    desk.start_skryb()
    for vk in others:
        desk.key(True, vk)

    assert desk.microphone.start_calls == 0


@pytest.mark.parametrize("combo", ["ctrl+cmd", "ctrl+alt+m"])
def test_a_second_tap_begins_nothing_though_its_keys_are_still_down_when_the_listener_takes_over(monkeypatch, combo) -> None:
    desk = Desk(monkeypatch, combo, BindingMode.TOGGLE)
    desk.press()
    desk.let_go(desk.vks)
    desk.press()
    desk.meanwhile = dict.fromkeys(MOMENTS, [desk.hold_on])

    desk.start_skryb()

    assert desk.microphone.start_calls == 0


@pytest.mark.parametrize("second_tap", MOMENTS)
def test_ctrl_and_alt_may_stay_down_from_one_tap_to_the_next(monkeypatch, second_tap) -> None:
    desk = Desk(monkeypatch, "ctrl+alt+m", BindingMode.TOGGLE)
    desk.press()
    desk.let_go(desk.vks[-1:])
    desk.meanwhile[second_tap].append(lambda: (desk.key(True, desk.vks[-1]), desk.let_go(desk.vks[-1:])))

    desk.start_skryb()

    assert not desk.microphone.is_recording()
    assert desk.microphone.start_calls == (0 if second_tap in (BEFORE, AS_IT_STARTS) else 1)


@pytest.mark.parametrize("up", MOMENTS)
@pytest.mark.parametrize(("combo", "mode"), TAPPED, ids=str)
def test_a_tapped_shortcut_starts_one_recording_and_the_next_tap_ends_it(monkeypatch, state, combo, mode, up) -> None:
    desk = Desk(monkeypatch, combo, mode, state)

    desk.start_skryb_with_the_shortcut_down(BEFORE, up)

    assert desk.microphone.is_recording()
    assert desk.microphone.start_calls == 1

    desk.press()
    desk.let_go(desk.vks)

    assert not desk.microphone.is_recording()
    assert desk.microphone.start_calls == 1


@pytest.mark.parametrize("up", MOMENTS)
@pytest.mark.parametrize(("combo", "mode"), HELD + TAPPED, ids=str)
def test_the_window_in_front_never_gets_the_last_key(monkeypatch, combo, mode, up) -> None:
    desk = Desk(monkeypatch, combo, mode)

    desk.start_skryb_with_the_shortcut_down(BEFORE, up)

    assert (True, desk.vks[-1]) not in desk.window_saw


@pytest.mark.parametrize("first_up", [-1, 0], ids=["the last key up first", "the first key up first"])
@pytest.mark.parametrize(("down", "up"), DOWN_AND_UP)
@pytest.mark.parametrize(("combo", "mode"), HELD + TAPPED, ids=str)
def test_no_key_stays_down_in_the_window_in_front(monkeypatch, combo, mode, down, up, first_up) -> None:
    desk = Desk(monkeypatch, combo, mode)

    desk.start_skryb_with_the_shortcut_down(down, up, first_up)

    assert desk.keys_stuck_in_the_window() == set()


@pytest.mark.parametrize(("down", "up"), DOWN_AND_UP)
@pytest.mark.parametrize(("combo", "mode"), HELD, ids=str)
def test_the_first_hold_after_the_start_works_as_always(monkeypatch, combo, mode, down, up) -> None:
    desk = Desk(monkeypatch, combo, mode)
    desk.start_skryb_with_the_shortcut_down(down, up)
    started = desk.microphone.start_calls

    desk.press()
    desk.hold_on()
    assert desk.microphone.is_recording()
    assert desk.microphone.start_calls == started + 1

    desk.clock.now += 5
    desk.let_go(desk.vks)
    assert not desk.microphone.is_recording()


@pytest.mark.parametrize("up", MOMENTS)
def test_two_modifiers_may_have_gone_down_in_either_order(monkeypatch, up) -> None:
    desk = Desk(monkeypatch, "ctrl+cmd", BindingMode.HOLD)
    desk.vks.reverse()

    desk.start_skryb_with_the_shortcut_down(BEFORE, up)

    assert not desk.microphone.is_recording()
    assert desk.keys_stuck_in_the_window() == set()
    assert (True, desk.vks[-1]) not in desk.window_saw


def test_locking_the_pc_lets_go_of_a_shortcut_that_was_down_before_the_listener(monkeypatch) -> None:
    desk = Desk(monkeypatch, "ctrl+cmd", BindingMode.HOLD)
    desk.press()
    desk.start_skryb()
    assert desk.microphone.is_recording()

    desk.listener.session_changed(SessionChange.LOCKED)

    assert not desk.microphone.is_recording()


@pytest.mark.parametrize("up", MOMENTS)
@pytest.mark.parametrize(("combo", "mode"), HELD + TAPPED, ids=str)
def test_a_shortcut_that_was_down_before_skryb_exe_is_let_go_in_windows_too(monkeypatch, combo, mode, up) -> None:
    desk = Desk(monkeypatch, combo, mode, already_down=3)
    desk.press = lambda: None

    desk.start_skryb_with_the_shortcut_down(BEFORE, up)

    assert desk.keys_stuck_in_the_window() == set()
    assert desk.microphone.start_calls == 0


@pytest.mark.parametrize(("down", "up"), DOWN_AND_UP)
@pytest.mark.parametrize("combo", ["ctrl+cmd", "ctrl+alt+m"])
def test_all_but_the_last_key_may_have_gone_down_before_skryb_exe(monkeypatch, combo, down, up) -> None:
    desk = Desk(monkeypatch, combo, BindingMode.HOLD, already_down=combo.count("+"))
    desk.press = lambda: desk.key(True, desk.vks[-1])

    desk.start_skryb_with_the_shortcut_down(down, up)

    assert not desk.microphone.is_recording()
    assert desk.microphone.start_calls == (0 if up in (BEFORE, AS_IT_STARTS) else 1)
    assert desk.keys_stuck_in_the_window() == set()


def test_a_letter_typed_while_skryb_starts_reaches_the_window(monkeypatch) -> None:
    desk = Desk(monkeypatch, "ctrl+alt+m", BindingMode.HOLD)
    desk.meanwhile = dict.fromkeys(MOMENTS, [lambda: [desk.key(True, vk) for vk in (VK_LCONTROL, desk.vks[-1])]])

    desk.start_skryb()

    assert desk.window_saw == [(True, VK_LCONTROL), (True, desk.vks[-1])] * len(MOMENTS)
    assert desk.microphone.start_calls == 0
