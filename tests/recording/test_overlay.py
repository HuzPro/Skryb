"""Core lifecycle tests for the recording overlay."""

import sys

import pytest

from tests.fakes.dispatcher import InlineActionDispatcher
from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import (
    RecordingPausedEvent,
    RecordingResumedEvent,
    StateChangedEvent,
    TextPastedEvent,
)
from skryb.recording.overlay import RecordingOverlay
from skryb.recording.pill import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    DEFAULT_PILL_POSITION,
    DEFAULT_SKIN,
    Button,
    Mode,
    PillSkin,
    button_centres,
)

_FRAME_SECONDS = 1 / 60


@pytest.fixture(autouse=True)
def restore_switch_interval():
    before = sys.getswitchinterval()
    yield
    sys.setswitchinterval(before)


class FakeWindowApi:
    def __init__(self) -> None:
        self.shown_at: list[tuple[int, int]] = []
        self.frames: list[bytes] = []
        self.hidden = 0
        self.disposed = 0
        self.mouse = None
        self.cursor: tuple[int, int] | None = None
        self.hand_cursor = False
        self.synced = True
        self.scale = 1.0
        self.work_area = (100, 50, 1100, 850)
        self.origin = (0, 0)
        self.moved_to: list[tuple[int, int]] = []
        self.button_down = False
        self.can_follow = False
        self.refuses = 0
        self.screens_changed = None

    def work_area_for_foreground(self) -> tuple[int, int, int, int]:
        return self.work_area

    def show_at(self, x: int, y: int) -> None:
        self.shown_at.append((x, y))
        self.origin = (x, y)

    def move_to(self, x: int, y: int) -> None:
        if self.cursor is not None:
            self.cursor = (
                self.cursor[0] - (x - self.origin[0]),
                self.cursor[1] - (y - self.origin[1]),
            )
        self.moved_to.append((x, y))
        self.origin = (x, y)

    def left_button_down(self) -> bool:
        return self.button_down

    def push_frame(self, pixels: bytes) -> None:
        assert len(pixels) == CANVAS_WIDTH * CANVAS_HEIGHT * 4
        if self.refuses:
            self.refuses -= 1
            raise OSError("UpdateLayeredWindow failed")
        self.frames.append(pixels)

    def hide(self) -> None:
        self.hidden += 1

    def dispose(self) -> None:
        self.disposed += 1

    def set_mouse_handler(self, handler) -> None:
        self.mouse = handler

    def set_screens_handler(self, handler) -> None:
        self.screens_changed = handler

    def cursor_position(self) -> tuple[int, int] | None:
        return self.cursor

    def set_hand_cursor(self, hand: bool) -> None:
        self.hand_cursor = hand

    def wait_for_frame(self) -> bool:
        return self.synced

    def follow_backdrop(self, frost) -> bool:
        return frost is not None and self.can_follow

    def backdrop(self):
        return None


class FakeRoot:
    def __init__(self) -> None:
        self.now = 100.0
        self.pending = None

    def after(self, _ms: int, callback) -> str:
        self.pending = callback
        return "frame"

    def after_cancel(self, _after_id: str) -> None:
        self.pending = None

    def run(self, seconds: float) -> None:
        end = self.now + seconds
        while self.pending is not None and self.now < end:
            self.now += _FRAME_SECONDS
            callback, self.pending = self.pending, None
            callback()


class Harness:
    def __init__(self) -> None:
        self.root = FakeRoot()
        self.bus = SimpleEventBus()
        self.api = FakeWindowApi()
        self.actions: list[str] = []
        self.skin: PillSkin = DEFAULT_SKIN
        self.wanted = True
        self.overlay = RecordingOverlay(
            root=self.root,
            event_bus=self.bus,
            dispatcher=InlineActionDispatcher(),
            level_provider=lambda: 0.25,
            window_api=self.api,
            on_cancel=lambda: self.actions.append("cancel"),
            on_pause_toggle=lambda: self.actions.append("pause"),
            on_finish=lambda: self.actions.append("finish"),
            clock=lambda: self.root.now,
            load_position=lambda: DEFAULT_PILL_POSITION,
            save_position=lambda _pos: None,
            skin=lambda: self.skin,
            wanted=lambda: self.wanted,
        )

    def state(self, old: str, new: str) -> None:
        self.bus.publish(StateChangedEvent(old_state=old, new_state=new))

    def start_recording(self) -> None:
        self.state("idle", "recording")
        self.root.run(0.6)

    def click(self, button: Button, release_on: Button | None = None) -> None:
        x, y, _ = button_centres(self.overlay.frame)[button]
        self.api.mouse(True, round(x), round(y))
        rx, ry, _ = button_centres(self.overlay.frame)[release_on or button]
        self.api.mouse(False, round(rx), round(ry))


def test_switched_off_shows_nothing() -> None:
    harness = Harness()
    harness.wanted = False

    harness.start_recording()
    harness.state("recording", "transcribing")
    harness.bus.publish(TextPastedEvent())
    harness.state("transcribing", "idle")

    assert harness.api.shown_at == []
    assert harness.overlay.mode is Mode.CLOSED


@pytest.mark.parametrize(
    ("button", "action"),
    [(Button.CANCEL, "cancel"), (Button.PAUSE, "pause"), (Button.FINISH, "finish")],
)
def test_buttons_fire_their_actions(button: Button, action: str) -> None:
    harness = Harness()
    harness.start_recording()

    harness.click(button)

    assert harness.actions == [action]


def test_dragged_button_press_does_not_fire() -> None:
    harness = Harness()
    harness.start_recording()

    harness.click(Button.CANCEL, release_on=Button.FINISH)

    assert harness.actions == []


def test_transcribing_and_paste_hide_the_pill() -> None:
    harness = Harness()
    harness.start_recording()

    harness.state("recording", "transcribing")
    harness.root.run(0.3)
    assert harness.overlay.mode is Mode.TRANSCRIBING

    harness.bus.publish(TextPastedEvent())
    harness.state("transcribing", "idle")
    harness.root.run(0.8)

    assert harness.overlay.mode is Mode.CLOSED
    assert harness.api.hidden >= 1


def test_pause_resume_and_cancel_transitions() -> None:
    harness = Harness()
    harness.start_recording()

    harness.bus.publish(RecordingPausedEvent())
    harness.root.run(0.2)
    harness.bus.publish(RecordingResumedEvent())
    harness.root.run(0.2)
    harness.state("recording", "idle")
    harness.root.run(0.6)

    assert harness.overlay.mode is Mode.CLOSED


def test_refused_frames_do_not_freeze_or_leave_pill_stuck() -> None:
    harness = Harness()
    harness.api.refuses = 3

    harness.start_recording()
    harness.state("recording", "idle")
    harness.root.run(0.6)

    assert harness.overlay.mode is Mode.CLOSED
    assert harness.api.hidden >= 1


def test_dispose_stops_listening_and_destroys_window() -> None:
    harness = Harness()
    harness.start_recording()

    harness.overlay.dispose()

    assert harness.api.disposed == 1
    harness.state("idle", "recording")
    assert len(harness.api.shown_at) == 1
