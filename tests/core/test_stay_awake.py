import sys

import pytest

from skryb.core import stay_awake
from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import RecordingPausedEvent, RecordingResumedEvent, StateChangedEvent
from skryb.core.stay_awake import SCREEN, SYSTEM, StayAwake, stay_awake_while_dictating


@pytest.fixture
def asked(monkeypatch) -> set[int]:
    """What Windows is asked to keep on; asking twice, or taking back what was never asked, fails."""
    kept: set[int] = set()

    def change(_request: int, kind: int, wanted: bool) -> bool:
        assert (kind in kept) != wanted
        (kept.add if wanted else kept.remove)(kind)
        return True

    monkeypatch.setattr(stay_awake, "_open_request", lambda reason: 77)
    monkeypatch.setattr(stay_awake, "_change", change)
    return kept


def test_the_screen_and_the_pc_stay_on_during_a_dictation_and_only_then(asked):
    bus = SimpleEventBus()
    stay_awake_while_dictating(bus)

    for old, new, kept in [
        ("loading", "idle", set()),
        ("idle", "recording", {SYSTEM, SCREEN}),
        ("recording", "transcribing", set()),
        ("transcribing", "idle", set()),
        ("idle", "recording", {SYSTEM, SCREEN}),
        ("recording", "error", set()),
    ]:
        bus.publish(StateChangedEvent(old_state=old, new_state=new))
        assert asked == kept, f"{old} -> {new}"


def test_a_paused_dictation_lets_the_pc_sleep_until_it_goes_on(asked):
    bus = SimpleEventBus()
    stay_awake_while_dictating(bus)
    bus.publish(StateChangedEvent(old_state="idle", new_state="recording"))

    bus.publish(RecordingPausedEvent())
    assert asked == set()
    bus.publish(RecordingResumedEvent())
    assert asked == {SYSTEM, SCREEN}
    bus.publish(StateChangedEvent(old_state="recording", new_state="transcribing"))
    assert asked == set()


def test_a_meeting_keeps_the_pc_on_but_lets_the_screen_go_dark(asked):
    awake = StayAwake("Skryb is recording a meeting.", SYSTEM)

    awake.hold(True)
    awake.hold(True)
    assert asked == {SYSTEM}
    awake.hold(False)
    awake.hold(False)
    assert asked == set()


def test_windows_saying_no_does_not_stop_the_recording(monkeypatch):
    monkeypatch.setattr(stay_awake, "_open_request", lambda reason: -1)
    monkeypatch.setattr(stay_awake, "_change", lambda request, kind, wanted: False)

    StayAwake("Skryb is recording a meeting.", SYSTEM).hold(True)


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows itself")
def test_windows_takes_the_request_and_lets_it_go_again():
    request = stay_awake._open_request("Skryb's own test")

    assert stay_awake._change(request, SYSTEM, True)
    assert stay_awake._change(request, SYSTEM, False)
