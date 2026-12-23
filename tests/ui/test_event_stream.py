"""The shell's one event stream: the app's events, in order, to every window."""

import math
import threading

import pytest

from tests.ui.rig import NEMOTRON, QWEN, Rig
from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import (
    DictationBroughtBackEvent,
    DomainEvent,
    DownloadCompletedEvent,
    DownloadFailedEvent,
    DownloadProgressEvent,
    DownloadStateChangedEvent,
    EngineLoadFailedEvent,
    EngineLoadStartedEvent,
    MicrophoneConnectedEvent,
    RecordingCancelledEvent,
    TranscriptionCompletedEvent,
)
from skryb.core.state_machine import AppState
from skryb.ui.event_hub import EventHub


def _names_until(stream, last: str) -> list[str]:
    names: list[str] = []
    while True:
        name, _data = stream.next()
        if name == "heartbeat":
            continue
        names.append(name)
        if name == last:
            return names


def test_two_windows_see_the_same_events_in_the_order_they_happened(rig: Rig) -> None:
    first, second = rig.events(), rig.events()
    assert first.next()[0] == second.next()[0] == "app"

    rig.bus.publish(DownloadProgressEvent(job_id=NEMOTRON, bytes_done=1_000, bytes_total=2_470_000_000))
    rig.bus.publish(EngineLoadStartedEvent(model_name=QWEN))
    rig.state_machine.transition_to(AppState.RECORDING)
    rig.state_machine.transition_to(AppState.TRANSCRIBING)
    rig.bus.publish(TranscriptionCompletedEvent(text="Café at 9 with 東京 team"))

    expected = ["download", "engine", "app", "app", "app", "history"]
    seen = [_names_until(first, "history"), _names_until(second, "history")]
    first.close()
    second.close()
    assert seen == [expected, expected]


def test_the_stream_says_hello_with_the_app_and_then_keeps_the_line_alive(make_rig) -> None:
    rig = make_rig(heartbeat_seconds=0.05)
    stream = rig.events()

    name, app = stream.next()
    heartbeat = stream.next()

    stream.close()
    assert name == "app" and app["state"] == "idle"
    assert heartbeat == ("heartbeat", {})


def test_a_download_is_followed_from_progress_to_its_end(rig: Rig) -> None:
    stream = rig.events()

    rig.bus.publish(DownloadStateChangedEvent(job_id=QWEN, state="queued"))
    rig.bus.publish(DownloadProgressEvent(job_id=QWEN, bytes_done=10, bytes_total=100))
    rig.bus.publish(DownloadStateChangedEvent(job_id=QWEN, state="paused"))
    rig.bus.publish(DownloadStateChangedEvent(job_id=QWEN, state="failed"))
    rig.bus.publish(DownloadFailedEvent(job_id=QWEN, error="HTTP 503 from huggingface.co"))
    rig.bus.publish(DownloadStateChangedEvent(job_id=NEMOTRON, state="completed"))
    rig.bus.publish(DownloadCompletedEvent(job_id=NEMOTRON))

    states = [stream.until("download") for _ in range(5)]
    stream.close()
    assert [(state["name"], state["state"]) for state in states] == [
        (QWEN, "queued"), (QWEN, "downloading"), (QWEN, "paused"), (QWEN, "failed"), (NEMOTRON, "completed"),
    ]
    assert states[3] == {
        "name": QWEN, "state": "failed", "bytes_done": 10, "bytes_total": 100, "minutes_left": None, "silent": False,
        "error": "HTTP 503 from huggingface.co",
    }


def _progress(seconds_left: float | None) -> DownloadProgressEvent:
    return DownloadProgressEvent(job_id=QWEN, bytes_done=1_000, bytes_total=4_080_000_000, eta_seconds=seconds_left)


def test_the_minutes_left_only_count_down_however_unsteady_the_line_is() -> None:
    now = 0.0
    bus = SimpleEventBus()
    hub = EventHub(bus, clock=lambda: now)
    shown: list[int] = []

    while now < 25 * 60:
        now += 0.11
        true_seconds = 25 * 60 - now
        bus.publish(_progress(max(true_seconds, 0.0) * (1 + 0.06 * math.sin(now / 3) + 0.04 * math.sin(now * 5))))
        minutes = hub.download_of(QWEN)["minutes_left"]
        assert abs(minutes - true_seconds / 60) <= max(1.0, 0.3 * true_seconds / 60)
        if not shown or shown[-1] != minutes:
            shown.append(minutes)

    assert shown == sorted(shown, reverse=True)
    assert shown[0] in (25, 26) and shown[-1] == 0


def test_the_minutes_left_rise_again_when_the_line_slows_down_for_good() -> None:
    now = 0.0
    bus = SimpleEventBus()
    hub = EventHub(bus, clock=lambda: now)
    shown: list[int] = []

    for minutes in (4.0, 4.4, 5.9, 6.4, 12.0, 11.8):
        now += 1.0
        bus.publish(_progress(minutes * 60))
        shown.append(hub.download_of(QWEN)["minutes_left"])

    assert shown == [4, 4, 4, 6, 12, 12]


def test_the_minutes_left_go_with_a_pause_and_start_afresh_after_it() -> None:
    now = 0.0
    bus = SimpleEventBus()
    hub = EventHub(bus, clock=lambda: now)
    seen: list[int | None] = []

    for event in (
        _progress(None), _progress(240.0), _progress(None),
        DownloadStateChangedEvent(job_id=QWEN, state="paused"), DownloadStateChangedEvent(job_id=QWEN, state="queued"),
        DownloadStateChangedEvent(job_id=QWEN, state="downloading"), _progress(None), _progress(200.0),
    ):
        now += 1.0
        bus.publish(event)
        seen.append(hub.download_of(QWEN)["minutes_left"])

    assert seen == [None, 4, 4, None, None, None, None, 3]


def test_no_minutes_are_left_while_the_server_is_silent_and_they_start_afresh_when_it_goes_on() -> None:
    now = 0.0
    bus = SimpleEventBus()
    hub = EventHub(bus, clock=lambda: now)
    window = hub.connect()

    for event in (
        _progress(240.0),
        DownloadProgressEvent(job_id=QWEN, bytes_done=1_000, bytes_total=4_080_000_000, silent=True),
        _progress(None), _progress(660.0),
        DownloadStateChangedEvent(job_id=QWEN, state="paused"),
    ):
        now += 1.0
        bus.publish(event)
    told = [window.get_nowait() for _ in range(window.qsize())]

    assert [(data["state"], data["silent"], data["minutes_left"]) for _name, data in told] == [
        ("downloading", False, 4), ("downloading", True, None), ("downloading", False, None), ("downloading", False, 11), ("paused", False, None),
    ]


def test_thousands_of_progress_reports_reach_the_shell_as_a_few_updates(rig: Rig) -> None:
    stream = rig.events()

    for done in range(5_000):
        rig.bus.publish(DownloadProgressEvent(job_id=QWEN, bytes_done=done, bytes_total=5_000))
    rig.bus.publish(DownloadCompletedEvent(job_id=QWEN))

    updates = []
    while not updates or updates[-1]["state"] != "completed":
        updates.append(stream.until("download"))
    stream.close()
    assert len(updates) < 100
    assert updates[-1]["name"] == QWEN


def test_a_dictation_that_came_back_after_a_crash_shows_in_a_history_that_is_already_open(rig: Rig) -> None:
    stream = rig.events()

    rig.bus.publish(DictationBroughtBackEvent(audio_seconds=42.0))

    assert stream.until("history") == {"event": "changed"}
    stream.close()


def test_a_failed_model_load_and_a_new_microphone_are_announced(rig: Rig) -> None:
    stream = rig.events()

    rig.bus.publish(EngineLoadFailedEvent(model_name=QWEN, error="CUDA out of memory"))
    rig.bus.publish(MicrophoneConnectedEvent(name="Jabra Evolve2 65", will_be_used=True))
    rig.bus.publish(RecordingCancelledEvent(recoverable=True))

    engine = stream.until("engine")
    microphone = stream.until("microphones")
    history = stream.until("history")
    stream.close()
    assert engine == {
        "state": "failed", "loading": False, "ready": False, "error": "CUDA out of memory", "model": QWEN,
    }
    assert microphone == {"name": "Jabra Evolve2 65", "will_be_used": True}
    assert history == {"event": "changed"}


def test_many_windows_connecting_at_once_all_get_every_event(rig: Rig) -> None:
    streams = [rig.events() for _ in range(8)]
    for stream in streams:
        stream.until("app")
    heard: list[dict] = []
    lock = threading.Lock()

    def listen(stream) -> None:
        data = stream.until("history")
        with lock:
            heard.append(data)

    listeners = [threading.Thread(target=listen, args=(stream,)) for stream in streams]
    for listener in listeners:
        listener.start()
    rig.bus.publish(TranscriptionCompletedEvent(text="hello"))
    for listener in listeners:
        listener.join(10)
    for stream in streams:
        stream.close()
    assert heard == [{"event": "changed"}] * 8


@pytest.mark.parametrize(("last", "running"), [
    (None, False),
    (DownloadStateChangedEvent(job_id=QWEN, state="queued"), True),
    (DownloadProgressEvent(job_id=QWEN, bytes_done=10, bytes_total=3_400_000_000), True),
    (DownloadStateChangedEvent(job_id=QWEN, state="paused"), False),
    (DownloadStateChangedEvent(job_id=QWEN, state="cancelled"), False),
    (DownloadFailedEvent(job_id=QWEN, error="HTTP 503 from huggingface.co"), False),
    (DownloadCompletedEvent(job_id=QWEN), False),
])
def test_a_download_is_under_way_until_it_is_paused_stops_or_is_done(rig: Rig, last: DomainEvent | None, running: bool) -> None:
    if last is not None:
        rig.bus.publish(DownloadStateChangedEvent(job_id=QWEN, state="queued"))
        rig.bus.publish(last)

    assert rig.server.hub.is_downloading() is running


def test_quitting_reaches_connected_windows_and_client_count_tracks_them(rig: Rig) -> None:
    assert rig.server.hub.client_count() == 0
    stream = rig.events()
    assert stream.next()[0] == "app"
    assert rig.server.hub.client_count() == 1

    rig.server.hub.publish("quit", {})
    assert stream.until("quit") == {}

    stream.close()
