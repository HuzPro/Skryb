"""The shell's one event stream: the app's events, in order, to every window."""

import threading

from tests.ui.rig import NEMOTRON, QWEN, Rig
from skryb.core.events import (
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
        "name": QWEN, "state": "failed", "bytes_done": 10, "bytes_total": 100,
        "error": "HTTP 503 from huggingface.co",
    }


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


def test_quitting_reaches_connected_windows_and_client_count_tracks_them(rig: Rig) -> None:
    assert rig.server.hub.client_count() == 0
    stream = rig.events()
    assert stream.next()[0] == "app"
    assert rig.server.hub.client_count() == 1

    rig.server.hub.publish("quit", {})
    assert stream.until("quit") == {}

    stream.close()
