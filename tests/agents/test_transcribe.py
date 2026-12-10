"""``skryb transcribe``: handing a file to the running app, against a stand-in for the app on loopback."""

import json
import socket
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from skryb.agents import cli
from skryb.agents import running_app as running_app_module
from skryb.agents.running_app import AppAddress, AppNotRunning, AppRefused, RunningApp, address_path, transcribe
from skryb.core.event_bus import SimpleEventBus
from skryb.meetings.query import MeetingLibrary
from skryb.ui.api_server import ApiError, ApiRequest, ApiResponse, ApiServer
from skryb.ui.event_hub import EventHub
from tests.agents.conftest import REPO, Home
from tests.builders.meetings import ROMAN_URDU_LINE, URDU_LINE, write_meeting

NOT_RUNNING = "Skryb isn't running. Start Skryb, then run this again."
BUSY = "A meeting is being recorded. Stop it before transcribing a file."


class StandInApp:
    """The three routes ``skryb transcribe`` uses, on the app's own API server, with a file "transcribed" at once.

    The meeting's folder is written when the file is accepted; ``/api/meetings/live`` then reports it in
    progress for each state given, and as finished after that.
    """

    def __init__(self, meetings: Path, *, refuse: str | None = None, states: int = 3) -> None:
        self.meetings = meetings
        self.received: list[object] = []
        self._refuse = refuse
        self._states = states
        self._live: list[dict[str, object]] = []
        self.server = ApiServer(EventHub(SimpleEventBus()), poll_seconds=0.02)
        self.server.bind([
            ("GET", "/api/app", lambda _request: ApiResponse(200, {"version": "0.22.0"})),
            ("POST", "/api/meetings/files", self._transcribe_file),
            ("GET", "/api/meetings/live", lambda _request: ApiResponse(200, {"meeting": self._live.pop(0) if self._live else None})),
        ])
        self.server.start()

    def _transcribe_file(self, request: ApiRequest) -> ApiResponse:
        self.received.append(request.body)
        if self._refuse:
            raise ApiError(400, self._refuse)
        assert isinstance(request.body, dict)
        name = f"2026-12-10 15-30 {Path(str(request.body['path'])).stem}"
        write_meeting(self.meetings, name, "2026-12-10T15:30:07", [
            ("them", 0, 2.0, URDU_LINE, ""), ("me", 0, 6.5, ROMAN_URDU_LINE, ""),
        ])
        self._live = [
            {"id": name, "status": "Reading the file", "progress": 0.0, "warning": None, "source": "interview.m4a"},
            {"id": name, "status": "Transcribing", "progress": 0.5, "warning": "Speakers aren't told apart"},
            {"id": name, "status": "Transcribing", "progress": 0.5, "warning": "Speakers aren't told apart"},
        ][: self._states]
        return ApiResponse(202)

    def close(self) -> None:
        self.server.stop()


@pytest.fixture
def interview(home: Home) -> Path:
    file = home.root / "Recordings" / "interview.m4a"
    file.parent.mkdir()
    file.write_bytes(b"\x00\x00\x00\x20ftypM4A " + bytes(2048))
    return file


@pytest.fixture
def app(home: Home) -> Iterator[StandInApp]:
    started = StandInApp(home.meetings)
    AppAddress(address_path()).publish(started.server.port, started.server.token)
    yield started
    started.close()


def _run(home: Home, *arguments: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(home.command(*arguments), capture_output=True, cwd=REPO, env=home.env(), timeout=120)


# -- the address file ---------------------------------------------------------------------------


def test_the_app_leaves_its_address_for_the_cli_and_takes_it_away_on_quit(home: Home) -> None:
    address = AppAddress(address_path())

    address.publish(51234, "a-token")

    assert address_path() == home.local / "Skryb" / "api-address.json"
    saved = json.loads(address_path().read_text(encoding="utf-8"))
    assert (saved["port"], saved["token"]) == (51234, "a-token")
    address.dispose()
    assert not address_path().exists()


def test_quitting_leaves_alone_an_address_a_newer_copy_wrote(home: Home) -> None:
    address_path().parent.mkdir(parents=True)
    address_path().write_text(json.dumps({"port": 1, "token": "t", "pid": -1}), encoding="utf-8")

    AppAddress(address_path()).dispose()

    assert address_path().exists()


def test_an_address_that_cannot_be_written_does_not_stop_the_app(home: Home) -> None:
    home.local.mkdir(parents=True)
    (home.local / "Skryb").write_text("a file where the folder should be", encoding="utf-8")

    AppAddress(address_path()).publish(51234, "a-token")


# -- finding the app ----------------------------------------------------------------------------


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.mark.parametrize("saved", [
    None, "", "{", '{"port": "51234", "token": "t"}', '{"token": "t"}', "[1]", "CLOSED",
])
def test_no_app_or_an_address_left_by_a_crash_says_to_start_skryb(saved: str | None, home: Home) -> None:
    if saved is not None:
        address_path().parent.mkdir(parents=True)
        address_path().write_text(saved.replace("CLOSED", json.dumps({"port": _closed_port(), "token": "t"})), encoding="utf-8")

    with pytest.raises(AppNotRunning, match=f"^{NOT_RUNNING}$"):
        RunningApp.find()


def test_another_program_on_the_saved_port_or_a_stale_token_counts_as_skryb_not_running(home: Home) -> None:
    other = ApiServer(EventHub(SimpleEventBus()), poll_seconds=0.02)
    other.bind([("GET", "/api/app", lambda _request: ApiResponse(200, b"<html>hello</html>", "text/html"))])
    other.start()
    try:
        with pytest.raises(AppNotRunning):
            RunningApp(other.port, other.token).call("GET", "/api/app")
        with pytest.raises(AppNotRunning):
            RunningApp(other.port, "an old token").call("GET", "/api/app")
    finally:
        other.stop()


# -- transcribing -------------------------------------------------------------------------------


def test_the_file_is_handed_over_by_its_full_path_and_its_meeting_returned_once_saved(
    home: Home, app: StandInApp, interview: Path,
) -> None:
    reported: list[str] = []

    meeting = transcribe(
        RunningApp.find(), MeetingLibrary(lambda: home.meetings), interview, "ur", report=reported.append, sleep=lambda _s: None,
    )

    assert app.received == [{"path": str(interview), "language": "ur"}]
    assert (meeting.id, meeting.title) == ("20261210-153007", "2026-12-10 15-30 interview")
    assert [line.text for line in meeting.lines] == [URDU_LINE, ROMAN_URDU_LINE]
    assert reported == ["Reading the file 0%", "Transcribing 50% (Speakers aren't told apart)"]


def test_a_file_finished_before_the_first_look_is_still_found(home: Home, interview: Path) -> None:
    quick = StandInApp(home.meetings, states=0)
    write_meeting(home.meetings, "2026-12-09 11-00 Earlier", "2026-12-09T11:00:00", [("me", 0, 1.0, "Earlier.", "")])
    try:
        meeting = transcribe(
            RunningApp(quick.server.port, quick.server.token), MeetingLibrary(lambda: home.meetings), interview, "en",
            report=lambda _status: None, sleep=lambda _s: None,
        )
    finally:
        quick.close()

    assert meeting.title == "2026-12-10 15-30 interview"


def test_the_apps_refusal_is_passed_on_in_its_own_words(home: Home, interview: Path) -> None:
    busy = StandInApp(home.meetings, refuse=BUSY)
    try:
        with pytest.raises(AppRefused, match=f"^{BUSY}$"):
            transcribe(
                RunningApp(busy.server.port, busy.server.token), MeetingLibrary(lambda: home.meetings), interview, "en",
                report=lambda _status: None,
            )
    finally:
        busy.close()


def test_ctrl_c_stops_the_wait_and_says_the_app_carries_on(
    home: Home, interview: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    def interrupted(*_arguments: object, **_options: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(RunningApp, "find", classmethod(lambda _cls: RunningApp(1, "t")))
    monkeypatch.setattr(running_app_module, "transcribe", interrupted)

    code = cli.run(["transcribe", str(interview)])

    assert code == 130
    assert "Skryb is still transcribing the file" in capsys.readouterr().err


# -- the command itself -------------------------------------------------------------------------


def test_skryb_transcribe_prints_the_transcript_and_says_where_the_meeting_was_saved(
    home: Home, app: StandInApp, interview: Path,
) -> None:
    home.settings(language="ur")

    done = _run(home, "transcribe", str(interview))

    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert done.stdout.decode("utf-8") == f"[00:00:02] Speaker 1: {URDU_LINE}\n[00:00:06] Me: {ROMAN_URDU_LINE}\n"
    assert app.received == [{"path": str(interview), "language": "ur"}]
    said = done.stderr.decode("utf-8").splitlines()
    assert said == [
        "Reading the file 0%", "Transcribing 50% (Speakers aren't told apart)",
        f"Saved as meeting 20261210-153007 in {home.meetings / '2026-12-10 15-30 interview'}",
    ]


def test_skryb_transcribe_writes_subtitles_to_a_file_when_asked(home: Home, app: StandInApp, interview: Path) -> None:
    subtitles = home.root / "interview.srt"

    done = _run(home, "transcribe", str(interview), "--lang", "ar", "--format", "srt", "-o", str(subtitles))

    assert done.returncode == 0 and done.stdout == b""
    assert app.received == [{"path": str(interview), "language": "ar"}]
    assert subtitles.read_bytes().decode("utf-8").startswith(f"1\n00:00:02,000 --> 00:00:05,000\nSpeaker 1: {URDU_LINE}\n")


def test_skryb_transcribe_with_no_app_running_says_to_start_skryb(home: Home, interview: Path) -> None:
    done = _run(home, "transcribe", str(interview))

    assert (done.returncode, done.stdout, done.stderr.decode("utf-8")) == (1, b"", NOT_RUNNING + "\n")


def test_skryb_transcribe_passes_on_the_apps_refusal(home: Home, interview: Path) -> None:
    busy = StandInApp(home.meetings, refuse=BUSY)
    AppAddress(address_path()).publish(busy.server.port, busy.server.token)
    try:
        done = _run(home, "transcribe", str(interview))
    finally:
        busy.close()

    assert (done.returncode, done.stdout, done.stderr.decode("utf-8")) == (1, b"", BUSY + "\n")


def test_skryb_transcribe_says_so_when_the_file_is_not_there(home: Home) -> None:
    done = _run(home, "transcribe", str(home.root / "missing.m4a"))

    assert done.returncode == 1
    assert done.stderr.decode("utf-8") == f"There is no file at {home.root / 'missing.m4a'}.\n"
