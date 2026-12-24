"""The Meetings window's endpoints over loopback HTTP, recording through fake devices and models."""

import errno
import http.client
import io
import json
import logging
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from datetime import datetime
from email.message import Message
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from skryb.core.event_bus import SimpleEventBus
from skryb.meetings.model_files import MeetingModelFiles
from skryb.meetings.models import DIARIZER, ROMAN_URDU
from skryb.meetings.recorder import MeetingRecorder
from skryb.meetings.segmenter import Segment
from skryb.meetings.storage import MeetingSettings
from skryb.meetings.thumbnail import Grab
from skryb.meetings.transcript import English, Transcript
from skryb.translation.translator import Translation
from skryb.ui.api_server import ApiServer
from skryb.ui.event_hub import EventHub
from skryb.ui.meeting_handlers import MeetingApi
from tests.meetings.fakes import FakeCapture, FakeModels, no_thumbnail, silence, voice
from tests.ui.rig import EventStream

_TIMEOUT_SECONDS = 10.0


class MeetingRig:
    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "Meetings"
        self.recycle_bin = tmp_path / "Recycle Bin"
        self.recycle_refusal: OSError | None = None
        self.installed = {"nemotron-3-diarization": True, "qwen3-asr-1.7b": True, "whisper-hindi2hinglish-apex": True}
        self.downloads: list[str] = []
        self.opened: list[Path] = []
        self.captures: list[FakeCapture] = []
        self.english: English | None = None
        self.hub = EventHub(SimpleEventBus())
        self.server = ApiServer(self.hub, poll_seconds=0.02)
        self.server.start()
        files = MeetingModelFiles(
            language=lambda: "en",
            dictation_model=lambda: "qwen3-asr-1.7b",
            offered=lambda: "qwen3-asr-1.7b",
            diarizer=lambda: DIARIZER,
            meeting_only=lambda: (DIARIZER, ROMAN_URDU),
            meeting_only_installed=lambda name: self.installed.get(name, False),
            download_meeting_only=self.downloads.append,
            is_installed=lambda name: self.installed.get(name, False),
            start_download=self.downloads.append,
        )
        self.recorder = MeetingRecorder(
            settings=lambda: MeetingSettings(self.root, record_microphone=False, language="en"),
            missing_models=files.missing,
            make_models=lambda _settings: FakeModels(),
            make_capture=self._capture,
            publish=lambda event: self.hub.publish("meeting", event),
            people=self.root / "people.json",
            clock=lambda: datetime(2026, 10, 29, 14, 5),
        )
        self.server.bind(MeetingApi(
            self.recorder, self.hub, folder=lambda: self.root, model_files=files,
            open_path=self.opened.append, run_in_background=lambda action: action(), recycle=self._recycle,
            english=lambda: self.english,
        ).routes())

    def _recycle(self, folder: Path) -> None:
        if self.recycle_refusal is not None:
            raise self.recycle_refusal
        self.recycle_bin.mkdir(exist_ok=True)
        folder.rename(self.recycle_bin / folder.name)

    def _capture(self, _record_microphone: bool) -> FakeCapture:
        self.captures.append(FakeCapture(np.concatenate([voice(0, 2.5), silence(1)])))
        return self.captures[-1]

    def call(self, method: str, path: str, body: object = None) -> tuple[int, Any]:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.server.port}{urllib.request.quote(path)}",
            data=None if body is None else json.dumps(body).encode(), method=method,
            headers={"Authorization": f"Bearer {self.server.token}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
                raw = response.read()
                return response.status, json.loads(raw) if raw else None
        except urllib.error.HTTPError as error:
            with error:
                raw = error.read()
                return error.code, json.loads(raw) if raw else None

    def fetch(self, path: str) -> tuple[int, str, bytes]:
        """A GET whose answer may not be JSON: its status, Content-Type and raw body; a query after ? goes as is."""
        route, mark, query = path.partition("?")
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.server.port}{urllib.request.quote(route)}{mark}{query}",
            headers={"Authorization": f"Bearer {self.server.token}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
                return response.status, response.headers.get("Content-Type", ""), response.read()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.headers.get("Content-Type", ""), error.read()

    def sound(
        self, meeting_id: str, byte_range: str | None = None, *, token: str | None = None, method: str = "GET",
    ) -> tuple[int, Message, bytes]:
        """The meeting's ``audio.wav``, with the token as a bearer header, or in the address when *token* is given."""
        address = urllib.request.quote(f"/api/meetings/{meeting_id}/audio.wav")
        headers = {} if token is not None else {"Authorization": f"Bearer {self.server.token}"}
        if byte_range is not None:
            headers["Range"] = byte_range
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.server.port}{address}{'' if token is None else f'?token={token}'}",
            headers=headers, method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.headers, error.read()

    def events(self) -> EventStream:
        return EventStream(f"http://127.0.0.1:{self.server.port}/api/events?token={self.server.token}")

    def saved_meeting(self, name: str, lines: list[tuple[str, int, float, str]]) -> Path:
        folder = self.root / name
        folder.mkdir(parents=True)
        transcript = Transcript(folder, datetime(2026, 10, 16, 20, 20))
        for track, speaker, start, text in lines:
            transcript.add(track, Segment(start, start + 2.0, speaker), text)
        return folder


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[MeetingRig]:
    built = MeetingRig(tmp_path)
    yield built
    built.recorder.stop()
    built.server.stop()


def test_before_any_meeting_there_is_no_live_meeting(rig: MeetingRig) -> None:
    assert rig.call("GET", "/api/meetings/live") == (200, {"meeting": None})


def test_the_overview_lists_saved_meetings_the_folder_and_whether_the_models_are_ready(rig: MeetingRig) -> None:
    rig.saved_meeting("2026-10-16 Ops Onboarding", [("them", 0, 0.0, "All right, let's jump in."), ("me", 0, 5.0, "Theek hai.")])

    status, overview = rig.call("GET", "/api/meetings")

    assert status == 200
    assert overview["recording"] is False and overview["models_ready"] is True
    assert overview["folder"] == str(rig.root)
    assert [m["id"] for m in overview["meetings"]] == ["2026-10-16 Ops Onboarding"]
    assert [m["name"] for m in overview["models"]] == [
        "nemotron-3-diarization", "qwen3-asr-1.7b", "whisper-hindi2hinglish-apex", "jais-asr",
    ]
    assert all(m["download"] is None for m in overview["models"])


def test_asking_for_english_while_show_english_is_off_is_refused(rig: MeetingRig) -> None:
    rig.saved_meeting("2026-10-16 Souq", [("them", 0, 0.0, "وين المفاتيح؟")])

    status, body = rig.call("POST", "/api/meetings/2026-10-16 Souq/english")

    assert status == 409 and "Show English" in body["error"]


def test_a_saved_meeting_gets_english_for_its_arabic_lines_and_keeps_it(rig: MeetingRig) -> None:
    folder = rig.saved_meeting("2026-10-16 Souq", [
        ("them", 0, 0.0, "وين المفاتيح؟"), ("me", 0, 3.0, "In the car."), ("them", 1, 6.0, "زين، بجيبها بكرة"),
    ])
    rig.english = lambda line, done: done(Translation(f"EN {line}", [(word, "g") for word in line.split()]))

    assert rig.call("POST", "/api/meetings/2026-10-16 Souq/english") == (200, {"lines": 2})

    saved = Transcript.load(folder)
    assert [e.english for e in saved.entries] == ["EN وين المفاتيح؟", "", "EN زين، بجيبها بكرة"]
    assert rig.call("POST", "/api/meetings/2026-10-16 Souq/english") == (200, {"lines": 0})


def test_starting_without_the_models_says_what_to_download_and_the_download_button_fetches_only_those(rig: MeetingRig) -> None:
    rig.installed["nemotron-3-diarization"] = False

    status, body = rig.call("POST", "/api/meetings/start")
    assert status == 400 and body["error"] == "Download the meeting models first. You still need Speaker labels."

    assert rig.call("POST", "/api/meetings/models/download")[0] == 202
    assert rig.downloads == ["nemotron-3-diarization"]


def test_a_meeting_started_from_the_window_streams_its_lines_and_stops_into_a_saved_meeting(rig: MeetingRig) -> None:
    stream = rig.events()

    assert rig.call("POST", "/api/meetings/start")[0] == 202
    kinds: list[str] = []
    entry: dict[str, Any] = {}
    while not entry:
        event = stream.until("meeting")
        kinds.append(event["type"])
        entry = event if event["type"] == "entry" else {}
    assert "started" in kinds
    assert entry["id"] == "2026-10-29 14-05" and entry["entry"]["key"] == "them:0"

    status, body = rig.call("GET", "/api/meetings/live")
    live = body["meeting"]
    assert status == 200 and live["recording"] is True and live["id"] == "2026-10-29 14-05"

    assert rig.call("POST", "/api/meetings/stop")[0] == 202
    _status, overview = rig.call("GET", "/api/meetings")
    assert overview["recording"] is False
    assert [m["id"] for m in overview["meetings"]] == ["2026-10-29 14-05"]
    stream.close()


def test_renaming_a_speaker_in_a_saved_meeting_rewrites_its_files_and_tells_every_window(rig: MeetingRig) -> None:
    folder = rig.saved_meeting("2026-10-21 Harbor sailing plans", [("them", 0, 0.0, "Hi."), ("them", 1, 3.0, "Hello.")])
    stream = rig.events()

    assert rig.call("POST", "/api/meetings/2026-10-21 Harbor sailing plans/rename", {"key": "them:1", "name": "  نادیہ رحمان  "})[0] == 204

    names = stream.until("meeting")
    assert names == {"type": "names", "names": {"them:0": "Speaker 1", "them:1": "نادیہ رحمان"}, "id": "2026-10-21 Harbor sailing plans"}
    assert "**نادیہ رحمان**" in (folder / "transcript.md").read_text(encoding="utf-8")
    status, transcript = rig.call("GET", "/api/meetings/2026-10-21 Harbor sailing plans")
    assert status == 200 and transcript["names"]["them:1"] == "نادیہ رحمان"
    stream.close()


def test_a_name_longer_than_sixty_characters_is_cut_to_sixty(rig: MeetingRig) -> None:
    rig.saved_meeting("2026-10-21 Harbor sailing plans", [("them", 0, 0.0, "Hi.")])

    rig.call("POST", "/api/meetings/2026-10-21 Harbor sailing plans/rename", {"key": "them:0", "name": "Z" * 500})

    _status, transcript = rig.call("GET", "/api/meetings/2026-10-21 Harbor sailing plans")
    assert transcript["names"]["them:0"] == "Z" * 60


@pytest.mark.parametrize("body", [
    {"key": "../../x", "name": "Omar"}, {"key": "them:x", "name": "Omar"}, {"name": "Omar"}, {"key": "them:0"}, ["them:0"],
])
def test_a_rename_that_names_no_real_speaker_is_refused(rig: MeetingRig, body: object) -> None:
    rig.saved_meeting("2026-10-21 Harbor sailing plans", [("them", 0, 0.0, "Hi.")])

    assert rig.call("POST", "/api/meetings/2026-10-21 Harbor sailing plans/rename", body)[0] == 400


_SPOKEN = "2026-11-05 14-10 Café opening – März"
_SAID = [("them", 0, 2.0, "Shall we start?"), ("me", 0, 3665.0, "نعم، let's.")]


def test_a_meetings_text_is_given_for_the_clipboard_with_who_said_it_and_when(rig: MeetingRig) -> None:
    rig.saved_meeting(_SPOKEN, _SAID)
    rig.call("POST", f"/api/meetings/{_SPOKEN}/rename", {"key": "them:0", "name": "Zoë"})

    assert rig.call("GET", f"/api/meetings/{_SPOKEN}/text") == (200, {
        "text": "[00:00:02] Zoë: Shall we start?\n[01:01:05] Me: نعم، let's.\n",
    })


@pytest.mark.parametrize(("name", "expected"), [
    ("Planning – März.txt", "[00:00:02] Speaker 1: Shall we start?"),
    ("Planning.MD", "**Speaker 1** [00:00:02]"),
    ("Planning.srt", "1\n00:00:02,000 --> 00:00:04,000\nSpeaker 1: Shall we start?"),
    ("Planning.vtt", "<v Speaker 1>Shall we start?"),
])
def test_a_meetings_text_is_saved_as_the_kind_of_file_its_name_ends_in(
    rig: MeetingRig, tmp_path: Path, name: str, expected: str,
) -> None:
    rig.saved_meeting(_SPOKEN, _SAID)

    status, _ = rig.call("POST", f"/api/meetings/{_SPOKEN}/export", {"path": str(tmp_path / name)})

    written = (tmp_path / name).read_text(encoding="utf-8")
    assert status == 204
    assert expected in written and "نعم، let's." in written


@pytest.mark.parametrize(("path", "message"), [
    ("notes.docx", "Save it as a .txt, .md, .srt or .vtt file."),
    ("notes", "Save it as a .txt, .md, .srt or .vtt file."),
    ("no such folder/notes.txt", "Couldn't save notes.txt. That file or folder isn't there. It may have been moved or deleted, or its drive is unplugged."),
])
def test_a_file_the_text_cant_go_into_is_refused_with_a_sentence(
    rig: MeetingRig, tmp_path: Path, path: str, message: str,
) -> None:
    rig.saved_meeting(_SPOKEN, _SAID)

    status, answer = rig.call("POST", f"/api/meetings/{_SPOKEN}/export", {"path": str(tmp_path / path)})

    assert (status, answer["error"]) == (400, message)


def test_a_text_that_cannot_be_written_because_the_file_is_open_elsewhere_says_what_to_do(
    rig: MeetingRig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, app_caplog: pytest.LogCaptureFixture,
) -> None:
    rig.saved_meeting(_SPOKEN, _SAID)
    open_elsewhere = PermissionError(13, "Permission denied", str(tmp_path / "Übersicht.txt"))
    monkeypatch.setattr(Path, "write_text", MagicMock(side_effect=open_elsewhere))

    answer = rig.call("POST", f"/api/meetings/{_SPOKEN}/export", {"path": str(tmp_path / "Übersicht.txt")})

    assert answer == (400, {
        "error": "Couldn't save Übersicht.txt. Windows won't let Skryb use that file or folder. "
                 "Close any program that has it open, or pick another folder.",
    })
    assert "Permission denied" in app_caplog.text


@pytest.mark.parametrize("meeting_id", ["..", "missing", "vocabulary.txt"])
def test_only_meetings_in_the_meetings_folder_can_be_read_or_opened(rig: MeetingRig, meeting_id: str) -> None:
    rig.root.mkdir(parents=True)
    (rig.root / "vocabulary.txt").write_text("Northwind\n", encoding="utf-8")

    assert rig.call("GET", f"/api/meetings/{meeting_id}")[0] in (404, 400)
    assert rig.call("POST", f"/api/meetings/{meeting_id}/open")[0] in (404, 400)
    assert rig.opened == []


def test_a_meeting_cut_short_by_a_crash_opens_with_every_line_and_gets_its_files_completed(rig: MeetingRig) -> None:
    folder = rig.root / "2026-12-01 10-00"
    folder.mkdir(parents=True)
    cut_short = Transcript(folder, datetime(2026, 12, 1, 10, 0), running=True)
    lines = ["Shall we begin?", "وبالكتاب نبدأ الدرس", "Yes, the harbour plan first."]
    for number, said in enumerate(lines):
        cut_short.add("them", Segment(number * 5.0, number * 5.0 + 1, number), said)

    assert "harbour plan" in rig.call("GET", f"/api/meetings/{folder.name}/text")[1]["text"]
    assert [entry["text"] for entry in rig.call("GET", f"/api/meetings/{folder.name}")[1]["entries"]] == lines

    assert "harbour plan" in (folder / "transcript.md").read_text(encoding="utf-8")
    assert sorted(path.name for path in folder.iterdir()) == ["transcript.json", "transcript.md"]


def _cut_short(rig: MeetingRig) -> Path:
    """A meeting that a crash ended: its last line stops after 24 seconds, and its files were never completed."""
    folder = rig.root / "2026-12-01 10-00"
    folder.mkdir(parents=True)
    Transcript(folder, datetime(2026, 12, 1, 10, 0), running=True).add("them", Segment(20.0, 24.0, 0), "That was all.")
    return folder


def test_a_meeting_cut_short_by_a_crash_is_as_long_as_its_sound_and_the_list_is_read_again(rig: MeetingRig) -> None:
    folder = _cut_short(rig)
    _write_track(folder, "me", np.zeros(57 * _RATE, np.float32))
    _write_track(folder, "them", np.zeros(56 * _RATE, np.float32))
    stream = rig.events()

    assert rig.call("GET", f"/api/meetings/{folder.name}")[1]["seconds"] == 57.0

    assert stream.until("meeting") == {"type": "saved", "id": folder.name}
    assert [meeting["seconds"] for meeting in rig.call("GET", "/api/meetings")[1]["meetings"]] == [57.0]


@pytest.mark.parametrize("sound", [None, b"", b"not a flac at all"], ids=["gone", "empty", "unreadable"])
def test_a_meeting_cut_short_whose_sound_cant_be_read_opens_all_the_same(rig: MeetingRig, sound: bytes | None) -> None:
    folder = _cut_short(rig)
    if sound is not None:
        (folder / "them.flac").write_bytes(sound)

    status, meeting = rig.call("GET", f"/api/meetings/{folder.name}")

    assert (status, meeting["seconds"], len(meeting["entries"])) == (200, 24.0, 1)


def test_a_saved_transcript_that_cannot_be_read_is_explained(rig: MeetingRig) -> None:
    folder = rig.root / "Dana call"
    folder.mkdir(parents=True)
    (folder / "transcript.json").write_text("{ half written", encoding="utf-8")

    status, body = rig.call("GET", "/api/meetings/Dana call")

    assert (status, body["error"]) == (400, "Couldn't read this meeting's text. The file is damaged.")
    assert rig.call("GET", "/api/meetings/Dana call/text")[1]["error"] == body["error"]


def test_open_folder_opens_a_saved_meetings_folder(rig: MeetingRig) -> None:
    folder = rig.saved_meeting("2026-10-16 Ops Onboarding", [("them", 0, 0.0, "Hi.")])

    assert rig.call("POST", "/api/meetings/2026-10-16 Ops Onboarding/open")[0] == 204
    assert rig.call("POST", "/api/meetings/folder/open")[0] == 204
    assert rig.opened == [folder, rig.root]


def _with_fake_file_reader(rig: MeetingRig, grab: Grab = no_thumbnail) -> None:
    rig.recorder._check_file = lambda path: None
    rig.recorder._decode_file = lambda path, progress, cancelled: [voice(0, 2.5), silence(1)]
    rig.recorder._grab_thumbnail = grab


def _transcribe(rig: MeetingRig, path: Path) -> None:
    stream = rig.events()
    assert rig.call("POST", "/api/meetings/files", {"path": str(path), "language": "en"})[0] == 202
    while stream.until("meeting")["type"] != "saved":
        pass
    stream.close()


def test_a_dropped_file_is_transcribed_into_a_saved_meeting_named_after_it(rig: MeetingRig, tmp_path: Path) -> None:
    _with_fake_file_reader(rig)
    video = tmp_path / "Weekly sync – ہفتہ وار.mp4"
    video.write_bytes(b"fake")

    stream = rig.events()
    assert rig.call("POST", "/api/meetings/files", {"path": str(video), "language": "ur"})[0] == 202
    events: list[dict[str, Any]] = []
    while not events or events[-1]["type"] != "saved":
        events.append(stream.until("meeting"))
    stream.close()

    started = next(event for event in events if event["type"] == "started")
    assert started["source"] == "Weekly sync – ہفتہ وار.mp4"
    assert any(event["type"] == "entry" for event in events)
    meetings = rig.call("GET", "/api/meetings")[1]["meetings"]
    assert [m["id"] for m in meetings] == ["2026-10-29 14-05 Weekly sync – ہفتہ وار"]
    assert rig.call("GET", "/api/meetings/live")[1] == {"meeting": None}


@pytest.mark.parametrize(("body", "message"), [
    ({"language": "en"}, "Say which file to transcribe and in which language."),
    ({"path": "notes.mp4", "language": "en"}, "notes.mp4 isn't there any more."),
    ({"path": r"C:\nowhere\gone.mp4", "language": "en"}, "gone.mp4 isn't there any more."),
])
def test_a_file_request_that_doesnt_name_a_file_on_disk_is_refused(rig: MeetingRig, body: dict, message: str) -> None:
    status, error = rig.call("POST", "/api/meetings/files", body)

    assert status == 400 and message in json.dumps(error, ensure_ascii=False)


def test_a_file_in_a_language_skryb_doesnt_offer_is_refused(rig: MeetingRig, tmp_path: Path) -> None:
    _with_fake_file_reader(rig)
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"fake")

    status, error = rig.call("POST", "/api/meetings/files", {"path": str(video), "language": "fr"})

    assert status == 400 and "Pick English, Urdu or Arabic for the file." in json.dumps(error)


def _ids(rig: MeetingRig) -> list[str]:
    return [m["id"] for m in rig.call("GET", "/api/meetings")[1]["meetings"]]


def test_renaming_a_saved_meeting_renames_its_folder_and_answers_with_its_new_id(rig: MeetingRig) -> None:
    rig.saved_meeting("2026-10-16 20-20 Ops Onboarding", [("them", 0, 0.0, "Welcome aboard.")])

    status, body = rig.call("POST", "/api/meetings/2026-10-16 20-20 Ops Onboarding/name", {"name": "Onboarding – ٹیم"})

    assert status == 200 and body == {"id": "2026-10-16 20-20 Onboarding – ٹیم"}
    assert _ids(rig) == ["2026-10-16 20-20 Onboarding – ٹیم"]
    status, transcript = rig.call("GET", "/api/meetings/2026-10-16 20-20 Onboarding – ٹیم")
    assert status == 200 and transcript["entries"][0]["text"] == "Welcome aboard."


def test_deleting_a_saved_meeting_sends_its_folder_to_the_recycle_bin(rig: MeetingRig) -> None:
    rig.saved_meeting("2026-10-16 20-20 Ops Onboarding", [("them", 0, 0.0, "Welcome aboard.")])
    rig.saved_meeting("2026-10-21 15-05 Harbor sailing plans", [("them", 0, 0.0, "Hi.")])

    assert rig.call("DELETE", "/api/meetings/2026-10-16 20-20 Ops Onboarding")[0] == 204

    assert _ids(rig) == ["2026-10-21 15-05 Harbor sailing plans"]
    assert (rig.recycle_bin / "2026-10-16 20-20 Ops Onboarding" / "transcript.json").is_file()


def test_a_delete_windows_refuses_keeps_the_meeting_and_says_why(rig: MeetingRig) -> None:
    rig.saved_meeting("2026-10-16 20-20 Ops Onboarding", [("them", 0, 0.0, "Welcome aboard.")])
    rig.recycle_refusal = OSError("Windows couldn't move 2026-10-16 20-20 Ops Onboarding to the Recycle Bin (code 0x20).")

    status, body = rig.call("DELETE", "/api/meetings/2026-10-16 20-20 Ops Onboarding")

    assert status == 400 and body["error"].startswith("Couldn't delete this meeting. Windows couldn't move")
    assert _ids(rig) == ["2026-10-16 20-20 Ops Onboarding"]


@pytest.mark.parametrize("meeting_id", ["..", "missing", "vocabulary.txt"])
def test_only_meetings_in_the_meetings_folder_can_be_renamed_or_deleted(rig: MeetingRig, meeting_id: str) -> None:
    rig.root.mkdir(parents=True)
    (rig.root / "vocabulary.txt").write_text("Northwind\n", encoding="utf-8")

    assert rig.call("POST", f"/api/meetings/{meeting_id}/name", {"name": "x"})[0] in (404, 400)
    assert rig.call("DELETE", f"/api/meetings/{meeting_id}")[0] in (404, 400)
    assert (rig.root / "vocabulary.txt").is_file() and not rig.recycle_bin.exists()


@pytest.mark.parametrize("body", [{}, {"name": 7}, ["Retro"], None])
def test_a_rename_without_a_name_is_refused(rig: MeetingRig, body: object) -> None:
    rig.saved_meeting("2026-10-16 20-20 Ops Onboarding", [("them", 0, 0.0, "Hi.")])

    assert rig.call("POST", "/api/meetings/2026-10-16 20-20 Ops Onboarding/name", body)[0] == 400
    assert _ids(rig) == ["2026-10-16 20-20 Ops Onboarding"]


def test_a_meeting_being_recorded_cant_be_deleted(rig: MeetingRig) -> None:
    stream = rig.events()
    rig.call("POST", "/api/meetings/start")
    while stream.until("meeting")["type"] != "entry":
        pass

    deleted = rig.call("DELETE", "/api/meetings/2026-10-29 14-05")

    assert deleted[0] == 400 and deleted[1]["error"] == "This meeting is still being recorded or transcribed. Stop it first."
    assert (rig.root / "2026-10-29 14-05").is_dir()
    stream.close()


def test_a_name_given_while_recording_shows_at_once_and_the_folder_takes_it_when_the_meeting_is_saved(rig: MeetingRig) -> None:
    stream = rig.events()
    rig.call("POST", "/api/meetings/start")
    while stream.until("meeting")["type"] != "entry":
        pass

    renamed = rig.call("POST", "/api/meetings/2026-10-29 14-05/name", {"name": "Retro – ٹیم"})
    live = rig.call("GET", "/api/meetings/live")[1]["meeting"]

    assert renamed == (200, {"id": "2026-10-29 14-05", "later": True})
    assert live["name"] == "Retro – ٹیم" and live["recording"] is True
    assert (rig.root / "2026-10-29 14-05").is_dir()  # the folder is still being written

    rig.call("POST", "/api/meetings/stop")
    saved = stream.until("meeting")
    while saved["type"] != "saved":
        saved = stream.until("meeting")
    stream.close()

    assert saved == {"type": "saved", "id": "2026-10-29 14-05", "saved_as": "2026-10-29 14-05 Retro – ٹیم",
                     "folder": str(rig.root / "2026-10-29 14-05 Retro – ٹیم")}
    assert _ids(rig) == ["2026-10-29 14-05 Retro – ٹیم"]
    assert rig.call("GET", "/api/meetings/2026-10-29 14-05 Retro – ٹیم")[1]["entries"]
    assert rig.call("GET", "/api/meetings/live")[1]["meeting"] is None


def _refuse_as_windows_does_while_a_file_in_the_folder_is_open(self: Path, target: Path) -> None:
    raise PermissionError(errno.EACCES, "Access is denied", str(self), 5, str(target))


def test_a_name_that_a_saved_meeting_cant_get_is_refused_in_plain_words_and_stays_out_of_the_log(
    rig: MeetingRig, monkeypatch: pytest.MonkeyPatch, app_caplog: pytest.LogCaptureFixture,
) -> None:
    rig.saved_meeting("2026-10-16 20-20 Ops Onboarding", [("them", 0, 0.0, "Welcome aboard.")])
    monkeypatch.setattr(Path, "rename", _refuse_as_windows_does_while_a_file_in_the_folder_is_open)

    answer = rig.call("POST", "/api/meetings/2026-10-16 20-20 Ops Onboarding/name", {"name": "Salary talks – ٹیم"})

    assert answer == (400, {"error": (
        "Couldn't rename this meeting. Windows won't let Skryb use that file or folder. "
        "Close any program that has it open, or pick another folder."
    )})
    assert "2026-10-16 20-20 Ops Onboarding" in app_caplog.text and "Salary" not in app_caplog.text


def test_a_name_given_while_recording_that_the_folder_cant_get_stays_out_of_the_log(
    rig: MeetingRig, monkeypatch: pytest.MonkeyPatch, app_caplog: pytest.LogCaptureFixture,
) -> None:
    stream = rig.events()
    rig.call("POST", "/api/meetings/start")
    while stream.until("meeting")["type"] != "entry":
        pass
    rig.call("POST", "/api/meetings/2026-10-29 14-05/name", {"name": "Salary talks – ٹیم"})
    monkeypatch.setattr(Path, "rename", _refuse_as_windows_does_while_a_file_in_the_folder_is_open)

    rig.call("POST", "/api/meetings/stop")
    saved = stream.until("meeting")
    while saved["type"] != "saved":
        saved = stream.until("meeting")
    stream.close()

    assert saved == {"type": "saved", "id": "2026-10-29 14-05"}
    assert "the name it got while recording" in app_caplog.text and "Access is denied" in app_caplog.text
    assert "Salary" not in app_caplog.text


def test_the_last_name_given_while_recording_wins_and_a_blank_one_keeps_just_the_date(rig: MeetingRig) -> None:
    stream = rig.events()
    rig.call("POST", "/api/meetings/start")
    while stream.until("meeting")["type"] != "entry":
        pass
    stream.close()

    rig.call("POST", "/api/meetings/2026-10-29 14-05/name", {"name": "Retro"})
    rig.call("POST", "/api/meetings/2026-10-29 14-05/name", {"name": "   "})
    rig.call("POST", "/api/meetings/stop")

    assert _ids(rig) == ["2026-10-29 14-05"]


def test_the_meeting_just_recorded_can_be_renamed_and_its_speakers_named_in_the_new_folder(rig: MeetingRig) -> None:
    stream = rig.events()
    rig.call("POST", "/api/meetings/start")
    while stream.until("meeting")["type"] != "entry":
        pass
    rig.call("POST", "/api/meetings/stop")
    stream.close()

    _status, body = rig.call("POST", "/api/meetings/2026-10-29 14-05/name", {"name": "Retro"})
    assert rig.call("POST", f"/api/meetings/{body['id']}/rename", {"key": "them:0", "name": "Sana"})[0] == 204

    assert body["id"] == "2026-10-29 14-05 Retro"
    assert not (rig.root / "2026-10-29 14-05").exists()
    assert "**Sana**" in (rig.root / "2026-10-29 14-05 Retro" / "transcript.md").read_text(encoding="utf-8")


def test_the_same_video_dropped_twice_gives_each_meeting_its_own_thumbnail_listed_and_served_as_jpeg(
    rig: MeetingRig, tmp_path: Path,
) -> None:
    colours = iter([(38, 104, 150), (176, 112, 64)])
    _with_fake_file_reader(rig, lambda _path, _size: Image.new("RGB", (1920, 1080), next(colours)))
    video = tmp_path / "Weekly sync – ہفتہ وار.mp4"
    video.write_bytes(b"fake")

    _transcribe(rig, video)
    _transcribe(rig, video)

    meetings = rig.call("GET", "/api/meetings")[1]["meetings"]
    assert [(m["id"], m["has_thumbnail"]) for m in meetings] == [
        ("2026-10-29 14-05 Weekly sync – ہفتہ وار (2)", True), ("2026-10-29 14-05 Weekly sync – ہفتہ وار", True),
    ]
    pictures = []
    for meeting in meetings:
        status, content_type, jpeg = rig.fetch(f"/api/meetings/{meeting['id']}/thumbnail")
        assert (status, content_type) == (200, "image/jpeg")
        with Image.open(io.BytesIO(jpeg)) as picture:
            assert picture.format == "JPEG" and picture.size == (480, 270)
            pictures.append(picture.getpixel((240, 135)))
    assert pictures[0] != pictures[1]


def test_a_meeting_without_a_thumbnail_says_so_in_the_list_and_answers_404_at_its_thumbnail_address(
    rig: MeetingRig, tmp_path: Path,
) -> None:
    _with_fake_file_reader(rig, no_thumbnail)
    recording = tmp_path / "standup.mp3"
    recording.write_bytes(b"fake")
    rig.saved_meeting("2026-10-21 Harbor sailing plans", [("them", 0, 0.0, "Hi.")])

    _transcribe(rig, recording)

    meetings = rig.call("GET", "/api/meetings")[1]["meetings"]
    assert {m["id"]: m["has_thumbnail"] for m in meetings} == {
        "2026-10-29 14-05 standup": False, "2026-10-21 Harbor sailing plans": False,
    }
    for meeting in meetings:
        status, content_type, body = rig.fetch(f"/api/meetings/{meeting['id']}/thumbnail")
        assert (status, content_type) == (404, "application/json; charset=utf-8")
        assert json.loads(body) == {"error": "This meeting has no thumbnail."}


@pytest.mark.parametrize("meeting_id", ["", ".", "..", "missing", "vocabulary.txt", "..\\Meetings", "..\\..", "C:", "a/../.."])
def test_only_a_meeting_s_own_thumbnail_can_be_fetched(rig: MeetingRig, tmp_path: Path, meeting_id: str) -> None:
    rig.root.mkdir(parents=True)
    (rig.root / "vocabulary.txt").write_text("Northwind\n", encoding="utf-8")
    for decoy in (rig.root / "thumbnail.jpg", tmp_path / "thumbnail.jpg"):
        Image.new("RGB", (8, 8)).save(decoy, "JPEG")

    status, content_type, _body = rig.fetch(f"/api/meetings/{meeting_id}/thumbnail")

    assert status == 404 and content_type != "image/jpeg"




# -- playing a saved meeting --------------------------------------------------------------

_RATE = 16000
_PLAYED = "2026-10-16 20-20 Ops Onboarding"
_FIVE_SECONDS = 44 + 2 * 5 * _RATE
_STILL_RECORDING = "This meeting is still being recorded or transcribed. Stop it first."


def _write_track(folder: Path, track: str, audio: np.ndarray, rate: int = _RATE) -> None:
    import soundfile

    soundfile.write(folder / f"{track}.flac", audio, rate, format="FLAC")


def _wav(body: bytes) -> np.ndarray:
    import soundfile

    audio, rate = soundfile.read(io.BytesIO(body), dtype="float32")
    assert rate == _RATE
    return audio


def _two_sides(rig: MeetingRig) -> Path:
    """Five seconds; each side changes level every second, so a wrong offset or a missing side shows."""
    folder = rig.saved_meeting(_PLAYED, [("them", 0, 1.0, "Welcome aboard."), ("me", 0, 3.0, "Thanks.")])
    _write_track(folder, "them", np.repeat(np.array([0.1, 0.2, 0.3, 0.4, 0.5], np.float32), _RATE))
    _write_track(folder, "me", np.repeat(np.array([0.0, 0.01, 0.02, 0.03, 0.04], np.float32), _RATE))
    return folder


def test_the_whole_meeting_plays_as_one_wav_with_both_sides_mixed(rig: MeetingRig) -> None:
    _two_sides(rig)

    status, headers, body = rig.sound(_PLAYED)

    assert status == 200
    assert (headers["Content-Type"], headers["Accept-Ranges"]) == ("audio/wav", "bytes")
    assert int(headers["Content-Length"]) == len(body) == _FIVE_SECONDS
    audio = _wav(body)
    assert len(audio) == 5 * _RATE
    assert [float(audio[s * _RATE:(s + 1) * _RATE].mean()) for s in range(5)] == pytest.approx(
        [0.1, 0.21, 0.32, 0.43, 0.54], abs=2e-3,
    )


@pytest.mark.parametrize(("second", "level"), [(0.0, 0.1), (1.0, 0.21), (2.5, 0.32), (3.0, 0.43), (4.0, 0.54), (4.99994, 0.54)])
def test_byte_44_plus_two_for_every_sample_is_that_moment_of_the_meeting(rig: MeetingRig, second: float, level: float) -> None:
    _two_sides(rig)
    offset = 44 + 2 * int(second * _RATE)

    status, headers, body = rig.sound(_PLAYED, f"bytes={offset}-{offset + 1}")

    assert status == 206
    assert (headers["Content-Range"], headers["Content-Length"]) == (f"bytes {offset}-{offset + 1}/{_FIVE_SECONDS}", "2")
    assert struct.unpack("<h", body)[0] / 32768 == pytest.approx(level, abs=2e-3)


def test_the_first_44_bytes_are_a_wav_header_for_the_whole_meeting(rig: MeetingRig) -> None:
    _two_sides(rig)

    status, headers, body = rig.sound(_PLAYED, "bytes=0-43")

    assert status == 206 and headers["Content-Range"] == f"bytes 0-43/{_FIVE_SECONDS}"
    riff, riff_size, wave, fmt, fmt_size, pcm, channels, rate, byte_rate, block, bits, data, data_size = struct.unpack(
        "<4sI4s4sIHHIIHH4sI", body,
    )
    assert (riff, wave, fmt, data) == (b"RIFF", b"WAVE", b"fmt ", b"data")
    assert (riff_size, fmt_size, pcm, channels, rate, byte_rate, block, bits, data_size) == (
        _FIVE_SECONDS - 8, 16, 1, 1, _RATE, 2 * _RATE, 2, 16, 2 * 5 * _RATE,
    )


def test_any_range_is_exactly_those_bytes_of_the_whole_file(rig: MeetingRig) -> None:
    folder = rig.saved_meeting(_PLAYED, [("them", 0, 0.0, "Hi.")])
    # Every sample differs, and the sound is read in pieces of 32768 samples, so a misplaced byte shows.
    _write_track(folder, "them", (np.sin(np.arange(5 * _RATE) / 7) * 0.6).astype(np.float32))
    _write_track(folder, "me", (np.cos(np.arange(3 * _RATE) / 11) * 0.3).astype(np.float32))
    whole = rig.sound(_PLAYED)[2]
    piece = 44 + 2 * 32768
    me_ends = 44 + 2 * 3 * _RATE

    for first, last in [
        (0, 0), (1, 2), (43, 44), (45, 46), (piece - 1, piece + 2), (me_ends - 3, me_ends + 2),
        (1, _FIVE_SECONDS - 2), (_FIVE_SECONDS - 1, _FIVE_SECONDS - 1),
    ]:
        status, headers, body = rig.sound(_PLAYED, f"bytes={first}-{last}")
        assert (status, body) == (206, whole[first:last + 1])
        assert int(headers["Content-Length"]) == last - first + 1


def test_a_range_from_the_middle_runs_to_the_end(rig: MeetingRig) -> None:
    _two_sides(rig)
    whole = rig.sound(_PLAYED)[2]

    status, headers, body = rig.sound(_PLAYED, "bytes=80001-")

    assert status == 206 and headers["Content-Range"] == f"bytes 80001-{_FIVE_SECONDS - 1}/{_FIVE_SECONDS}"
    assert body == whole[80001:]


def test_a_range_running_past_the_end_stops_at_the_end(rig: MeetingRig) -> None:
    _two_sides(rig)
    whole = rig.sound(_PLAYED)[2]

    status, headers, body = rig.sound(_PLAYED, f"bytes=100-{_FIVE_SECONDS + 5000}")

    assert status == 206 and headers["Content-Range"] == f"bytes 100-{_FIVE_SECONDS - 1}/{_FIVE_SECONDS}"
    assert body == whole[100:]


@pytest.mark.parametrize("byte_range", [
    f"bytes={_FIVE_SECONDS}-", f"bytes={_FIVE_SECONDS}-{_FIVE_SECONDS + 10}", "bytes=900000000000-", "bytes=50-10",
])
def test_a_range_that_starts_past_the_end_is_refused_with_416(rig: MeetingRig, byte_range: str) -> None:
    _two_sides(rig)

    status, headers, _body = rig.sound(_PLAYED, byte_range)

    assert status == 416 and headers["Content-Range"] == f"bytes */{_FIVE_SECONDS}"


@pytest.mark.parametrize("byte_range", ["", "bytes=-500", "bytes=0-1,5-9", "items=0-5", "bytes=abc-", "bytes= 5-9"])
def test_a_range_of_a_kind_not_served_gets_the_whole_meeting(rig: MeetingRig, byte_range: str) -> None:
    _two_sides(rig)

    status, _headers, body = rig.sound(_PLAYED, byte_range)

    assert status == 200 and len(body) == _FIVE_SECONDS


@pytest.mark.parametrize(("me_seconds", "them_seconds"), [(1, 3), (3, 1)])
def test_a_side_that_ends_first_is_silence_for_the_rest_of_the_meeting(rig: MeetingRig, me_seconds: int, them_seconds: int) -> None:
    folder = rig.saved_meeting(_PLAYED, [("them", 0, 0.0, "Hi.")])
    _write_track(folder, "me", np.full(me_seconds * _RATE, 0.3, np.float32))
    _write_track(folder, "them", np.full(them_seconds * _RATE, 0.1, np.float32))

    audio = _wav(rig.sound(_PLAYED)[2])

    assert len(audio) == 3 * _RATE
    assert audio[:_RATE] == pytest.approx(0.4, abs=2e-3)
    assert audio[-_RATE:] == pytest.approx(0.3 if me_seconds > them_seconds else 0.1, abs=2e-3)


def test_a_side_that_recorded_nothing_leaves_the_other_to_play(rig: MeetingRig) -> None:
    folder = rig.saved_meeting(_PLAYED, [("them", 0, 0.0, "Hi.")])
    (folder / "me.flac").write_bytes(b"")
    _write_track(folder, "them", np.full(_RATE, 0.25, np.float32))

    audio = _wav(rig.sound(_PLAYED)[2])

    assert len(audio) == _RATE and audio == pytest.approx(0.25, abs=2e-3)


def _cut_off_by_a_crash(path: Path, seconds: int) -> None:
    """What is on disk while the recording is still open: a FLAC that doesn't say how long it is."""
    import soundfile

    with soundfile.SoundFile(path, "w", _RATE, 1, format="FLAC") as track:
        track.write(np.full(seconds * _RATE, 0.25, np.float32))
        track.flush()
        left = path.read_bytes()
    path.write_bytes(left)


@pytest.mark.skipif(sys.platform != "win32", reason="Media Foundation is part of Windows")
def test_a_recording_a_crash_cut_off_plays_up_to_where_it_stopped(rig: MeetingRig) -> None:
    folder = rig.saved_meeting(_PLAYED, [("them", 0, 0.0, "Hi.")])
    _cut_off_by_a_crash(folder / "them.flac", 3)

    status, _headers, body = rig.sound(_PLAYED)

    assert status == 200
    audio = _wav(body)
    assert 2 * _RATE < len(audio) <= 3 * _RATE and audio == pytest.approx(0.25, abs=2e-3)


@pytest.mark.skipif(sys.platform != "win32", reason="Media Foundation is part of Windows")
def test_a_meeting_a_crash_cut_off_mid_recording_is_as_long_as_what_plays_of_it(rig: MeetingRig) -> None:
    folder = _cut_short(rig)
    _cut_off_by_a_crash(folder / "them.flac", 57)

    seconds = rig.call("GET", f"/api/meetings/{folder.name}")[1]["seconds"]

    assert 56 < seconds <= 57 and len(_wav(rig.sound(folder.name)[2])) == pytest.approx(seconds * _RATE, abs=_RATE / 100)


@pytest.mark.skipif(sys.platform != "win32", reason="Media Foundation is part of Windows")
def test_a_recording_a_crash_left_without_any_sound_says_it_cant_be_played(rig: MeetingRig) -> None:
    folder = rig.saved_meeting(_PLAYED, [("them", 0, 0.0, "Hi.")])
    _cut_off_by_a_crash(folder / "them.flac", 0)

    status, _headers, _body = rig.sound(_PLAYED)

    assert status == 404


def test_two_loud_sides_together_are_held_at_full_scale_instead_of_wrapping_round(rig: MeetingRig) -> None:
    folder = rig.saved_meeting(_PLAYED, [("them", 0, 0.0, "Hi.")])
    _write_track(folder, "them", np.full(_RATE, 0.8, np.float32))
    _write_track(folder, "me", np.full(_RATE, 0.9, np.float32))

    audio = _wav(rig.sound(_PLAYED)[2])

    assert audio.max() == pytest.approx(1.0, abs=1e-3) and audio.min() > 0.99


@pytest.mark.parametrize("damage", [
    lambda folder: None,
    lambda folder: (folder / "them.flac").write_bytes(b""),
    lambda folder: (folder / "them.flac").write_bytes(b"not a flac at all"),
    lambda folder: (_write_track(folder, "them", np.zeros(_RATE, np.float32)), _write_track(folder, "me", np.zeros(_RATE, np.float32), 48000)),
], ids=["gone", "empty", "unreadable", "two-rates"])
def test_a_meeting_whose_recording_is_gone_or_unreadable_says_it_cant_be_played(
    rig: MeetingRig, damage: Callable[[Path], object],
) -> None:
    damage(rig.saved_meeting(_PLAYED, [("them", 0, 0.0, "Hi.")]))

    status, _headers, body = rig.sound(_PLAYED)

    assert status == 404 and json.loads(body)["error"] == "Couldn't play this meeting's recording."


@pytest.mark.parametrize("meeting_id", ["..", "missing", "vocabulary.txt"])
def test_only_meetings_in_the_meetings_folder_can_be_played(rig: MeetingRig, meeting_id: str) -> None:
    rig.root.mkdir(parents=True)
    (rig.root / "vocabulary.txt").write_text("Northwind\n", encoding="utf-8")

    assert rig.sound(meeting_id)[0] in (400, 404)


def test_the_sound_takes_the_token_in_its_address_since_an_audio_element_cant_send_a_header(
    rig: MeetingRig, app_caplog: pytest.LogCaptureFixture,
) -> None:
    app_caplog.set_level(logging.DEBUG, logger="skryb")
    _two_sides(rig)

    status, _headers, body = rig.sound(_PLAYED, "bytes=0-", token=rig.server.token)

    assert status == 206 and len(body) == _FIVE_SECONDS
    assert rig.sound(_PLAYED, token="not-" + rig.server.token)[0] == 401
    assert rig.sound(_PLAYED, token="")[0] == 401
    assert "audio.wav?token=***" in app_caplog.text and rig.server.token not in app_caplog.text


@pytest.mark.parametrize(("method", "path"), [
    ("GET", "/api/meetings"),
    ("GET", f"/api/meetings/{_PLAYED}"),
    ("POST", f"/api/meetings/{_PLAYED}/thumbnail"),
    ("GET", f"/api/meetings/{_PLAYED}/thumbnail/x"),
    ("POST", f"/api/meetings/{_PLAYED}/undo"),
    ("DELETE", f"/api/meetings/{_PLAYED}/lines/0"),
    ("POST", f"/api/meetings/{_PLAYED}/audio.wav"),
    ("GET", f"/api/meetings/{_PLAYED}/audio.wave"),
    ("GET", f"/api/meetings/{_PLAYED}/audio.wav/x"),
])
def test_a_token_in_the_address_is_refused_everywhere_but_media(rig: MeetingRig, method: str, path: str) -> None:
    folder = _two_sides(rig)
    request = urllib.request.Request(
        f"http://127.0.0.1:{rig.server.port}{urllib.request.quote(path)}?token={rig.server.token}", method=method,
    )

    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS)

    with refused.value:
        assert refused.value.code == 401
    assert len(Transcript.load(folder).entries) == 2


def test_a_meeting_thumbnail_accepts_the_token_in_the_address_for_img_tags(rig: MeetingRig) -> None:
    folder = _two_sides(rig)
    (folder / "thumbnail.jpg").write_bytes(b"\xff\xd8\xff\xe0test-jpeg")
    url = f"http://127.0.0.1:{rig.server.port}{urllib.request.quote(f'/api/meetings/{_PLAYED}/thumbnail')}?token={rig.server.token}"

    with urllib.request.urlopen(url, timeout=_TIMEOUT_SECONDS) as response:
        assert response.status == 200
        assert response.read() == b"\xff\xd8\xff\xe0test-jpeg"


def test_a_player_hanging_up_part_way_through_is_not_an_error(rig: MeetingRig, app_caplog: pytest.LogCaptureFixture) -> None:
    app_caplog.set_level(logging.DEBUG, logger="skryb")
    folder = rig.saved_meeting(_PLAYED, [("them", 0, 0.0, "Hi.")])
    _write_track(folder, "them", np.full(10 * 60 * _RATE, 0.2, np.float32))  # 19 MB as a WAV, far more than a socket holds
    connection = http.client.HTTPConnection("127.0.0.1", rig.server.port, timeout=_TIMEOUT_SECONDS)

    connection.request("GET", urllib.request.quote(f"/api/meetings/{_PLAYED}/audio.wav"),
                       headers={"Authorization": f"Bearer {rig.server.token}"})
    response = connection.getresponse()
    assert response.status == 200 and len(response.read(64 * 1024)) == 64 * 1024
    response.close()
    connection.close()

    deadline = time.monotonic() + _TIMEOUT_SECONDS
    while "the client stopped reading part way" not in app_caplog.text:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert [record for record in app_caplog.records if record.levelno >= logging.WARNING] == []


# -- correcting a saved meeting -----------------------------------------------------------

_LIVE = "2026-10-29 14-05"
_PLANNING = "2026-11-03 09-30 Quarterly planning – منصوبہ"
_LINES = [
    ("them", 0, 0.0, "Morning all, shall we start with the Kwik numbers?"),
    ("me", 0, 4.0, "Haan, Kwik ka dashboard ready hai."),
    ("them", 1, 8.0, "بكرة نروح السوق"),
    ("them", 0, 12.0, "“Kwik” looks good 🚀 — kwik, KWIK, Kwiker."),
    ("me", 0, 16.0, "Okay."),
    ("them", 1, 20.0, "Okay."),
]
_EVERY_CORRECTION = [
    ("POST", "lines/0/text", {"text": "Morning all."}),
    ("POST", "lines/0/revert", None),
    ("DELETE", "lines/0", None),
    ("POST", "lines/0/speaker", {"key": "new"}),
    ("POST", "lines/0/join", None),
    ("POST", "replace", {"find": "jump", "replace": "leap"}),
    ("POST", "speakers/merge", {"from": "them:0", "into": "me:0"}),
    ("POST", "undo", None),
]


def _planning(rig: MeetingRig) -> Path:
    return rig.saved_meeting(_PLANNING, _LINES)


def _at(path: str) -> str:
    return f"/api/meetings/{_PLANNING}/{path}"


def _until_a_line(rig: MeetingRig) -> None:
    stream = rig.events()
    rig.call("POST", "/api/meetings/start")
    while stream.until("meeting")["type"] != "entry":
        pass
    stream.close()


def test_correcting_a_line_answers_with_the_whole_transcript_and_saves_it(rig: MeetingRig) -> None:
    folder = _planning(rig)

    status, view = rig.call("POST", _at("lines/0/text"), {"text": "  Morning all, shall we start with the Quick numbers?  "})

    assert status == 200 and set(view) == {"folder", "started", "seconds", "names", "entries", "undoable"}
    assert view["undoable"] == 1
    line = view["entries"][0]
    assert {key: line[key] for key in ("text", "heard", "edited", "speaker_key", "key")} == {
        "text": "Morning all, shall we start with the Quick numbers?", "heard": _LINES[0][3], "edited": True,
        "speaker_key": "", "key": "them:0",
    }
    assert rig.call("GET", f"/api/meetings/{_PLANNING}") == (200, view)
    assert "start with the Quick numbers?" in (folder / "transcript.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(("method", "path", "body"), [
    ("POST", "lines/1/text", {"text": "Haan, Quick ka dashboard ready hai."}),
    ("DELETE", "lines/5", None),
    ("POST", "lines/3/speaker", {"key": "me:0"}),
    ("POST", "lines/3/speaker", {"key": "new"}),
    ("POST", "lines/4/join", None),
    ("POST", "replace", {"find": "kwik", "replace": "Quick"}),
    ("POST", "speakers/merge", {"from": "them:1", "into": "them:0"}),
])
def test_each_correction_changes_the_meeting_and_undo_takes_it_back(rig: MeetingRig, method: str, path: str, body: object) -> None:
    folder = _planning(rig)
    original = rig.call("GET", f"/api/meetings/{_PLANNING}")[1]

    status, changed = rig.call(method, _at(path), body)
    assert status == 200 and changed["undoable"] == 1
    assert {**changed, "undoable": 0, "changed": None} != {**original, "changed": None}
    status, undone = rig.call("POST", _at("undo"))

    assert (status, undone) == (200, original)
    assert [e.text for e in Transcript.load(folder).entries] == [line[3] for line in _LINES]


def test_a_corrected_line_goes_back_to_what_was_heard(rig: MeetingRig) -> None:
    _planning(rig)
    rig.call("POST", _at("lines/1/text"), {"text": "Haan, Quick ka dashboard ready hai."})

    status, view = rig.call("POST", _at("lines/1/revert"))

    assert status == 200
    assert {key: view["entries"][1][key] for key in ("text", "heard", "edited")} == {"text": _LINES[1][3], "heard": "", "edited": False}


def test_a_line_moved_to_a_new_speaker_gets_the_next_number(rig: MeetingRig) -> None:
    _planning(rig)

    status, view = rig.call("POST", _at("lines/3/speaker"), {"key": "new"})

    assert status == 200 and view["entries"][3]["key"] == "them:2" and view["names"]["them:2"] == "Speaker 3"


def test_replace_everywhere_says_how_many_lines_it_changed(rig: MeetingRig) -> None:
    _planning(rig)

    status, view = rig.call("POST", _at("replace"), {"find": "KWIK", "replace": "Quick"})
    assert (status, view["changed"], view["undoable"]) == (200, 3, 1)

    status, view = rig.call("POST", _at("replace"), {"find": "nowhere", "replace": "x"})
    assert (status, view["changed"], view["undoable"]) == (200, 0, 1)


def test_naming_a_speaker_is_a_step_undo_takes_back(rig: MeetingRig) -> None:
    _planning(rig)

    assert rig.call("POST", _at("rename"), {"key": "them:0", "name": "Tomas Reil"})[0] == 204
    assert rig.call("GET", f"/api/meetings/{_PLANNING}")[1]["undoable"] == 1
    status, view = rig.call("POST", _at("undo"))

    assert status == 200 and view["names"]["them:0"] == "Speaker 1" and view["undoable"] == 0


@pytest.mark.parametrize(("method", "path", "body", "status"), [
    ("POST", "lines/99/text", {"text": "Hi."}, 404),
    ("POST", "lines/abc/text", {"text": "Hi."}, 404),
    ("POST", "lines/-1/text", {"text": "Hi."}, 404),
    ("POST", f"lines/{'9' * 5000}/text", {"text": "Hi."}, 404),
    ("POST", "lines/0/text", {"text": "   "}, 400),
    ("POST", "lines/0/text", {"text": 5}, 400),
    ("POST", "lines/0/text", None, 400),
    ("POST", "lines/0/revert", None, 409),
    ("POST", "lines/99/revert", None, 404),
    ("DELETE", "lines/99", None, 404),
    ("POST", "lines/0/speaker", {"key": "them:9"}, 404),
    ("POST", "lines/0/speaker", {"key": "../me:0"}, 400),
    ("POST", "lines/0/speaker", {}, 400),
    ("POST", "lines/0/join", None, 409),
    ("POST", "lines/99/join", None, 404),
    ("POST", "replace", {"find": "  ", "replace": "x"}, 400),
    ("POST", "replace", {"find": "kwik"}, 400),
    ("POST", "replace", ["kwik", "Quick"], 400),
    ("POST", "speakers/merge", {"from": "them:0", "into": "them:0"}, 400),
    ("POST", "speakers/merge", {"from": "them:7", "into": "them:0"}, 400),
    ("POST", "speakers/merge", {"from": "them:0"}, 400),
    ("POST", "undo", None, 409),
])
def test_a_correction_that_cant_be_made_is_refused_and_changes_nothing(
    rig: MeetingRig, method: str, path: str, body: object, status: int,
) -> None:
    folder = _planning(rig)
    before = (folder / "transcript.json").read_bytes()

    answer = rig.call(method, _at(path), body)

    assert answer[0] == status and answer[1]["error"]
    assert (folder / "transcript.json").read_bytes() == before


@pytest.mark.parametrize(("method", "path", "body"), _EVERY_CORRECTION)
def test_a_correction_to_a_meeting_not_in_the_meetings_folder_is_refused(rig: MeetingRig, method: str, path: str, body: object) -> None:
    rig.root.mkdir(parents=True)

    assert rig.call(method, f"/api/meetings/missing/{path}", body)[0] == 404


def test_a_meeting_still_being_recorded_can_be_neither_played_nor_corrected(rig: MeetingRig) -> None:
    _until_a_line(rig)

    status, _headers, body = rig.sound(_LIVE)
    assert (status, json.loads(body)["error"]) == (409, _STILL_RECORDING)
    for method, path, correction in _EVERY_CORRECTION:
        status, answer = rig.call(method, f"/api/meetings/{_LIVE}/{path}", correction)
        assert (status, answer["error"]) == (409, _STILL_RECORDING)
    # Naming a speaker while they talk still works.
    assert rig.call("POST", f"/api/meetings/{_LIVE}/rename", {"key": "them:0", "name": "Ines Varga"})[0] == 204


def test_the_meeting_just_recorded_can_be_played_and_corrected_once_it_is_saved(rig: MeetingRig) -> None:
    _until_a_line(rig)
    rig.call("POST", "/api/meetings/stop")
    held = rig.recorder.live_session(_LIVE)
    assert held is not None and held.status == "Saved"

    status, headers, body = rig.sound(_LIVE)
    assert status == 200 and int(headers["Content-Length"]) == len(body) > 44
    status, view = rig.call("POST", f"/api/meetings/{_LIVE}/lines/0/text", {"text": "Right, let's begin."})

    assert status == 200 and view["entries"][0]["text"] == "Right, let's begin."
    assert held.transcript.entries[0].text == "Right, let's begin."
    assert Transcript.load(rig.root / _LIVE).entries[0].heard == "All right, let's jump in."


def test_an_edit_a_rename_and_english_arriving_together_on_a_saved_meeting_all_survive(rig: MeetingRig) -> None:
    folder = rig.saved_meeting("2026-10-16 Souq", [
        ("them", 0, 0.0, "وين المفاتيح؟"), ("me", 0, 3.0, "In the car."), ("them", 1, 6.0, "زين، بجيبها بكرة"),
    ])
    waiting: list[tuple[str, Callable[[Translation], None]]] = []
    rig.english = lambda line, done: waiting.append((line, done))

    assert rig.call("POST", "/api/meetings/2026-10-16 Souq/english") == (200, {"lines": 2})
    assert rig.call("POST", "/api/meetings/2026-10-16 Souq/lines/1/text", {"text": "In the blue car."})[0] == 200
    assert rig.call("POST", "/api/meetings/2026-10-16 Souq/rename", {"key": "them:1", "name": "Ines Varga"})[0] == 204
    for line, done in waiting:
        done(Translation(f"EN {line}", []))

    saved = Transcript.load(folder)
    assert [(e.text, e.english) for e in saved.entries] == [
        ("وين المفاتيح؟", "EN وين المفاتيح؟"), ("In the blue car.", ""), ("زين، بجيبها بكرة", "EN زين، بجيبها بكرة"),
    ]
    assert saved.names == {"them:1": "Ines Varga"}


def test_english_for_a_line_corrected_while_it_was_being_translated_is_dropped(rig: MeetingRig) -> None:
    folder = rig.saved_meeting("2026-10-16 Souq", [("them", 0, 0.0, "وين المفاتيح؟")])
    waiting: list[tuple[str, Callable[[Translation], None]]] = []
    rig.english = lambda line, done: waiting.append((line, done))

    rig.call("POST", "/api/meetings/2026-10-16 Souq/english")
    rig.call("POST", "/api/meetings/2026-10-16 Souq/lines/0/text", {"text": "وين مفاتيح السيارة؟"})
    for line, done in reversed(waiting):  # the English for the old words arrives last
        done(Translation(f"EN {line}", []))

    assert [line for line, _done in waiting] == ["وين المفاتيح؟", "وين مفاتيح السيارة؟"]
    assert Transcript.load(folder).entries[0].english == "EN وين مفاتيح السيارة؟"


def test_a_transcript_another_program_changed_is_read_again(rig: MeetingRig) -> None:
    folder = _planning(rig)
    rig.call("POST", _at("lines/0/text"), {"text": "Morning all."})

    other = Transcript.load(folder)
    other.rename("them:1", "Rafa Quint")
    later = (folder / "transcript.json").stat().st_mtime_ns + 1_000_000_000
    os.utime(folder / "transcript.json", ns=(later, later))
    status, view = rig.call("GET", f"/api/meetings/{_PLANNING}")

    assert status == 200 and view["names"]["them:1"] == "Rafa Quint" and view["entries"][0]["text"] == "Morning all."
    assert view["undoable"] == 0


def test_a_renamed_meeting_is_corrected_in_its_new_folder(rig: MeetingRig) -> None:
    _planning(rig)
    rig.call("POST", _at("lines/0/text"), {"text": "Morning all."})

    status, renamed = rig.call("POST", _at("name"), {"name": "Roadmap"})
    assert (status, renamed) == (200, {"id": "2026-11-03 09-30 Roadmap"})
    assert rig.call("POST", "/api/meetings/2026-11-03 09-30 Roadmap/lines/1/text", {"text": "Haan."})[0] == 200

    saved = Transcript.load(rig.root / "2026-11-03 09-30 Roadmap")
    assert [e.text for e in saved.entries[:2]] == ["Morning all.", "Haan."]
    assert rig.call("POST", _at("lines/2/text"), {"text": "Gone."})[0] == 404


def test_a_meeting_deleted_and_made_again_under_the_same_name_is_read_afresh(rig: MeetingRig) -> None:
    _planning(rig)
    rig.call("POST", _at("lines/0/text"), {"text": "Morning all."})

    assert rig.call("DELETE", f"/api/meetings/{_PLANNING}")[0] == 204
    rig.saved_meeting(_PLANNING, [("them", 0, 0.0, "A different meeting.")])
    view = rig.call("GET", f"/api/meetings/{_PLANNING}")[1]

    assert [e["text"] for e in view["entries"]] == ["A different meeting."] and view["undoable"] == 0
