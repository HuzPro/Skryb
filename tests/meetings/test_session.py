"""A whole meeting through the real session, on fake devices and fake models."""

import json
import os
import threading
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile

from skryb.meetings.capture import RATE
from skryb.meetings.session import Session
from skryb.meetings.transcript import Event
from skryb.people.terms import Term, update_people
from tests.fakes.locked_files import scan_new_files
from tests.meetings.fakes import PHRASES, FakeCapture, FakeModels, silence, talk, voice

_WAIT_SECONDS = 10.0
STARTED = datetime(2026, 10, 29, 14, 5)


def _run(
    tmp_path: Path, capture: FakeCapture, models: FakeModels, *, record_microphone: bool = True,
) -> tuple[Session, list[Event]]:
    events: list[Event] = []
    session = Session(
        tmp_path / "2026-10-29 14-05", STARTED,
        capture=capture, models=models, people=tmp_path / "people.json",
        publish=events.append, record_microphone=record_microphone,
    )
    session.start()
    assert capture.them.done.wait(_WAIT_SECONDS)
    session.stop()
    return session, events


def _saved(session: Session) -> dict[str, object]:
    return json.loads((session.folder / "transcript.json").read_text(encoding="utf-8"))


def _call() -> FakeCapture:
    """Two remote voices taking turns, and the user answering between them."""
    them = np.concatenate([voice(0, 3), silence(2.5), voice(1, 2.5), silence(1)])
    me = np.concatenate([silence(3.5), voice(2, 1.5), silence(4)])
    return FakeCapture(them, me)


def test_a_meeting_writes_each_voice_as_its_own_speaker_and_the_microphone_as_me(tmp_path: Path) -> None:
    session, _events = _run(tmp_path, _call(), FakeModels())

    saved = _saved(session)
    lines = [(e["track"], e["speaker"], e["text"]) for e in saved["entries"]]  # type: ignore[index]
    assert lines == [("them", 0, PHRASES[0]), ("me", 0, PHRASES[2]), ("them", 1, PHRASES[1])]
    assert saved["names"] == {"me:0": "Me", "them:0": "Speaker 1", "them:1": "Speaker 2"}
    assert saved["started"] == "2026-10-29T14:05:00"
    markdown = (session.folder / "transcript.md").read_text(encoding="utf-8")
    assert markdown.startswith("# Meeting 2026-10-29 14:05")
    assert "**Me** [00:00:03]" in markdown


def test_a_virus_scanner_that_looks_at_every_file_just_written_doesnt_stop_a_meeting_from_being_written_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scan_new_files(monkeypatch)

    session, _events = _run(tmp_path, _call(), FakeModels())

    assert session.warning is None
    assert [e["text"] for e in _saved(session)["entries"]] == [PHRASES[0], PHRASES[2], PHRASES[1]]  # type: ignore[index]


def test_when_both_sides_talk_on_without_a_pause_each_is_cut_where_they_draw_breath(tmp_path: Path) -> None:
    them, me = talk(1, 20, breaths=(15.3,)), talk(2, 20, breaths=(16.6,))
    models = FakeModels()
    heard: dict[bool, list[np.ndarray]] = {True: [], False: []}
    models.transcribe = lambda audio, _context: heard[bool(audio.max() > 0.5)].append(audio) or ""

    _run(tmp_path, FakeCapture(them, me), models)

    for pieces, breath in ((heard[False], 15.3), (heard[True], 16.6)):
        assert len(pieces) == 2 and breath < len(pieces[0]) / RATE <= breath + 0.216
    np.testing.assert_array_equal(np.concatenate(heard[False]), them)
    np.testing.assert_array_equal(np.concatenate(heard[True]), me)


def test_both_tracks_are_saved_as_16k_flac_as_long_as_the_meeting(tmp_path: Path) -> None:
    session, _events = _run(tmp_path, _call(), FakeModels())

    for track in ("them", "me"):
        audio, rate = soundfile.read(session.folder / f"{track}.flac", dtype="float32")
        assert rate == RATE
        assert len(audio) == 9 * RATE
    them, _rate = soundfile.read(session.folder / "them.flac", dtype="float32")
    assert abs(them[RATE] - 0.2) < 1e-3


def test_a_meeting_is_as_long_as_its_recording_with_the_quiet_after_the_last_line(tmp_path: Path) -> None:
    capture = FakeCapture(np.concatenate([voice(0, 2), silence(9)]), silence(12))

    session, events = _run(tmp_path, capture, FakeModels())

    assert max(entry.end for entry in session.transcript.entries) < 3
    assert _saved(session)["seconds"] == 12.0  # the longer of its two tracks
    stopped = [event["seconds"] for event in events if event["type"] == "status" and event["status"] in ("Finishing", "Saved")]
    assert len(stopped) >= 2 and {*stopped, session.state()["seconds"]} == {12.0}


def test_the_window_hears_the_status_change_from_loading_to_recording_to_saved(tmp_path: Path) -> None:
    _session, events = _run(tmp_path, _call(), FakeModels())

    statuses = [e["status"] for e in events if e["type"] == "status"]
    assert statuses[0] in ("Recording", "Loading models")
    assert "Loading models" in statuses
    assert statuses[-2:] == ["Finishing", "Saved"]
    assert all(e["id"] == "2026-10-29 14-05" for e in events)
    assert {e["type"] for e in events} >= {"status", "entry"}


def test_stopping_waits_for_every_line_already_heard_and_then_lets_go_of_the_models(tmp_path: Path) -> None:
    capture = _call()
    models = FakeModels()

    session, _events = _run(tmp_path, capture, models)

    assert len(session.transcript.entries) == 3
    assert models.released == 1
    assert models.speakers is not None and models.speakers.finished
    assert capture.stopped.is_set()


def test_the_microphones_speech_detection_loads_after_the_speaker_models_never_beside_them(tmp_path: Path) -> None:
    models = FakeModels()

    session, _events = _run(tmp_path, _call(), models)

    assert models.loaded == ["speaker labels", "speech detection"]
    assert any(e.track == "me" for e in session.transcript.entries)


def test_with_the_microphone_off_only_the_speakers_are_recorded(tmp_path: Path) -> None:
    models = FakeModels()

    session, _events = _run(tmp_path, _call(), models, record_microphone=False)

    assert not (session.folder / "me.flac").exists()
    assert models.voice_asked == 0
    assert {e.track for e in session.transcript.entries} == {"them"}
    assert session.warning is None


def test_every_clip_is_handed_the_people_and_terms_list(tmp_path: Path) -> None:
    update_people(tmp_path / "people.json", lambda people: replace(people, terms=(Term("Northwind"), Term("BRIGHTLINE"))))
    them = np.concatenate([voice(0, 3), silence(1), voice(1, 1), silence(1)])
    models = FakeModels()

    _run(tmp_path, FakeCapture(them), models, record_microphone=False)

    assert models.told == [["Northwind", "BRIGHTLINE"]] * 2


def test_a_heard_as_spelling_is_written_the_entrys_way(tmp_path: Path) -> None:
    update_people(tmp_path / "people.json", lambda people: replace(people, terms=(Term("NORTHWYND", heard_as=("north wind",)),)))
    them = np.concatenate([voice(0, 3), silence(1)])

    session, _events = _run(tmp_path, FakeCapture(them), FakeModels(["Is North Wind ready? By the way, northwinds."]), record_microphone=False)

    assert [e.text for e in session.transcript.entries] == ["Is NORTHWYND ready? By the way, northwinds."]


def test_when_speech_to_text_fails_the_audio_is_still_saved_and_the_window_is_told(tmp_path: Path) -> None:
    models = FakeModels(fails=RuntimeError("HIP out of memory. Tried to allocate 20.00 MiB."))

    session, events = _run(tmp_path, _call(), models)

    assert (session.folder / "them.flac").is_file()
    warnings = [e["warning"] for e in events if e["type"] == "status" and e["warning"]]
    assert warnings[-1] == (
        "Skryb stopped writing this meeting down, but it's still recording the sound. There isn't enough graphics memory. "
        "Close a game or another program that uses it, then try again."
    )
    assert models.released == 1
    assert session.transcript.entries == []


@pytest.mark.parametrize("tries", [1, 2, 3])
def test_lines_said_while_another_program_has_the_models_memory_are_written_once_it_is_free(tmp_path: Path, tries: int) -> None:
    session, events = _run(tmp_path, _call(), FakeModels(missing=tries))

    assert [(e.track, e.text) for e in session.transcript.entries] == [("them", PHRASES[0]), ("me", PHRASES[2]), ("them", PHRASES[1])]
    assert session.status == "Saved"
    assert [e["warning"] for e in events if e["type"] == "status" and e["warning"]] == []


def test_a_meeting_whose_model_never_comes_back_keeps_its_sound_and_says_that_its_end_has_no_text(tmp_path: Path) -> None:
    models = FakeModels(missing=float("inf"))

    session, _events = _run(tmp_path, _call(), models)

    assert session.status == "Saved"
    assert session.warning == "Skryb couldn't write down the end of this meeting. Not enough graphics memory."
    assert session.transcript.entries == []
    assert models.released == 1
    assert soundfile.info(session.folder / "them.flac").frames == 9 * RATE


@pytest.mark.parametrize("after_it", [[], [silence(2.5), voice(0, 3)]])
def test_an_error_in_a_line_still_to_write_when_the_meeting_is_stopped_ends_it_all_the_same(
    tmp_path: Path, after_it: list[np.ndarray],
) -> None:
    class FailsOnceStopped(FakeModels):
        def transcribe(self, audio: np.ndarray, terms: Sequence[Term]) -> str:
            if self.told:
                assert session._stopping.wait(_WAIT_SECONDS)
                raise RuntimeError("The graphics driver was reset.")
            return super().transcribe(audio, terms)

    # With nothing after it, the second voice's line is only cut when the meeting is stopped.
    capture = FakeCapture(np.concatenate([voice(0, 3), silence(2.5), voice(1, 2.5), *after_it]))
    session = Session(
        tmp_path / "2026-10-29 14-05", STARTED, capture=capture, models=FailsOnceStopped(), people=tmp_path / "people.json",
        publish=lambda _event: None, record_microphone=False,
    )
    session.start()
    assert capture.them.done.wait(_WAIT_SECONDS)
    stopping = threading.Thread(target=session.stop, daemon=True)
    stopping.start()
    stopping.join(_WAIT_SECONDS)

    assert not stopping.is_alive()
    assert [e.text for e in session.transcript.entries] == [PHRASES[0]]
    assert session.warning == "Skryb couldn't write down the end of this meeting. The graphics driver was reset."


def test_a_warning_from_the_models_reaches_the_window(tmp_path: Path) -> None:
    models = FakeModels(warning="No GPU found, so speakers are not told apart.")

    session, _events = _run(tmp_path, _call(), models)

    assert session.warning == "No GPU found, so speakers are not told apart."


@pytest.mark.parametrize("tries", [0, 3])  # with three every line waits until the recording has ended
def test_when_the_processor_takes_over_during_a_meeting_the_window_is_told_even_if_that_was_for_its_last_lines(tmp_path: Path, tries: int) -> None:
    took_over = "Your graphics card couldn't run the model, so your processor took over. There isn't enough graphics memory."

    session, events = _run(tmp_path, _call(), FakeModels(missing=tries, news=took_over))

    told = [e for e in events if e["type"] == "status" and e["warning"]]
    assert told[0]["warning"] == session.warning == took_over
    assert len(session.transcript.entries) == 3


def test_when_nothing_can_be_recorded_no_meeting_folder_is_left_behind(tmp_path: Path) -> None:
    session = Session(
        tmp_path / "2026-10-29 14-05", STARTED,
        capture=FakeCapture(silence(1), fails=RuntimeError("No speaker output found to record.")),
        models=FakeModels(), people=tmp_path / "people.json", publish=lambda _event: None,
    )

    with pytest.raises(RuntimeError, match="No speaker output"):
        session.start()

    assert not session.folder.exists()


def test_quitting_mid_meeting_closes_the_audio_files_and_keeps_the_lines_so_far(tmp_path: Path) -> None:
    capture = FakeCapture(np.concatenate([voice(0, 2), silence(1)] * 20))
    session = Session(
        tmp_path / "2026-10-29 14-05", STARTED,
        capture=capture, models=FakeModels(), people=tmp_path / "people.json", publish=lambda _event: None,
    )
    session.start()

    session.close_quickly()

    assert capture.stopped.wait(_WAIT_SECONDS)
    audio, _rate = soundfile.read(session.folder / "them.flac", dtype="float32")
    assert len(audio) > 0


def test_quitting_mid_meeting_leaves_both_files_with_every_line_so_far(tmp_path: Path) -> None:
    three_lines = threading.Event()
    heard: list[Event] = []

    def publish(event: Event) -> None:
        heard.extend([event] if event["type"] == "entry" else [])
        if len(heard) >= 3:
            three_lines.set()

    session = Session(
        tmp_path / "2026-10-29 14-05", STARTED,
        capture=FakeCapture(np.concatenate([voice(0, 2), silence(1), voice(1, 2), silence(1)] * 3)),
        models=FakeModels(), people=tmp_path / "people.json", publish=publish,
    )
    session.start()
    assert three_lines.wait(_WAIT_SECONDS)

    session.close_quickly()

    session._threads[1].join(_WAIT_SECONDS)  # a line in flight may still come
    lines = [entry.text for entry in session.transcript.entries]
    assert len(lines) >= 3
    assert [entry["text"] for entry in _saved(session)["entries"]] == lines  # type: ignore[index]
    markdown = (session.folder / "transcript.md").read_text(encoding="utf-8")
    assert [line for line in markdown.splitlines() if line in PHRASES] == lines
    assert not list(session.folder.glob("*.jsonl"))
    recorded = soundfile.info(session.folder / "them.flac").duration
    assert _saved(session)["seconds"] == pytest.approx(recorded, abs=1.0)  # a second a read, and quitting waits for one


def test_every_line_of_a_meeting_is_on_the_disk_itself_before_the_next_is_transcribed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    happened: list[str] = []

    class Watched(FakeModels):
        def transcribe(self, audio: np.ndarray, terms: Sequence[Term]) -> str:
            happened.append("transcribed")
            return super().transcribe(audio, terms)

    monkeypatch.setattr(os, "fsync", lambda _file: happened.append("on the disk"))

    _run(tmp_path, _call(), Watched())

    assert happened.count("transcribed") == 3
    assert ("transcribed", "transcribed") not in zip(happened, happened[1:], strict=False)
