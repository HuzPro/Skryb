"""Correcting a saved meeting's transcript by hand: words, speakers, joins, replace everywhere and undo."""

import json
import os
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest

from skryb.core import text_file
from skryb.meetings.segmenter import Segment
from skryb.meetings.storage import list_meetings
from skryb.meetings.transcript import EditRefused, Entry, Transcript
from skryb.translation.translator import Translation

LINES = [
    ("them", 0, 0.0, "Morning all, shall we start with the Kwik numbers?"),
    ("me", 0, 4.0, "Haan, Kwik ka dashboard ready hai."),
    ("them", 1, 8.0, "بكرة نروح السوق"),
    ("them", 0, 12.0, "“Kwik” looks good 🚀 — kwik, KWIK, Kwiker."),
    ("me", 0, 16.0, "Okay."),
    ("them", 1, 20.0, "Okay."),
]


def meeting(folder: Path, lines: list[tuple[str, int, float, str]] = LINES) -> Transcript:
    transcript = Transcript(folder, datetime(2026, 11, 3, 9, 30))
    for track, speaker, start, text in lines:
        transcript.add(track, Segment(start, start + 2.0, speaker), text)
    return transcript


def saved(folder: Path) -> dict:
    return json.loads((folder / "transcript.json").read_text(encoding="utf-8"))


def markdown(folder: Path) -> str:
    return (folder / "transcript.md").read_text(encoding="utf-8")


class Sent:
    """Lines handed over for English, answered one at a time by ``answer``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Callable[[Translation], None]]] = []

    def __call__(self, line: str, done: Callable[[Translation], None]) -> None:
        self.calls.append((line, done))

    def answer(self, index: int) -> None:
        line, done = self.calls[index]
        done(Translation(f"EN {line}", [(word, f"g:{word}") for word in line.split()]))


# -- words ------------------------------------------------------------------------


def test_an_edited_line_keeps_what_was_first_heard(tmp_path: Path) -> None:
    t = meeting(tmp_path)

    t.edit(0, "Morning all, shall we start with the Quick numbers?")
    t.edit(0, "  Morning all — start with the Quick numbers?  ")

    line = t.entries[0]
    assert (line.text, line.heard, line.edited) == ("Morning all — start with the Quick numbers?", LINES[0][3], True)
    on_disk = saved(tmp_path)["entries"][0]
    assert (on_disk["heard"], on_disk["edited"]) == (LINES[0][3], True)
    assert "Morning all — start with the Quick numbers?" in markdown(tmp_path)
    assert LINES[0][3] not in markdown(tmp_path)


def test_words_put_back_as_first_heard_read_as_never_changed(tmp_path: Path) -> None:
    t = meeting(tmp_path)

    t.edit(1, "Haan, Quick ka dashboard ready hai.")
    t.edit(1, LINES[1][3])

    assert (t.entries[1].text, t.entries[1].heard, t.entries[1].edited) == (LINES[1][3], "", False)


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_a_blank_line_is_refused_and_nothing_changes(tmp_path: Path, text: str) -> None:
    t = meeting(tmp_path)
    before = (tmp_path / "transcript.json").read_bytes()

    with pytest.raises(ValueError):
        t.edit(2, text)

    assert (tmp_path / "transcript.json").read_bytes() == before
    assert t.view()["undoable"] == 0


@pytest.mark.parametrize("change", [
    lambda t, line: t.edit(line, "Hello."),
    lambda t, line: t.revert(line),
    lambda t, line: t.delete(line),
    lambda t, line: t.move(line, "me:0"),
    lambda t, line: t.join(line),
], ids=["edit", "revert", "delete", "move", "join"])
@pytest.mark.parametrize("line", [6, 99, -1])
def test_a_line_not_in_the_meeting_is_refused(tmp_path: Path, change: Callable[[Transcript, int], None], line: int) -> None:
    t = meeting(tmp_path)

    with pytest.raises(LookupError):
        change(t, line)

    assert len(t.entries) == 6 and t.view()["undoable"] == 0


def test_revert_puts_back_the_words_first_heard(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    t.edit(3, "“Quick” looks good 🚀")

    t.revert(3)

    assert (t.entries[3].text, t.entries[3].heard, t.entries[3].edited) == (LINES[3][3], "", False)
    assert saved(tmp_path)["entries"][3]["text"] == LINES[3][3]


def test_a_line_never_changed_cant_be_reverted(tmp_path: Path) -> None:
    t = meeting(tmp_path)

    with pytest.raises(EditRefused):
        t.revert(0)


def test_the_first_and_the_last_line_can_be_deleted(tmp_path: Path) -> None:
    t = meeting(tmp_path)

    t.delete(0)
    t.delete(5)

    assert [e.id for e in t.entries] == [1, 2, 3, 4]
    assert [e["id"] for e in saved(tmp_path)["entries"]] == [1, 2, 3, 4]


def test_deleting_every_line_leaves_an_empty_meeting(tmp_path: Path) -> None:
    t = meeting(tmp_path)

    for line in range(6):
        t.delete(line)

    assert t.entries == [] and saved(tmp_path)["entries"] == []


# -- speakers ---------------------------------------------------------------------


def test_a_line_moves_from_a_remote_speaker_to_me_and_back(tmp_path: Path) -> None:
    t = meeting(tmp_path)

    t.move(3, "me:0")

    moved = t.entries[3]
    assert (moved.key, moved.speaker_key, moved.track, moved.speaker) == ("me:0", "me:0", "them", 0)
    assert "**Me** [00:00:12]\n“Kwik” looks good" in markdown(tmp_path)
    t.move(3, "them:0")
    assert (t.entries[3].key, t.entries[3].speaker_key) == ("them:0", "")


def test_a_microphone_line_moves_to_a_remote_speaker(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    t.rename("them:1", "Ines Varga")

    t.move(4, "them:1")

    assert t.entries[4].key == "them:1"
    assert "**Ines Varga** [00:00:16]\nOkay.\nOkay." in markdown(tmp_path)


def test_any_line_can_move_to_me_even_when_the_microphone_was_off(tmp_path: Path) -> None:
    t = meeting(tmp_path, [line for line in LINES if line[0] == "them"])

    t.move(0, "me:0")

    assert t.entries[0].key == "me:0"


def test_a_new_speaker_takes_the_lowest_number_no_line_or_name_uses(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    t.rename("them:2", "Rafa Quint")  # named, though no line is theirs

    t.move(5, "new")
    t.move(2, "new")

    assert [t.entries[5].key, t.entries[2].key] == ["them:3", "them:4"]
    assert t.name_view()["them:3"] == "Speaker 4"
    assert "them:1" not in t.name_view()


@pytest.mark.parametrize("key", ["them:7", "me:1"])
def test_a_line_cant_move_to_a_speaker_not_in_the_meeting(tmp_path: Path, key: str) -> None:
    t = meeting(tmp_path)

    with pytest.raises(LookupError):
        t.move(0, key)


def test_merging_a_speaker_gives_all_their_lines_to_another_and_drops_their_name(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    t.rename("them:0", "Tomas Reil")
    t.rename("them:1", "Ines Varga")

    t.merge("them:1", "them:0")

    assert [e.key for e in t.entries] == ["them:0", "me:0", "them:0", "them:0", "me:0", "them:0"]
    assert t.names == {"them:0": "Tomas Reil"}
    assert "Ines Varga" not in markdown(tmp_path) and "them:1" not in saved(tmp_path)["names"]


def test_a_line_merged_back_into_the_speaker_it_was_heard_as_loses_its_mark(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    t.move(0, "them:1")

    t.merge("them:1", "them:0")

    assert (t.entries[0].speaker_key, t.entries[2].speaker_key) == ("", "them:0")


def test_merging_a_remote_speaker_into_me(tmp_path: Path) -> None:
    t = meeting(tmp_path)

    t.merge("them:1", "me:0")

    assert [e.key for e in t.entries] == ["them:0", "me:0", "me:0", "them:0", "me:0", "me:0"]


@pytest.mark.parametrize(("source", "target"), [
    ("them:0", "them:0"), ("them:9", "them:0"), ("them:0", "them:9"), ("radio:0", "them:0"), ("", "them:0"),
])
def test_merging_a_speaker_with_itself_or_one_not_in_the_meeting_is_refused(tmp_path: Path, source: str, target: str) -> None:
    t = meeting(tmp_path)

    with pytest.raises(ValueError):
        t.merge(source, target)

    assert t.view()["undoable"] == 0


# -- joining ----------------------------------------------------------------------


def test_joining_puts_a_line_on_the_end_of_the_line_above_whoever_said_it(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    t.edit(1, "Haan, Quick ka dashboard ready hai.")

    t.join(2)

    above = t.entries[1]
    assert [e.id for e in t.entries] == [0, 1, 3, 4, 5]
    assert above.text == "Haan, Quick ka dashboard ready hai. بكرة نروح السوق"
    assert above.heard == "Haan, Kwik ka dashboard ready hai. بكرة نروح السوق"
    assert (above.key, above.start, above.end, above.edited) == ("me:0", 4.0, 10.0, True)


def test_the_last_line_joins_onto_a_line_saying_the_same(tmp_path: Path) -> None:
    t = meeting(tmp_path)

    t.join(5)

    assert (t.entries[-1].id, t.entries[-1].text, t.entries[-1].end) == (4, "Okay. Okay.", 22.0)


def test_the_first_line_has_nothing_above_to_join_onto(tmp_path: Path) -> None:
    t = meeting(tmp_path)

    with pytest.raises(EditRefused):
        t.join(0)


# -- replace everywhere -----------------------------------------------------------


def test_replace_everywhere_swaps_whole_words_in_any_case_and_marks_each_line(tmp_path: Path) -> None:
    t = meeting(tmp_path)

    changed = t.replace("kwik", "Quick")

    assert changed == 3
    assert [e.text for e in t.entries] == [
        "Morning all, shall we start with the Quick numbers?",
        "Haan, Quick ka dashboard ready hai.",
        "بكرة نروح السوق",
        "“Quick” looks good 🚀 — Quick, Quick, Kwiker.",
        "Okay.",
        "Okay.",
    ]
    assert [e.heard for e in t.entries] == [LINES[0][3], LINES[1][3], "", LINES[3][3], "", ""]
    assert [e.edited for e in t.entries] == [True, True, False, True, False, False]


@pytest.mark.parametrize(("text", "find", "replacement", "after"), [
    ("بكرة نروح السوق", "السوق", "the souk", "بكرة نروح the souk"),
    ("We ship C++ and C++17.", "C++", "Rust", "We ship Rust and C++17."),
    ("Price is $5 not $50.", "$5", "$6", "Price is $6 not $50."),
    ("It’s “done” 🎉 and done-ish", "DONE", "finished", "It’s “finished” 🎉 and finished-ish"),
    ("Haan haan theek hai", "haan", "", "theek hai"),
    ("Send it to group one", "group one", r"group \1", r"Send it to group \1"),
    ("Okay okay okay.", " okay ", "fine", "fine fine fine."),
])
def test_replace_everywhere_with_unicode_symbols_and_blanks(
    tmp_path: Path, text: str, find: str, replacement: str, after: str,
) -> None:
    t = meeting(tmp_path, [("them", 0, 0.0, text)])

    assert t.replace(find, replacement) == 1
    assert t.entries[0].text == after


def test_a_replacement_that_would_leave_a_line_blank_leaves_it_alone(tmp_path: Path) -> None:
    t = meeting(tmp_path, [("them", 0, 0.0, "Um"), ("me", 0, 5.0, "Um, okay.")])

    assert t.replace("um", "") == 1
    assert [e.text for e in t.entries] == ["Um", ", okay."]


@pytest.mark.parametrize("find", ["", "   "])
def test_replacing_nothing_is_refused(tmp_path: Path, find: str) -> None:
    with pytest.raises(ValueError):
        meeting(tmp_path).replace(find, "x")


# -- undo -------------------------------------------------------------------------


CHANGES = {
    "edit": (lambda t: None, lambda t: t.edit(0, "Morning all.")),
    "revert": (lambda t: t.edit(1, "Haan."), lambda t: t.revert(1)),
    "delete": (lambda t: None, lambda t: t.delete(5)),
    "move": (lambda t: None, lambda t: t.move(3, "new")),
    "join": (lambda t: None, lambda t: t.join(4)),
    "replace": (lambda t: None, lambda t: t.replace("okay", "Fine")),
    "merge": (lambda t: t.rename("them:1", "Ines Varga"), lambda t: t.merge("them:1", "them:0")),
    "rename": (lambda t: None, lambda t: t.rename("them:0", "Tomas Reil")),
}


@pytest.mark.parametrize(("prepare", "change"), CHANGES.values(), ids=CHANGES.keys())
def test_undo_puts_back_the_lines_names_and_files_as_before_each_kind_of_change(
    tmp_path: Path, prepare: Callable[[Transcript], None], change: Callable[[Transcript], None],
) -> None:
    t = meeting(tmp_path)
    prepare(t)
    steps = t.view()["undoable"]
    before = ({k: v for k, v in t.view().items() if k != "undoable"}, saved(tmp_path), markdown(tmp_path))

    change(t)
    assert t.view()["undoable"] == steps + 1
    t.undo()

    assert ({k: v for k, v in t.view().items() if k != "undoable"}, saved(tmp_path), markdown(tmp_path)) == before
    assert t.view()["undoable"] == steps


@pytest.mark.parametrize(("prepare", "change"), [
    *CHANGES.values(), (lambda t: t.edit(0, "Morning all."), lambda t: t.undo()),
], ids=[*CHANGES.keys(), "undo"])
def test_a_change_that_cant_be_saved_is_none_and_can_be_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepare: Callable[[Transcript], None], change: Callable[[Transcript], None],
) -> None:
    def refuse(_source: Path, target: Path) -> None:
        raise PermissionError(13, "The process cannot access the file", str(target))

    t = meeting(tmp_path)
    prepare(t)
    before = (t.view(), saved(tmp_path), markdown(tmp_path))
    with monkeypatch.context() as in_use, pytest.raises(PermissionError):
        in_use.setattr(text_file, "_RETRY_SECONDS", 0)
        in_use.setattr(os, "replace", refuse)
        change(t)
    assert (t.view(), saved(tmp_path), markdown(tmp_path)) == before

    change(t)

    assert Transcript.load(tmp_path).entries == t.entries
    assert (t.view(), saved(tmp_path), markdown(tmp_path)) != before


def test_undo_takes_back_one_change_at_a_time_then_says_there_is_nothing_left(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    t.edit(0, "First.")
    t.delete(1)
    t.rename("them:0", "Tomas Reil")

    t.undo()
    assert t.names == {} and len(t.entries) == 5
    t.undo()
    assert len(t.entries) == 6 and t.entries[0].text == "First."
    t.undo()
    assert t.entries[0].text == LINES[0][3]
    with pytest.raises(EditRefused, match="Nothing to undo."):
        t.undo()


def test_undo_remembers_the_last_fifty_changes(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    for n in range(60):
        t.edit(0, f"Version {n}.")

    assert t.view()["undoable"] == 50
    for _ in range(50):
        t.undo()
    assert t.entries[0].text == "Version 9."
    with pytest.raises(EditRefused):
        t.undo()


def test_a_change_that_changes_nothing_is_not_a_step_to_undo_and_writes_nothing(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    os.utime(tmp_path / "transcript.json", ns=(1_000_000_000, 1_000_000_000))

    t.edit(0, f"  {LINES[0][3]} ")
    assert t.replace("nowhere", "x") == 0
    t.move(0, "them:0")
    t.rename("them:0", "Speaker 1")

    assert t.view()["undoable"] == 0
    assert (tmp_path / "transcript.json").stat().st_mtime_ns == 1_000_000_000


def test_a_line_heard_live_clears_what_can_be_undone(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    t.rename("them:0", "Tomas Reil")

    t.add("them", Segment(30.0, 32.0, 0), "One more thing.")

    assert t.view()["undoable"] == 0
    with pytest.raises(EditRefused):
        t.undo()
    assert t.entries[-1].text == "One more thing."


# -- English ----------------------------------------------------------------------


def test_english_for_words_a_line_no_longer_has_is_dropped(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    sent = Sent()
    assert t.request_english(sent) == 1

    t.edit(2, "بكرة نروح المول")
    sent.answer(0)
    assert (t.entries[2].english, t.entries[2].words) == ("", [])
    sent.answer(1)

    assert [line for line, _done in sent.calls] == ["بكرة نروح السوق", "بكرة نروح المول"]
    assert t.entries[2].english == "EN بكرة نروح المول"
    assert saved(tmp_path)["entries"][2]["english"] == "EN بكرة نروح المول"


def test_changed_words_lose_their_english_which_is_asked_for_again_only_while_show_english_is_on(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    sent = Sent()
    t.request_english(sent)
    sent.answer(0)
    t.english = None

    t.edit(2, "بكرة نروح المول")
    assert (t.entries[2].english, t.entries[2].words, len(sent.calls)) == ("", [], 1)

    t.english = sent
    t.edit(0, "Morning all.")  # no Arabic: nothing to ask for
    t.join(2)
    assert [line for line, _done in sent.calls] == ["بكرة نروح السوق", "Haan, Kwik ka dashboard ready hai. بكرة نروح المول"]


def test_undo_brings_back_the_english_a_line_had(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    sent = Sent()
    t.request_english(sent)
    sent.answer(0)

    t.replace("السوق", "المول")
    t.undo()

    assert t.entries[2].english == "EN بكرة نروح السوق"
    sent.answer(1)  # the English asked for the replaced words, arriving after the undo
    assert t.entries[2].english == "EN بكرة نروح السوق"


# -- lines still being heard ------------------------------------------------------


def test_a_line_heard_live_never_merges_into_a_line_someone_corrected(tmp_path: Path) -> None:
    t = meeting(tmp_path, [("them", 0, 0.0, "First part.")])
    t.edit(0, "First part, corrected.")

    t.add("them", Segment(2.5, 4.0, 0), "Second part.")

    assert [e.text for e in t.entries] == ["First part, corrected.", "Second part."]


def test_a_corrected_microphone_line_is_never_dropped_as_echo(tmp_path: Path) -> None:
    t = Transcript(tmp_path, datetime(2026, 11, 3, 9, 30))
    t.add("me", Segment(10.1, 13.8, 0), "the tailor can come to you")
    t.edit(0, "the tailor can come to you, right?")

    t.add("them", Segment(10.0, 14.0, 1), "One of the perks of Lisbon is the tailor can come to you.")

    assert [e.track for e in t.entries] == ["them", "me"]


# -- the saved file ---------------------------------------------------------------


def test_a_transcript_saved_before_lines_could_be_corrected_loads_unchanged(tmp_path: Path) -> None:
    (tmp_path / "transcript.json").write_text(json.dumps({
        "started": "2026-10-16T20:20:00",
        "names": {"them:0": "Ines Varga"},
        "entries": [
            {"id": 0, "track": "them", "speaker": 0, "start": 1.0, "end": 2.0, "text": "هلا", "english": "Hi", "words": [["هلا", "hi"]]},
            {"id": 1, "track": "me", "speaker": 0, "start": 3.0, "end": 4.0, "text": "Haan ji."},
        ],
    }, ensure_ascii=False), encoding="utf-8")

    t = Transcript.load(tmp_path)

    assert [(e.key, e.text, e.heard, e.edited, e.speaker_key) for e in t.entries] == [
        ("them:0", "هلا", "", False, ""), ("me:0", "Haan ji.", "", False, ""),
    ]
    assert t.view()["entries"][0] == {
        "id": 0, "track": "them", "speaker": 0, "start": 1.0, "end": 2.0, "text": "هلا", "english": "Hi",
        "words": [("هلا", "hi")], "heard": "", "edited": False, "speaker_key": "", "key": "them:0",
    }
    assert t.view()["undoable"] == 0


def test_corrections_survive_saving_and_reading_back(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    t.edit(0, "Morning all.")
    t.move(3, "me:0")
    t.join(5)

    again = Transcript.load(tmp_path)

    assert again.view()["entries"] == t.view()["entries"]
    assert again.entries[0].heard == LINES[0][3] and again.entries[3].key == "me:0"


@pytest.mark.parametrize(("extra", "heard", "edited", "key"), [
    ({"speaker_key": "../them:0"}, "", False, "them:2"),
    ({"speaker_key": "radio:1"}, "", False, "them:2"),
    ({"speaker_key": 7}, "", False, "them:2"),
    ({"speaker_key": "them:x"}, "", False, "them:2"),
    ({"speaker_key": "them:2"}, "", False, "them:2"),
    ({"speaker_key": "me:0"}, "", False, "me:0"),
    ({"heard": 5, "edited": True}, "", False, "them:2"),
    ({"heard": "   ", "edited": True}, "", False, "them:2"),
    ({"heard": "Hello.", "edited": "yes"}, "", False, "them:2"),
    ({"heard": "Hello.", "edited": True}, "Hello.", True, "them:2"),
])
def test_hand_written_corrections_that_make_no_sense_read_as_none(
    tmp_path: Path, extra: dict, heard: str, edited: bool, key: str,
) -> None:
    (tmp_path / "transcript.json").write_text(json.dumps({"entries": [
        {"id": 0, "track": "them", "speaker": 2, "start": 1.0, "end": 2.0, "text": "Hi there.", **extra},
    ]}), encoding="utf-8")

    entry = Transcript.load(tmp_path).entries[0]

    assert (entry.heard, entry.edited, entry.key) == (heard, edited, key)
    assert entry.speaker_key in ("", "me:0")


def test_a_transcript_another_program_wrote_is_read_again_and_undo_starts_over(tmp_path: Path) -> None:
    t = meeting(tmp_path)
    t.edit(0, "Morning all.")
    t.reload_if_changed()  # its own save: nothing to read
    assert t.view()["undoable"] == 1

    other = Transcript.load(tmp_path)
    other.edit(1, "Written elsewhere.")
    later = (tmp_path / "transcript.json").stat().st_mtime_ns + 1_000_000_000
    os.utime(tmp_path / "transcript.json", ns=(later, later))
    t.reload_if_changed()

    assert [e.text for e in t.entries[:2]] == ["Morning all.", "Written elsewhere."]
    assert t.view()["undoable"] == 0


def test_a_line_moved_to_me_counts_as_my_talk_time_and_speakers_are_counted_as_attributed(tmp_path: Path) -> None:
    folder = tmp_path / "2026-11-03 09-30 Planning"
    folder.mkdir()
    t = meeting(folder)

    t.merge("them:1", "me:0")

    summary = list_meetings(tmp_path)[0]
    assert (summary.speakers, summary.me_seconds, summary.talk_seconds) == (2, 8.0, 12.0)


# -- a long meeting ---------------------------------------------------------------


def test_a_three_thousand_line_meeting_is_corrected_and_undone_quickly(tmp_path: Path) -> None:
    t = Transcript(tmp_path, datetime(2026, 11, 3, 9, 30))
    t.entries = [
        Entry(i, "them" if i % 3 else "me", i % 4, i * 1.8, i * 1.8 + 1.5,
              "Okay." if i % 10 == 0 else f"Line {i}: Kwik ✓ connects — “ठीक” {i % 7}.")
        for i in range(3000)
    ]
    t._next_id = 3000
    t.save()
    original = saved(tmp_path)
    started = time.monotonic()

    t.edit(2999, "The very last line, corrected.")
    assert t.replace("okay", "Sure") == 300
    t.join(1501)
    t.move(0, "new")
    t.delete(0)
    for _ in range(5):
        t.undo()

    assert time.monotonic() - started < 10.0
    assert saved(tmp_path) == original
