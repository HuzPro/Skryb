import json
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from skryb.meetings.capture import RATE
from skryb.meetings.query import read_meeting
from skryb.meetings.segmenter import Segment
from skryb.meetings.session import _Audio
from skryb.meetings.transcript import Entry, Event, Transcript, asr_context, is_echo, is_speaker_key
from skryb.people.terms import Term, update_people
from skryb.translation.translator import Translation

LONG = Segment(10.0, 14.0, 0)


def make(tmp_path: Path, events: list[Event] | None = None) -> Transcript:
    return Transcript(tmp_path, datetime(2026, 10, 16, 20, 20), (events if events is not None else []).append)


def test_mic_lines_that_repeat_what_the_speakers_played_are_dropped_as_echo(tmp_path: Path) -> None:
    t = make(tmp_path)
    t.add("them", Segment(10.0, 14.0, 0), "One of the perks of Lisbon is the tailor can come to you.")
    t.add("me", Segment(10.1, 13.8, 0), "perks of Lisbon is the tailor can come to")
    assert [e.track for e in t.entries] == ["them"]


def test_echo_is_dropped_whichever_track_finishes_first(tmp_path: Path) -> None:
    events: list[Event] = []
    t = make(tmp_path, events)
    t.add("me", Segment(10.1, 13.8, 0), "the tailor can come to you")
    t.add("them", Segment(10.0, 14.0, 1), "One of the perks of Lisbon is the tailor can come to you.")
    assert [e.track for e in t.entries] == ["them"]
    assert {"type": "remove", "entry_id": 0} in events


def test_the_same_words_at_different_times_are_not_echo() -> None:
    mic = Entry(0, "me", 0, 30.0, 31.0, "Yeah, exactly.")
    speakers = Entry(1, "them", 0, 10.0, 11.0, "Yeah, exactly.")
    assert not is_echo(mic, speakers)


def test_overlapping_talk_with_different_words_is_kept(tmp_path: Path) -> None:
    t = make(tmp_path)
    t.add("them", Segment(5.0, 9.0, 0), "So the estimator connects to LedgerLine first.")
    t.add("me", Segment(7.0, 8.0, 0), "Right, makes sense.")
    assert len(t.entries) == 2


def test_lines_with_no_words_are_never_echo() -> None:
    assert not is_echo(Entry(0, "me", 0, 1.0, 2.0, "..."), Entry(1, "them", 0, 1.0, 2.0, "Okay."))


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_blank_transcriptions_are_ignored(tmp_path: Path, text: str) -> None:
    t = make(tmp_path)
    t.add("them", Segment(1.0, 2.0, 0), text)
    assert t.entries == []
    assert not (tmp_path / "transcript.md").exists()


def test_lines_arriving_out_of_order_are_kept_in_time_order(tmp_path: Path) -> None:
    t = make(tmp_path)
    t.add("me", Segment(20.0, 22.0, 0), "Second.")
    t.add("them", Segment(3.0, 5.0, 0), "First.")
    t.add("them", Segment(40.0, 41.0, 1), "Third.")
    assert [e.text for e in t.entries] == ["First.", "Second.", "Third."]
    saved = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    assert [e["text"] for e in saved["entries"]] == ["First.", "Second.", "Third."]


def test_renaming_a_speaker_relabels_every_line_and_the_saved_files(tmp_path: Path) -> None:
    events: list[Event] = []
    t = make(tmp_path, events)
    t.add("them", Segment(0.0, 2.0, 0), "All right, let's jump in.")
    t.add("them", Segment(3.0, 5.0, 1), "Sounds good.")
    t.add("them", Segment(6.0, 8.0, 0), "Launch Board first.")
    t.rename("them:0", "Leo Brandt")
    t.rename("them:1", "نادیہ رحمان")
    markdown = (tmp_path / "transcript.md").read_text(encoding="utf-8")
    assert markdown.count("**Leo Brandt**") == 2
    assert "**نادیہ رحمان**" in markdown
    assert events[-1] == {"type": "names", "names": {"them:0": "Leo Brandt", "them:1": "نادیہ رحمان"}}


def test_clearing_a_name_goes_back_to_the_numbered_label(tmp_path: Path) -> None:
    t = make(tmp_path)
    t.add("them", Segment(0.0, 2.0, 2), "Hello.")
    t.rename("them:2", "Omar")
    t.rename("them:2", "   ")
    assert t.label("them:2") == "Speaker 3"
    assert t.label("me:0") == "Me"


def test_consecutive_lines_from_one_speaker_share_a_heading(tmp_path: Path) -> None:
    t = make(tmp_path)
    t.add("me", Segment(61.0, 62.0, 0), "I think that's just it.")
    t.add("me", Segment(65.0, 66.0, 0), "Yeah.")
    t.add("them", Segment(3725.0, 3726.0, 0), "That's amazing.")
    assert t.markdown() == (
        "# Meeting 2026-10-16 20:20\n\n\n**Me** [00:01:01]\nI think that's just it.\nYeah.\n\n"
        "**Speaker 1** [01:02:05]\nThat's amazing.\n"
    )


def test_an_hour_long_meeting_of_two_thousand_lines_saves_as_it_goes(tmp_path: Path) -> None:
    t = make(tmp_path)
    t.entries = [
        Entry(i, "them" if i % 3 else "me", i % 4, i * 1.8, i * 1.8 + 1.5, f"Line {i}: the estimator ✓ connects.")
        for i in range(1990)
    ]
    t._next_id = 1990
    started = time.monotonic()
    for i in range(1990, 2000):
        t.add("them" if i % 3 else "me", Segment(i * 1.8, i * 1.8 + 1.5, i % 4), f"Line {i}: the estimator ✓ connects.")
    assert (time.monotonic() - started) / 10 < 0.25  # a line arrives every ~2 s; saving must stay well under that
    saved = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    assert len(saved["entries"]) == 2000
    assert not list(tmp_path.glob("*.tmp"))


def test_a_saved_meeting_reads_back_with_its_names_and_lines(tmp_path: Path) -> None:
    t = make(tmp_path)
    t.add("them", Segment(0.0, 2.0, 0), "Hello there.")
    t.add("me", Segment(3.0, 4.0, 0), "Haan theek hai.")
    t.rename("them:0", "Marta Lindgren")

    again = Transcript.load(tmp_path)

    assert again.started == datetime(2026, 10, 16, 20, 20)
    assert again.names == {"them:0": "Marta Lindgren"}
    assert [(e.key, e.text) for e in again.entries] == [("them:0", "Hello there."), ("me:0", "Haan theek hai.")]
    again.add("them", Segment(5.0, 6.0, 1), "New line.")
    assert again.entries[-1].id == 2


def test_a_meeting_stays_as_long_as_it_was_recorded_whatever_happens_to_its_lines(tmp_path: Path) -> None:
    meeting = Transcript(tmp_path, datetime(2026, 10, 16, 20, 20), running=True)
    meeting.add("them", Segment(3.0, 9.0, 0), "Shall we begin?")
    kept = Transcript.load(tmp_path)
    meeting.add("me", Segment(20.0, 24.0, 0), "That was all.")
    assert (meeting.seconds, kept.seconds) == (24.0, 9.0)  # still running, so its last line so far

    meeting.finish(57.312)
    kept.reload_if_changed()
    kept.delete(1)
    kept.rename("them:0", "Marta Lindgren")

    assert [read.view()["seconds"] for read in (meeting, kept, Transcript.load(tmp_path))] == [57.31] * 3


@pytest.mark.parametrize("noted", [None, "57", -3, float("nan"), float("inf"), [57], 12.5])
def test_a_meeting_from_before_its_recording_was_measured_ends_with_its_last_line(tmp_path: Path, noted: object) -> None:
    t = make(tmp_path)
    t.add("them", Segment(20.0, 24.0, 0), "That was all.")
    path = tmp_path / "transcript.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "seconds": noted}), encoding="utf-8")

    assert Transcript.load(tmp_path).seconds == 24.0
    assert read_meeting(tmp_path).seconds == 24.0


def test_a_transcript_written_by_hand_skips_the_lines_it_cannot_read(tmp_path: Path) -> None:
    (tmp_path / "transcript.json").write_text(json.dumps({
        "started": "not a date",
        "names": {"them:0": "Speaker 1", "them:1": "Ivan Petrov", "../x": "intruder", "them:2": ""},
        "entries": [
            {"id": 0, "track": "them", "speaker": 0, "start": 1.0, "end": 2.0, "text": "Kept."},
            {"id": 1, "track": "them", "speaker": "x", "start": 2.0, "end": 3.0, "text": "Bad speaker."},
            {"id": 2, "track": "radio", "speaker": 0, "start": 3.0, "end": 4.0, "text": "Unknown track."},
            "not a line",
            {"id": 3, "track": "me", "speaker": 0, "start": 0.5, "end": 0.9, "text": "Earlier, kept."},
        ],
    }), encoding="utf-8")

    transcript = Transcript.load(tmp_path)

    assert [e.text for e in transcript.entries] == ["Earlier, kept.", "Kept."]
    assert transcript.names == {"them:1": "Ivan Petrov"}


def test_a_file_that_is_not_a_transcript_is_refused(tmp_path: Path) -> None:
    (tmp_path / "transcript.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError):
        Transcript.load(tmp_path)


@pytest.mark.parametrize("key, valid", [
    ("them:0", True), ("me:0", True), ("them:12", True), ("them:", False), ("them:-1", False),
    ("../me:0", False), ("them:१", False), ("radio:0", False), ("", False),
])
def test_only_real_speaker_keys_are_accepted(key: str, valid: bool) -> None:
    assert is_speaker_key(key) is valid


def test_a_tracks_sound_is_cut_by_time_and_let_go_of_once_no_line_can_need_it() -> None:
    audio = _Audio()
    tone = np.arange(RATE * 600, dtype=np.float32)  # ten minutes, each sample its own index
    for i in range(0, len(tone), 1600):
        audio.append(tone[i:i + 1600])
    middle, end = audio.cut([Segment(123.5, 125.0, 0), Segment(599.0, 700.0, 0)], needed_since=599.0)
    assert middle[0] == 123.5 * RATE and len(middle) == 1.5 * RATE
    assert len(end) == RATE
    old, kept = audio.cut([Segment(123.5, 125.0, 0), Segment(599.0, 600.0, 0)], needed_since=600.0)
    assert len(old) == 0 and len(kept) == RATE


# -- the names-and-terms hint ----------------------------------------------------


def _people(tmp_path: Path, *terms: Term) -> Path:
    path = tmp_path / "people.json"
    update_people(path, lambda people: replace(people, terms=terms))
    return path


def test_entries_from_the_people_and_terms_list_become_the_hint_with_their_notes(tmp_path: Path) -> None:
    people = _people(tmp_path, Term("Launch Board"), Term("BRIGHTLINE", note="the client"), Term("QuoteDesk"))
    assert asr_context(people, {}) == "Names and terms that may come up: Launch Board, BRIGHTLINE (the client), QuoteDesk."


def test_speaker_names_typed_in_are_added_once(tmp_path: Path) -> None:
    people = _people(tmp_path, Term("Leo Brandt"))
    names = {"them:0": "Leo Brandt", "them:1": "leo brandt", "them:2": "نادیہ رحمان"}
    assert asr_context(people, names) == "Names and terms that may come up: Leo Brandt, نادیہ رحمان."


def test_no_list_and_no_names_means_no_hint(tmp_path: Path) -> None:
    assert asr_context(tmp_path / "missing.json", {}) is None


def test_an_unreadable_list_still_gives_the_speaker_names(tmp_path: Path) -> None:
    people = tmp_path / "people.json"
    people.write_bytes("Zürich".encode("utf-16"))
    assert asr_context(people, {"them:0": "Omar"}) == "Names and terms that may come up: Omar."


def test_a_list_edited_mid_meeting_applies_to_the_next_clip(tmp_path: Path) -> None:
    people = _people(tmp_path, Term("Northwind"))
    assert asr_context(people, {}) == "Names and terms that may come up: Northwind."
    _people(tmp_path, Term("Northwind"), Term("Tallis"))
    assert asr_context(people, {}) == "Names and terms that may come up: Northwind, Tallis."


def test_a_list_of_hundreds_of_entries_is_passed_whole(tmp_path: Path) -> None:
    people = _people(tmp_path, *(Term(f"Term{i}") for i in range(500)))
    hint = asr_context(people, {})
    assert hint is not None
    assert hint.count(", ") == 499 and hint.endswith("Term499.")


class Sent:
    """Lines handed over for English, answered later by ``answer``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Callable[[Translation], None]]] = []

    def __call__(self, line: str, done: Callable[[Translation], None]) -> None:
        self.calls.append((line, done))

    @property
    def lines(self) -> list[str]:
        return [line for line, _done in self.calls]

    def answer(self) -> None:
        for line, done in self.calls:
            done(Translation(f"EN {len(line.split())} words", [(word, f"g:{word}") for word in line.split()]))


GULF = "بكرة نروح السوق ونشتري Laptop جديد"


def test_an_arabic_line_comes_back_under_its_own_id_with_english_saved_and_exported(tmp_path: Path) -> None:
    events: list[Event] = []
    t = make(tmp_path, events)
    sent = Sent()
    t.english = sent
    t.add("them", Segment(1.0, 3.0, 0), GULF)
    sent.answer()

    first, again = [e["entry"] for e in events if e["type"] == "entry"]
    assert isinstance(first, dict) and isinstance(again, dict)
    assert first["id"] == again["id"] and first["english"] == "" and again["english"] == "EN 6 words"
    assert again["words"][4] == ("Laptop", "g:Laptop")
    saved = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    assert saved["entries"][0]["english"] == "EN 6 words" and saved["entries"][0]["words"][0] == ["بكرة", "g:بكرة"]
    markdown = (tmp_path / "transcript.md").read_text(encoding="utf-8")
    assert f"{GULF}\n> EN 6 words\n> بكرة = g:بكرة · " in markdown


def test_english_and_blank_lines_are_never_sent_but_a_repeated_arabic_line_is_sent_each_time(tmp_path: Path) -> None:
    t = make(tmp_path)
    sent = Sent()
    t.english = sent
    t.add("them", Segment(1.0, 2.0, 0), "Send me the invoice tonight.")
    t.add("them", Segment(3.0, 4.0, 0), "   ")
    t.add("them", Segment(5.0, 6.0, 0), "إن شاء الله")
    t.add("them", Segment(30.0, 31.0, 1), "إن شاء الله")
    assert sent.lines == ["إن شاء الله", "إن شاء الله"]


def test_a_reopened_meeting_sends_only_the_arabic_lines_still_without_english(tmp_path: Path) -> None:
    t = make(tmp_path)
    sent = Sent()
    t.english = sent
    t.add("them", Segment(1.0, 2.0, 0), GULF)
    sent.answer()
    t.english = None
    t.add("them", Segment(3.0, 4.0, 1), "وين المفاتيح؟")
    t.add("me", Segment(5.0, 6.0, 0), "On the table.")

    again = Transcript.load(tmp_path)
    later = Sent()
    assert again.entries[0].english == "EN 6 words" and again.entries[0].words[0] == ("بكرة", "g:بكرة")
    assert again.request_english(later) == 1 and later.lines == ["وين المفاتيح؟"]


def test_english_for_a_line_dropped_as_echo_since_is_ignored(tmp_path: Path) -> None:
    t = make(tmp_path)
    sent = Sent()
    t.english = sent
    t.add("me", Segment(10.1, 13.8, 0), "نروح السوق بكرة الصبح")
    t.add("them", Segment(10.0, 14.0, 1), "قلت لك نروح السوق بكرة الصبح إن شاء الله")
    sent.answer()
    assert [(e.track, e.english) for e in t.entries] == [("them", "EN 9 words")]


def test_saved_glosses_that_are_not_word_pairs_read_as_no_gloss(tmp_path: Path) -> None:
    (tmp_path / "transcript.json").write_text(json.dumps({
        "started": "2026-10-16T20:20:00",
        "entries": [
            {"id": 0, "track": "them", "speaker": 0, "start": 1.0, "end": 2.0, "text": "هلا", "english": "Hi", "words": [["هلا"]]},
            {"id": 1, "track": "them", "speaker": 0, "start": 3.0, "end": 4.0, "text": "زين", "english": None, "words": "زين"},
        ],
    }), encoding="utf-8")
    entries = Transcript.load(tmp_path).entries
    assert [(e.english, e.words) for e in entries] == [("Hi", []), ("", [])]


# -- consecutive same-speaker turn merging ----------------------------------------


def test_consecutive_same_speaker_fragments_within_two_seconds_merge_in_place(tmp_path: Path) -> None:
    events: list[Event] = []
    t = make(tmp_path, events)
    t.add("them", Segment(10.0, 12.0, 0), "Let's check the deployment logs.")
    t.add("them", Segment(13.5, 16.0, 0), "Then we can tag the release.")

    assert len(t.entries) == 1
    entry = t.entries[0]
    assert (entry.id, entry.start, entry.end) == (0, 10.0, 16.0)
    assert entry.text == "Let's check the deployment logs. Then we can tag the release."

    published = [e["entry"] for e in events if e["type"] == "entry"]
    assert len(published) == 2
    assert published[0]["id"] == published[1]["id"] == 0
    assert published[1]["end"] == 16.0 and published[1]["text"] == entry.text

    saved = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    assert len(saved["entries"]) == 1 and saved["entries"][0]["end"] == 16.0
    markdown = (tmp_path / "transcript.md").read_text(encoding="utf-8")
    assert "Let's check the deployment logs. Then we can tag the release." in markdown


@pytest.mark.parametrize(("first", "second", "joined"), [
    ("We should deploy the.", "New build tonight.", "We should deploy the new build tonight."),
    ("Make a plan and.", "I will review it.", "Make a plan and I will review it."),
    ("Send it over and.", "QuoteDesk will pick it up.", "Send it over and QuoteDesk will pick it up."),
    ("We talked to Marta and.", "Marta said yes.", "We talked to Marta and Marta said yes."),
    ("It was like.", "Ten minutes ago.", "It was like ten minutes ago."),
    ("Main keh raha tha ke.", "Kal bhej dunga.", "Main keh raha tha ke kal bhej dunga."),
    ("Check the API.", "Tomorrow morning.", "Check the API. Tomorrow morning."),
    ("And.", "Then we left.", "And. Then we left."),
    ("We waited...", "Until noon.", "We waited... Until noon."),
])
def test_merging_fragments_smooths_a_dangling_pause_period_without_corrupting_names(
    tmp_path: Path, first: str, second: str, joined: str,
) -> None:
    t = make(tmp_path)
    t.add("them", Segment(1.0, 3.0, 0), first)
    t.add("them", Segment(3.8, 5.5, 0), second)

    assert len(t.entries) == 1
    assert t.entries[0].text == joined


def test_merging_respects_the_two_second_gap_and_thirty_second_duration_limits(tmp_path: Path) -> None:
    t = make(tmp_path)
    t.add("them", Segment(0.0, 10.0, 0), "Part one.")
    t.add("them", Segment(12.0, 20.0, 0), "Part two.")  # exact 2.0 s gap: merges
    t.add("them", Segment(21.0, 30.0, 0), "Part three.")  # exact 30.0 s total: merges
    t.add("them", Segment(31.0, 35.0, 0), "Part four.")  # 35.0 s > 30.0 s: new entry
    t.add("them", Segment(37.01, 40.0, 0), "Part five.")  # 2.01 s gap > 2.0 s: new entry

    assert [(e.start, e.end, e.text) for e in t.entries] == [
        (0.0, 30.0, "Part one. Part two. Part three."),
        (31.0, 35.0, "Part four."),
        (37.01, 40.0, "Part five."),
    ]


def test_another_speaker_in_between_prevents_merging_even_within_two_seconds(tmp_path: Path) -> None:
    t = make(tmp_path)
    t.add("them", Segment(1.0, 3.0, 0), "First half.")
    t.add("me", Segment(3.2, 3.8, 0), "Right.")
    t.add("them", Segment(4.0, 5.5, 0), "Second half.")

    assert [(e.key, e.text) for e in t.entries] == [
        ("them:0", "First half."),
        ("me:0", "Right."),
        ("them:0", "Second half."),
    ]


def test_echo_dropped_between_same_speaker_fragments_still_allows_merging(tmp_path: Path) -> None:
    t = make(tmp_path)
    t.add("them", Segment(0.0, 2.0, 0), "Opening line.")
    t.add("me", Segment(2.6, 4.9, 0), "the tailor can come to you")
    t.add("them", Segment(2.5, 5.0, 0), "One of the perks of Lisbon is the tailor can come to you.")

    assert len(t.entries) == 1
    assert t.entries[0].key == "them:0"
    assert t.entries[0].text == "Opening line. One of the perks of Lisbon is the tailor can come to you."


def test_arabic_lines_do_not_merge_while_live_english_or_saved_annotations_would_desync(tmp_path: Path) -> None:
    t = make(tmp_path)
    sent = Sent()
    t.english = sent
    t.add("them", Segment(1.0, 3.0, 0), "بكرة نروح السوق")
    t.add("them", Segment(3.5, 5.0, 0), "ونشتري خبز")
    sent.answer()

    assert len(t.entries) == 2
    assert [e.english for e in t.entries] == ["EN 3 words", "EN 2 words"]

    # Even after live translation stops, an already-annotated line is not merged into.
    t.english = None
    t.add("them", Segment(5.5, 7.0, 0), "Okay.")
    assert len(t.entries) == 3


def test_arabic_lines_without_live_translation_merge_and_translate_together_later(tmp_path: Path) -> None:
    t = make(tmp_path)
    t.add("them", Segment(1.0, 3.0, 0), "بكرة نروح السوق")
    t.add("them", Segment(3.5, 5.0, 0), "ونشتري خبز")

    assert len(t.entries) == 1
    assert t.entries[0].text == "بكرة نروح السوق ونشتري خبز"
    sent = Sent()
    assert t.request_english(sent) == 1
    assert sent.lines == ["بكرة نروح السوق ونشتري خبز"]


def test_hundreds_of_consecutive_fragments_collapse_into_bounded_turns_quickly(tmp_path: Path) -> None:
    t = make(tmp_path)
    started = time.monotonic()
    for i in range(400):
        t.add("them", Segment(i * 2.5, i * 2.5 + 1.5, 0), f"Fragment {i}.")
    assert time.monotonic() - started < 30.0  # took 5.03 s on a busy GitHub machine
    assert all(e.end - e.start <= 30.0 + 1e-9 for e in t.entries)
    assert len(t.entries) < 60
