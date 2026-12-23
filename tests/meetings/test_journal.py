"""A meeting still running keeps its lines in a journal: what a crash, a power cut or a full disk leaves, and who can read it."""

import errno
import json
import os
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

import pytest

from skryb.core import text_file
from skryb.meetings import journal as journal_module
from skryb.meetings import transcript as transcript_module
from skryb.meetings.journal import JOURNAL
from skryb.meetings.query import read_meeting
from skryb.meetings.segmenter import Segment
from skryb.meetings.transcript import Entry, Transcript
from skryb.translation.translator import Translation
from tests.fakes.locked_files import scan_new_files

STARTED = datetime(2026, 12, 1, 10, 0, 7)
ARABIC = "وبالكتاب نبدأ الدرس الثالث اليوم"
_NEVER, _EVERY_LINE = 1e9, 0.0


def _running(folder: Path) -> Transcript:
    folder.mkdir(parents=True, exist_ok=True)
    return Transcript(folder, STARTED, running=True)


def _steps(t: Transcript) -> Iterator[Callable[[], None]]:
    """What happens to the lines of a call: they arrive late, merge, repeat, echo, and get names and English."""
    yield lambda: t.add("them", Segment(0.5, 3.0, 0), "All right, let's jump in.")
    yield lambda: t.add("them", Segment(3.4, 6.0, 0), "First the launch board.")  # the same turn, so the same line
    yield lambda: t.add("me", Segment(8.1, 10.9, 0), "the tailor can come to you")
    yield lambda: t.add("them", Segment(8.0, 11.0, 1), "One of the perks of Lisbon is the tailor can come to you.")
    yield lambda: t.rename("them:1", "نادیہ رحمان")
    yield lambda: t.add("me", Segment(8.1, 10.9, 0), "perks of Lisbon is the tailor can come to")  # an echo again
    yield lambda: t.add("them", Segment(20.0, 22.0, 0), "   ")
    yield lambda: t.add("me", Segment(30.0, 31.0, 0), "Yeah.")
    yield lambda: t.add("them", Segment(25.0, 27.0, 2), "Yeah.")  # said earlier, transcribed later
    yield lambda: t.add("them", Segment(30.0, 32.0, 2), f"{ARABIC}\nline two \u2028 “ok” 🙂")
    english = t.entries[-1]
    yield lambda: t.annotate(english.id, english.text, Translation("We start the third lesson", [("اليوم", "today")]))
    yield lambda: t.add("me", Segment(30.0, 31.5, 0), "Starting at the very same moment.")
    yield lambda: t.rename("them:0", "Omar")
    yield lambda: t.add("them", Segment(40.0, 41.0, 0), "See you on Friday.")


def _texts(folder: Path) -> list[str]:
    return [entry.text for entry in Transcript.load(folder).entries]


def _saved(folder: Path) -> dict[str, object]:
    return json.loads((folder / "transcript.json").read_text(encoding="utf-8"))


def _refuse(code: int) -> Callable[..., None]:
    def refused(*_args: object, **_options: object) -> None:
        raise OSError(code, os.strerror(code))
    return refused


@pytest.mark.parametrize("files_every", [_NEVER, _EVERY_LINE])
def test_a_meeting_cut_off_at_any_moment_opens_with_every_line_up_to_the_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files_every: float,
) -> None:
    monkeypatch.setattr(transcript_module, "_FILES_EVERY_SECONDS", files_every)
    meeting = _running(tmp_path)
    for step in _steps(meeting):
        step()

        opened = Transcript.load(tmp_path)

        assert (opened.started, opened.entries, opened.names) == (STARTED, meeting.entries, meeting.names)
        assert [(line.entry_id, line.speaker, line.end, line.text, line.english) for line in read_meeting(tmp_path).lines] == [
            (entry.id, meeting.label(entry.key), entry.end, entry.text, entry.english) for entry in meeting.entries
        ]
    assert len(meeting.entries) == 7


def test_a_finished_meeting_leaves_the_same_two_files_as_one_written_whole_on_every_line(tmp_path: Path) -> None:
    whole, meeting = tmp_path / "whole", tmp_path / "running"
    whole.mkdir()
    for transcript in (Transcript(whole, STARTED), _running(meeting)):
        for step in _steps(transcript):
            step()
        transcript.finish()

    assert sorted(path.name for path in meeting.iterdir()) == ["transcript.json", "transcript.md"]
    for name in ("transcript.json", "transcript.md"):
        assert (meeting / name).read_bytes() == (whole / name).read_bytes()


def test_a_line_in_a_five_thousand_line_meeting_is_written_without_writing_the_others_again(tmp_path: Path) -> None:
    meeting = _running(tmp_path)
    meeting.entries = [Entry(n, "them", n % 4, n * 3.6, n * 3.6 + 1.5, f"Line {n}: the estimator ✓ connects.") for n in range(5000)]
    meeting._next_id = 5000
    meeting.save()
    before = (tmp_path / "transcript.json").stat()

    for n in range(5000, 5010):
        meeting.add("them", Segment(n * 3.6, n * 3.6 + 1.5, n % 4), f"Line {n}: the estimator ✓ connects.")

    after = (tmp_path / "transcript.json").stat()
    assert (after.st_mtime_ns, after.st_size) == (before.st_mtime_ns, before.st_size)
    assert (tmp_path / JOURNAL).stat().st_size < 10 * 400
    assert _texts(tmp_path) == [entry.text for entry in meeting.entries]


def test_a_line_cut_short_by_a_power_cut_costs_only_itself(tmp_path: Path) -> None:
    meeting = _running(tmp_path)
    for n, said in enumerate(["First.", "Second.", ARABIC]):
        meeting.add("them", Segment(n * 5.0, n * 5.0 + 1, 0), said)
    journal = tmp_path / JOURNAL
    whole = journal.read_bytes()

    for kept in range(whole.rindex(b"\n"), len(whole)):
        for lost in (b"", bytes(len(whole) - kept)):  # cut off there, or zeros where the disk never got the rest
            journal.write_bytes(whole[:kept] + lost)
            assert _texts(tmp_path) == ["First.", "Second."]


def test_while_a_meeting_runs_a_file_is_on_the_disk_itself_before_it_replaces_the_one_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    happened: list[str] = []
    replace = os.replace
    monkeypatch.setattr(os, "fsync", lambda _file: happened.append("on the disk"))
    monkeypatch.setattr(os, "replace", lambda *files: (happened.append("replaced"), replace(*files)))

    meeting = _running(tmp_path)
    meeting.add("them", Segment(0.0, 1.0, 0), "First.")
    meeting.rename("them:0", "Omar")
    meeting.add("them", Segment(5.0, 6.0, 0), "Second.")
    meeting.finish()

    assert happened == ["on the disk", "replaced"] * 6


def test_the_line_after_one_a_full_disk_cut_short_is_kept(tmp_path: Path) -> None:
    meeting = _running(tmp_path)
    meeting.add("them", Segment(0.0, 1.0, 0), "First.")
    with (tmp_path / JOURNAL).open("ab") as journal:
        journal.write(b'\n{"id": 1, "track": "them", "spea')

    meeting.add("them", Segment(5.0, 6.0, 0), "There is room again.")

    assert _texts(tmp_path) == ["First.", "There is room again."]


def test_a_journal_another_program_keeps_open_never_undoes_a_later_correction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Path, "unlink", _refuse(errno.EACCES))
    monkeypatch.setattr(text_file, "_RETRY_SECONDS", 0)
    meeting = _running(tmp_path)
    for step in _steps(meeting):
        step()
    meeting.finish()
    first, second = meeting.entries[0].id, meeting.entries[1].id

    meeting.edit(first, "All right, let's begin.")
    meeting.delete(second)

    assert (tmp_path / JOURNAL).is_file()
    assert Transcript.load(tmp_path).entries == meeting.entries
    assert meeting.entries[0].text == "All right, let's begin."


def test_a_line_corrected_or_deleted_while_the_meeting_runs_stays_so(tmp_path: Path) -> None:
    meeting = _running(tmp_path)
    for step in _steps(meeting):
        step()
    meeting.edit(meeting.entries[-1].id, "See you on Thursday.")
    meeting.delete(meeting.entries[0].id)
    assert Transcript.load(tmp_path).entries == meeting.entries

    meeting.add("me", Segment(50.0, 51.0, 0), "Bye.")

    assert Transcript.load(tmp_path).entries == meeting.entries
    assert _texts(tmp_path)[-2:] == ["See you on Thursday.", "Bye."]


def test_a_full_disk_when_the_meeting_ends_loses_no_line_and_the_files_follow_when_it_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    meeting = _running(tmp_path)
    for step in _steps(meeting):
        step()
    with monkeypatch.context() as full_disk:
        full_disk.setattr(transcript_module, "write_atomic", _refuse(errno.ENOSPC))
        meeting.finish()
    assert Transcript.load(tmp_path).entries == meeting.entries
    assert "See you on Friday." not in (tmp_path / "transcript.md").read_text(encoding="utf-8")

    Transcript.load(tmp_path).finish()

    assert "See you on Friday." in (tmp_path / "transcript.md").read_text(encoding="utf-8")
    assert "journal" not in _saved(tmp_path)
    assert not (tmp_path / JOURNAL).exists()


def test_a_file_in_use_while_the_meeting_runs_holds_up_no_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transcript_module, "_FILES_EVERY_SECONDS", _EVERY_LINE)
    meeting = _running(tmp_path)
    meeting.add("them", Segment(0.0, 1.0, 0), "First.")
    with monkeypatch.context() as in_use:
        in_use.setattr(os, "replace", _refuse(errno.EACCES))
        in_use.setattr(text_file.time, "sleep", lambda _seconds: pytest.fail("the line waited for the file"))
        meeting.add("them", Segment(5.0, 6.0, 0), "Said while another program read the file.")
    assert _texts(tmp_path) == ["First.", "Said while another program read the file."]

    meeting.add("them", Segment(10.0, 11.0, 0), "Third.")

    assert len(_saved(tmp_path)["entries"]) == 3  # type: ignore[arg-type]


def test_a_file_in_use_for_a_moment_when_the_meeting_ends_still_gets_every_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    meeting = _running(tmp_path)
    meeting.add("them", Segment(0.0, 1.0, 0), "First.")
    meeting.add("them", Segment(5.0, 6.0, 0), "Last.")
    replace, refused = os.replace, []

    def refuse_three_times(source: Path, target: Path) -> None:
        if len(refused) < 3:
            refused.append(target)
            raise PermissionError(errno.EACCES, "The file is in use")
        replace(source, target)

    monkeypatch.setattr(text_file, "_RETRY_SECONDS", 0)
    monkeypatch.setattr(os, "replace", refuse_three_times)

    meeting.finish()

    assert "Last." in (tmp_path / "transcript.md").read_text(encoding="utf-8")
    assert not (tmp_path / JOURNAL).exists()


@pytest.mark.parametrize("files_every", [_NEVER, _EVERY_LINE])
def test_a_virus_scanner_that_looks_at_every_file_just_written_changes_nothing_about_a_meeting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files_every: float,
) -> None:
    monkeypatch.setattr(transcript_module, "_FILES_EVERY_SECONDS", files_every)
    undisturbed, meeting = _running(tmp_path / "undisturbed"), _running(tmp_path / "scanned")
    for step in _steps(undisturbed):
        step()
    undisturbed.finish()

    scan_new_files(monkeypatch)
    for step in _steps(meeting):
        step()
        assert Transcript.load(meeting.folder).entries == meeting.entries
    meeting.finish()

    assert sorted(path.name for path in meeting.folder.iterdir()) == ["transcript.json", "transcript.md"]
    for name in ("transcript.json", "transcript.md"):
        assert (meeting.folder / name).read_bytes() == (undisturbed.folder / name).read_bytes()


def test_a_journal_that_cant_be_put_on_the_disk_itself_just_now_stops_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    meeting = _running(tmp_path)
    for step in _steps(meeting):
        step()
    with monkeypatch.context() as in_use:
        in_use.setattr(text_file, "_RETRY_SECONDS", 0)
        in_use.setattr(Path, "open", _refuse(errno.EACCES))
        journal_module.flush(tmp_path)

    assert Transcript.load(tmp_path).entries == meeting.entries


@pytest.mark.parametrize("held", ["transcript.json", "transcript.md"])
def test_a_name_that_cant_be_saved_while_the_meeting_runs_isnt_kept_either(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: str,
) -> None:
    meeting = _running(tmp_path)
    meeting.add("them", Segment(0.0, 1.0, 0), "First.")
    replace = os.replace

    def refuse_that_one(source: Path, target: Path) -> None:
        if target.name == held:
            raise PermissionError(errno.EACCES, "The file is in use")
        replace(source, target)

    with monkeypatch.context() as in_use, pytest.raises(PermissionError):
        in_use.setattr(text_file, "_RETRY_SECONDS", 0)
        in_use.setattr(os, "replace", refuse_that_one)
        meeting.rename("them:0", "Omar")
    assert meeting.names == {}
    meeting.add("them", Segment(5.0, 6.0, 0), "Second.")
    meeting.finish()

    assert _saved(tmp_path)["names"] == {"them:0": "Speaker 1"}
    assert _texts(tmp_path) == ["First.", "Second."]


def test_a_name_with_half_an_emoji_doesnt_keep_a_meeting_from_being_saved(tmp_path: Path) -> None:
    meeting = _running(tmp_path)
    meeting.add("them", Segment(0.0, 1.0, 0), "First.")
    meeting.rename("them:0", "Omar \ud83d")
    meeting.add("them", Segment(5.0, 6.0, 0), "Second.")

    meeting.finish()

    assert _saved(tmp_path)["names"] == {"them:0": "Omar ?"}
    assert _texts(tmp_path) == ["First.", "Second."]


@pytest.mark.parametrize("entries", [None, 5, "abc", {"id": 1}, [7, None, {"text": "No id."}, {"id": [], "text": "Odd."}]])
def test_a_running_meetings_file_damaged_by_hand_still_gives_the_journals_lines(tmp_path: Path, entries: object) -> None:
    meeting = _running(tmp_path)
    meeting.add("them", Segment(0.0, 1.0, 0), "First.")
    meeting.add("them", Segment(5.0, 6.0, 0), "Second.")
    (tmp_path / "transcript.json").write_text(json.dumps({**_saved(tmp_path), "entries": entries}), encoding="utf-8")

    assert _texts(tmp_path) == ["Second."]
    assert [line.text for line in read_meeting(tmp_path).lines] == ["Second."]
