"""``skryb meetings``: what a person at a terminal, or a script reading its output, gets."""

import json
import subprocess
import sys

import pytest

from skryb.meetings.query import MeetingLibrary, line_text
from tests.agents.conftest import REPO, Home
from tests.builders.meetings import ARABIC_LINE, PLANNING_CALL, ROMAN_URDU_LINE, URDU_LINE, write_meeting

PLANNING = "2026-11-18 14-00 Planning call"
PLANNING_ID = "20261118-140032"
URDU_TITLE = "2026-11-19 10-00 جمعرات کی میٹنگ"


@pytest.fixture
def saved(home: Home) -> Home:
    write_meeting(
        home.meetings, PLANNING, "2026-11-18T14:00:32", PLANNING_CALL,
        names={"them:0": "Farah Siddiqui"}, notes="[00:00:05] budget moves to Thursday\n",
    )
    write_meeting(home.meetings, URDU_TITLE, "2026-11-19T10:00:00", [
        ("them", 0, 3.0, URDU_LINE, ""), ("me", 0, 8.0, "Theek hai, main bata dunga.", ""),
    ])
    return home


def _run(home: Home, *arguments: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(home.command(*arguments), capture_output=True, cwd=REPO, env=home.env(), timeout=120)


def _out(done: subprocess.CompletedProcess[bytes]) -> str:
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert b"\r" not in done.stdout
    return done.stdout.decode("utf-8")


def test_meetings_are_listed_newest_first_in_utf8_with_plain_newlines_even_with_agent_access_off(saved: Home) -> None:
    rows = _out(_run(saved, "meetings", "list")).splitlines()

    assert [row.split()[0] for row in rows] == ["20261119-100000", PLANNING_ID]
    assert rows[0].endswith(URDU_TITLE)
    assert rows[1] == f"{PLANNING_ID}   2026-11-18 14:00  00:12:43      8 lines  notes         {PLANNING}"


def test_the_list_as_json_is_what_a_script_reads(saved: Home) -> None:
    listed = json.loads(_out(_run(saved, "meetings", "list", "--json", "--limit", "1")))

    assert listed == [{
        "id": "20261119-100000", "title": URDU_TITLE, "folder": str(saved.meetings / URDU_TITLE),
        "started": "2026-11-19T10:00:00", "seconds": 11.0, "speakers": ["Speaker 1", "Me"], "lines": 2, "words": 10,
        "has_notes": False, "has_summary": False,
    }]


def test_a_search_prints_one_hit_a_line_naming_the_meeting_speaker_and_time(saved: Home) -> None:
    found = _out(_run(saved, "meetings", "search", "كتاب"))
    scripted = json.loads(_out(_run(saved, "meetings", "search", "bhej", "--json")))
    elsewhere = _out(_run(saved, "meetings", "search", "budget", "--meeting", "20261119-100000"))

    assert found == f"{PLANNING_ID}  [00:00:22] Farah Siddiqui: وبال«كتاب» نبدأ الدرس الثالث اليوم\n"
    assert scripted == {"hits": [{
        "meeting": PLANNING, "meeting_id": PLANNING_ID, "entry_id": 2, "key": "them:1", "speaker": "Speaker 2",
        "start": 15.0, "field": "text", "snippet": ROMAN_URDU_LINE.replace("bhej", "\u0002bhej\u0003"),
    }], "more": False}
    assert elsewhere == 'Nothing matches "budget".\n'


@pytest.mark.parametrize(("format", "begins"), [
    ("md", f"# {PLANNING}\n\nMeeting {PLANNING_ID}, started 2026-11-18T14:00:32.\n\n**Farah Siddiqui** [00:00:04]\n"
           "Okay, let's move the budget review to Thursday.\n\n**Me** [00:00:09]\n"),
    ("srt", "1\n00:00:04,000 --> 00:00:07,000\nFarah Siddiqui: Okay, let's move the budget review to Thursday.\n\n2\n"),
    ("vtt", "WEBVTT\n\n00:00:04.000 --> 00:00:07.000\n<v Farah Siddiqui>Okay, let's move the budget review to Thursday.\n"),
    ("txt", "[00:00:04] Farah Siddiqui: Okay, let's move the budget review to Thursday.\n[00:00:09] Me: "),
])
def test_a_meeting_is_printed_whole_in_each_format(format: str, begins: str, saved: Home) -> None:
    printed = _out(_run(saved, "meetings", "show", PLANNING_ID, "--format", format))

    assert printed.startswith(begins)
    assert ARABIC_LINE in printed and "With the book we start the third lesson today" in printed


def test_a_meeting_as_text_is_exactly_its_lines_and_as_json_carries_every_line(saved: Home) -> None:
    library = MeetingLibrary(lambda: saved.meetings)
    meeting = library.find(PLANNING_ID)

    assert _out(_run(saved, "meetings", "show", PLANNING, "--format", "txt")) == "".join(map(line_text, meeting.lines))
    document = json.loads(_out(_run(saved, "meetings", "show", PLANNING_ID, "--format", "json")))
    assert [(line["start"], line["speaker"], line["text"]) for line in document["lines"]] == [
        (line.start, line.speaker, line.text) for line in meeting.lines
    ]


def test_show_keeps_to_one_speaker_and_stretch_of_time(saved: Home) -> None:
    printed = _out(_run(saved, "meetings", "show", PLANNING_ID, "--speaker", "SPEAKER 2", "--from", "0", "--to", "20"))

    assert printed == f"[00:00:15] Speaker 2: {ROMAN_URDU_LINE}\n"


def test_an_unknown_meeting_is_a_sentence_on_stderr_and_a_failing_exit_with_nothing_on_stdout(saved: Home) -> None:
    done = _run(saved, "meetings", "show", "20250101-000000")

    assert done.returncode == 1 and done.stdout == b""
    assert "may have been deleted; list the meetings again" in done.stderr.decode("utf-8")


def test_an_empty_meetings_folder_says_so(home: Home) -> None:
    assert _out(_run(home, "meetings", "list")) == "No saved meetings.\n"
    assert json.loads(_out(_run(home, "meetings", "list", "--json"))) == []


_LOADED_AFTER = """
import sys
sys.argv = ["skryb", *sys.argv[1:]]
import skryb.__main__
try:
    skryb.__main__.main()
except SystemExit:
    pass
sys.stderr.write("\\nloaded: " + ",".join(name for name in ("torch", "tkinter", "numpy", "PIL") if name in sys.modules))
"""


@pytest.mark.parametrize("arguments", [
    ["meetings", "list"], ["meetings", "search", "budget"], ["meetings", "search", "bu"],
    ["meetings", "show", PLANNING_ID, "--format", "vtt"], ["mcp"], ["transcribe", "call.m4a"],
])
def test_the_terminal_and_agent_commands_load_no_torch_tkinter_numpy_or_pil(arguments: list[str], saved: Home) -> None:
    (saved.root / "call.m4a").write_bytes(b"\x00" * 64)

    done = subprocess.run(
        [sys.executable, "-c", _LOADED_AFTER, *arguments], capture_output=True, cwd=saved.root,
        env={**saved.env(), "PYTHONPATH": str(REPO)}, stdin=subprocess.DEVNULL, timeout=120,
    )

    assert done.stderr.decode("utf-8", "replace").rsplit("\n", 1)[-1] == "loaded: "
