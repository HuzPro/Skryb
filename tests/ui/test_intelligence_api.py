"""Search across meetings, a meeting's notes and summary, and the agent setup, over loopback HTTP as the shell asks."""

import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from skryb.core.event_bus import SimpleEventBus
from skryb.meetings.query import MeetingLibrary
from skryb.ui.api_server import ApiServer
from skryb.ui.event_hub import EventHub
from skryb.ui.intelligence_handlers import IntelligenceApi
from tests.builders.meetings import PLANNING_CALL, write_meeting

PLANNING = "2026-11-18 14-00 Planning call"
LIVE = "2026-12-10 16-00 Live call"
_TIMEOUT_SECONDS = 10.0


class IntelligenceRig:
    def __init__(self, tmp_path: Path, executable: Path | None = None) -> None:
        self.root = tmp_path / "Meetings"
        self.root.mkdir(parents=True)
        # The meeting being recorded: its folder, before its first line is saved.
        self.live = tmp_path / "Recording" / LIVE
        self.live.mkdir(parents=True)
        self.library = MeetingLibrary(lambda: self.root)
        self.server = ApiServer(EventHub(SimpleEventBus()), poll_seconds=0.02)
        self.server.start()
        self.server.bind(IntelligenceApi(
            self.library, folder=lambda: self.root,
            live_folder=lambda meeting_id: self.live if meeting_id == LIVE else None,
            **({"executable": executable} if executable else {}),
        ).routes())

    def call(self, method: str, path: str, body: object = None) -> tuple[int, Any]:
        """*path* goes as is, already quoted where it needs to be."""
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.server.port}{path}",
            data=None if body is None else json.dumps(body).encode("utf-8"), method=method,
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

    def close(self) -> None:
        self.server.stop()
        self.library.close()


def _quoted(meeting: str) -> str:
    return urllib.request.quote(meeting, safe="")


@pytest.fixture
def rig(tmp_path: Path) -> Iterator[IntelligenceRig]:
    made = IntelligenceRig(tmp_path)
    write_meeting(made.root, PLANNING, "2026-11-18T14:00:32", PLANNING_CALL, names={"them:0": "Farah Siddiqui"})
    yield made
    made.close()


# -- search -------------------------------------------------------------------------------------


def test_a_search_answers_in_the_contracts_shape_naming_the_meeting_by_its_folder(rig: IntelligenceRig) -> None:
    status, found = rig.call("GET", f"/api/meeting-search?q={_quoted('كتاب')}")

    assert status == 200
    assert found == {"hits": [{
        "meeting": PLANNING, "entry_id": 3, "key": "them:0", "speaker": "Farah Siddiqui", "start": 22.0, "field": "text",
        "snippet": "وبال\u0002كتاب\u0003 نبدأ الدرس الثالث اليوم",
    }], "more": False}


def test_a_search_says_when_its_limit_cut_the_hits_and_a_blank_one_finds_nothing(rig: IntelligenceRig) -> None:
    write_meeting(rig.root, "2026-11-24 10-00 Long call", "2026-11-24T10:00:00", [
        ("them", 0, n * 4.5, f"The roadmap item {n} is on track.", "") for n in range(1200)
    ])

    _status, cut = rig.call("GET", "/api/meeting-search?q=roadmap&limit=3")
    _status, default = rig.call("GET", "/api/meeting-search?q=roadmap")
    _status, most = rig.call("GET", "/api/meeting-search?q=roadmap&limit=100000")

    assert (len(cut["hits"]), cut["more"]) == (3, True)
    assert (len(default["hits"]), len(most["hits"])) == (50, 200)
    assert rig.call("GET", "/api/meeting-search?q=%20%20") == (200, {"hits": [], "more": False})
    assert rig.call("GET", "/api/meeting-search") == (200, {"hits": [], "more": False})


@pytest.mark.parametrize("limit", ["lots", "-1", "2.5"])
def test_a_limit_that_is_not_a_whole_number_is_refused(limit: str, rig: IntelligenceRig) -> None:
    status, body = rig.call("GET", f"/api/meeting-search?q=budget&limit={limit}")

    assert (status, body["error"]) == (400, "The number of hits must be a whole number.")


# -- notes and summary --------------------------------------------------------------------------


def test_notes_are_empty_until_written_then_read_back_as_typed_and_found_by_search(rig: IntelligenceRig) -> None:
    notes = "[00:12:34] pricing goes up in January\n[00:15:02] Imogen owns the follow-up\n  no stamp, kept as typed  \n\n"
    path = f"/api/meetings/{_quoted(PLANNING)}/notes"

    assert rig.call("GET", path) == (200, {"text": ""})
    assert rig.call("PUT", path, {"text": notes}) == (204, None)

    assert rig.call("GET", path) == (200, {"text": notes})
    assert (rig.root / PLANNING / "notes.md").read_bytes() == notes.encode("utf-8")
    _status, found = rig.call("GET", "/api/meeting-search?q=follow-up")
    assert [(hit["field"], hit["speaker"], hit["start"]) for hit in found["hits"]] == [("note", "Note", 902.0)]


def test_notes_can_be_written_for_the_meeting_being_recorded(rig: IntelligenceRig) -> None:
    path = f"/api/meetings/{_quoted(LIVE)}/notes"

    assert rig.call("PUT", path, {"text": "[00:00:41] اگلی میٹنگ جمعرات کو\n"}) == (204, None)

    assert rig.call("GET", path) == (200, {"text": "[00:00:41] اگلی میٹنگ جمعرات کو\n"})
    assert (rig.live / "notes.md").is_file()


def test_notes_of_up_to_1_mb_are_kept_and_more_is_refused_leaving_the_old_ones(rig: IntelligenceRig) -> None:
    path = f"/api/meetings/{_quoted(PLANNING)}/notes"
    rig.call("PUT", path, {"text": "x" * (1024 * 1024)})

    status, body = rig.call("PUT", path, {"text": "ب" * (512 * 1024 + 1)})

    assert (status, body["error"]) == (400, "Notes can't be longer than 1 MB.")
    assert (rig.root / PLANNING / "notes.md").stat().st_size == 1024 * 1024


@pytest.mark.parametrize("body", [None, {}, {"text": 42}, {"text": None}, ["text"]])
def test_notes_that_are_not_text_are_refused(body: object, rig: IntelligenceRig) -> None:
    status, answer = rig.call("PUT", f"/api/meetings/{_quoted(PLANNING)}/notes", body)

    assert (status, answer["error"]) == (400, "Send the notes as text.")


def test_the_summary_is_empty_until_an_agent_saves_one(rig: IntelligenceRig) -> None:
    path = f"/api/meetings/{_quoted(PLANNING)}/summary"
    assert rig.call("GET", path) == (200, {"text": ""})

    (rig.root / PLANNING / "summary.md").write_text("# Planning call\n\n- Budget review on Thursday\n", encoding="utf-8")

    assert rig.call("GET", path) == (200, {"text": "# Planning call\n\n- Budget review on Thursday\n"})


@pytest.mark.parametrize("meeting", [
    "2026-11-18 14-00 Gone", "Not a meeting", "..", ".", "../Elsewhere", "..\\Elsewhere", "C:\\Windows", "C:",
    f"{PLANNING}/../..",
])
def test_notes_and_summary_of_a_meeting_that_is_not_there_are_a_404_and_nothing_is_written(
    meeting: str, tmp_path: Path, rig: IntelligenceRig,
) -> None:
    (rig.root / "Not a meeting").mkdir()
    (tmp_path / "Elsewhere").mkdir()
    path = f"/api/meetings/{_quoted(meeting)}"

    answers = [rig.call("GET", f"{path}/notes"), rig.call("PUT", f"{path}/notes", {"text": "x"}), rig.call("GET", f"{path}/summary")]

    assert [status for status, _body in answers] == [404, 404, 404]
    assert answers[0][1]["error"] == "That meeting isn't in your meetings folder any more."
    assert list(tmp_path.rglob("notes.md")) == []


# -- agent setup --------------------------------------------------------------------------------


def _setup_from(tmp_path: Path, executable: Path) -> dict[str, Any]:
    rig = IntelligenceRig(tmp_path, executable)
    try:
        status, body = rig.call("GET", "/api/agents/setup")
    finally:
        rig.close()
    assert status == 200
    return body


def test_the_agent_setup_of_an_installed_app_runs_the_skryb_cli_that_no_update_moves(tmp_path: Path) -> None:
    app = tmp_path / "Program Files" / "Skryb"
    for name in ("0.36.0/pythonw.exe", "0.36.0/python.exe", "0.36.0/programs/skryb-cli.exe", "python/skryb-cli.exe"):
        (app / name).parent.mkdir(parents=True, exist_ok=True)
        (app / name).write_bytes(b"MZ")
    cli = str(app / "python" / "skryb-cli.exe")

    setup = _setup_from(tmp_path, app / "0.36.0" / "pythonw.exe")

    assert (setup["command"], setup["args"]) == (cli, ["mcp"])
    assert json.loads(setup["config_json"]) == {"mcpServers": {"skryb": {"command": cli, "args": ["mcp"]}}}
    assert setup["config_json"].startswith('{\n  "mcpServers": {\n    "skryb": {\n')
    assert setup["command_line"] == f'"{cli}" mcp'


def test_the_agent_setup_of_a_source_checkout_runs_the_console_python_with_dash_m(tmp_path: Path) -> None:
    venv = tmp_path / "venv" / "Scripts"
    venv.mkdir(parents=True)
    for name in ("pythonw.exe", "python.exe"):
        (venv / name).write_bytes(b"MZ")

    windowless = _setup_from(tmp_path, venv / "pythonw.exe")
    console = _setup_from(tmp_path / "again", venv / "python.exe")

    assert (windowless["command"], windowless["args"]) == (str(venv / "python.exe"), ["-m", "skryb", "mcp"])
    assert console["command_line"] == f'"{venv / "python.exe"}" -m skryb mcp'
