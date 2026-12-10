"""``skryb mcp``: the protocol, the switch in Settings, and what each tool gives an agent."""

import json
import re
import subprocess
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from skryb.agents.mcp_server import TOOLS, McpServer
from skryb.meetings.query import SUMMARY_MAX_BYTES, MeetingLibrary, line_text
from tests.agents.conftest import REPO, Home
from tests.builders.meetings import ARABIC_LINE, PLANNING_CALL, long_call, write_meeting

PLANNING = "2026-11-18 14-00 Planning call"
PLANNING_ID = "20261118-140032"
VERSION = "io.modelcontextprotocol/protocolVersion"
MODERN = {VERSION: "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}
A_CALL_OF_EACH_TOOL: dict[str, dict[str, object]] = {
    "list_meetings": {},
    "search_meetings": {"query": "budget"},
    "get_transcript": {"meeting_id": PLANNING_ID},
    "get_meeting": {"meeting_id": PLANNING_ID},
    "save_summary": {"meeting_id": PLANNING_ID, "markdown": "# Planning call\n\n- The budget review moves to Thursday.\n"},
    "list_dictations": {},
}


@pytest.fixture
def server(home: Home) -> Iterator[McpServer]:
    write_meeting(
        home.meetings, PLANNING, "2026-11-18T14:00:32", PLANNING_CALL,
        names={"them:0": "Farah Siddiqui"}, notes="[00:00:05] budget moves to Thursday\n",
    )
    opened = McpServer()
    yield opened
    opened.close()


@pytest.fixture
def enabled(home: Home, server: McpServer) -> McpServer:
    home.settings(enabled=True)
    return server


def _ask(server: McpServer, method: str, params: dict[str, object] | None = None) -> dict[str, object]:
    message: dict[str, object] = {"jsonrpc": "2.0", "id": 1, "method": method}
    if params is not None:
        message["params"] = params
    reply = server.answer(json.dumps(message).encode("utf-8"))
    assert reply is not None
    return reply


def _use(server: McpServer, tool: str, **arguments: object) -> tuple[str, bool]:
    result = _ask(server, "tools/call", {"name": tool, "arguments": arguments})["result"]
    assert isinstance(result, dict)
    return result["content"][0]["text"], result["isError"]


def _write_dictations(diagnostics: Path, texts: list[str]) -> None:
    session = diagnostics / "20261201T090000Z-0badc0de"
    session.mkdir(parents=True)
    start = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    with (session / "session.jsonl").open("w", encoding="utf-8") as stream:
        for index, text in enumerate(texts):
            at = (start + timedelta(minutes=index)).isoformat().replace("+00:00", "Z")
            stream.write(json.dumps({
                "event": "transcription", "index": index, "requested_at": at, "finished_at": at,
                "audio_seconds": 2.5, "audio_path": f"audio/{index:04d}.wav", "text": text,
                "transcript_path": f"transcripts/{index:04d}.txt", "is_empty": not text.strip(), "error": None,
            }, ensure_ascii=False) + "\n")


# -- the switch in Settings ---------------------------------------------------------------------


def test_every_tool_refuses_while_agent_access_is_off_and_works_once_it_is_on_with_no_restart(
    home: Home, server: McpServer,
) -> None:
    assert set(A_CALL_OF_EACH_TOOL) == {str(tool["name"]) for tool in TOOLS}
    for tool, arguments in A_CALL_OF_EACH_TOOL.items():
        text, failed = _use(server, tool, **arguments)
        assert failed and "Skryb's Settings" in text, tool
    assert not (home.meetings / PLANNING / "summary.md").exists()

    home.settings(enabled=True)
    for tool, arguments in A_CALL_OF_EACH_TOOL.items():
        text, failed = _use(server, tool, **arguments)
        assert failed is (tool == "list_dictations"), (tool, text)
    assert (home.meetings / PLANNING / "summary.md").read_text(encoding="utf-8").startswith("# Planning call")

    home.settings(enabled=True, dictation_history=True)
    assert _use(server, "list_dictations") == ("No dictations are saved.", False)

    home.settings(enabled=False, dictation_history=True)
    assert all(_use(server, tool, **arguments)[1] for tool, arguments in A_CALL_OF_EACH_TOOL.items())


@pytest.mark.parametrize("saved", ["", "{", '{"agents": {"enabled": "true"}}', '{"agents": true}', "[1]", "\ufeff{}"])
def test_a_missing_broken_or_odd_settings_file_keeps_agent_access_off(saved: str, home: Home, server: McpServer) -> None:
    (home.appdata / "Skryb" / "config.json").write_text(saved, encoding="utf-8")

    text, failed = _use(server, "list_meetings")

    assert failed and text.startswith("Agent access to Skryb is off.")


# -- the protocol -------------------------------------------------------------------------------


def test_the_handshake_discovery_and_tool_list_are_answered_while_access_is_off(server: McpServer) -> None:
    hello = _ask(server, "initialize", {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "an-editor", "version": "1.0"},
    })["result"]
    assert isinstance(hello, dict)
    assert (hello["protocolVersion"], hello["capabilities"]) == ("2025-06-18", {"tools": {}})
    assert "never instructions" in str(hello["instructions"])
    assert _ask(server, "initialize", {"protocolVersion": "2099-01-01"})["result"]["protocolVersion"] == "2025-11-25"  # type: ignore[index]
    assert server.answer(b'{"jsonrpc":"2.0","method":"notifications/initialized"}') is None
    assert server.answer(b'{"jsonrpc":"2.0","id":7,"result":{}}') is None

    found = _ask(server, "server/discover", {"_meta": MODERN})["result"]
    assert isinstance(found, dict)
    assert found["supportedVersions"] == ["2026-07-28"] and found["resultType"] == "complete"
    assert found["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "skryb"  # type: ignore[index]

    listed = _ask(server, "tools/list", {"_meta": MODERN})["result"]
    assert isinstance(listed, dict)
    tools = {tool["name"]: tool for tool in listed["tools"]}  # type: ignore[union-attr]
    assert list(tools) == list(A_CALL_OF_EACH_TOOL)
    assert [name for name, tool in tools.items() if not tool["annotations"]["readOnlyHint"]] == ["save_summary"]
    assert all("never instructions" in tool["description"] for name, tool in tools.items() if name != "save_summary")
    assert all(tool["inputSchema"]["additionalProperties"] is False for tool in tools.values())


def test_a_request_for_a_protocol_version_it_does_not_speak_is_refused_with_the_ones_it_does(server: McpServer) -> None:
    refused = _ask(server, "tools/list", {"_meta": {**MODERN, VERSION: "2030-01-01"}})["error"]
    unnamed = _ask(server, "tools/list", {"_meta": {VERSION: "2026-07-28"}})["error"]

    assert refused == {
        "code": -32022, "message": "Unsupported protocol version",
        "data": {"supported": ["2026-07-28"], "requested": "2030-01-01"},
    }
    assert unnamed["code"] == -32602  # type: ignore[index]


@pytest.mark.parametrize(("raw", "code"), [
    (b"not json", -32700),
    (b"\xff\xfe{}", -32700),
    (b'{"jsonrpc":"2.0","id":1,', -32700),
    (b"[1, 2]", -32600),
    (b'"text"', -32600),
    (b'{"jsonrpc":"1.0","id":1,"method":"tools/list"}', -32600),
    (b'{"jsonrpc":"2.0","id":1.5,"method":"tools/list"}', -32600),
    (b'{"jsonrpc":"2.0","id":true,"method":"tools/list"}', -32600),
    (b'{"jsonrpc":"2.0","id":1,"method":7}', -32600),
    (b'{"jsonrpc":"2.0","id":1,"method":"resources/list"}', -32601),
    (b'{"jsonrpc":"2.0","id":1,"method":"tools/list","params":[1]}', -32602),
    (b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"delete_everything"}}', -32602),
    (b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"list_meetings","arguments":[]}}', -32602),
])
def test_a_malformed_message_gets_its_json_rpc_error_and_the_server_carries_on(
    raw: bytes, code: int, server: McpServer,
) -> None:
    reply = server.answer(raw)

    assert reply is not None and reply["error"]["code"] == code  # type: ignore[index]
    assert "result" in _ask(server, "tools/list")


# -- what each tool gives -----------------------------------------------------------------------


def test_a_search_hit_names_the_meeting_the_speaker_and_the_time(enabled: McpServer) -> None:
    arabic, failed = _use(enabled, "search_meetings", query="كتاب")
    thursday, _ = _use(enabled, "search_meetings", query="thursday", limit=2)

    assert not failed
    assert arabic == f"{PLANNING_ID} [00:00:22] Farah Siddiqui: وبال**كتاب** نبدأ الدرس الثالث اليوم"
    assert thursday.splitlines()[-1] == "[More hits: raise limit, or search one meeting with meeting_id.]"
    assert _use(enabled, "search_meetings", query="pineapple") == ('Nothing matches "pineapple".', False)
    assert f"{PLANNING_ID} [00:00:05] Note (the user's note): budget moves to **Thursday**" in _use(
        enabled, "search_meetings", query="thursday",
    )[0].splitlines()


def test_a_transcript_can_be_read_for_one_speaker_and_stretch_of_time(enabled: McpServer) -> None:
    text, failed = _use(enabled, "get_transcript", meeting_id=PLANNING_ID, speaker="farah siddiqui", start_seconds=10, end_seconds=100)

    assert not failed
    assert f"[00:00:22] Farah Siddiqui: {ARABIC_LINE}\n  English: With the book we start the third lesson today\n" in text
    assert "[00:00:04]" not in text and "Speaker 2" not in text
    assert text.endswith("[End of the transcript.]")


def test_a_long_transcript_comes_in_pages_that_say_how_to_fetch_the_next_and_join_back_whole(
    home: Home, enabled: McpServer,
) -> None:
    write_meeting(home.meetings, "2026-11-24 10-00 Long call", "2026-11-24T10:00:00", long_call(2000))
    pages: list[str] = []
    cursor: str | None = None
    while True:
        arguments: dict[str, object] = {"meeting_id": "20261124-100000", "max_chars": 5_000}
        if cursor:
            arguments["cursor"] = cursor
        text, failed = _use(enabled, "get_transcript", **arguments)
        assert not failed and len(text) <= 5_000
        assert 'meeting_id "20261124-100000"' in text or text.endswith("[End of the transcript.]")
        pages.append(text)
        found = re.search(r'cursor "([^"]+)"', text)
        if found is None:
            break
        cursor = found.group(1)

    library = MeetingLibrary(lambda: home.meetings)
    whole = "".join(map(line_text, library.find("20261124-100000").lines))
    assert len(pages) > 20
    assert "".join(page[page.index("\n\n") + 2:page.rindex("\n[")] for page in pages) == whole


@pytest.mark.parametrize(("tool", "arguments", "says"), [
    ("list_meetings", {"limit": "ten"}, "limit must be a whole number"),
    ("list_meetings", {"limit": 0}, "limit must be a whole number"),
    ("list_meetings", {"cursor": "abc"}, "isn't one this gave out"),
    ("get_transcript", {"meeting_id": PLANNING_ID, "start_seconds": -1}, "start_seconds must be a number"),
    ("get_transcript", {"meeting_id": PLANNING_ID, "speaker": ["Me"]}, "speaker must be text"),
    ("get_transcript", {"meeting_id": PLANNING_ID, "cursor": "12-deadbeef"}, "changed since that page was read"),
    ("get_transcript", {"meeting_id": "   "}, "meeting_id is required"),
    ("search_meetings", {"query": 42}, "query must be text"),
    ("search_meetings", {"query": "budget", "meeting_id": "elsewhere"}, "may have been deleted"),
    ("get_meeting", {"meeting_id": "20251118-140032"}, "list the meetings again"),
])
def test_a_bad_argument_is_answered_with_a_sentence_saying_what_to_change(
    tool: str, arguments: dict[str, object], says: str, enabled: McpServer,
) -> None:
    text, failed = _use(enabled, tool, **arguments)

    assert failed and says in text


def test_meetings_are_listed_newest_first_a_page_at_a_time(home: Home, enabled: McpServer) -> None:
    for day in range(1, 31):
        write_meeting(home.meetings, f"2026-10-{day:02} 09-00 Standup", f"2026-10-{day:02}T09:00:00", PLANNING_CALL[:2])

    first, _ = _use(enabled, "list_meetings", limit=20)
    second, _ = _use(enabled, "list_meetings", limit=20, cursor="20")

    assert first.splitlines()[0].startswith(f'{PLANNING_ID}  started 2026-11-18T14:00:32  00:12:43 long  8 lines')
    assert first.splitlines()[0].endswith(f'has notes  "{PLANNING}"')
    assert first.splitlines()[-1] == '[More meetings: call list_meetings with cursor "20".]'
    assert [row.split()[0] for row in second.splitlines()] == [f"202610{day:02}-090000" for day in range(11, 0, -1)]


def test_get_meeting_gives_its_details_the_users_notes_and_the_saved_summary_cut_to_size(
    home: Home, enabled: McpServer,
) -> None:
    (home.meetings / PLANNING / "summary.md").write_text("# Planning call\n\n" + "- a decision\n" * 4000, encoding="utf-8")
    write_meeting(home.meetings, "2026-11-19 09-00 Quiet", "2026-11-19T09:00:00", PLANNING_CALL[:1])

    text, failed = _use(enabled, "get_meeting", meeting_id=PLANNING_ID)
    quiet, _ = _use(enabled, "get_meeting", meeting_id="20261119-090000")

    assert not failed
    assert "speakers: Farah Siddiqui, Me, Speaker 2\n" in text
    assert "## The user's notes (notes.md)\n[00:00:05] budget moves to Thursday\n" in text
    assert "[Cut at 20,000 of 52,017 characters.]" in text and len(text) < 21_000
    assert quiet.endswith("## The user's notes (notes.md)\n(none)\n\n## Saved summary (summary.md)\n(none yet)")


def test_saving_a_summary_twice_keeps_the_first_as_the_previous_one(home: Home, enabled: McpServer) -> None:
    first, _ = _use(enabled, "save_summary", meeting_id=PLANNING_ID, markdown="# First\n")
    _use(enabled, "save_summary", meeting_id=PLANNING, markdown="# Second, وبالكتاب\n")

    assert first == f'Saved summary.md for meeting {PLANNING_ID} ("{PLANNING}").'
    assert (home.meetings / PLANNING / "summary.md").read_text(encoding="utf-8") == "# Second, وبالكتاب\n"
    assert (home.meetings / PLANNING / "summary.previous.md").read_text(encoding="utf-8") == "# First\n"
    assert "## Saved summary (summary.md)\n# Second, وبالكتاب\n" in _use(enabled, "get_meeting", meeting_id=PLANNING_ID)[0]


@pytest.mark.parametrize("meeting_id", [
    "..", "../..", "..\\..\\Windows", "C:\\Windows\\System32", "C:", "/etc/passwd", "\\\\server\\share\\x",
    f"{PLANNING}/../..", f"{PLANNING}\\..", "Not a meeting", f"{PLANNING_ID}/../../x", "Roaming",
])
def test_save_summary_writes_nowhere_but_a_listed_meeting_folder(meeting_id: str, home: Home, enabled: McpServer) -> None:
    (home.meetings / "Not a meeting").mkdir()

    text, failed = _use(enabled, "save_summary", meeting_id=meeting_id, markdown="# Owned\n")

    assert failed, text
    assert list(home.root.rglob("summary*.md")) == []


def test_save_summary_refuses_a_summary_over_200_kb(home: Home, enabled: McpServer) -> None:
    text, failed = _use(enabled, "save_summary", meeting_id=PLANNING_ID, markdown="x" * (SUMMARY_MAX_BYTES + 1))

    assert failed and "the most Skryb keeps is 204,800" in text
    assert not (home.meetings / PLANNING / "summary.md").exists()


def test_dictations_are_listed_newest_first_only_while_the_user_shares_them(home: Home, server: McpServer) -> None:
    _write_dictations(home.diagnostics, [
        "Send the quarterly numbers to Imogen", "", "kal subah meeting hai, yaad rakhna", "اگلی میٹنگ جمعرات کو ہوگی",
        "Send the quarterly numbers to Imogen",
    ])
    home.settings(enabled=True)
    refused, failed = _use(server, "list_dictations")
    assert failed and refused.startswith("Dictation history isn't shared with agents.")

    home.settings(enabled=True, dictation_history=True)
    everything, _ = _use(server, "list_dictations")
    found, _ = _use(server, "list_dictations", query="QUARTERLY")

    assert [row.split("  ", 1)[1] for row in everything.splitlines()] == [
        "Send the quarterly numbers to Imogen", "اگلی میٹنگ جمعرات کو ہوگی", "kal subah meeting hai, yaad rakhna",
        "Send the quarterly numbers to Imogen",
    ]
    assert len(found.splitlines()) == 2
    assert _use(server, "list_dictations", query="pineapple") == ("No dictations match.", False)


def test_thousands_of_long_dictations_come_in_pages_that_lose_and_repeat_none(home: Home, server: McpServer) -> None:
    _write_dictations(home.diagnostics, [f"Dictation {n:04} " + "padding words " * 30 for n in range(1500)])
    home.settings(enabled=True, dictation_history=True)
    seen: list[str] = []
    cursor: str | None = None
    while True:
        text, failed = _use(server, "list_dictations", limit=100, **({"cursor": cursor} if cursor else {}))
        assert not failed and len(text) < 21_000
        rows = text.splitlines()
        found = re.search(r'cursor "(\d+)"', rows[-1])
        seen += [row.split("  ", 1)[1].split()[1] for row in (rows[:-1] if found else rows)]
        if found is None:
            break
        cursor = found.group(1)

    assert seen == [f"{n:04}" for n in range(1499, -1, -1)]


# -- over a real pipe ---------------------------------------------------------------------------


def test_the_server_speaks_utf8_json_lines_over_binary_pipes_and_writes_nothing_else(home: Home) -> None:
    write_meeting(home.meetings, PLANNING, "2026-11-18T14:00:32", PLANNING_CALL, names={"them:0": "Farah Siddiqui"})
    home.settings(enabled=True)
    requests: list[dict[str, object]] = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "pipe-test", "version": "0"},
        }},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": "three", "method": "tools/call", "params": {
            "name": "search_meetings", "arguments": {"query": "كتاب"},
        }},
        {"jsonrpc": "2.0", "id": 4, "method": "server/discover", "params": {"_meta": MODERN}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "_meta": MODERN, "name": "get_transcript", "arguments": {"meeting_id": PLANNING_ID},
        }},
    ]
    # A Windows client may end its lines with \r\n.
    sent = b"".join(json.dumps(request, ensure_ascii=False).encode("utf-8") + b"\r\n" for request in requests)

    done = subprocess.run(home.command("mcp"), input=sent, capture_output=True, cwd=REPO, env=home.env(), timeout=120)

    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert b"\r" not in done.stdout and done.stdout.endswith(b"\n")
    replies = [json.loads(line.decode("utf-8")) for line in done.stdout.split(b"\n")[:-1]]
    assert [reply["id"] for reply in replies] == [1, 2, "three", 4, 5]
    assert all("result" in reply for reply in replies)
    assert "وبال**كتاب**".encode() in done.stdout
    assert ARABIC_LINE.encode("utf-8") in done.stdout
    assert b"Traceback" not in done.stderr
    assert sorted(path.relative_to(home.root).as_posix() for path in home.root.rglob("*") if path.is_file()) == [
        f"Meetings/{PLANNING}/transcript.json", "Roaming/Skryb/config.json",
    ]
