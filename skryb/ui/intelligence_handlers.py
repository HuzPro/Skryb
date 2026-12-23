"""Search across every saved meeting, a meeting's notes and summary, and the MCP config an agent needs.

Search reads meetings through the same ``MeetingLibrary`` as ``skryb meetings`` and ``skryb mcp``,
one long-lived index for the app. The app writes ``notes.md`` for the shell's notepad but never
``summary.md``: only an agent does, through the MCP server.
"""

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from skryb.core.installed_versions import IN_A_TERMINAL, program
from skryb.downloads.failure import in_words
from skryb.meetings.query import NOTES_MD, MeetingLibrary, read_notes, read_summary, write_atomic
from skryb.meetings.storage import meeting_folder
from skryb.ui.api_server import ApiError, ApiRequest, ApiResponse, Route
from skryb.ui.shapes import Fields

if TYPE_CHECKING:
    from skryb.meetings.recorder import MeetingRecorder

_NOTES_MAX_BYTES = 1024 * 1024
_HITS = 50
_MOST_HITS = 200
_NO_CONTENT = ApiResponse(204)


def live_meeting_folder(recorder: "MeetingRecorder", meeting_id: str) -> Path | None:
    """The folder of the meeting being recorded or transcribed, if that is *meeting_id*."""
    session = recorder.live_session(meeting_id)
    return None if session is None else session.folder


def mcp_command(executable: Path) -> tuple[str, list[str]]:
    """How an agent starts ``skryb mcp``: an installed app's ``skryb-cli.exe``, which no update moves, else this Python."""
    cli = program(IN_A_TERMINAL, executable.parent)
    if cli.is_file():
        return str(cli), ["mcp"]
    console = executable.with_name("python.exe")
    windowless = executable.name.lower() == "pythonw.exe" and console.is_file()
    return str(console if windowless else executable), ["-m", "skryb", "mcp"]


class IntelligenceApi:
    def __init__(
        self,
        library: MeetingLibrary,
        *,
        folder: Callable[[], Path],
        live_folder: Callable[[str], Path | None],
        executable: Path = Path(sys.executable),
    ) -> None:
        self._library = library
        self._folder = folder
        self._live_folder = live_folder
        self._executable = executable

    def routes(self) -> list[Route]:
        return [
            ("GET", "/api/meeting-search", self._search),
            ("GET", "/api/meetings/{id}/notes", self._notes),
            ("PUT", "/api/meetings/{id}/notes", self._save_notes),
            ("GET", "/api/meetings/{id}/summary", self._summary),
            ("GET", "/api/agents/setup", self._setup),
        ]

    def _search(self, request: ApiRequest) -> ApiResponse:
        hits, more = self._library.search(request.query.get("q", ""), limit=_limit(request.query.get("limit")))
        return ApiResponse(200, {"hits": [hit.json() for hit in hits], "more": more})

    def _notes(self, request: ApiRequest) -> ApiResponse:
        return ApiResponse(200, {"text": read_notes(self._meeting_folder(request))})

    def _save_notes(self, request: ApiRequest) -> ApiResponse:
        try:
            text = Fields(request.body, "body").text("text")
        except ValueError as exc:
            raise ApiError(400, "Send the notes as text.", str(exc)) from exc
        if len(text.encode("utf-8", "replace")) > _NOTES_MAX_BYTES:
            raise ApiError(400, "Notes can't be longer than 1 MB.")
        folder = self._meeting_folder(request)
        try:
            write_atomic(folder / NOTES_MD, text)
        except OSError as exc:
            raise ApiError(400, f"Couldn't save your notes. {in_words(exc)}") from exc
        return _NO_CONTENT

    def _summary(self, request: ApiRequest) -> ApiResponse:
        return ApiResponse(200, {"text": read_summary(self._meeting_folder(request))})

    def _setup(self, _request: ApiRequest) -> ApiResponse:
        command, args = mcp_command(self._executable)
        config = {"mcpServers": {"skryb": {"command": command, "args": args}}}
        return ApiResponse(200, {
            "command": command,
            "args": args,
            "config_json": json.dumps(config, indent=2),
            "command_line": f'"{command}" {subprocess.list2cmdline(args)}',
        })

    def _meeting_folder(self, request: ApiRequest) -> Path:
        meeting_id = request.params["id"]
        folder = self._live_folder(meeting_id) or meeting_folder(self._folder(), meeting_id)
        if folder is None:
            raise ApiError(404, "That meeting isn't in your meetings folder any more.")
        return folder


def _limit(raw: str | None) -> int:
    if raw is None or not raw.strip():
        return _HITS
    if not raw.strip().isdigit():
        raise ApiError(400, "The number of hits must be a whole number.", f"limit={raw}")
    return min(max(int(raw), 1), _MOST_HITS)
