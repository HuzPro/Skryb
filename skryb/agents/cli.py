"""``skryb dictate``, ``skryb meetings``, ``skryb mcp`` and ``skryb transcribe``: Skryb from a terminal or an agent.

``skryb.__main__`` hands these over before the app starts anything, so they import none of it.
The CLI is the user at their own terminal, so unlike the MCP server it reads meetings whether or
not agent access is on in Settings.
"""

import argparse
import io
import json
import sys
from collections.abc import Callable
from pathlib import Path

from skryb.agents.formats import FORMATS, render
from skryb.meetings.query import (
    Hit,
    MeetingLibrary,
    QueryError,
    clock,
    meetings_folder,
    meetings_language,
    read_config,
    select_lines,
)

_INTERRUPTED = 130
# The languages a file can be transcribed in; the app turns down any other.
_FILE_LANGUAGES = ("en", "ur", "ar")


def run(arguments: list[str]) -> int:
    _speak_utf8()
    options = _parser().parse_args(arguments)
    handler: Callable[[argparse.Namespace], int] = options.handler
    try:
        return handler(options)
    except QueryError as refusal:
        return _complain(str(refusal))
    except OSError as exc:
        return _complain(f"{exc.strerror or exc}: {exc.filename}" if exc.filename else str(exc))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skryb", description="Skryb from the command line.")
    commands = parser.add_subparsers(required=True, metavar="command")

    dictate = commands.add_parser("dictate", help="start or stop a dictation in the running app")
    dictate.add_argument("action", nargs="?", choices=("toggle", "start", "stop", "cancel", "status"), default="toggle",
                         help="default: toggle, which starts or stops like your shortcut")
    dictate.set_defaults(handler=_dictate)

    meetings = commands.add_parser("meetings", help="list, search and print saved meetings")
    actions = meetings.add_subparsers(required=True, metavar="action")
    listing = actions.add_parser("list", help="saved meetings, newest first")
    listing.add_argument("--limit", type=int, default=50)
    listing.add_argument("--json", action="store_true", help="JSON for scripts")
    listing.set_defaults(handler=_list)

    search = actions.add_parser("search", help="find text in every meeting's lines and notes")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=20)
    search.add_argument("--meeting", metavar="ID", help="search only this meeting")
    search.add_argument("--json", action="store_true", help="JSON for scripts")
    search.set_defaults(handler=_search)

    show = actions.add_parser("show", help="print one meeting")
    show.add_argument("id", help="the meeting's id (from list) or its folder name")
    show.add_argument("--speaker", help="only this speaker's lines (a name or a key such as them:1)")
    show.add_argument("--from", dest="start", type=float, metavar="SECONDS")
    show.add_argument("--to", dest="end", type=float, metavar="SECONDS")
    show.add_argument("--format", choices=FORMATS, default="txt")
    show.set_defaults(handler=_show)

    mcp = commands.add_parser("mcp", help="serve meetings to an agent over MCP (stdio)")
    mcp.set_defaults(handler=_mcp)

    transcribe = commands.add_parser("transcribe", help="transcribe an audio or video file with the running app")
    transcribe.add_argument("file", type=Path)
    transcribe.add_argument(
        "--lang", choices=_FILE_LANGUAGES, help="default: the meetings language in Settings, or en when that is English and Urdu mixed",
    )
    transcribe.add_argument("--format", choices=FORMATS, default="txt")
    transcribe.add_argument("-o", "--output", type=Path, help="write the transcript here instead of printing it")
    transcribe.set_defaults(handler=_transcribe)
    return parser


def _dictate(options: argparse.Namespace) -> int:
    from skryb.agents.running_app import RunningApp

    app = RunningApp.find()
    if options.action == "status":
        return _print(f"{app.state()}\n")
    app.call("POST", f"/api/dictation/{options.action}")
    return 0


def _library() -> MeetingLibrary:
    config = read_config()
    return MeetingLibrary(lambda: meetings_folder(config))


def _list(options: argparse.Namespace) -> int:
    meetings = _library().meetings()[: max(0, options.limit)]
    if options.json:
        return _print_json([meeting.summary_json() for meeting in meetings])
    if not meetings:
        return _print("No saved meetings.\n")
    rows = [
        f"{m.id:<17} {m.started[:16].replace('T', ' ')}  {clock(m.seconds)}  {len(m.lines):>5} lines  "
        f"{'notes ' if m.has_notes else '      '}{'summary ' if m.has_summary else '        '}{m.title}"
        for m in meetings
    ]
    return _print("\n".join(rows) + "\n")


def _search(options: argparse.Namespace) -> int:
    hits, more = _library().search(options.query, limit=max(1, options.limit), meeting_id=options.meeting)
    if options.json:
        return _print_json({"hits": [{**hit.json(), "meeting_id": hit.meeting.id} for hit in hits], "more": more})
    if not hits:
        return _print(f"Nothing matches \"{options.query.strip()}\".\n")
    return _print("".join(map(_hit_row, hits)) + ("(more: raise --limit)\n" if more else ""))


def _show(options: argparse.Namespace) -> int:
    meeting = _library().find(options.id)
    lines = select_lines(meeting, speaker=options.speaker, start=options.start, end=options.end)
    return _print(render(meeting, lines, options.format))


def _mcp(_options: argparse.Namespace) -> int:
    from skryb.agents.mcp_server import main

    return main()


def _transcribe(options: argparse.Namespace) -> int:
    from skryb.agents.running_app import RunningApp, transcribe

    file = options.file.expanduser().resolve()
    if not file.is_file():
        return _complain(f"There is no file at {file}.")
    config = read_config()
    configured = meetings_language(config)
    language = options.lang or (configured if configured in _FILE_LANGUAGES else "en")
    app = RunningApp.find()
    progress = _Progress()
    try:
        meeting = transcribe(app, MeetingLibrary(lambda: meetings_folder(config)), file, language, report=progress)
    except KeyboardInterrupt:
        progress.end()
        sys.stderr.write(
            "Stopped waiting. Skryb is still transcribing the file; it will be under Meetings when it's done "
            "(skryb meetings list).\n",
        )
        return _INTERRUPTED
    finally:
        progress.end()
    if not meeting.lines:
        sys.stderr.write("Skryb found nothing to transcribe in the file, or stopped early; its page under Meetings says why.\n")
    transcript = render(meeting, meeting.lines, options.format)
    if options.output is not None:
        options.output.write_text(transcript, encoding="utf-8", newline="\n")
    else:
        _print(transcript)
    sys.stderr.write(f"Saved as meeting {meeting.id} in {meeting.folder}\n")
    return 0


class _Progress:
    """Each change of status on stderr: rewritten in place in a terminal, one per line in a log."""

    def __init__(self) -> None:
        self._in_place = sys.stderr.isatty()
        self._open = False

    def __call__(self, status: str) -> None:
        sys.stderr.write(f"\r{status:<60}" if self._in_place else f"{status}\n")
        sys.stderr.flush()
        self._open = self._in_place

    def end(self) -> None:
        if self._open:
            sys.stderr.write("\n")
            self._open = False


def _hit_row(hit: Hit) -> str:
    where = f"[{clock(hit.start)}] " if hit.start is not None else ""
    said = hit.snippet.replace("\u0002", "«").replace("\u0003", "»")
    field = {"text": "", "english": " (English)", "note": " (note)"}[hit.field]
    return f"{hit.meeting.id}  {where}{hit.speaker}{field}: {said}\n"


def _speak_utf8() -> None:
    """UTF-8 out whatever the console's code page, and plain ``\\n`` when piped: Arabic and Urdu arrive intact."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace", newline="\n")


def _print(text: str) -> int:
    sys.stdout.write(text)
    sys.stdout.flush()
    return 0


def _print_json(document: object) -> int:
    return _print(json.dumps(document, ensure_ascii=False, indent=1) + "\n")


def _complain(message: str) -> int:
    sys.stderr.write(message + "\n")
    return 1
