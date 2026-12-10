"""A meeting's lines written out as text, Markdown, JSON or subtitles, for ``skryb meetings show`` and ``skryb transcribe``."""

import json
from collections.abc import Callable, Sequence

from skryb.meetings.query import Line, Meeting, clock, line_text

FORMATS = ("txt", "md", "json", "srt", "vtt")
# A cue that ends where it starts shows for no time at all in most players.
_SHORTEST_CUE_SECONDS = 1.0


def render(meeting: Meeting, lines: Sequence[Line], format: str) -> str:
    return _RENDERERS[format](meeting, lines)


def _text(_meeting: Meeting, lines: Sequence[Line]) -> str:
    return "".join(map(line_text, lines))


def _markdown(meeting: Meeting, lines: Sequence[Line]) -> str:
    out = [f"# {meeting.title}", "", f"Meeting {meeting.id}, started {meeting.started}."]
    previous = None
    for line in lines:
        if line.key != previous:
            out += ["", f"**{line.speaker}** [{clock(line.start)}]"]
            previous = line.key
        out.append(line.text)
        if line.english:
            out.append(f"> {line.english}")
    return "\n".join(out) + "\n"


def _json(meeting: Meeting, lines: Sequence[Line]) -> str:
    document = {
        **meeting.summary_json(),
        "lines": [
            {
                "entry_id": line.entry_id, "key": line.key, "speaker": line.speaker,
                "start": line.start, "end": line.end, "text": line.text, "english": line.english,
            }
            for line in lines
        ],
    }
    return json.dumps(document, ensure_ascii=False, indent=1) + "\n"


def _srt(_meeting: Meeting, lines: Sequence[Line]) -> str:
    cues = []
    for number, line in enumerate(lines, start=1):
        english = f"\n{line.english}" if line.english else ""
        cues.append(
            f"{number}\n{_cue_time(line.start, ',')} --> {_cue_time(_cue_end(line), ',')}\n"
            f"{line.speaker}: {line.text}{english}\n",
        )
    return "\n".join(cues)


def _vtt(_meeting: Meeting, lines: Sequence[Line]) -> str:
    cues = ["WEBVTT\n"]
    for line in lines:
        english = f"\n{_escaped(line.english)}" if line.english else ""
        cues.append(
            f"{_cue_time(line.start, '.')} --> {_cue_time(_cue_end(line), '.')}\n"
            f"<v {_escaped(line.speaker)}>{_escaped(line.text)}{english}\n",
        )
    return "\n".join(cues)


def _cue_end(line: Line) -> float:
    return line.end if line.end > line.start else line.start + _SHORTEST_CUE_SECONDS


def _cue_time(seconds: float, separator: str) -> str:
    milliseconds = max(0, round(seconds * 1000))
    whole, fraction = divmod(milliseconds, 1000)
    return f"{whole // 3600:02}:{whole // 60 % 60:02}:{whole % 60:02}{separator}{fraction:03}"


def _escaped(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


_RENDERERS: dict[str, Callable[[Meeting, Sequence[Line]], str]] = {
    "txt": _text, "md": _markdown, "json": _json, "srt": _srt, "vtt": _vtt,
}
