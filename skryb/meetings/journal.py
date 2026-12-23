"""The lines of a meeting still running, each added to ``transcript.jsonl`` as it comes.

Writing ``transcript.json`` whole for every line takes longer with every line, so while a meeting runs that
file is only brought up to date now and then. Its ``journal`` field says how many bytes of the journal it
already holds, and whoever reads the meeting adds the rest. Without that field the journal counts for nothing,
so one left behind when the meeting ended never undoes a later correction.

Standard library only: ``query.py`` reads meetings through this with the app closed.
"""

import contextlib
import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path

from skryb.core.text_file import delete_patiently, open_patiently, put_on_disk

TRANSCRIPT_JSON = "transcript.json"
JOURNAL = "transcript.jsonl"


def add(folder: Path, changes: Iterable[dict[str, object]]) -> None:
    """Keep *changes*: lines as they now stand, or only the id of one taken out."""
    with open_patiently(folder / JOURNAL, "ab") as journal:
        for change in changes:
            # The line break comes first, so a change cut short by a full disk doesn't spoil the next one.
            journal.write(b"\n" + json.dumps(change, ensure_ascii=False).encode("utf-8", "replace"))


def flush(folder: Path) -> None:
    """Wait until the disk itself has every change so far, so that a power cut can't take them. Where another
    program keeps the journal to itself, the wait after the next line is for this one too."""
    with contextlib.suppress(OSError), open_patiently(folder / JOURNAL, "r+b") as journal:
        put_on_disk(journal)


def length(folder: Path) -> int:
    """How many bytes the journal has, starting one where there is none."""
    with open_patiently(folder / JOURNAL, "ab") as journal:
        return journal.tell()


def exists(folder: Path) -> bool:
    return (folder / JOURNAL).is_file()


def remove(folder: Path) -> None:
    """Called once ``transcript.json`` holds every line, so a journal another program keeps open may stay."""
    with contextlib.suppress(OSError):
        delete_patiently(folder / JOURNAL)


def read_transcript(folder: Path) -> object:
    """What ``transcript.json`` says, with the lines that only the journal has yet."""
    # The journal is read first: lines that reach transcript.json in between are then found there.
    journal = _read(folder)
    try:
        data: object = json.loads((folder / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError("The file is damaged.") from exc
    if isinstance(data, dict) and isinstance(held := data.get("journal"), int):
        data["entries"] = _changed(data.get("entries"), _changes(journal[held:]))
    return data


def recorded_seconds(transcript: dict[str, object]) -> float:
    """How long the meeting was recorded, as its transcript notes it once it is over; 0 in one that doesn't say."""
    noted = transcript.get("seconds")
    return float(noted) if isinstance(noted, int | float) and math.isfinite(noted) else 0.0


def _read(folder: Path) -> bytes:
    try:
        return (folder / JOURNAL).read_bytes()
    except FileNotFoundError:
        return b""


def _changes(journal: bytes) -> Iterator[dict[str, object]]:
    for line in journal.split(b"\n"):
        try:
            change = json.loads(line.rstrip(b"\0"))  # after a power cut, zeros can stand where the next line should
        except ValueError:  # blank, or cut short
            continue
        if isinstance(change, dict):
            yield change


def _changed(entries: object, changes: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    lines = {str(line.get("id")): line for line in (entries if isinstance(entries, list) else []) if isinstance(line, dict)}
    for change in changes:
        if "text" in change:
            lines[str(change.get("id"))] = change
        else:
            lines.pop(str(change.get("id")), None)
    return list(lines.values())
