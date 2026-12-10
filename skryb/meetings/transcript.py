"""The growing transcript of one meeting: its lines, speaker names and saved files.

``transcript.json`` and ``transcript.md`` are rewritten whole on every line,
in the layout the standalone meeting transcriber wrote, so meetings it saved
open here unchanged. With Show English on, an Arabic line gets its English
and a gloss under each word a moment later, and is published again under the
same id.
"""

import functools
import json
import logging
import os
import re
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

from skryb.meetings.segmenter import Segment
from skryb.people.hints import hint_text
from skryb.people.terms import load_terms
from skryb.translation.translator import Translation, has_arabic

Event = dict[str, object]
Publish = Callable[[Event], None]
# Hands an Arabic line to the translation thread, which calls back with its English.
English = Callable[[str, Callable[[Translation], None]], None]

TRANSCRIPT_JSON = "transcript.json"
TRANSCRIPT_MD = "transcript.md"
_ECHO_SHARE = 0.6
_MERGE_GAP_SECONDS = 2.0
_MERGE_MAX_SECONDS = 30.0
_TRACKS = ("me", "them")
# Words a sentence never ends on: a full stop right before a merged continuation was a pause, not a sentence end.
_PAUSE_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "my", "your", "our", "their", "like",
    "ke", "ki", "ka", "aur", "se", "ko",
})
_DANGLING_PAUSE = re.compile(r"(?<=\s)([^\W\d_]+)\.$")
_LEADING_WORD = re.compile(r"^([^\W\d_][\w'’]*)")
_MID_SENTENCE_CAPITAL = re.compile(r"(?<=[\w,;:] )([A-Z][\w'’]*)")
_logger = logging.getLogger(__name__)


def asr_context(people: Path, names: dict[str, str]) -> str | None:
    """The names-and-terms hint for one clip: the people and terms list, re-read each time so edits apply
    mid-meeting, and the speaker names typed in this meeting."""
    return hint_text(load_terms(people), names.values())


@dataclass
class Entry:
    id: int
    track: str  # "me" (microphone) or "them" (speaker output)
    speaker: int
    start: float
    end: float
    text: str
    # Show English: the line in English, and each written word with its English gloss.
    english: str = ""
    words: list[tuple[str, str]] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.track}:{self.speaker}"


def default_label(key: str) -> str:
    track, _, speaker = key.partition(":")
    return "Me" if track == "me" else f"Speaker {int(speaker) + 1}"


def is_speaker_key(key: str) -> bool:
    track, _, speaker = key.partition(":")
    return track in _TRACKS and speaker.isascii() and speaker.isdigit()


def _words(text: str) -> list[str]:
    return re.findall(r"[\w']+", text.lower())


def is_echo(mic: Entry, speakers: Entry) -> bool:
    """The mic heard the same words the speakers played at the same time."""
    if min(mic.end, speakers.end) <= max(mic.start, speakers.start):
        return False
    a, b = _words(mic.text), _words(speakers.text)
    if not a or not b:
        return False
    matched = sum(block.size for block in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return matched / min(len(a), len(b)) >= _ECHO_SHARE


def _ignore(_event: Event) -> None:
    return None


class Transcript:
    """One meeting's lines, names and files; every change is saved before it is published."""

    def __init__(self, folder: Path, started: datetime, publish: Publish = _ignore) -> None:
        self.folder = folder
        self.started = started
        self.entries: list[Entry] = []
        self.names: dict[str, str] = {}
        # Set while Show English is on: every Arabic line added is handed to it.
        self.english: English | None = None
        self._publish = publish
        self._lock = threading.Lock()
        self._next_id = 0

    @classmethod
    def load(cls, folder: Path, publish: Publish = _ignore) -> "Transcript":
        """A saved meeting, read back; lines that cannot be read are skipped."""
        data = json.loads((folder / TRANSCRIPT_JSON).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{folder / TRANSCRIPT_JSON} is not a transcript.")
        transcript = cls(folder, _started(data.get("started"), folder), publish)
        transcript.entries = sorted(
            (entry for entry in map(_entry, data.get("entries") or []) if entry is not None),
            key=lambda entry: entry.start,
        )
        names = data.get("names")
        if isinstance(names, dict):
            transcript.names = {
                str(key): str(name) for key, name in names.items()
                if is_speaker_key(str(key)) and str(name).strip() and str(name) != default_label(str(key))
            }
        transcript._next_id = max((entry.id for entry in transcript.entries), default=-1) + 1
        return transcript

    def label(self, key: str) -> str:
        return self.names.get(key) or default_label(key)

    def add(self, track: str, segment: Segment, text: str) -> None:
        if not text.strip():
            return
        with self._lock:
            entry = Entry(self._next_id, track, segment.speaker, round(segment.start, 2), round(segment.end, 2), text.strip())
            others = [e for e in self.entries if e.track != track]
            # ponytail: on speakers without echo cancellation the mic re-hears remote voices; drop those
            # mic lines by text match. Add WebRTC AEC if overlapping talk gets lost.
            if track == "me" and any(is_echo(entry, e) for e in others):
                _logger.info("Dropped a microphone line that echoed the speakers.")
                return
            echoes = [e for e in others if track == "them" and is_echo(e, entry)]
            for echo in echoes:
                self.entries.remove(echo)
            published = self._insert_or_merge(entry)
            self._save()
            published_view = self.entry_view(published)
            english = self.english
            arabic_job = (
                (published.id, published.text)
                if published is entry and english is not None and has_arabic(published.text)
                else None
            )
        for echo in echoes:
            self._publish({"type": "remove", "entry_id": echo.id})
        self._publish({"type": "entry", "entry": published_view})
        if arabic_job is not None and english is not None:
            english(arabic_job[1], functools.partial(self.annotate, arabic_job[0]))

    def _insert_or_merge(self, entry: Entry) -> Entry:
        pos = len(self.entries)
        while pos > 0 and self.entries[pos - 1].start > entry.start:
            pos -= 1
        prev = self.entries[pos - 1] if pos > 0 else None
        if prev is not None and self._can_merge(prev, entry):
            prev.end = max(prev.end, entry.end)
            prev.text = _join_turn_text(prev.text, entry.text)
            return prev
        self._next_id += 1
        self.entries.insert(pos, entry)
        return entry

    def _can_merge(self, prev: Entry, entry: Entry) -> bool:
        if prev.key != entry.key:
            return False
        if entry.start - prev.end > _MERGE_GAP_SECONDS + 1e-9:
            return False
        if max(prev.end, entry.end) - prev.start > _MERGE_MAX_SECONDS + 1e-9:
            return False
        if prev.english or prev.words or entry.english or entry.words:
            return False
        if self.english is not None and (has_arabic(prev.text) or has_arabic(entry.text)):
            return False
        return True

    def request_english(self, english: English) -> int:
        """Hand every Arabic line still without English to *english*, and each new one from now on; how many went."""
        self.english = english
        with self._lock:
            waiting = [entry for entry in self.entries if not entry.english and has_arabic(entry.text)]
        for entry in waiting:
            english(entry.text, functools.partial(self.annotate, entry.id))
        return len(waiting)

    def annotate(self, entry_id: int, translation: Translation) -> None:
        """Keep a line's English and gloss, and publish the line again under its id; a line gone since is left alone."""
        with self._lock:
            entry = next((e for e in self.entries if e.id == entry_id), None)
            if entry is None:
                return
            entry.english, entry.words = translation.english, list(translation.words)
            self._save()
        self._publish({"type": "entry", "entry": self.entry_view(entry)})

    def rename(self, key: str, name: str) -> None:
        with self._lock:
            name = name.strip()
            if name and name != default_label(key):
                self.names[key] = name
            else:
                self.names.pop(key, None)
            self._save()
        self._publish({"type": "names", "names": self.name_view()})

    def entry_view(self, entry: Entry) -> Event:
        return {**asdict(entry), "key": entry.key}

    def name_view(self) -> dict[str, str]:
        keys = {e.key for e in self.entries} | set(self.names)
        return {key: self.label(key) for key in sorted(keys)}

    def view(self) -> Event:
        with self._lock:
            return {
                "folder": str(self.folder),
                "started": self.started.isoformat(timespec="seconds"),
                "names": self.name_view(),
                "entries": [self.entry_view(e) for e in self.entries],
            }

    def markdown(self) -> str:
        lines = [f"# Meeting {self.started:%Y-%m-%d %H:%M}", ""]
        previous = None
        for e in self.entries:
            if e.key != previous:
                lines += ["", f"**{self.label(e.key)}** [{_clock(e.start)}]"]
                previous = e.key
            lines.append(e.text)
            if e.english:
                lines.append(f"> {e.english}")
            if e.words:
                lines.append("> " + " · ".join(f"{word} = {gloss}" for word, gloss in e.words))
        return "\n".join(lines).strip() + "\n"

    def save(self) -> None:
        with self._lock:
            self._save()

    def _save(self) -> None:
        data = {
            "started": self.started.isoformat(timespec="seconds"),
            "names": self.name_view(),
            "entries": [asdict(e) for e in self.entries],
        }
        write_atomic(self.folder / TRANSCRIPT_JSON, json.dumps(data, indent=1, ensure_ascii=False))
        write_atomic(self.folder / TRANSCRIPT_MD, self.markdown())


def _join_turn_text(first: str, second: str) -> str:
    """Join two consecutive fragments from the same speaker, smoothing a mid-sentence pause period."""
    match = _DANGLING_PAUSE.search(first)
    if match is None or match.group(1) not in _PAUSE_WORDS:
        return f"{first} {second}"
    merged = first[:-1]
    lead = _LEADING_WORD.match(second)
    if lead is not None:
        word = lead.group(1)
        keep_case = (
            word == "I"
            or word.startswith(("I'", "I’"))
            or any(ch.isupper() for ch in word[1:])
            or word in set(_MID_SENTENCE_CAPITAL.findall(f"{first} {second}"))
        )
        if word[0].isupper() and not keep_case:
            second = word[0].lower() + second[1:]
    return f"{merged} {second}"


def _clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02}:{s // 60 % 60:02}:{s % 60:02}"


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _started(value: object, folder: Path) -> datetime:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    return datetime.fromtimestamp(folder.stat().st_mtime)


def _entry(raw: object) -> Entry | None:
    if not isinstance(raw, dict):
        return None
    try:
        entry = Entry(
            int(raw["id"]), str(raw["track"]), int(raw["speaker"]),
            float(raw["start"]), float(raw["end"]), str(raw["text"]),
            str(raw.get("english") or ""), _word_pairs(raw.get("words")),
        )
    except (KeyError, TypeError, ValueError):
        return None
    return entry if entry.track in _TRACKS else None


def _word_pairs(raw: object) -> list[tuple[str, str]]:
    """Saved ``[word, gloss]`` pairs; anything else reads as no gloss."""
    if not isinstance(raw, list) or not all(isinstance(pair, list) and len(pair) == 2 for pair in raw):
        return []
    return [(str(word), str(gloss)) for word, gloss in raw]
