"""The growing transcript of one meeting: its lines, speaker names and saved files.

``transcript.json`` and ``transcript.md`` are written whole on every change,
in the layout the standalone meeting transcriber wrote, so meetings it saved
open here unchanged. While a meeting runs, each line goes into its journal
instead (see ``journal.py``), and the two files follow every few minutes and
when it ends. With Show English on, an Arabic line gets its English
and a gloss under each word a moment later, and is published again under the
same id. A saved meeting's lines can be corrected by hand: each corrected line
keeps the words first heard, and the last changes can be undone.
"""

import copy
import functools
import itertools
import json
import logging
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

from skryb.core.text_file import open_patiently, put_on_disk, replace_patiently
from skryb.meetings import journal
from skryb.meetings.journal import TRANSCRIPT_JSON, read_transcript, recorded_seconds
from skryb.meetings.segmenter import Segment
from skryb.people.hints import with_names
from skryb.people.terms import Term, load_terms
from skryb.translation.translator import Translation, has_arabic

Event = dict[str, object]
Publish = Callable[[Event], None]
# Hands an Arabic line to the translation thread, which calls back with its English.
English = Callable[[str, Callable[[Translation], None]], None]

TRANSCRIPT_MD = "transcript.md"
# While a meeting runs, programs other than Skryb that read its two files are at most this far behind.
_FILES_EVERY_SECONDS = 300.0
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
_UNDO_STEPS = 50
_logger = logging.getLogger(__name__)


class EditRefused(Exception):
    """A change the transcript can't make as it stands; the message is a sentence to show as is."""


def terms_here(people: Path, names: dict[str, str]) -> list[Term]:
    """The names and terms one clip may hold: the people and terms list, re-read each time so edits apply
    mid-meeting, and the speaker names typed in this meeting."""
    return with_names(load_terms(people), names.values())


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
    # Once someone changed the words: what was first heard, and that it was changed.
    heard: str = ""
    edited: bool = False
    # The speaker someone moved the line to; blank is the one it was heard as (track and speaker).
    speaker_key: str = ""

    @property
    def key(self) -> str:
        return self.speaker_key or f"{self.track}:{self.speaker}"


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

    def __init__(self, folder: Path, started: datetime, publish: Publish = _ignore, *, running: bool = False) -> None:
        self.folder = folder
        self.started = started
        self.entries: list[Entry] = []
        self.names: dict[str, str] = {}
        self._recorded = 0.0
        # Set while Show English is on: every Arabic line added is handed to it.
        self.english: English | None = None
        self._publish = publish
        self._lock = threading.Lock()
        self._next_id = 0
        # Each undo step is a copy of every line and name, so memory and time per change grow with the
        # meeting's length; keep only the lines each change touched if long meetings make editing slow.
        self._undo: deque[tuple[list[Entry], dict[str, str]]] = deque(maxlen=_UNDO_STEPS)
        # transcript.json as this last read or wrote it, to notice another writer.
        self._written: tuple[int, int] | None = None
        # Until ``finish``, lines go into the journal once there is a transcript.json for it to belong to.
        self._running = running
        self._files_written_at: float | None = None

    @classmethod
    def load(cls, folder: Path, publish: Publish = _ignore) -> "Transcript":
        """A saved meeting, read back; lines that cannot be read are skipped."""
        written = _stamp(folder)
        started, entries, names, recorded = _read(folder)
        transcript = cls(folder, started, publish)
        transcript._take(entries, names, recorded, written)
        return transcript

    def reload_if_changed(self) -> None:
        """Read the files again when something else wrote them since this read or wrote them; undo starts over."""
        with self._lock:
            written = _stamp(self.folder)
            if written != self._written:
                self.started, entries, names, recorded = _read(self.folder)
                self._take(entries, names, recorded, written)

    def _take(self, entries: list[Entry], names: dict[str, str], recorded: float, written: tuple[int, int]) -> None:
        self.entries, self.names, self._recorded, self._written = entries, names, recorded, written
        self._next_id = max((entry.id for entry in entries), default=-1) + 1
        self._undo.clear()

    @property
    def seconds(self) -> float:
        """How long the meeting is: its recording's length, or the end of its last line where that isn't noted."""
        return max(0.0, self._recorded, *(entry.end for entry in self.entries))

    def label(self, key: str) -> str:
        return self.names.get(key) or default_label(key)

    def add(self, track: str, segment: Segment, text: str) -> None:
        if not text.strip():
            return
        with self._lock:
            entry = Entry(self._next_id, track, segment.speaker, round(segment.start, 2), round(segment.end, 2), text.strip())
            others = [e for e in self.entries if e.track != track]
            # On speakers without echo cancellation the mic re-hears remote voices; drop those
            # mic lines by text match. Add WebRTC AEC if overlapping talk gets lost.
            if track == "me" and any(is_echo(entry, e) for e in others):
                _logger.info("Dropped a microphone line that echoed the speakers.")
                return
            echoes = [e for e in others if track == "them" and not e.edited and is_echo(e, entry)]
            for echo in echoes:
                self.entries.remove(echo)
            # A step to undo holds every line, so one taken before this line would take it away again.
            self._undo.clear()
            published = self._insert_or_merge(entry)
            self._save(*({"id": echo.id} for echo in echoes), asdict(published))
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
            english(arabic_job[1], functools.partial(self.annotate, *arabic_job))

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
        if prev.key != entry.key or prev.edited:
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
            waiting = [(entry.id, entry.text) for entry in self.entries if not entry.english and has_arabic(entry.text)]
        for entry_id, text in waiting:
            english(text, functools.partial(self.annotate, entry_id, text))
        return len(waiting)

    def annotate(self, entry_id: int, source: str, translation: Translation) -> None:
        """Keep a line's English and gloss, and publish the line again under its id; English for words the line
        no longer has, or for a line gone since, is left alone."""
        with self._lock:
            entry = next((e for e in self.entries if e.id == entry_id), None)
            if entry is None or entry.text != source:
                return
            entry.english, entry.words = translation.english, list(translation.words)
            self._save(asdict(entry))
        self._publish({"type": "entry", "entry": self.entry_view(entry)})

    def rename(self, key: str, name: str) -> None:
        with self._changing():
            name = name.strip()
            if name and name != default_label(key):
                self.names[key] = name
            else:
                self.names.pop(key, None)
        self._publish({"type": "names", "names": self.name_view()})

    def edit(self, entry_id: int, text: str) -> None:
        """New words for a line; the words first heard are kept until the line says them again."""
        text = text.strip()
        if not text:
            raise ValueError("A line can't be blank. Delete it instead.")
        with self._changing():
            _retext(self._line(entry_id), text)

    def revert(self, entry_id: int) -> None:
        """Put back the words a line was first heard as."""
        with self._changing():
            entry = self._line(entry_id)
            if not entry.edited:
                raise EditRefused("This line hasn't been changed.")
            _retext(entry, entry.heard)

    def delete(self, entry_id: int) -> None:
        with self._changing():
            self.entries.remove(self._line(entry_id))

    def move(self, entry_id: int, key: str) -> None:
        """Say the line was *key*'s, a speaker already in the meeting or ``"new"`` for a new remote speaker."""
        with self._changing():
            entry = self._line(entry_id)
            _attribute(entry, self._new_speaker() if key == "new" else self._speaker(key))

    def join(self, entry_id: int) -> None:
        """Put a line's words on the end of the line above it, whoever said that one."""
        with self._changing():
            entry = self._line(entry_id)
            index = self.entries.index(entry)
            if index == 0:
                raise EditRefused("This is the first line, so there's nothing above it to join.")
            above = self.entries[index - 1]
            above.heard = f"{above.heard or above.text} {entry.heard or entry.text}"
            above.text = f"{above.text} {entry.text}"
            above.end = max(above.end, entry.end)
            above.edited = True
            del self.entries[index]

    def replace(self, find: str, replacement: str) -> int:
        """Swap every whole-word *find*, in any case, for *replacement* in every line; how many lines changed.
        A line the swap would leave blank keeps its words."""
        find, replacement = find.strip(), replacement.strip()
        if not find:
            raise ValueError("Say which words to replace.")
        pattern = re.compile(rf"(?<!\w){re.escape(find)}(?!\w)", re.IGNORECASE)
        changed = 0
        with self._changing():
            for entry in self.entries:
                text = " ".join(pattern.sub(lambda _match: replacement, entry.text).split())
                if text and text != entry.text:
                    _retext(entry, text)
                    changed += 1
        return changed

    def merge(self, source: str, target: str) -> None:
        """Every line of speaker *source* becomes *target*'s; *source*'s name goes."""
        with self._changing():
            if source == target or not {source, target} <= set(self.name_view()):
                raise ValueError("Pick two different speakers in this meeting to merge.")
            for entry in self.entries:
                if entry.key == source:
                    _attribute(entry, target)
            self.names.pop(source, None)

    def undo(self) -> None:
        """Lines and names back as they were before the last change or speaker rename."""
        with self._lock:
            if not self._undo:
                raise EditRefused("Nothing to undo.")
            now = self.entries, self.names
            self.entries, self.names = self._undo[-1]
            self._save_or_put_back(now)
            self._undo.pop()

    @contextmanager
    def _changing(self) -> Iterator[None]:
        """One change, made under the lock: kept for undo and saved when it changed anything. A line whose words
        changed loses its English, and asks for it again while Show English is on."""
        with self._lock:
            before = ([copy.copy(e) for e in self.entries], dict(self.names))
            yield
            if (self.entries, self.names) == before:
                return
            said = {e.id: e.text for e in before[0]}
            retexted = [e for e in self.entries if said.get(e.id, e.text) != e.text]
            for entry in retexted:
                entry.english, entry.words = "", []
            self._save_or_put_back(before)
            self._undo.append(before)
            english = self.english
            arabic = [(e.id, e.text) for e in retexted if has_arabic(e.text)]
        if english is not None:
            for entry_id, text in arabic:
                english(text, functools.partial(self.annotate, entry_id, text))

    def _save_or_put_back(self, before: tuple[list[Entry], dict[str, str]]) -> None:
        """Save a change. One that can't be saved is none, so the lines and names are what they were *before*."""
        try:
            self._save()
        except OSError:
            self.entries, self.names = before
            raise

    def _line(self, entry_id: int) -> Entry:
        entry = next((e for e in self.entries if e.id == entry_id), None)
        if entry is None:
            raise LookupError("That line isn't in this meeting any more.")
        return entry

    def _speaker(self, key: str) -> str:
        """*key*, when it is a speaker in this meeting; Me always is."""
        if key != "me:0" and key not in self.name_view():
            raise LookupError("That speaker isn't in this meeting.")
        return key

    def _new_speaker(self) -> str:
        used = set(self.name_view())
        return next(key for key in (f"them:{n}" for n in itertools.count()) if key not in used)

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
                "seconds": self.seconds,
                "names": self.name_view(),
                "entries": [self.entry_view(e) for e in self.entries],
                "undoable": len(self._undo),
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

    def finish(self, recorded: float = 0.0) -> None:
        """The meeting is over, or was cut short earlier, with *recorded* seconds of sound: that and what only its
        journal holds goes into both files."""
        with self._lock:
            self._running, self._recorded = False, round(recorded, 2) or self._recorded
            if journal.exists(self.folder):
                self._bring_files_up_to_date()

    def _save(self, *changes: Event) -> None:
        """Both files whole; but *changes*, made while the meeting runs, go into its journal and the files follow
        later. A change is a line as it now stands, or only the id of one taken out."""
        if not self._running or not changes or self._files_written_at is None:
            self._write_files()
            return
        journal.add(self.folder, changes)
        if time.monotonic() - self._files_written_at >= _FILES_EVERY_SECONDS:
            self._bring_files_up_to_date()

    def _bring_files_up_to_date(self) -> None:
        """Every line is in the journal already, so a file that can't be written now is written another time."""
        # A file in use holds up no line, as the next one tries again. There is no next one at the end.
        swap = os.replace if self._running else replace_patiently
        try:
            self._write_files(swap)
        except OSError:
            _logger.exception("Could not bring a meeting's files up to date; its journal keeps the lines")

    def _write_files(self, swap: Callable[[Path, Path], None] = replace_patiently) -> None:
        data: Event = {
            "started": self.started.isoformat(timespec="seconds"),
            "names": self.name_view(),
            "entries": [asdict(e) for e in self.entries],
        }
        # A journal is read only as this transcript.json says, so a power cut must not take that.
        journaled = self._running or journal.exists(self.folder)
        if self._running:
            data["journal"] = journal.length(self.folder)
        elif self._recorded:
            data["seconds"] = self._recorded
        write_atomic(self.folder / TRANSCRIPT_JSON, json.dumps(data, indent=1, ensure_ascii=False), swap, on_disk=journaled)
        self._written, self._files_written_at = _stamp(self.folder), time.monotonic()
        write_atomic(self.folder / TRANSCRIPT_MD, self.markdown(), swap, on_disk=journaled)
        if journaled and not self._running:
            journal.remove(self.folder)


def _retext(entry: Entry, text: str) -> None:
    """New words for *entry*; words that are what was first heard read as never changed."""
    heard = entry.heard or entry.text
    entry.text = text
    entry.heard, entry.edited = ("", False) if text == heard else (heard, True)


def _attribute(entry: Entry, key: str) -> None:
    entry.speaker_key = "" if key == f"{entry.track}:{entry.speaker}" else key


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


def write_atomic(path: Path, text: str, swap: Callable[[Path, Path], None], *, on_disk: bool) -> None:
    """*path* holds *text* in full or keeps what it had; with *on_disk* that is so even after a power cut."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open_patiently(tmp, "w", encoding="utf-8", errors="replace") as file:
        file.write(text)
        if on_disk:
            put_on_disk(file)
    swap(tmp, path)


def _stamp(folder: Path) -> tuple[int, int]:
    """When transcript.json was last written, and its size."""
    written = (folder / TRANSCRIPT_JSON).stat()
    return written.st_mtime_ns, written.st_size


def _read(folder: Path) -> tuple[datetime, list[Entry], dict[str, str], float]:
    data = read_transcript(folder)
    if not isinstance(data, dict):
        raise ValueError("The file is damaged.")
    entries = sorted(
        (entry for entry in map(_entry, data.get("entries") or []) if entry is not None),
        key=lambda entry: entry.start,
    )
    names = data.get("names")
    names = {str(key): str(name) for key, name in names.items()} if isinstance(names, dict) else {}
    return _started(data.get("started"), folder), entries, {
        key: name for key, name in names.items()
        if is_speaker_key(key) and name.strip() and name != default_label(key)
    }, recorded_seconds(data)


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
    heard = raw.get("heard")
    if isinstance(heard, str) and heard.strip() and raw.get("edited") is True:
        entry.heard, entry.edited = heard, True
    speaker_key = raw.get("speaker_key")
    if isinstance(speaker_key, str) and is_speaker_key(speaker_key):
        _attribute(entry, speaker_key)
    return entry if entry.track in _TRACKS else None


def _word_pairs(raw: object) -> list[tuple[str, str]]:
    """Saved ``[word, gloss]`` pairs; anything else reads as no gloss."""
    if not isinstance(raw, list) or not all(isinstance(pair, list) and len(pair) == 2 for pair in raw):
        return []
    return [(str(word), str(gloss)) for word, gloss in raw]
