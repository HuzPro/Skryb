"""Where meetings are kept: one folder per meeting under the meetings folder.

Each meeting folder holds ``them.flac`` (what the PC played), ``me.flac``
(the microphone), ``transcript.json`` and ``transcript.md``, and while it runs
its journal; a meeting made from a video also keeps the video's ``thumbnail.jpg``.
"""

import json
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from skryb.core.config import ConfigurationStore
from skryb.core.text_file import rename_patiently
from skryb.meetings.journal import JOURNAL, TRANSCRIPT_JSON
from skryb.meetings.transcript import Transcript

THUMBNAIL_JPG = "thumbnail.jpg"

_SECOND_DRIVE = Path("D:/")
# English; Urdu, written in Roman Urdu; each sentence in whichever of those two it is; or Arabic.
LANGUAGES = ("en", "ur", "auto", "ar")


_NAME_CHARS = 80
_DATE_AND_TIME = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}(?: [0-9]{2}-[0-9]{2})?")


@dataclass(frozen=True)
class MeetingSettings:
    folder: Path
    record_microphone: bool
    language: str


def meeting_settings_from(config: ConfigurationStore) -> MeetingSettings:
    """The saved meeting settings; a blank folder is the default meetings folder."""
    folder = str(config.get("meetings.folder", "") or "").strip()
    language = config.get("meetings.language", "en")
    return MeetingSettings(
        folder=Path(folder) if folder else default_meetings_folder(),
        record_microphone=config.get("meetings.record_microphone", True) is not False,
        language=language if isinstance(language, str) and language in LANGUAGES else "en",
    )


def default_meetings_folder(
    drive_exists: Callable[[Path], bool] = Path.exists, home: Path | None = None,
) -> Path:
    """``D:\\Meetings`` on a PC with a D: drive, else ``Skryb Meetings`` in Documents."""
    if drive_exists(_SECOND_DRIVE):
        return _SECOND_DRIVE / "Meetings"
    return (home or Path.home()) / "Documents" / "Skryb Meetings"


def new_meeting_folder(root: Path, started: datetime, name: str = "") -> Path:
    """``YYYY-MM-DD HH-MM``, then *name* when given, with `` (2)`` and up when a meeting already has that name."""
    return _unused(root / " ".join(part for part in (started.strftime("%Y-%m-%d %H-%M"), _folder_safe(name)) if part))


def rename_meeting(folder: Path, name: str) -> Path:
    """Call the meeting in *folder* *name*: its date and time stay, a blank name leaves only them. Returns the new folder.

    An ``OSError`` names only the folder as it was: it goes to the log, and what somebody has just typed stays out of there.
    """
    stamp = _DATE_AND_TIME.match(folder.name)
    wanted = folder.with_name(" ".join(part for part in (stamp and stamp.group(0), _folder_safe(name)) if part) or "Meeting")
    try:
        return _moved(folder, wanted)
    except OSError as exc:
        exc.filename = str(folder)
        del exc.filename2
        raise


def _moved(folder: Path, wanted: Path) -> Path:
    target = _unused(wanted, folder)
    # Compared by name: Windows paths are equal in any case, and a change of case is still a rename.
    if target.name != folder.name:
        rename_patiently(folder, target)
    return target


def _unused(folder: Path, owner: Path | None = None) -> Path:
    """*folder*, or with `` (2)`` and up when another meeting has it; *owner* may keep its own name, in any case."""
    candidate, n = folder, 2
    while candidate.exists() and not (owner is not None and os.path.samefile(candidate, owner)):
        candidate = folder.with_name(f"{folder.name} ({n})")
        n += 1
    return candidate


def _folder_safe(name: str) -> str:
    """*name* as part of a folder name: no characters Windows refuses, one line, at most 80 characters."""
    cleaned = "".join(" " if ch in '<>:"/\\|?*' or ord(ch) < 32 else ch for ch in name)
    return " ".join(cleaned.split())[:_NAME_CHARS].rstrip(" .")


@dataclass(frozen=True)
class MeetingSummary:
    id: str
    started: str
    seconds: float
    speakers: int
    lines: int
    words: int
    has_audio: bool
    has_thumbnail: bool
    # Seconds of speech: the lines said by Me, and every line; Home's talk share is one over the other.
    me_seconds: float = 0.0
    talk_seconds: float = 0.0

    def json(self) -> dict[str, object]:
        return {
            "id": self.id, "started": self.started, "seconds": self.seconds, "speakers": self.speakers,
            "lines": self.lines, "words": self.words, "has_audio": self.has_audio,
            "has_thumbnail": self.has_thumbnail,
            "me_seconds": round(self.me_seconds, 1), "talk_seconds": round(self.talk_seconds, 1),
        }


def list_meetings(root: Path) -> list[MeetingSummary]:
    """Every meeting folder with a readable transcript, newest first."""
    try:
        folders = [entry for entry in os.scandir(root) if entry.is_dir() and (Path(entry.path) / TRANSCRIPT_JSON).is_file()]
    except OSError:
        return []
    summaries = [summary for summary in map(_summary, folders) if summary is not None]
    return sorted(summaries, key=lambda summary: (summary.started, summary.id), reverse=True)


def meeting_folder(root: Path, meeting_id: str) -> Path | None:
    """The folder of meeting *meeting_id*, which must be a meeting directly under *root*."""
    if not meeting_id or meeting_id in (".", "..") or any(sep in meeting_id for sep in ("/", "\\", ":")):
        return None
    folder = root / meeting_id
    return folder if (folder / TRANSCRIPT_JSON).is_file() else None


def _summary(entry: os.DirEntry[str]) -> MeetingSummary | None:
    folder = Path(entry.path)
    return _summary_for_folder(
        folder,
        entry.name,
        has_audio=(folder / "them.flac").is_file() or (folder / "me.flac").is_file(),
        has_thumbnail=(folder / THUMBNAIL_JPG).is_file(),
    )


def _summary_for_folder(
    folder: Path,
    meeting_id: str,
    *,
    has_audio: bool,
    has_thumbnail: bool,
) -> MeetingSummary | None:
    try:
        transcript = Transcript.load(folder)
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    entries = transcript.entries
    return MeetingSummary(
        id=meeting_id,
        started=transcript.started.isoformat(timespec="seconds"),
        seconds=transcript.seconds,
        speakers=len({e.key for e in entries}),
        lines=len(entries),
        words=sum(len(e.text.split()) for e in entries),
        has_audio=has_audio,
        has_thumbnail=has_thumbnail,
        me_seconds=sum(max(0.0, e.end - e.start) for e in entries if e.key.startswith("me:")),
        talk_seconds=sum(max(0.0, e.end - e.start) for e in entries),
    )


_MEETINGS_CACHE_VERSION = 1


def _probe_meeting_folder(folder: Path) -> tuple[int, int, bool, bool] | None:
    """One scandir per meeting folder: transcript stat (with its journal's) + audio/thumbnail flags."""
    try:
        with os.scandir(folder) as scan:
            written: dict[str, os.stat_result] = {}
            has_audio = False
            has_thumbnail = False
            for child in scan:
                name = child.name.lower()
                if name in (TRANSCRIPT_JSON, JOURNAL) and child.is_file():
                    written[name] = child.stat()
                elif name in ("them.flac", "me.flac") and child.is_file():
                    has_audio = True
                elif name == THUMBNAIL_JPG and child.is_file():
                    has_thumbnail = True
    except OSError:
        return None
    if TRANSCRIPT_JSON not in written:
        return None
    stats = written.values()
    return max(st.st_mtime_ns for st in stats), sum(st.st_size for st in stats), has_audio, has_thumbnail


def _encode_meeting_summary(summary: MeetingSummary) -> list[object]:
    return [
        summary.id,
        summary.started,
        summary.seconds,
        summary.speakers,
        summary.lines,
        summary.words,
        summary.has_audio,
        summary.has_thumbnail,
        summary.me_seconds,
        summary.talk_seconds,
    ]


def _decode_meeting_summary(row: object) -> MeetingSummary | None:
    if not isinstance(row, list) or len(row) != 10:
        return None
    (
        mid, started, seconds, speakers, lines, words,
        has_audio, has_thumbnail, me_seconds, talk_seconds,
    ) = row
    if not isinstance(mid, str) or not isinstance(started, str):
        return None
    if not isinstance(has_audio, bool) or not isinstance(has_thumbnail, bool):
        return None
    if not isinstance(speakers, int) or not isinstance(lines, int) or not isinstance(words, int):
        return None
    if not isinstance(seconds, int | float) or not isinstance(me_seconds, int | float) or not isinstance(talk_seconds, int | float):
        return None
    return MeetingSummary(
        id=mid,
        started=started,
        seconds=float(seconds),
        speakers=speakers,
        lines=lines,
        words=words,
        has_audio=has_audio,
        has_thumbnail=has_thumbnail,
        me_seconds=float(me_seconds),
        talk_seconds=float(talk_seconds),
    )


class MeetingSummaryCache:
    """Stat-keyed cache for ``list_meetings`` with optional NVMe persistence."""

    def __init__(self, cache_path: Path | None = None) -> None:
        self._cache_path = cache_path
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._root: str | None = None
        self._loaded_disk = False
        self._entries: dict[str, tuple[int, int, bool, bool, MeetingSummary]] = {}

    def warm_from_disk(self, root: Path) -> None:
        """Load the NVMe cache file into memory without touching *root*."""
        if self._cache_path is None:
            return
        with self._lock:
            root_key = str(root)
            if self._root == root_key and self._loaded_disk:
                return
            self._entries.clear()
            self._root = root_key
            self._loaded_disk = True
            self._load_disk_cache(root_key)

    def list_meetings(self, root: Path) -> list[MeetingSummary]:
        with self._lock:
            return self._list_locked(root)

    def _list_locked(self, root: Path) -> list[MeetingSummary]:
        root_key = str(root)
        if self._root != root_key:
            self._entries.clear()
            self._root = root_key
            self._loaded_disk = False
        if not self._loaded_disk:
            self._loaded_disk = True
            self._load_disk_cache(root_key)
        folders = _scan_meeting_dirs(root)
        if folders is None:
            return []
        active: set[str] = set()
        summaries: list[MeetingSummary] = []
        dirty = False
        for name, folder in folders:
            probe = _probe_meeting_folder(folder)
            if probe is None:
                continue
            active.add(name)
            mtime_ns, size, has_audio, has_thumbnail = probe
            cached = self._entries.get(name)
            if (
                cached is not None
                and cached[0] == mtime_ns
                and cached[1] == size
                and cached[2] == has_audio
                and cached[3] == has_thumbnail
            ):
                summaries.append(cached[4])
                continue
            summary = _summary_for_folder(
                folder, name, has_audio=has_audio, has_thumbnail=has_thumbnail,
            )
            if summary is not None:
                self._entries[name] = (mtime_ns, size, has_audio, has_thumbnail, summary)
                summaries.append(summary)
                dirty = True
        for stale in [name for name in self._entries if name not in active]:
            del self._entries[stale]
            dirty = True
        if dirty and self._cache_path is not None:
            payload = {
                "v": _MEETINGS_CACHE_VERSION,
                "root": root_key,
                "meetings": {
                    name: [m, s, ha, ht, _encode_meeting_summary(summary)]
                    for name, (m, s, ha, ht, summary) in self._entries.items()
                },
            }
            threading.Thread(
                target=self._write_disk_cache,
                args=(payload,),
                name="meetings-index-save",
                daemon=True,
            ).start()
        return sorted(summaries, key=lambda summary: (summary.started, summary.id), reverse=True)

    def _load_disk_cache(self, root_key: str) -> None:
        if self._cache_path is None:
            return
        data = _read_meeting_cache_json(self._cache_path)
        if not isinstance(data, dict):
            return
        if data.get("v") != _MEETINGS_CACHE_VERSION or data.get("root") != root_key:
            return
        raw = data.get("meetings")
        if not isinstance(raw, dict):
            return
        for name, row in raw.items():
            if not isinstance(name, str) or not isinstance(row, list) or len(row) != 5:
                continue
            mtime_ns, size, has_audio, has_thumbnail, encoded = row
            if (
                not isinstance(mtime_ns, int)
                or not isinstance(size, int)
                or not isinstance(has_audio, bool)
                or not isinstance(has_thumbnail, bool)
            ):
                continue
            summary = _decode_meeting_summary(encoded)
            if summary is not None:
                self._entries[name] = (mtime_ns, size, has_audio, has_thumbnail, summary)

    def _write_disk_cache(self, payload: dict[str, object]) -> None:
        if self._cache_path is None:
            return
        with self._write_lock:
            _write_meeting_cache_atomic(self._cache_path, payload)


def _scan_meeting_dirs(root: Path) -> list[tuple[str, Path]] | None:
    try:
        with os.scandir(root) as scan:
            return [(entry.name, Path(entry.path)) for entry in scan if entry.is_dir()]
    except OSError:
        return None


def _read_meeting_cache_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_meeting_cache_atomic(path: Path, payload: dict[str, object]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        temp.replace(path)
    except OSError:
        pass
