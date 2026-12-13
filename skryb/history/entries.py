import json
import math
import os
import re
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

from skryb.output.dictation_trace import TYPED_FIELD

_INDEX_CACHE_VERSION = 1

# Matches the folder names ``startup_log`` gives sessions. The ownership
# marker is not required: sessions from before it existed still hold
# dictations worth listing, and history only ever reads them.
_SESSION_NAME = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{8}")
_SESSION_TIME_FORMAT = "%Y%m%dT%H%M%SZ"
_PREVIEW_CHARS = 120

CANCELLED = "Cancelled"
FAILED = "Failed"
EMPTY = "Empty"
NOT_SAVED = "Not saved"

_CAPTURE_HINT = (
    "Dictations are listed here when \"Save history\" is on in "
    "Settings > History."
)
_DELETED_EVENT = "history_deleted"


@dataclass(frozen=True)
class HistoryEntry:
    """One dictation or cancelled recording read back from a session log.

    ``key`` is stable across re-reads of the same append-only log, so a
    selection survives a refresh. ``audio_path`` is where the recording
    should be; the file itself may have been removed since. ``seq`` is the
    number the session gave the recording, which a deletion names.
    """

    key: tuple[str, int]
    at: datetime
    text: str
    audio_seconds: float
    audio_path: Path | None
    status: str
    error: str | None
    seq: int | None = None
    transcript_path: Path | None = None
    # What the text pipeline typed; empty with content capture off, and in
    # dictations from before it was recorded.
    typed: str = ""

    @property
    def is_cancelled(self) -> bool:
        return self.status == CANCELLED

    @property
    def shown_text(self) -> str:
        """What was typed when that was saved, else what the engine heard."""
        return self.typed or self.text


def load_history(diagnostics_dir: Path) -> list[HistoryEntry]:
    """Every dictation and cancelled recording under *diagnostics_dir*, newest first.

    Unreadable sessions and malformed lines (a line still being written
    included) are skipped rather than failing the whole history.
    """
    try:
        session_dirs = [
            path for path in diagnostics_dir.iterdir()
            if _SESSION_NAME.fullmatch(path.name)
        ]
    except OSError:
        return []
    entries: list[HistoryEntry] = []
    for session_dir in session_dirs:
        entries.extend(_session_entries(session_dir))
    entries.sort(key=lambda entry: (entry.at, entry.key), reverse=True)
    return entries


def find_entry(diagnostics_dir: Path, key: tuple[str, int]) -> HistoryEntry | None:
    """The entry *key* names, reading only its own session's log.

    A key that does not name a session folder finds nothing, so it can
    never lead a caller outside *diagnostics_dir*.
    """
    session, _line = key
    if not _SESSION_NAME.fullmatch(session):
        return None
    return next(
        (entry for entry in _session_entries(diagnostics_dir / session) if entry.key == key),
        None,
    )


def filter_entries(entries: list[HistoryEntry], query: str) -> list[HistoryEntry]:
    needle = query.strip().casefold()
    if not needle:
        return entries
    return [entry for entry in entries if any(needle in text.casefold() for text in _searched(entry))]


def _searched(entry: HistoryEntry) -> tuple[str, ...]:
    return (entry.text, entry.typed)


def preview(entry: HistoryEntry) -> str:
    text = " ".join(entry.shown_text.split())
    if not text:
        if entry.error:
            return f"({entry.error})"
        return "(cancelled - not transcribed)" if entry.status == CANCELLED else ""
    if len(text) <= _PREVIEW_CHARS:
        return text
    return text[: _PREVIEW_CHARS - 1] + "…"


def local_time(entry: HistoryEntry) -> str:
    return entry.at.astimezone().strftime("%Y-%m-%d %H:%M")


def empty_state_message(
    entries: list[HistoryEntry], diagnostics_dir: Path, *, saving: bool,
) -> str:
    """What to tell the user when history has nothing useful to show, else ``""``.

    The hint to turn history saving on is left out while *saving* is on.
    """
    hint = "" if saving else f" {_CAPTURE_HINT}"
    if not entries:
        where = (
            "No dictations yet." if diagnostics_dir.is_dir()
            else f"The logs folder {diagnostics_dir} does not exist yet."
        )
        return f"{where}{hint}"
    if entries[0].status == NOT_SAVED:
        return f"Recent dictations were not saved.{hint}"
    return ""


def _session_entries(session_dir: Path) -> list[HistoryEntry]:
    return _session_entries_with_cacheability(session_dir)[0]


def _session_entries_with_cacheability(session_dir: Path) -> tuple[list[HistoryEntry], bool]:
    try:
        started_at = datetime.strptime(
            session_dir.name[:16], _SESSION_TIME_FORMAT,
        ).replace(tzinfo=UTC)
        with (session_dir / "session.jsonl").open(
            encoding="utf-8", errors="replace",
        ) as stream:
            lines = stream.readlines()
    except (OSError, ValueError):
        return [], True
    events = [
        (line_number, event)
        for line_number, event in enumerate(map(_parsed, lines))
        if event is not None
    ]
    deleted = {
        _seq(event.get("seq")) for _line_number, event in events
        if event.get("event") == _DELETED_EVENT
    }
    deleted.discard(None)
    entries: list[HistoryEntry] = []
    cacheable = True
    for line_number, event in events:
        entry = _entry(event, session_dir, line_number, started_at)
        if _depends_on_external_transcript(event, entry):
            cacheable = False
        if entry is not None and entry.seq not in deleted:
            entries.append(entry)
    return entries, cacheable


def _depends_on_external_transcript(event: dict, entry: HistoryEntry | None) -> bool:
    if event.get("event") != "transcription":
        return False
    text = event.get("text")
    has_inline_text = isinstance(text, str) and bool(text.strip())
    transcript_rel = event.get("transcript_path")
    has_transcript_path = isinstance(transcript_rel, str) and bool(transcript_rel.strip())
    if has_inline_text or not has_transcript_path:
        return False
    # An empty dictation with an empty transcript file carries no external text to go stale.
    if event.get("is_empty") is True and (entry is None or not entry.text.strip()):
        return False
    return True


def _relative_posix(session_dir: Path, target: Path | None) -> str | None:
    if target is None:
        return None
    try:
        return target.relative_to(session_dir).as_posix()
    except ValueError:
        return None


def _encode_entry(session_dir: Path, entry: HistoryEntry) -> list[object]:
    return [
        entry.key[1],
        entry.at.isoformat(),
        entry.text,
        entry.audio_seconds,
        _relative_posix(session_dir, entry.audio_path),
        entry.status,
        entry.error,
        entry.seq,
        _relative_posix(session_dir, entry.transcript_path),
        entry.typed,
    ]


def _decode_entry(session_dir: Path, row: object) -> HistoryEntry | None:
    if not isinstance(row, list) or len(row) != 10:
        return None
    line_no, at_raw, text, audio_sec, audio_rel, status, error, seq, transcript_rel, typed = row
    if not isinstance(line_no, int) or isinstance(line_no, bool):
        return None
    if not isinstance(at_raw, str) or not isinstance(text, str) or not isinstance(status, str):
        return None
    if not isinstance(typed, str):
        return None
    try:
        at = datetime.fromisoformat(at_raw)
    except ValueError:
        return None
    if at.tzinfo is None:
        at = at.replace(tzinfo=UTC)
    return HistoryEntry(
        key=(session_dir.name, line_no),
        at=at,
        text=text,
        audio_seconds=_seconds(audio_sec),
        audio_path=_session_file(session_dir, audio_rel),
        status=status,
        error=error if isinstance(error, str) else None,
        seq=_seq(seq),
        transcript_path=_session_file(session_dir, transcript_rel),
        typed=typed,
    )


def _stat_session_jsonl(session_dir: Path) -> tuple[int, int] | None:
    try:
        st = os.stat(session_dir / "session.jsonl")
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def _list_session_dirs(diagnostics_dir: Path) -> list[tuple[str, Path]] | None:
    try:
        with os.scandir(diagnostics_dir) as scan:
            return [
                (entry.name, Path(entry.path))
                for entry in scan
                if _SESSION_NAME.fullmatch(entry.name)
            ]
    except OSError:
        return None


class HistoryIndex:
    """Stat-keyed session cache with optional NVMe persistence.

    Single-flight locked so concurrent ``/api/history`` and ``/api/history/usage``
    calls share one directory scan instead of racing on a slow log drive.
    """

    def __init__(self, cache_path: Path | None = None) -> None:
        self._cache_path = cache_path
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._loaded_disk = False
        self._root: str | None = None
        # Each session keeps its decoded entries alongside their encoded cache rows so
        # a single new dictation never re-encodes thousands of untouched entries.
        self._sessions: dict[str, tuple[int, int, list[HistoryEntry], list[list[object]]]] = {}
        self._last_sig: tuple[tuple[str, int, int], ...] | None = None
        self._last_entries: list[HistoryEntry] = []

    def load(self, diagnostics_dir: Path) -> list[HistoryEntry]:
        return self.snapshot(diagnostics_dir)[1]

    def snapshot(self, diagnostics_dir: Path) -> tuple[tuple[tuple[str, int, int], ...] | None, list[HistoryEntry]]:
        with self._lock:
            return self._snapshot_locked(diagnostics_dir)

    def invalidate_session(self, session_name: str) -> None:
        with self._lock:
            self._sessions.pop(session_name, None)
            self._last_sig = None

    def warm_from_disk(self, diagnostics_dir: Path) -> None:
        """Load the NVMe cache file into memory without touching *diagnostics_dir*."""
        if self._cache_path is None:
            return
        with self._lock:
            root_key = str(diagnostics_dir)
            if self._root == root_key and self._loaded_disk:
                return
            self._sessions.clear()
            self._last_sig = None
            self._last_entries = []
            self._root = root_key
            self._loaded_disk = True
            self._load_disk_cache(diagnostics_dir)

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._last_sig = None
            self._last_entries = []
        if self._cache_path is not None:
            self._remove_disk_cache()

    def _snapshot_locked(
        self, diagnostics_dir: Path,
    ) -> tuple[tuple[tuple[str, int, int], ...] | None, list[HistoryEntry]]:
        root_key = str(diagnostics_dir)
        if self._root != root_key:
            self._sessions.clear()
            self._last_sig = None
            self._last_entries = []
            self._root = root_key
            self._loaded_disk = False
        if not self._loaded_disk:
            self._loaded_disk = True
            self._load_disk_cache(diagnostics_dir)

        session_dirs = _list_session_dirs(diagnostics_dir)
        if session_dirs is None:
            return None, []

        active_names: set[str] = set()
        sig_parts: list[tuple[str, int, int]] = []
        all_cacheable = True
        dirty = False
        parsed_uncacheable: dict[str, list[HistoryEntry]] = {}

        for name, session_dir in session_dirs:
            active_names.add(name)
            stat = _stat_session_jsonl(session_dir)
            if stat is None:
                if name in self._sessions:
                    del self._sessions[name]
                    dirty = True
                continue
            mtime_ns, size = stat
            cached = self._sessions.get(name)
            if cached is not None and cached[0] == mtime_ns and cached[1] == size:
                sig_parts.append((name, mtime_ns, size))
                continue
            entries, cacheable = _session_entries_with_cacheability(session_dir)
            if cacheable:
                encoded = [_encode_entry(session_dir, entry) for entry in entries]
                self._sessions[name] = (mtime_ns, size, entries, encoded)
                sig_parts.append((name, mtime_ns, size))
                dirty = True
            else:
                if name in self._sessions:
                    del self._sessions[name]
                    dirty = True
                parsed_uncacheable[name] = entries
                all_cacheable = False

        removed = [name for name in self._sessions if name not in active_names]
        for name in removed:
            del self._sessions[name]
            dirty = True

        sig = tuple(sorted(sig_parts)) if all_cacheable else None
        if sig is not None and sig == self._last_sig:
            return sig, list(self._last_entries)

        combined: list[HistoryEntry] = []
        for _mtime, _size, session_entries, _encoded in self._sessions.values():
            combined.extend(session_entries)
        for session_entries in parsed_uncacheable.values():
            combined.extend(session_entries)
        combined.sort(key=lambda entry: (entry.at, entry.key), reverse=True)
        self._last_sig = sig
        self._last_entries = combined

        if dirty and self._cache_path is not None:
            snapshot = {
                name: (mtime_ns, size, encoded)
                for name, (mtime_ns, size, _entries, encoded) in self._sessions.items()
            }
            threading.Thread(
                target=self._write_disk_cache,
                args=(root_key, snapshot),
                name="history-index-save",
                daemon=True,
            ).start()
        return sig, list(combined)

    def _serialize_cache(self, diagnostics_dir: Path) -> dict[str, object]:
        return _build_cache_payload(
            str(diagnostics_dir),
            {
                name: (mtime_ns, size, encoded)
                for name, (mtime_ns, size, _entries, encoded) in self._sessions.items()
            },
        )

    def _load_disk_cache(self, diagnostics_dir: Path) -> None:
        if self._cache_path is None:
            return
        data = _read_json_file(self._cache_path)
        if not isinstance(data, dict):
            return
        if data.get("v") != _INDEX_CACHE_VERSION or data.get("root") != str(diagnostics_dir):
            return
        raw_sessions = data.get("sessions")
        if not isinstance(raw_sessions, dict):
            return
        for name, record in raw_sessions.items():
            if not isinstance(name, str) or not _SESSION_NAME.fullmatch(name) or not isinstance(record, dict):
                continue
            mtime_ns = record.get("m")
            size = record.get("s")
            rows = record.get("e")
            if (
                not isinstance(mtime_ns, int)
                or not isinstance(size, int)
                or not isinstance(rows, list)
            ):
                continue
            session_dir = diagnostics_dir / name
            decoded: list[HistoryEntry] = []
            valid = True
            for row in rows:
                entry = _decode_entry(session_dir, row)
                if entry is None:
                    valid = False
                    break
                decoded.append(entry)
            if valid:
                self._sessions[name] = (mtime_ns, size, decoded, rows)

    def _write_disk_cache(
        self,
        root_key: str,
        snapshot: dict[str, tuple[int, int, list[list[object]]]],
    ) -> None:
        if self._cache_path is None:
            return
        payload = _build_cache_payload(root_key, snapshot)
        with self._write_lock:
            _write_json_atomic(self._cache_path, payload)

    def _remove_disk_cache(self) -> None:
        if self._cache_path is None:
            return
        with self._write_lock:
            _unlink_quietly(self._cache_path)


def _build_cache_payload(
    root_key: str,
    snapshot: dict[str, tuple[int, int, list[list[object]]]],
) -> dict[str, object]:
    return {
        "v": _INDEX_CACHE_VERSION,
        "root": root_key,
        "sessions": {
            name: {"m": mtime_ns, "s": size, "e": encoded}
            for name, (mtime_ns, size, encoded) in snapshot.items()
        },
    }


def _read_json_file(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        temp.replace(path)
    except OSError:
        pass


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _parsed(line: str) -> dict | None:
    try:
        event = json.loads(line)
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


def _entry(
    event: dict,
    session_dir: Path,
    line_number: int,
    started_at: datetime,
) -> HistoryEntry | None:
    kind = event.get("event")
    if event.get("history_deleted") is True:
        return None
    transcript = _session_file(session_dir, event.get("transcript_path"))
    if kind == "transcription":
        at = _timestamp(event.get("requested_at"), started_at)
        text = _text(event, transcript)
        if _text_is_gone(event, text, transcript):
            return None
    elif kind == "cancelled":
        at = _timestamp(event.get("at"), started_at)
        text = ""
    else:
        return None
    error = event.get("error")
    error = error.strip() if isinstance(error, str) and error.strip() else None
    return HistoryEntry(
        key=(session_dir.name, line_number),
        at=at,
        text=text,
        audio_seconds=_seconds(event.get("audio_seconds")),
        audio_path=_session_file(session_dir, event.get("audio_path")),
        status=_status(kind, text, error, event.get("is_empty")),
        error=error,
        seq=_seq(event.get("index")),
        transcript_path=transcript,
        typed=_string(event.get(TYPED_FIELD)),
    )


def _string(value: object) -> str:
    return value if isinstance(value, str) else ""


def _text_is_gone(event: dict, text: str, transcript: Path | None) -> bool:
    """A result with words whose saved transcript has since been deleted."""
    return (
        not text.strip()
        and event.get("is_empty") is False
        and transcript is not None
        and not transcript.is_file()
    )


def _seq(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _status(kind: str, text: str, error: str | None, is_empty: object) -> str:
    if kind == "cancelled":
        return CANCELLED
    if error is not None:
        return FAILED
    if text.strip():
        return ""
    # With content capture off the log keeps ``is_empty`` for the real
    # result but blanks the text, so a non-empty result lost its text.
    return NOT_SAVED if is_empty is False else EMPTY


def _text(event: dict, transcript: Path | None) -> str:
    text = event.get("text")
    if isinstance(text, str) and text.strip():
        return text
    # The log line and the transcript file are written from the same
    # string, so the file only matters when the line lost its copy.
    if transcript is None:
        return ""
    try:
        return transcript.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _session_file(session_dir: Path, relative: object) -> Path | None:
    if not isinstance(relative, str):
        return None
    cleaned = relative.strip()
    if not cleaned:
        return None
    # Fast path for ordinary relative paths like "audio/0001.wav": avoids allocating
    # PureWindowsPath and PurePosixPath tens of thousands of times when warming the cache.
    if not cleaned.startswith(("/", "\\")) and ":" not in cleaned and ".." not in cleaned:
        return session_dir / cleaned
    path = Path(cleaned)
    # Judged under both path flavours: "C:/Windows/x.wav" is relative on Linux.
    anchored = PureWindowsPath(path).anchor or PurePosixPath(path).anchor
    if anchored or ".." in path.parts:
        return None
    return session_dir / path


def _timestamp(value: object, fallback: datetime) -> datetime:
    if not isinstance(value, str):
        return fallback
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return fallback
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _seconds(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value) if math.isfinite(value) and value > 0 else 0.0
