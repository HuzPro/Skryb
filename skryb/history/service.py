"""Past dictations and what can be done to one, for the UI shell.

Nothing here caches: the logs are the record, and a dictation finished a
moment ago is in them before its completion event is published.
"""

import threading
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path

from skryb.core.timestamps import utc_now
from skryb.history.entries import (
    HistoryEntry,
    HistoryIndex,
    filter_entries,
    find_entry,
)
from skryb.history.management import (
    delete_all_in_background,
    delete_entries,
    export_audio,
    export_csv,
)
from skryb.history.usage import UsageReport, report
from skryb.recording.audio_segment import AudioSegment, load_recording
from skryb.recording.input_devices import play, stop_playing

RetryOutcome = str | Exception
Retranscribe = Callable[[Path, Callable[[RetryOutcome], None]], None]


def play_recording(path: Path) -> None:
    """Start playing *path* on the default output device, without waiting."""
    play_audio(load_recording(path))


def play_audio(audio: AudioSegment) -> None:
    import sounddevice as sd

    try:
        play(audio.data, audio.sample_rate)
    except sd.PortAudioError as exc:  # no output device, or one that will not open
        raise OSError(str(exc)) from exc


def parse_entry_id(text: str) -> tuple[str, int] | None:
    session, _dot, line = text.rpartition(".")
    if not session or not line.isdigit():
        return None
    return session, int(line)


class HistoryService:
    def __init__(
        self,
        diagnostics_dir: Path,
        retranscribe: Retranscribe,
        *,
        play: Callable[[Path], None] = play_recording,
        stop: Callable[[], None] = stop_playing,
        now: Callable[[], datetime] = utc_now,
        cache_path: Path | None = None,
    ) -> None:
        self._dir = diagnostics_dir
        self._retranscribe = retranscribe
        self._play = play
        self._stop = stop
        self._now = now
        self._index = HistoryIndex(cache_path=cache_path)
        self._usage_lock = threading.Lock()
        self._usage_cache: tuple[object, date, UsageReport] | None = None

    def warm_cache_in_background(self) -> None:
        """Pre-load the NVMe history index after startup reaches IDLE, without touching the log drive."""
        threading.Thread(
            target=self._index.warm_from_disk,
            args=(self._dir,),
            name="history-index-warm",
            daemon=True,
        ).start()

    def entries(self, query: str = "", limit: int | None = None, offset: int = 0) -> list[HistoryEntry]:
        """Up to *limit* (all by default) entries starting at *offset* whose text holds *query*."""
        filtered = filter_entries(self._index.load(self._dir), query)
        if offset > 0:
            filtered = filtered[offset:]
        return filtered[:limit]

    def usage(self) -> UsageReport:
        """Home's numbers, the days counted in local time."""
        today = self._now().astimezone().date()
        sig, all_entries = self._index.snapshot(self._dir)
        if sig is not None:
            with self._usage_lock:
                cached = self._usage_cache
                if cached is not None and cached[0] == sig and cached[1] == today:
                    return cached[2]
        computed = report(
            all_entries,
            today,
            lambda entry: entry.at.astimezone().date(),
            local_time_of=lambda entry: entry.at.astimezone(),
        )
        if sig is not None:
            with self._usage_lock:
                self._usage_cache = (sig, today, computed)
        return computed

    def find(self, entry_id: str) -> HistoryEntry | None:
        key = parse_entry_id(entry_id)
        return None if key is None else find_entry(self._dir, key)

    def delete(self, entry: HistoryEntry) -> None:
        self._stop()
        delete_entries(self._dir, [entry], self._now())
        self._index.invalidate_session(entry.key[0])
        with self._usage_lock:
            self._usage_cache = None

    def delete_all(self, on_done: Callable[[bool], None]) -> None:
        """Delete everything on a daemon thread; *on_done* is told from it."""
        self._stop()

        def finish(succeeded: bool) -> None:
            self._index.clear()
            with self._usage_lock:
                self._usage_cache = None
            on_done(succeeded)

        delete_all_in_background(self._dir, finish)

    def export(self, entry: HistoryEntry, destination: Path) -> None:
        export_audio(self._dir, entry, destination)

    def export_csv(self, query: str, destination: Path) -> int:
        """Every entry *query* keeps, as one spreadsheet row each."""
        return export_csv(self.entries(query), destination)

    def play(self, entry: HistoryEntry) -> None:
        if entry.audio_path is None or not entry.audio_path.is_file():
            raise FileNotFoundError("The sound wasn't saved for this dictation.")
        self._play(entry.audio_path)

    def stop(self) -> None:
        self._stop()

    def retry(self, entry: HistoryEntry, on_done: Callable[[RetryOutcome], None]) -> None:
        """Transcribe the recording again on a worker; the text is not saved to history."""
        if entry.audio_path is None or not entry.audio_path.is_file():
            raise FileNotFoundError("The sound wasn't saved for this dictation.")
        self._retranscribe(entry.audio_path, on_done)
