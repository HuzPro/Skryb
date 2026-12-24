"""A recording on disk while somebody still talks, so that a crash can't take what they said.

Until its text is typed, a dictation is only in memory. So each one gets a file of its own in the folder "unfinished",
beside the saved recordings, with nothing in it but 16-bit samples: it can be read however far it got. The file goes as
soon as the text is there. One that is still there at the next start goes into history.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from skryb.core.text_file import (
    delete_patiently,
    open_patiently,
    put_on_disk,
    replace_patiently,
)
from skryb.recording.audio_segment import AudioSegment, as_pcm
from skryb.recording.speech_level import has_no_sound

if TYPE_CHECKING:
    import numpy as np

_logger = logging.getLogger(__name__)

_FOLDER = "unfinished"
_SAMPLE_RATE = 16000
# A crash takes at most this much. Each piece keeps a hard disk busy for about 14 ms and an SSD for 2.
_PIECE_SECONDS = 5.0
# A shorter one is somebody brushing the shortcut.
_LEAST_SECONDS = 0.5


class UnfinishedRecording:
    """One recording, put on disk as it grows by a thread of its own, so that nobody waits for the disk.

    Without a *path* it is kept nowhere. Nor is what goes into a password box: *secret* is asked at the start, and again
    at the end, as the box can be another one by then. Once *wanted* says that dictations aren't saved, the file goes too.
    """

    def __init__(
        self, path: Path | None = None, secret: Callable[[], bool] = lambda: False,
        wanted: Callable[[], bool] = lambda: True, piece_seconds: float = _PIECE_SECONDS,
    ) -> None:
        self._path, self._secret, self._wanted, self._piece_seconds = path, secret, wanted, piece_seconds
        self._writing = path is not None and wanted()
        self._new: deque[np.ndarray] = deque()
        self._file: BinaryIO | None = None
        self._samples_written = 0
        self._ended, self._settled, self._looked = threading.Event(), threading.Event(), threading.Event()
        self._needed, self._was_secret = True, False
        self._thread = threading.Thread(target=self._run, daemon=True, name="unfinished-recording")

    def start(self) -> None:
        if self._writing:
            self._thread.start()

    def feed(self, block: np.ndarray) -> None:
        """One block from the microphone. Called on its thread, so it is only noted."""
        if self._writing:
            self._new.append(block)

    def end(self) -> None:
        """The recording is over, so the rest of it goes on disk now. The text is still to come."""
        self._ended.set()

    def was_secret(self, wait: bool = True) -> bool:
        """Whether the caret was in a password box as it began or as it ended, which this can *wait* for once it is over."""
        if wait and self._ended.is_set() and self._thread.is_alive():
            self._looked.wait()
        return self._was_secret

    def discard(self) -> None:
        """The text is there, or nobody wants it."""
        self._needed = False
        self._ended.set()
        self._settled.set()

    def leave(self, seconds: float) -> bool:
        """Skryb closes, so the next start finds the file. Waits up to *seconds* until the rest is in it.

        Says whether it is, and long enough for the next start not to take it for somebody brushing the shortcut.
        """
        self._ended.set()
        self._settled.set()
        if self._thread.is_alive():
            self._thread.join(seconds)
        return not self._thread.is_alive() and self._needed and self._samples_written >= _LEAST_SECONDS * _SAMPLE_RATE

    def _run(self) -> None:
        try:
            self._write_until_settled()
        except Exception as exc:  # noqa: BLE001 - a full disk, for one, and the dictation goes on without the file
            self._needed = False
            _logger.warning("Couldn't put a recording on disk while it goes on, so it is only in memory: %s", exc)
        self._writing = False
        self._new.clear()
        if self._file is not None:
            self._close(self._file)
        if not self._looked.is_set():
            self._ended.wait()
            self._is_secret(over=True)

    def _write_until_settled(self) -> None:
        if self._is_secret():
            return
        over = False
        while not over:
            over = self._ended.wait(self._piece_seconds)
            if not self._wanted() or (over and self._is_secret(over)) or not self._needed:
                self._needed = False
                return
            self._append()
        self._settled.wait()

    def _is_secret(self, over: bool = False) -> bool:
        self._was_secret = self._secret()
        if over or self._was_secret:
            self._looked.set()  # and nothing changes the answer any more
        return self._was_secret

    def _append(self) -> None:
        import numpy as np

        new = [self._new.popleft() for _ in range(len(self._new))]
        if not new:
            return
        if self._file is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self._path.open("xb")
        samples = np.concatenate(new)
        self._file.write(as_pcm(samples).tobytes())
        put_on_disk(self._file)
        self._samples_written += samples.size

    def _close(self, file: BinaryIO) -> None:
        with contextlib.suppress(OSError):  # a full disk refuses the last bytes once more
            file.close()
        if self._needed:
            return
        try:
            delete_patiently(self._path)
        except OSError as exc:
            _logger.warning("Couldn't delete %s: %s", self._path, exc)


def unfinished_file(diagnostics_dir: Path, session: str) -> Path:
    """Where a recording that starts now goes. Its name says which start of Skryb it is from, and sorts by time."""
    return diagnostics_dir / _FOLDER / f"{session}-{datetime.now(UTC):%Y%m%dT%H%M%S%f}.pcm"


def bring_back(
    diagnostics_dir: Path, session: str, save: Callable[[AudioSegment, datetime], Path | None],
) -> tuple[Path, float] | None:
    """Move what earlier starts of Skryb left behind into history with *save*. Those of *session*, this start, aren't.

    Returns where the newest one is now and how many seconds it has, or None without any.
    """
    newest = None
    for path in _files(diagnostics_dir):
        if path.name.startswith(session):
            continue
        try:
            newest = _into_history(path, save) or newest
        except OSError as exc:
            _logger.warning("%s stays where it is until the next start: %s", path, exc)
    return newest


def _into_history(path: Path, save: Callable[[AudioSegment, datetime], Path | None]) -> tuple[Path, float] | None:
    import numpy as np

    replace_patiently(path, path)  # Windows refuses this while another Skryb still writes the file
    samples = np.fromfile(path, "<i2").astype(np.float32) / 32768
    if samples.size < _LEAST_SECONDS * _SAMPLE_RATE or has_no_sound(audio := AudioSegment(samples, _SAMPLE_RATE)):
        delete_patiently(path)
        return None
    saved = save(audio, datetime.fromtimestamp(path.stat().st_mtime, UTC))
    if saved is None:
        return None
    with open_patiently(saved, "rb+") as copy:
        put_on_disk(copy)  # before the only other one goes
    delete_patiently(path)
    return saved, audio.duration_seconds


def delete_unfinished(diagnostics_dir: Path, before: datetime | None = None) -> None:
    """Delete what was left behind, all of it or what is from *before* then. One still being written goes at its end."""
    for path in _files(diagnostics_dir):
        try:
            if before is None or path.stat().st_mtime < before.timestamp():
                path.unlink()
        except OSError as exc:
            _logger.warning("Couldn't delete %s: %s", path, exc)


def _files(diagnostics_dir: Path) -> list[Path]:
    return sorted((diagnostics_dir / _FOLDER).glob("*.pcm"))
