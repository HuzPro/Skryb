"""A video or audio file transcribed as a meeting: read, told apart by speaker, transcribed, saved as it goes.

It has the surface of a recording ``Session`` (folder, transcript, status, ``state``, ``stop``,
``close_quickly``), so the recorder and the Meetings window treat it as the meeting in progress.
"""

import logging
import queue
import threading
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path

import numpy as np

from skryb.core.exceptions import ModelReloadError
from skryb.downloads.failure import in_words
from skryb.meetings.capture import RATE
from skryb.meetings.media_file import MediaFileError, decode_pieces
from skryb.meetings.segmenter import Segment, Segmenter
from skryb.meetings.session import LineWriter, Models, _Audio
from skryb.meetings.thumbnail import Grab, grab_shell_thumbnail, save_thumbnail
from skryb.meetings.transcript import _MERGE_GAP_SECONDS, Publish, Transcript

# Quitting keeps every line already saved without waiting for the rest.
_QUIT_WAIT_SECONDS = 1.0
# The thumbnail is made beside the transcription; "Saved" waits at most this long for one still coming.
_THUMBNAIL_WAIT_SECONDS = 2.0
# Nobody waits for the next line of a file, so the model hears it whole: up to a pause at which the transcript starts a
# new line, and no longer than every engine takes in one piece.
_LONGEST_LINE_SECONDS = 27.0
# Progress is published in steps of a percent, not for every block read.
_PROGRESS_STEP = 0.01
_log = logging.getLogger(__name__)

Decode = Callable[..., Iterable[np.ndarray]]


class FileSession:
    """Transcribes *source* into *folder* on its own thread; ``stop`` cancels and keeps the lines so far."""

    def __init__(
        self,
        folder: Path,
        started: datetime,
        *,
        source: Path,
        models: Models,
        people: Path,
        publish: Publish,
        on_done: Callable[["FileSession"], None],
        decode: Decode = decode_pieces,
        grab_thumbnail: Grab = grab_shell_thumbnail,
    ) -> None:
        self.folder = folder
        self.source = source
        self._publish: Publish = lambda event: publish({**event, "id": folder.name})
        self.transcript = Transcript(folder, started, self._publish, running=True)
        self.status = "Starting"
        self.device: str | None = None
        self.warning: str | None = None
        self.progress: float | None = None
        self._published: tuple[str, float | None] = ("", None)
        self._models = models
        self._lines = LineWriter(models, people, self.transcript)
        self._written = 0
        self._on_done = on_done
        self._decode = decode
        # Read ahead of the transcription, so the first line doesn't wait for the end of the file.
        # A file read faster than it is transcribed waits here, 230 MB an hour; bound it if memory gets short.
        self._pieces: queue.Queue[np.ndarray | None] = queue.Queue()
        self._read_share, self._read_seconds = 0.0, 0.0
        self._read_error: Exception | None = None
        self._cancel = threading.Event()
        self._thread = threading.Thread(target=self._run, name="meeting-file", daemon=True)
        self._thumbnail = threading.Thread(
            target=save_thumbnail, args=(source, folder, grab_thumbnail), name="meeting-thumbnail", daemon=True,
        )

    def start(self) -> None:
        """Create the meeting folder; nothing is read or published until ``begin``."""
        self.folder.mkdir(parents=True)
        self.transcript.save()  # listed with the other meetings from the start, even if nothing is said
        self.status, self.progress = "Reading the file", 0.0

    def begin(self) -> None:
        self._thumbnail.start()
        self._thread.start()

    def stop(self) -> None:
        """Cancel: stop after the line being transcribed, keeping every line already saved."""
        self._cancel.set()
        self._models.cancel()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join()

    def close_quickly(self) -> None:
        self._cancel.set()
        self._models.cancel()
        self._thread.join(_QUIT_WAIT_SECONDS)
        self.transcript.finish(self._read_seconds)

    def state(self) -> dict[str, object]:
        return {
            "id": self.folder.name, "status": self.status, "device": self.device, "warning": self.warning,
            "source": self.source.name, "progress": self.progress, **self.transcript.view(),
        }

    def _set_status(self, status: str, warning: str | None = None, progress: float | None = None) -> None:
        self.status = status
        self.progress = progress
        if warning:
            self.warning = warning
        last_status, last_progress = self._published
        if (not warning and status == last_status and progress is not None and last_progress is not None
                and progress < 1.0 and progress - last_progress < _PROGRESS_STEP):
            return
        self._published = (status, progress)
        self._publish({
            "type": "status", "status": self.status, "folder": str(self.folder), "device": self.device,
            "warning": self.warning, "source": self.source.name, "progress": self.progress,
            "seconds": self.transcript.seconds,
        })

    def _run(self) -> None:
        try:
            self._transcribe_file()
        except MediaFileError as exc:
            self.warning = str(exc)
        except Exception as exc:
            _log.exception("Transcribing %s failed", self.source)
            self.warning = f"Skryb stopped partway through the file. {in_words(exc)}"
        finally:
            self.transcript.finish(self._read_seconds)
            self._models.release()
            self._thumbnail.join(_THUMBNAIL_WAIT_SECONDS)
            if self._cancel.is_set() and not self.warning:
                self.warning = "You cancelled this. Everything written so far is saved."
            self._set_status("Saved")
            self._on_done(self)

    def _transcribe_file(self) -> None:
        reading = threading.Thread(target=self._read, name="meeting-file-read", daemon=True)
        reading.start()
        try:
            self._transcribe_as_it_is_read()
        finally:
            reading.join()

    def _read(self) -> None:
        """The file's sound, for the lines and beside the transcript as a recorded meeting keeps its own; the video isn't copied."""
        import soundfile

        try:
            with soundfile.SoundFile(self.folder / "them.flac", "w", RATE, 1, format="FLAC") as track:
                for piece in self._decode(self.source, progress=self._have_read, cancelled=self._cancel.is_set):
                    if len(piece):
                        track.write(piece)
                        self._read_seconds += len(piece) / RATE
                        self._pieces.put(piece)
            self._read_share = 1.0
        except Exception as error:
            self._read_error = error  # raised by the thread that writes the lines
        finally:
            self._pieces.put(None)

    def _have_read(self, share: float) -> None:
        self._read_share = share
        if not self._read_seconds:  # once a piece is handed over, the status is the other thread's
            self._set_status("Reading the file", progress=round(share, 3))

    def _transcribe_as_it_is_read(self) -> None:
        piece = self._pieces.get()
        if self._cancel.is_set():
            return
        if piece is None:
            raise self._read_error or MediaFileError(f"{self.source.name} has no sound to transcribe.")
        self._set_status("Loading models")
        labeller, warning = self._models.speaker_labeller(finished=True)
        self._set_status("Transcribing", warning, progress=0.0)
        sound = _Audio()
        segmenter = Segmenter(
            labeller.frame_seconds, min_silence=_MERGE_GAP_SECONDS, soft_length=20.0, max_length=_LONGEST_LINE_SECONDS,
            cut_at=sound.quietest,
        )
        while piece is not None:
            sound.append(piece)
            following = self._next_piece()
            segments = segmenter.push(labeller.push(piece, last=following is None))
            if following is None:
                segments += segmenter.flush()
            for segment, audio in zip(segments, sound.cut(segments, segmenter.needed_since), strict=True):
                if self._cancel.is_set():
                    return
                self._lines.add("them", segment, audio)
                self._catch_up(leave=self._ahead())
            piece = following
        self._write_lines()
        if self._read_error is not None:
            raise self._read_error
        if not self._cancel.is_set():
            self._set_status("Transcribing", progress=1.0)

    def _ahead(self) -> int:
        """How many lines may wait behind the one that is written, for a model that then writes several at once. None
        at first and few for a while, so that the first texts show as soon as they would one by one."""
        return min(2 * self._written, self._models.lines_ahead())

    def _next_piece(self) -> np.ndarray | None:
        """The next piece of the sound. While it is still being read, the lines that wait are written."""
        while self._pieces.empty() and self._lines.waiting and not self._cancel.is_set():
            if not self._catch_up(leave=self._lines.waiting - 1):
                break
        return self._pieces.get()

    def _catch_up(self, leave: int) -> bool:
        """Write the lines that wait, but for the last *leave*. Whether the model was there for them; if not, they go on waiting."""
        try:
            self._write_lines(leave)
        except ModelReloadError as exc:
            _log.warning("%d lines wait for the model: %s", self._lines.waiting, exc)
            return False
        return True

    def _write_lines(self, leave: int = 0) -> None:
        while self._lines.waiting > leave and not self._cancel.is_set():
            segment = self._lines.write_next(self._ahead())
            self._written += 1
            done = segment.end / self._read_seconds * self._read_share
            self._set_status("Transcribing", self._models.take_news(), round(min(1.0, max(done, self.progress or 0.0)), 3))
