"""One recorded meeting: capture, cut into utterances, transcribe, label, save as it goes."""

import itertools
import logging
import queue
import threading
from collections import deque
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from skryb.core.exceptions import ModelReloadError
from skryb.downloads.failure import in_words
from skryb.meetings import journal
from skryb.meetings.capture import RATE
from skryb.meetings.models import Labeller
from skryb.meetings.segmenter import Segment, Segmenter
from skryb.meetings.transcript import Publish, Transcript, terms_here
from skryb.output.text_pipeline import swap_heard_as
from skryb.people.terms import Term

_READ_SECONDS = 0.1
# Quitting closes the audio files and keeps every line already saved, without waiting for the rest.
_QUIT_WAIT_SECONDS = 1.0
_TRACKS = ("me", "them")
_log = logging.getLogger(__name__)


class TrackSource(Protocol):
    def read(self) -> np.ndarray: ...


class MeetingCapture(Protocol):
    them: TrackSource
    me: TrackSource
    output_name: str | None
    warning: str | None

    def start(self) -> None: ...
    def stop(self) -> None: ...


class Models(Protocol):
    def voice_detector(self) -> Labeller: ...
    def speaker_labeller(self, finished: bool = False) -> tuple[Labeller, str | None]: ...
    def lines_ahead(self) -> int: ...
    def expect(self, lines: Sequence[np.ndarray]) -> None: ...
    def transcribe(self, audio: np.ndarray, terms: Sequence[Term]) -> str: ...
    def take_news(self) -> str | None: ...
    def cancel(self) -> None: ...
    def release(self) -> None: ...


class _Audio:
    """The audio of one track that a line still to come may need, sliceable by time."""

    def __init__(self) -> None:
        self._pieces: deque[tuple[int, np.ndarray]] = deque()  # (its first sample, the samples)
        self._length = 0
        self._lock = threading.Lock()  # recorded on one thread, cut and forgotten on another

    def append(self, audio: np.ndarray) -> None:
        with self._lock:
            self._pieces.append((self._length, audio))
            self._length += len(audio)

    @property
    def seconds(self) -> float:
        return self._length / RATE

    def cut(self, segments: list[Segment], needed_since: float) -> list[np.ndarray]:
        """Each segment's audio; what comes before *needed_since* is then let go of."""
        with self._lock:
            cuts = [self._between(*(int(at * RATE) for at in (s.start, s.end))) for s in segments]
            while self._pieces and self._pieces[0][0] + len(self._pieces[0][1]) <= int(needed_since * RATE):
                self._pieces.popleft()
        return cuts

    def quietest(self, start: float, end: float) -> float:
        """The quietest moment in the last five seconds before *end*, for an utterance from *start* on that has to be cut."""
        from skryb.transcription.openvino_parakeet_adapter import split_at_pauses

        with self._lock:
            sound = self._between(int(start * RATE), int(end * RATE))
        return start + len(split_at_pauses(sound, len(sound) - 1)[0]) / RATE

    def _between(self, first: int, last: int) -> np.ndarray:
        parts = [piece[max(0, first - at):last - at] for at, piece in self._pieces if at < last and at + len(piece) > first]
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)


Job = tuple[str, Segment, np.ndarray]


class LineWriter:
    """Writes one line after the other into the transcript.

    A meeting that shares dictation's model can find it resting, and the memory it needs in use by another program. The
    line waits then and is tried again before the next one, so the text goes on once there is room.
    """

    def __init__(self, models: Models, people: Path, transcript: Transcript) -> None:
        self._models = models
        self._people = people
        self._transcript = transcript
        self._waiting: deque[Job] = deque()

    @property
    def waiting(self) -> int:
        return len(self._waiting)

    def add(self, track: str, segment: Segment, audio: np.ndarray) -> None:
        if len(audio):
            self._waiting.append((track, segment, audio))

    def write(self, track: str, segment: Segment, audio: np.ndarray) -> None:
        self.add(track, segment, audio)
        try:
            self.finish()
        except ModelReloadError as exc:
            _log.warning("%d lines wait for the model: %s", self.waiting, exc)

    def finish(self) -> None:
        """Write every line that still waits. Raises when the model isn't there for them."""
        while self._waiting:
            self.write_next()

    def write_next(self, ahead: int = 0) -> Segment:
        """Write the line that has waited longest, while the model is told of up to *ahead* lines behind it."""
        track, segment, audio = self._waiting[0]
        self._models.expect([audio for _, _, audio in itertools.islice(self._waiting, 1, 1 + ahead)])
        terms = terms_here(self._people, dict(self._transcript.names))
        self._transcript.add(track, segment, swap_heard_as(self._models.transcribe(audio, terms), terms))
        self._waiting.popleft()
        return segment


class Session:
    """Records until stop(). Audio and transcript land in the folder as they arrive,
    so a crash mid-meeting loses at most the utterance in flight."""

    def __init__(
        self,
        folder: Path,
        started: datetime,
        *,
        capture: MeetingCapture,
        models: Models,
        people: Path,
        publish: Publish,
        record_microphone: bool = True,
    ) -> None:
        self.folder = folder
        self._publish: Publish = lambda event: publish({**event, "id": folder.name})
        self.transcript = Transcript(folder, started, self._publish, running=True)
        self.status = "Starting"
        self.device: str | None = None
        self.warning: str | None = None
        self._capture = capture
        self._models = models
        self._lines = LineWriter(models, people, self.transcript)
        self._tracks = _TRACKS if record_microphone else ("them",)
        self._audio = {track: _Audio() for track in self._tracks}
        self._files: dict[str, Any] = {}  # soundfile.SoundFile, imported when a meeting starts
        self._inbox: queue.Queue[tuple[str, object]] = queue.Queue()
        self._stopping = threading.Event()
        self._all_heard = False  # nothing more comes from the inbox
        # The microphone's speech detector loads once the speaker models have: two threads
        # importing torch at once can deadlock. Until then the audio waits in the tracks.
        self._models_loaded = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        """Raises when nothing can be recorded, leaving no empty meeting folder behind."""
        self._capture.start()
        try:
            self._open_files()
        except Exception:
            self._capture.stop()
            raise
        self.device = self._capture.output_name
        self._threads = [
            threading.Thread(target=self._record, name="meeting-record", daemon=True),
            threading.Thread(target=self._transcribe, name="meeting-transcribe", daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        self._set_status("Recording")

    def stop(self) -> None:
        """Stop recording, then wait for every utterance already heard to be transcribed."""
        self._set_status("Finishing")
        self._stopping.set()
        for thread in self._threads:
            thread.join()
        self.transcript.finish(self._recorded_seconds())
        self._set_status("Saved")

    def close_quickly(self) -> None:
        """Stop recording and close the audio files, leaving utterances not yet transcribed."""
        self._stopping.set()
        self._models.cancel()
        if self._threads:
            self._threads[0].join(_QUIT_WAIT_SECONDS)
        self.transcript.finish(self._recorded_seconds())

    def _recorded_seconds(self) -> float:
        return max(track.seconds for track in self._audio.values())

    def state(self) -> dict[str, object]:
        return {
            "id": self.folder.name, "status": self.status, "device": self.device, "warning": self.warning,
            **self.transcript.view(), "seconds": self._recorded_seconds(),
        }

    def _open_files(self) -> None:
        import soundfile

        self.folder.mkdir(parents=True)
        self._files = {
            track: soundfile.SoundFile(self.folder / f"{track}.flac", "w", RATE, 1, format="FLAC")
            for track in self._tracks
        }

    def _set_status(self, status: str | None = None, warning: str | None = None) -> None:
        """Publish the status; a warning alone keeps the current status."""
        self.status = status or self.status
        if warning:
            self.warning = warning
        self._publish({
            "type": "status", "status": self.status, "folder": str(self.folder),
            "device": self.device, "warning": self.warning, "seconds": self._recorded_seconds(),
        })

    def _record(self) -> None:
        try:
            self._record_until_stopped()
        except Exception as exc:
            _log.exception("Meeting recording failed")
            self._set_status(warning=f"The recording stopped. {in_words(exc)}")
        finally:
            self._capture.stop()
            for file in self._files.values():
                file.close()
            self._inbox.put(("stop", None))

    def _record_until_stopped(self) -> None:
        self._models_loaded.wait()
        voice = self._models.voice_detector() if "me" in self._tracks else None
        mine = Segmenter(voice.frame_seconds, cut_at=self._audio["me"].quietest) if voice is not None else Segmenter(1.0)
        while True:
            stopping = self._stopping.wait(_READ_SECONDS)
            if voice is not None:
                for job in self._jobs("me", mine.push(voice.push(self._take("me"))), mine):
                    self._inbox.put(("me", job))
            self._inbox.put(("diarize", self._take("them")))
            self._pass_on_capture_news()
            if stopping:
                break
        if voice is not None:
            for job in self._jobs("me", mine.flush(), mine):
                self._inbox.put(("me", job))

    def _pass_on_capture_news(self) -> None:
        if self._capture.warning:
            self._set_status(warning=self._capture.warning)
            self._capture.warning = None
        if self._capture.output_name != self.device:
            self.device = self._capture.output_name
            self._set_status()

    def _jobs(self, track: str, segments: list[Segment], segmenter: Segmenter) -> list[Job]:
        return [(track, s, audio) for s, audio in zip(segments, self._audio[track].cut(segments, segmenter.needed_since), strict=True)]

    def _take(self, track: str) -> np.ndarray:
        audio = getattr(self._capture, track).read()
        self._files[track].write(audio)
        self._audio[track].append(audio)
        return audio

    def _transcribe(self) -> None:
        try:
            self._run_models()
        except Exception as exc:
            _log.exception("Meeting transcription failed")
            stopped = (
                "Skryb couldn't write down the end of this meeting." if self._all_heard or self._stopping.is_set() else
                "Skryb stopped writing this meeting down, but it's still recording the sound."
            )
            self._set_status(warning=f"{stopped} {in_words(exc)}")
            self._models_loaded.set()
            self._drain_until_stop()
        finally:
            self._models_loaded.set()
            self._models.release()

    def _drain_until_stop(self) -> None:
        while not self._all_heard and self._inbox.get()[0] != "stop":
            pass

    def _run_models(self) -> None:
        self._set_status("Loading models")
        labeller, warning = self._models.speaker_labeller()
        self._models_loaded.set()
        self._set_status("Finishing" if self._stopping.is_set() else "Recording", warning)
        theirs = Segmenter(labeller.frame_seconds, cut_at=self._audio["them"].quietest)
        jobs: list[Job] = []
        while not self._all_heard or jobs:
            for kind, payload in self._drain(block=not jobs and not self._all_heard):
                if kind == "diarize":
                    assert isinstance(payload, np.ndarray)
                    jobs += self._jobs("them", theirs.push(labeller.push(payload)), theirs)
                elif kind == "me":
                    assert isinstance(payload, tuple)
                    jobs.append(payload)
                elif kind == "stop":
                    self._all_heard = True
                    jobs += self._jobs("them", theirs.push(labeller.push(np.zeros(0, np.float32), last=True)), theirs)
                    jobs += self._jobs("them", theirs.flush(), theirs)
            if jobs:
                self._lines.write(*jobs.pop(0))
                self._tell_news()
                journal.flush(self.folder)
        self._lines.finish()
        self._tell_news()

    def _tell_news(self) -> None:
        if news := self._models.take_news():
            self._set_status(warning=news)

    def _drain(self, block: bool) -> list[tuple[str, object]]:
        items = [self._inbox.get()] if block else []
        while True:
            try:
                items.append(self._inbox.get_nowait())
            except queue.Empty:
                return items
