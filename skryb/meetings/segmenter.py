"""Turns per-frame speaker activity into utterances to transcribe."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

SILENCE = -1


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: int


class Segmenter:
    """Feeds on one label per frame (a speaker index, or SILENCE) and closes an
    utterance on a pause, on a speaker change that sticks, or at a length cap
    that keeps text arriving during long monologues.

    At the cap *cut_at* gets the utterance's start and end and says where to cut
    it, so that no word is cut in half. The labels can't tell: a diarizer's run
    on through a short pause."""

    def __init__(
        self, frame_seconds: float, min_silence: float = 0.85, min_turn: float = 0.3,
        max_length: float = 18.0, min_length: float = 0.3,
        soft_length: float = 12.0, soft_silence: float = 0.2,
        cut_at: Callable[[float, float], float] = lambda start, end: end,
    ) -> None:
        self._frame = frame_seconds
        self._min_silence = round(min_silence / frame_seconds)
        self._min_turn = round(min_turn / frame_seconds)
        self._max_length = round(max_length / frame_seconds)
        self._min_length = round(min_length / frame_seconds)
        self._soft_length = round(soft_length / frame_seconds)
        self._soft_silence = round(soft_silence / frame_seconds)
        self._cut_at = cut_at
        self._i = 0
        self._start: int | None = None
        self._speaker = 0
        self._last_speech = 0
        # (speaker, first frame, frames seen, previous speech end) of a possible turn change
        self._pending: tuple[int, int, int, int] | None = None

    @property
    def needed_since(self) -> float:
        """Every segment still to come starts at this second or later."""
        return (self._i if self._start is None else self._start) * self._frame

    def push(self, labels: Iterable[int]) -> list[Segment]:
        done: list[Segment] = []
        for label in labels:
            self._step(int(label), done)
            self._i += 1
        return done

    def flush(self) -> list[Segment]:
        done: list[Segment] = []
        if self._start is not None:
            self._close(self._last_speech + 1, done)
        return done

    def _step(self, label: int, done: list[Segment]) -> None:
        i = self._i
        if label == SILENCE:
            self._pending = None
            if self._start is not None:
                silence_needed = (
                    min(self._min_silence, self._soft_silence)
                    if self._last_speech + 1 - self._start >= self._soft_length
                    else self._min_silence
                )
                if i - self._last_speech >= silence_needed:
                    self._close(self._last_speech + 1, done)
            return
        if self._start is None:
            self._start, self._speaker, self._last_speech = i, label, i
            return
        prev_end = self._last_speech + 1
        self._last_speech = i
        if label == self._speaker:
            self._pending = None
        elif self._pending and self._pending[0] == label:
            speaker, first, seen, close_at = self._pending
            self._pending = (speaker, first, seen + 1, close_at)
            if seen + 1 >= self._min_turn:
                self._close(close_at, done)
                self._start, self._speaker = first, speaker
        else:
            self._pending = (label, i, 1, prev_end)
        if self._start is not None and i + 1 - self._start >= self._max_length:
            cut = round(self._cut_at(self._start * self._frame, (i + 1) * self._frame) / self._frame)
            self._close(cut, done)
            if cut <= i:
                self._start = cut

    def _close(self, end: int, done: list[Segment]) -> None:
        assert self._start is not None
        if end - self._start >= self._min_length:
            done.append(Segment(self._start * self._frame, end * self._frame, self._speaker))
        self._start = None
        self._pending = None
