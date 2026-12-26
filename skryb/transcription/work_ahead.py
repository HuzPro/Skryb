"""Working out a dictation's text while it is still being spoken.

The engine reads the recording so far at every pause. If the speaker goes on, that text is only a guess the next run
checks. If the stop key comes next, it is the answer: a recording always ends a fixed silence after its last sound, so
the run made at that pause read exactly the audio that is kept.
"""

import bisect
import ctypes
import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from skryb.recording.audio_segment import AudioSegment

if TYPE_CHECKING:
    import numpy as np

    from skryb.transcription.result import TranscriptionResult

_logger = logging.getLogger(__name__)

_SAMPLE_RATE = 16000
# A block is silent below twice the room noise (the level a tenth of the blocks so far stay under), but never above
# 15% or below 3% of the talking level (four fifths stay under it). Over 491 dictations that cut soft sound that stands
# out from the noise in 1, against 8 at 3 times the noise, 36 at 15% of the talking level alone and 81 at 10% of the
# loudest moment (one knock on the microphone moves it). With a fan or hiss added 25 to 30 dB below the voice, 3 times
# the noise lost a last word in 7 of 1,832 recordings, twice the noise in 2.
_ROOM_SHARE, _TALKING_SHARE = 0.1, 0.8
_ABOVE_ROOM, _LEAST, _MOST = 2.0, 0.03, 0.15
_SPARE = 60 * _SAMPLE_RATE  # room for another minute whenever a recording outgrows its array
_BLOCKS_AT_ONCE = 1000  # about a minute, so an hour is not copied three times over when a louder moment comes


class TextSoFar:
    """What an engine keeps of one recording between its runs.

    It belongs to the recording and goes only to that recording's runs, so dropping one of them can never cut short
    a meeting's or a retry's run on the same engine.
    """

    def __init__(self) -> None:
        self.drop = ctypes.c_int(0)  # 1: the run under way ends at its next step, and its text is only a guess
        self.guesses: dict[int, list[int]] = {}  # per piece of a long recording, the tokens it last came out as
        self.finished: dict[object, Any] = {}  # what a piece read to the end came out as, by what it holds
        self.cache_hits = 0
        self.cache_misses = 0


def audio_part_key(at: int, part: "np.ndarray") -> tuple[int, int, int, int]:
    """Scale-invariant fingerprint of one audio slice, so a boost gain shift doesn't invalidate cached parts.

    Log-mel features normalize each band by mean and standard deviation, so scaling an audible slice uniformly
    produces the same transcript; only a shift into or out of digital silence changes the log floor.
    """
    import numpy as np

    sampled = part[::100]
    if not sampled.size:
        return at, 0, 0, 0
    audible = 1 if float(np.abs(sampled).max()) >= 1e-4 else 0
    signs = hash(np.packbits(sampled > 0).tobytes())
    slopes = hash(np.packbits(sampled[1:] > sampled[:-1]).tobytes()) if sampled.size > 1 else 0
    return at, part.size, audible, signs ^ slopes


def _as_recorded(audio: AudioSegment) -> AudioSegment:
    return audio


class _Heard:
    """The recording so far as the engine hears it, in one array that grows.

    *prepare* makes a whole recording louder by one factor, which its loudest moment decides. So a new part prepared
    beside the loudest block comes out as it would with everything else around it, until a louder block comes.
    """

    def __init__(self, prepare: Callable[[AudioSegment], AudioSegment]) -> None:
        self._prepare = prepare
        self._loudest: np.ndarray | None = None
        self._samples: np.ndarray | None = None
        self._blocks = self._size = 0  # how much of the recording is in there
        self.peak_resets = 0

    def until(self, end: int, blocks: "list[np.ndarray]", loudest: "np.ndarray") -> AudioSegment:
        if loudest is not self._loudest:
            if self._loudest is not None:
                self.peak_resets += 1
            self._loudest, self._blocks, self._size = loudest, 0, 0
        self._make_room_for(sum(block.size for block in blocks[self._blocks:]))
        while new := blocks[self._blocks:self._blocks + _BLOCKS_AT_ONCE]:
            self._append(new)
        return AudioSegment(self._samples[:end], _SAMPLE_RATE)

    def _make_room_for(self, more: int) -> None:
        import numpy as np

        if self._samples is None or self._size + more > self._samples.size:
            grown = np.empty(self._size + more + _SPARE, np.float32)
            if self._size:
                grown[:self._size] = self._samples[:self._size]
            self._samples = grown

    def _append(self, new: "list[np.ndarray]") -> None:
        import numpy as np

        beside = np.concatenate([self._loudest, *new])
        part = self._prepare(AudioSegment(beside, _SAMPLE_RATE)).data[self._loudest.size:]
        self._samples[self._size:self._size + part.size] = part
        self._size += part.size
        self._blocks += len(new)


class WorkAhead:
    """Reads one recording with *transcribe* whenever the speaker pauses, and at least every *longest* seconds.

    *only_at_pauses* is for an engine that gains nothing from an unfinished text: it reads nothing in between, and stops
    as soon as the speaker goes on. It reads nothing at all until *may_read*, while an older dictation needs the engine.
    """

    def __init__(
        self, transcribe: "Callable[[AudioSegment, TextSoFar], TranscriptionResult]",
        prepare: Callable[[AudioSegment], AudioSegment] = _as_recorded,
        longest: float = 1.5, pause: float = 0.128, tail: float = 0.15, only_at_pauses: bool = False,
        may_read: Callable[[], bool] = lambda: True,
    ) -> None:
        self._transcribe, self._may_read = transcribe, may_read
        self._audio = _Heard(prepare)
        self._longest, self._pause = int(longest * _SAMPLE_RATE), int(pause * _SAMPLE_RATE)
        self._tail, self._only_at_pauses = tail, only_at_pauses
        self._so_far = TextSoFar()
        self._changed = threading.Condition()
        self._blocks: list[np.ndarray] = []
        self._loudest: np.ndarray | None = None
        self._levels: list[float] = []  # of every block, sorted
        self._heard = self._sound = 0  # samples received, and up to the end of the last sound
        self._read, self._result = 0, None  # samples the latest run was given, and its text once it is there
        self._end: int | None = None  # samples to keep, known once the stop key has come
        self._paused = False
        self._runs = 0
        self._dropped_runs = 0
        self._total_run_ms = 0.0
        self._max_run_ms = 0.0
        self._reused_final = False
        self._join_ms = 0.0
        self._final_transcribe_ms = 0.0
        self._thread = threading.Thread(target=self._work, daemon=True, name="work-ahead")

    def start(self) -> None:
        self._thread.start()

    def feed(self, frame: "np.ndarray") -> None:
        """One block from the microphone. Called on its thread, so it only notes the level and wakes the worker."""
        level = float(abs(frame).max())
        with self._changed:
            if self._end is not None:  # not kept, so it must not decide how loud the rest is made
                return
            self._blocks.append(frame)
            if not self._levels or level > self._levels[-1]:
                self._loudest = frame
            self._heard += frame.size
            bisect.insort(self._levels, level)
            room, talking = (self._levels[int(share * (len(self._levels) - 1))] for share in (_ROOM_SHARE, _TALKING_SHARE))
            if level >= min(_MOST * talking, max(_ABOVE_ROOM * room, _LEAST * talking)):
                self._sound = self._heard
                if self._only_at_pauses:
                    self._so_far.drop.value = 1
            self._changed.notify_all()

    def set_paused(self, paused: bool) -> None:
        """No blocks arrive while the recording is paused, so a pause counts as silence straight away."""
        with self._changed:
            self._paused = paused
            self._changed.notify_all()

    def finish(self) -> None:
        """The stop key came: listen until the last word has rung out, for the tail at most, and settle where to end.

        What was said just before the key is still in the block being filled, so that one is always waited for.
        Without it, clearly audible sound was lost at the end of 4 in 458 dictations, and with it in none.
        """
        with self._changed:
            if self._end is not None:
                return
            at_the_key = self._heard
            self._changed.wait_for(
                lambda: self._paused or (self._heard > at_the_key and self._is_quiet()), self._tail,
            )
            self._stop_at(self._quiet_end())

    def cut(self, recording: AudioSegment) -> AudioSegment:
        """The part of *recording* that is read and kept."""
        return AudioSegment(recording.data[:self._end], recording.sample_rate)

    def text(self) -> "TranscriptionResult":
        """The text of what *cut* returns: from the run that read exactly that, else from a run made now."""
        join_started = time.perf_counter()
        self._thread.join()
        self._join_ms = (time.perf_counter() - join_started) * 1000.0
        if self._result is not None and self._read == self._end:
            self._reused_final = True
            self._final_transcribe_ms = 0.0
            return self._result
        self._reused_final = False
        self._so_far.drop.value = 0
        started = time.perf_counter()
        result = self._transcribe(self._audio.until(self._end, self._blocks, self._loudest), self._so_far)
        self._final_transcribe_ms = (time.perf_counter() - started) * 1000.0
        return result

    def profile_stats(self) -> dict[str, object]:
        """Timing and cache summary of this work-ahead run for opt-in profiling."""
        return {
            "runs": self._runs,
            "dropped_runs": self._dropped_runs,
            "total_run_ms": round(self._total_run_ms, 1),
            "max_run_ms": round(self._max_run_ms, 1),
            "peak_resets": self._audio.peak_resets,
            "cache_hits": self._so_far.cache_hits,
            "cache_misses": self._so_far.cache_misses,
            "reused_final": self._reused_final,
            "join_ms": round(self._join_ms, 1),
            "final_transcribe_ms": round(self._final_transcribe_ms, 1),
        }

    def cancel(self, wait: bool = False) -> None:
        """The text is not needed. The run under way ends at its next step; *wait* for that before the engine goes."""
        with self._changed:
            self._stop_at(0)
        if wait:
            self._thread.join()

    def _stop_at(self, end: int) -> None:
        self._end = end
        if self._read != end:
            self._so_far.drop.value = 1
        self._changed.notify_all()

    def _is_quiet(self) -> bool:
        return self._paused or self._heard >= self._sound + self._pause

    def _quiet_end(self) -> int:
        return min(self._heard, self._sound + self._pause)

    def _is_due(self) -> bool:
        if not self._may_read():
            return False
        if self._is_quiet():
            return self._read != self._quiet_end()
        return not self._only_at_pauses and self._heard - self._read >= self._longest

    def _work(self) -> None:
        while (recording := self._next_to_read()) is not None:
            started_at = time.perf_counter()
            self._runs += 1
            try:
                self._result = self._transcribe(self._audio.until(*recording), self._so_far)
            except Exception:  # noqa: BLE001 - the recording is read again after the stop key
                _logger.warning("Working ahead failed; the text is worked out after the stop key.", exc_info=True)
                return
            elapsed = time.perf_counter() - started_at
            elapsed_ms = elapsed * 1000.0
            self._total_run_ms += elapsed_ms
            if elapsed_ms > self._max_run_ms:
                self._max_run_ms = elapsed_ms
            if self._so_far.drop.value:
                self._dropped_runs += 1
            self._rest(elapsed)

    def _rest(self, seconds: float) -> None:
        """As long as the run took, so even a slow card is free half the time. The stop key ends it."""
        with self._changed:
            self._changed.wait_for(lambda: self._end is not None, seconds)

    def _next_to_read(self) -> "tuple[int, list[np.ndarray], np.ndarray] | None":
        """Where to end, every block and the loudest one, as soon as there is a reason to read; None once it is over."""
        with self._changed:
            self._changed.wait_for(lambda: self._end is not None or self._is_due())
            if self._end is not None:
                return None
            self._so_far.drop.value = 0
            self._read, self._result = self._quiet_end(), None
            return self._read, list(self._blocks), self._loudest
