"""Another model that reads what the one in use is unsure of, such as a sentence in a language it doesn't know.

It is loaded only for that, and soon after its memory is free again. Nobody waits long for it, and whatever goes wrong with it, the
first model's text stays.
"""

import logging
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, InvalidStateError
from contextlib import suppress

from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.slow_disk import read_from_a_slow_disk

_logger = logging.getLogger(__name__)

# The next pause of the same recording comes sooner, and often the next sentence in the same language does.
_KEPT_SECONDS = 20.0
_A_MOMENT = 0.02
# Whoever waits for its end holds something up: dictation, while a model is put away, and Skryb has 3 s to close.
_LAST_READING_SECONDS = 1.0

Reading = Callable[[TranscriptionEngine], TranscriptionResult]


class SecondReader:
    """*build* gives the model, or None where there is no room for it now. *is_there* says whether it is installed."""

    def __init__(
        self, build: Callable[[], TranscriptionEngine | None], is_there: Callable[[], bool], patience: float, kept: float = _KEPT_SECONDS,
    ) -> None:
        self._build, self._is_installed, self._patience, self._kept = build, is_there, patience, kept
        # Who wants something read, or wants the model gone and waits for that.
        self._asked: queue.SimpleQueue[tuple[Future[TranscriptionResult | None], Reading] | threading.Event] = queue.SimpleQueue()
        self.dictations = 0  # that have asked for it so far, so that whoever has more patience can give way to the next
        self._engine: TranscriptionEngine | None = None
        self._changing = threading.Lock()
        self._at_work = self._has_to_go = self._is_over = False
        # When a model that comes from a slow disk will be in memory.
        self._near_at = 0.0

    def is_there(self) -> bool:
        """A disk that doesn't answer has none."""
        with suppress(OSError):
            return self._is_installed()
        return False

    def read(
        self, transcribe: Reading, dropped: Callable[[], bool] = lambda: False, patience: float | None = None,
    ) -> TranscriptionResult | None:
        """What *transcribe* gets out of it. None once that takes longer than *patience*, a dictation's if not given, or is
        *dropped*, where it fails, and at once while the model comes from a disk that is too slow for that."""
        if not self.is_there():
            return None
        reading, until = self._ask(transcribe), time.monotonic() + (self._patience if patience is None else patience)
        if patience is None:
            self.dictations += 1
        while not dropped() and max(time.monotonic(), self._near_at) < until:
            with suppress(TimeoutError):
                return reading.result(_A_MOMENT)
        reading.cancel()
        return None

    def rest(self) -> None:
        """Give its memory back until the next recording it is asked for. What it is reading is read to the end first, also if
        that takes longer than anybody waits here. What it hasn't begun yet isn't read any more."""
        gone = threading.Event()
        with self._changing:
            if not self._at_work:
                return
            self._has_to_go = True
            self._asked.put(gone)
        gone.wait(_LAST_READING_SECONDS)

    def dispose(self) -> None:
        """The same for good."""
        with self._changing:
            self._is_over = True
        self.rest()

    def _ask(self, transcribe: Reading) -> "Future[TranscriptionResult | None]":
        reading: Future[TranscriptionResult | None] = Future()
        with self._changing:
            if self._is_over:
                reading.set_result(None)
                return reading
            if not self._at_work:
                threading.Thread(target=self._work, daemon=True, name="second-reader").start()
                self._at_work = True
            self._asked.put((reading, transcribe))
        return reading

    def _work(self) -> None:
        while (asked := self._next()) is not None:
            reading, transcribe = asked
            try:
                self._answer(reading, transcribe)
            except Exception:  # noqa: BLE001 - the first model's text stays
                _logger.warning("The second model couldn't read a recording.", exc_info=True)
                self._let_go()
            with suppress(InvalidStateError):  # it has its answer, or nobody waits for one any more
                reading.set_result(None)

    def _next(self) -> "tuple[Future[TranscriptionResult | None], Reading] | None":
        """Who asks next. None once nobody has for a while or the model has to go, and then it is gone."""
        while True:
            with suppress(queue.Empty):
                asked = self._asked.get(timeout=self._kept)
                if isinstance(asked, tuple):
                    return asked
                self._let_go()
                self._has_to_go = False
                asked.set()
            with self._changing:
                if self._asked.empty():
                    self._let_go()
                    self._at_work = False
                    return None

    def _answer(self, reading: "Future[TranscriptionResult | None]", transcribe: Reading) -> None:
        started_at = time.monotonic()
        if self._engine is None and not self._has_to_go:
            engine = self._build()
            if engine is None or not self._comes_near(engine):
                return
            self._engine = engine
            self._engine.load_model()
            self._engine.recording_begins()
        if not self._has_to_go and reading.set_running_or_notify_cancel():
            reading.set_result(transcribe(self._engine))
            _logger.info("The model was unsure of a recording, and a second one read it in %.2fs.", time.monotonic() - started_at)

    def _comes_near(self, engine: TranscriptionEngine) -> bool:
        """Have its file in memory, if the disk is slow. False if it has to go before that."""
        file = engine.packed_file()
        with suppress(OSError):  # the load says what is wrong with the file
            for seconds in read_from_a_slow_disk(file, 2 * self._patience) if file else ():
                if self._has_to_go:
                    break
                self._near_at = time.monotonic() + seconds
        self._near_at = 0.0
        return not self._has_to_go

    def _let_go(self) -> None:
        engine, self._engine = self._engine, None
        try:
            if engine is not None:
                engine.dispose()
        except Exception:  # noqa: BLE001 - the next recording gets a new one
            _logger.warning("The second model didn't end well.", exc_info=True)
