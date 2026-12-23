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

_logger = logging.getLogger(__name__)

# The next pause of the same recording comes sooner, and often the next sentence in the same language does.
_KEPT_SECONDS = 20.0
_A_MOMENT = 0.02

Reading = Callable[[TranscriptionEngine], TranscriptionResult]


class SecondReader:
    """*build* gives the model, or None where there is no room for it now. *is_there* says whether it is installed."""

    def __init__(
        self, build: Callable[[], TranscriptionEngine | None], is_there: Callable[[], bool], patience: float, kept: float = _KEPT_SECONDS,
    ) -> None:
        self._build, self._is_installed, self._patience, self._kept = build, is_there, patience, kept
        self._asked: queue.SimpleQueue[tuple[Future[TranscriptionResult | None], Reading]] = queue.SimpleQueue()
        self._engine: TranscriptionEngine | None = None
        self._changing = threading.Lock()
        self._at_work = False

    def is_there(self) -> bool:
        """A disk that doesn't answer has none."""
        with suppress(OSError):
            return self._is_installed()
        return False

    def read(self, transcribe: Reading, dropped: Callable[[], bool] = lambda: False) -> TranscriptionResult | None:
        """What *transcribe* gets out of it. None once that takes longer than *patience* or is *dropped*, and where it fails."""
        if not self.is_there():
            return None
        reading, until = self._ask(transcribe), time.monotonic() + self._patience
        while not dropped() and time.monotonic() < until:
            with suppress(TimeoutError):
                return reading.result(_A_MOMENT)
        reading.cancel()
        return None

    def _ask(self, transcribe: Reading) -> "Future[TranscriptionResult | None]":
        reading: Future[TranscriptionResult | None] = Future()
        with self._changing:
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
        """Who asks next. None once nobody has for a while, and then the model is gone."""
        with suppress(queue.Empty):
            return self._asked.get(timeout=self._kept)
        with self._changing:
            if self._asked.empty():
                self._let_go()
                self._at_work = False
                return None
        return self._asked.get()

    def _answer(self, reading: "Future[TranscriptionResult | None]", transcribe: Reading) -> None:
        started_at = time.monotonic()
        if self._engine is None:
            self._engine = self._build()
            if self._engine is None:
                return
            self._engine.load_model()
            self._engine.recording_begins()
        if reading.set_running_or_notify_cancel():
            reading.set_result(transcribe(self._engine))
            _logger.info("The model was unsure of a recording, and a second one read it in %.2fs.", time.monotonic() - started_at)

    def _let_go(self) -> None:
        engine, self._engine = self._engine, None
        try:
            if engine is not None:
                engine.dispose()
        except Exception:  # noqa: BLE001 - the next recording gets a new one
            _logger.warning("The second model didn't end well.", exc_info=True)
