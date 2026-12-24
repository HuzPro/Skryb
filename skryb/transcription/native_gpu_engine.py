"""What Skryb's own engines for graphics cards have in common: they load a model so quickly that it needn't stay loaded."""

import logging
import math
from abc import abstractmethod

from skryb.core.exceptions import ModelReloadError
from skryb.downloads.failure import in_words
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.load_mark import loading

_logger = logging.getLogger(__name__)

# From here on somebody who says a sentence would wait for the model, as on a PC that reads it from a hard disk.
_LONG_LOAD_SECONDS = 3.0


class NativeGpuEngine(TranscriptionEngine):
    """An engine that can give the graphics memory back between two dictations.

    A resting engine counts as loaded, because the next ``transcribe`` loads the model again by itself.
    """

    encoder_device = "GPU"
    load_seconds = math.inf  # what the last load took, noted by ``load_model``
    _handle: int | None = None
    _resting = False

    def is_model_loaded(self) -> bool:
        return self._handle is not None or self._resting

    def is_resting(self) -> bool:
        return self._resting

    def rest(self) -> None:
        if self._handle is None or self.load_seconds >= _LONG_LOAD_SECONDS:
            return
        try:
            NativeGpuEngine.dispose(self)  # not the engine's own, which may end what the next recording needs
        finally:
            self._resting = True  # however that went, the next recording loads the model again
        _logger.info("The model rests: its graphics memory is free until the next recording.")

    def _come_back(self) -> None:
        """Load the model again if it rests; every ``transcribe`` begins with this."""
        if not self._resting:
            return
        try:
            self._load_again()
        except Exception as exc:
            raise ModelReloadError(in_words(exc)) from exc
        self._resting = False
        _logger.info("The model is back after a rest, in %.2fs.", self.load_seconds)

    def _load_again(self) -> None:
        with loading():
            self.load_model()

    def dispose(self) -> None:
        self._resting = False
        handle, self._handle = self._handle, None
        if handle is not None:
            self._free(handle)

    @abstractmethod
    def _free(self, handle: int) -> None:
        """Give the memory behind *handle* back to the graphics card."""
