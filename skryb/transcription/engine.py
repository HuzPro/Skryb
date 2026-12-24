from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.result import TranscriptionResult

if TYPE_CHECKING:
    from skryb.transcription.second_reader import SecondReader

_WARMUP_SAMPLE_RATE = 16000
# 2 s of silence is enough to traverse the full encoder → decoder
# pipeline on every adapter we ship - feature extraction, GPU
# transfer, kernel compilation, and at least one decoder step - while
# staying short enough that the cost is invisible to the user.
_WARMUP_DURATION_SECONDS = 2.0


class TranscriptionEngine(ABC):

    # The model it runs, by its name in the list of models. Empty where there is none.
    model_name: str = ""
    # Why this engine runs and not the one this PC's graphics card should, in a sentence; None when nothing went wrong.
    fell_back: str | None = None
    # Whether PyTorch, which this PC doesn't have, could use that card where Skryb's own engine couldn't.
    pytorch_could_help: bool = False
    # Who reads a recording again that this engine is unsure of.
    second_reader: "SecondReader | None" = None

    @abstractmethod
    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        pass

    @abstractmethod
    def load_model(self) -> None:
        pass

    @abstractmethod
    def is_model_loaded(self) -> bool:
        pass

    @abstractmethod
    def dispose(self) -> None:
        pass

    def rest(self) -> None:
        """Give the memory back until the next ``transcribe``, if having the model again is quick. For most it isn't."""

    def is_resting(self) -> bool:
        """Whether the next ``transcribe`` loads the model again first."""
        return False

    def packed_file(self) -> Path | None:
        """What ``load_model`` reads, where that is one large file."""
        return None

    def recording_begins(self) -> None:
        """Have back what Windows may have dropped from memory, by the time the text's turn comes. Must return at once."""

    def warmup(self) -> None:
        """Run one inference pass to compile kernels and warm allocators.

        Pays the per-engine cold-start cost during app startup so the
        user's first real transcription runs at warm-cache speed.
        Adapters may override with a cheaper warmup or a no-op, but
        the default works for every backend we ship.
        """
        if not self.is_model_loaded():
            return
        self.transcribe(_build_silent_warmup_audio())


def _build_silent_warmup_audio() -> AudioSegment:
    import numpy as np

    samples = int(_WARMUP_SAMPLE_RATE * _WARMUP_DURATION_SECONDS)
    return AudioSegment(
        data=np.zeros(samples, dtype=np.float32),
        sample_rate=_WARMUP_SAMPLE_RATE,
    )
