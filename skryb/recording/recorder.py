from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

from skryb.recording.audio_segment import AudioSegment

if TYPE_CHECKING:
    import numpy as np


class AudioRecorder(ABC):

    @abstractmethod
    def start_recording(
        self, on_frame: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        """Begin capturing. If *on_frame* is given, each live audio frame
        (float32, mono) is forwarded to it as it arrives - for streaming."""

    @abstractmethod
    def stop_recording(self, tail: bool = True) -> AudioSegment | None:
        """End the recording. Without *tail* at once, else after the moment kept for the end of the last word."""

    @abstractmethod
    def is_recording(self) -> bool:
        pass

    @abstractmethod
    def wait_for_sound(self, seconds: float) -> bool:
        """Whether this recording's first block of sound is here, waiting up to *seconds* for it.

        Windows accepts a stream at once; a Bluetooth headset can take seconds to send anything.
        """

    @abstractmethod
    def set_paused(self, paused: bool) -> None:
        """Drop incoming audio while paused, keeping the stream open."""

    @abstractmethod
    def dispose(self) -> None:
        pass
