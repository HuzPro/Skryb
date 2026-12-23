"""Whose turn it is on a speech model that dictation and a meeting share."""

import ctypes
import threading
from collections.abc import Iterator
from contextlib import contextmanager


class EngineTurns:
    """One decode at a time, and a waiting dictation always goes before a waiting meeting clip.

    A dictation therefore waits behind at most the one meeting clip already
    decoding, or one step of it with an engine that can stop in between;
    meeting clips wait while any dictation is queued or decoding.
    """

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._busy = False
        self._closed = False
        self._dictations_waiting = ctypes.c_int(0)  # an engine reads it while it works on a meeting clip

    def close(self) -> bool:
        """Skryb closes, so nobody gets another turn. Whether the last one is over and the model can go."""
        with self._changed:
            self._closed = True
            return not self._busy

    @contextmanager
    def dictation(self) -> Iterator[None]:
        with self._changed:
            self._dictations_waiting.value += 1
            try:
                self._changed.wait_for(lambda: not self._busy and not self._closed)
            finally:
                self._dictations_waiting.value -= 1
            self._busy = True
        try:
            yield
        finally:
            self._release()

    @contextmanager
    def meeting(self) -> Iterator[ctypes.c_int]:
        """A turn for a meeting clip, and how many dictations wait for its end."""
        with self._changed:
            self._changed.wait_for(lambda: not self._busy and not self._closed and not self._dictations_waiting.value)
            self._busy = True
        try:
            yield self._dictations_waiting
        finally:
            self._release()

    def _release(self) -> None:
        with self._changed:
            self._busy = False
            self._changed.notify_all()
