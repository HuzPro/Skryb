"""A model on a hard disk, which takes 10 to 20 s to read.

Where the engine's four readers want 16 MB each, or Windows is told to fetch all of it, whoever else wants something of that disk waits:
4 s to save a dictation, 8 s to read another file. Beside a single reader a save takes 0.2 s, and the model is there a quarter later.
"""

import logging
import time
from collections.abc import Iterator
from io import FileIO
from pathlib import Path

_logger = logging.getLogger(__name__)

_AT_ONCE = 4 << 20
_TRIED = 5


def read_from_a_slow_disk(file: Path, slow: float) -> Iterator[float]:
    """Read *file*, so that Windows has it in memory, and say before each piece how many seconds that still takes. Nothing where all of
    it would take less than *slow* seconds: then it is in memory already or on a fast disk, and the engine reads it sooner by itself."""
    size, room = file.stat().st_size, bytearray(_AT_ONCE)
    with file.open("rb", buffering=0) as raw:
        tried = sorted(_seconds_to_read(raw, size * number // _TRIED, room) for number in range(_TRIED))
        seconds = tried[_TRIED // 2] * size / _AT_ONCE
        if seconds < slow:
            return
        _logger.info("%s is on a slow disk and not in memory. Reading it takes about %.0f s.", file.name, seconds)
        for place in range(0, size, _AT_ONCE):
            yield seconds * (size - place) / size
            _seconds_to_read(raw, place, room)


def _seconds_to_read(raw: FileIO, place: int, room: bytearray) -> float:
    began = time.perf_counter()
    raw.seek(place)
    raw.readinto(room)
    return time.perf_counter() - began
