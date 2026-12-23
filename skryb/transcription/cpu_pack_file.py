"""The file a processor engine (``native/cpu``) works from: named tensors behind a 128 KiB header.

Header: magic "PKCPU002" (change it with the layout: every PC then packs again), u32 tensor count, then name (40 bytes),
u64 offset and u64 bytes for each. Tensors start on 4096-byte boundaries. The engine maps the file read-only, so the
weights cost no commit and Windows can drop and re-read them.
"""

import logging
import os
import struct
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

# Beside the download, so deleting the model deletes it too.
PACK_DIRECTORY_NAME = ".native-cpu"
_MAGIC = b"PKCPU002"
_HEADER = 131072
_ENTRY = struct.Struct("<40sQQ")
_ALIGN = 4096
# Startup and a settings change can load the same model at once.
_ONE_PACK_AT_A_TIME = threading.Lock()

_logger = logging.getLogger(__name__)


class PackWriter:
    """Writes tensors one after the other, a piece at a time if they are large. The file gets its name once it is whole."""

    def __init__(self, target: Path) -> None:
        self._target, self._partial = target, target.with_suffix(".partial")
        self._end = _HEADER
        self._entries: list[list] = []

    def __enter__(self) -> "PackWriter":
        self._target.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._partial.open("wb")
        return self

    def __exit__(self, failure: type[BaseException] | None, *_: object) -> None:
        try:
            self._close(whole=failure is None)
        finally:
            self._partial.unlink(missing_ok=True)  # there only if something failed

    def _close(self, whole: bool) -> None:
        with self._file:
            if whole:
                self._write_header()
                self._file.flush()
                os.fsync(self._file.fileno())  # else a power cut can leave the right length with nothing in it
        if whole:
            self._partial.replace(self._target)

    def begin(self, name: str) -> None:
        self._end = -(-self._end // _ALIGN) * _ALIGN
        self._file.seek(self._end)
        self._entries.append([name.encode(), self._end, 0])

    def add(self, piece: np.ndarray) -> None:
        self._file.write(np.ascontiguousarray(piece).data)
        self._end += piece.nbytes
        self._entries[-1][2] += piece.nbytes

    def tensor(self, name: str, array: np.ndarray) -> None:
        self.begin(name)
        self.add(array)

    def _write_header(self) -> None:
        header = bytearray(_HEADER)
        header[:8] = _MAGIC
        struct.pack_into("<I", header, 8, len(self._entries))
        for i, entry in enumerate(self._entries):
            _ENTRY.pack_into(header, 16 + i * _ENTRY.size, *entry)
        self._file.seek(0)
        self._file.write(header)


def int8_scales(rows: np.ndarray) -> np.ndarray:
    """One scale per row of weights. No weight becomes more than 127, nor do two neighbours of one sign add up to more
    than 128: AVX2 adds their products in 16 bits, and 128 times the largest activation, 255, still fits."""
    pairs = np.pad(rows, ((0, 0), (0, rows.shape[1] % 2))).reshape(len(rows), -1, 2)
    largest = np.maximum(pairs.clip(min=0).sum(axis=2), -pairs.clip(max=0).sum(axis=2)).max(axis=1)
    return np.where(largest == 0, 1, largest / 127).astype(np.float32)


def packed_once(target: Path, write: Callable[[PackWriter], None]) -> Path:
    """*target*, made by *write* unless an earlier load already did, and again if this version's engine can't read it."""
    with _ONE_PACK_AT_A_TIME:
        if not _is_readable(target):
            started_at = time.monotonic()
            target.unlink(missing_ok=True)  # first, for its room
            with PackWriter(target) as out:
                write(out)
            _logger.info("Packed %s (once per download) in %.1fs", target, time.monotonic() - started_at)
    return target


def _is_readable(path: Path) -> bool:
    """False when it isn't there, has another version's layout or lost its end."""
    if not path.is_file():
        return False
    with path.open("rb") as file:
        header = file.read(_HEADER)
        length = file.seek(0, os.SEEK_END)
    if length < _HEADER or not header.startswith(_MAGIC):
        return False
    return all(at + size <= length for _, at, size in _entries(header))


def _entries(header: bytes | np.ndarray) -> Iterator[tuple[bytes, int, int]]:
    (count,) = struct.unpack_from("<I", header, 8)
    return (_ENTRY.unpack_from(header, 16 + i * _ENTRY.size) for i in range(count))


def read_pack(path: Path) -> dict[str, np.ndarray]:
    """Every tensor's bytes, still on disk until they are read."""
    raw = np.memmap(path, np.uint8, "r")
    return {name.rstrip(b"\0").decode(): raw[at:at + size] for name, at, size in _entries(raw)}
