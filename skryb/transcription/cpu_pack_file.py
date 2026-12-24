"""The file a processor engine (``native/cpu``) works from, and Cohere's on a graphics card too: named tensors behind a 128 KiB header.

Header: magic "PKCPU002" (change it with the layout: every PC then packs again), u32 tensor count, then name (40 bytes),
u64 offset and u64 bytes for each, and in its last 4 bytes the CRC-32 of all before them. Tensors start on 4096-byte
boundaries. The engine maps the file read-only, so the weights cost no commit and Windows can drop and re-read them.
"""

import ctypes
import logging
import os
import struct
import threading
import time
import zlib
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from itertools import islice
from pathlib import Path
from typing import BinaryIO, TypeVar

import numpy as np

from skryb.core.action_dispatcher import ThreadedActionDispatcher
from skryb.core.exceptions import SkrybError, TranscriptionError
from skryb.transcription.whole_file import written_whole

# Beside the download, so deleting the model deletes it too.
PACK_DIRECTORY_NAME = ".native-cpu"
_MAGIC = b"PKCPU002"
_HEADER = 131072
_ENTRY = struct.Struct("<40sQQ")
_MOST_TENSORS = (_HEADER - 20) // _ENTRY.size
_ALIGN = 4096
_MOST_THREADS = 4
_WEIGHTS_AT_ONCE = 250_000  # just under 1 MB in fp32: Windows hands out larger arrays page by page
# A page that is in memory takes a few microseconds, and one from the quickest disks more than this.
_FROM_DISK_SECONDS = 40e-6
# Startup and a settings change can load the same model at once.
_ONE_PACK_AT_A_TIME = threading.Lock()
# A recording with Qwen3-ASR begins with two looks. At the same time, each would take the other for a slow disk.
_ONE_LOOK_AT_A_TIME = threading.Lock()
_THIS_PROCESS = ctypes.c_void_p(-1)
_PAGE_READONLY, _FILE_MAP_READ = 0x02, 0x04
# Windows' number for a damaged file, which an engine raises for one that doesn't hold what it reads.
_FILE_CORRUPT = 1392
# These say something about the PC. What else a load can end with comes from reading damaged bytes.
_NOT_THE_FILE = (OSError, MemoryError, ImportError, RuntimeError, SkrybError)

_Loaded, _Made = TypeVar("_Loaded"), TypeVar("_Made")

_logger = logging.getLogger(__name__)


class PackWriter:
    """Writes tensors one after the other, a piece at a time if they are large, and what they are once all are there."""

    def __init__(self, file: BinaryIO) -> None:
        self._file, self._end = file, _HEADER
        self._entries: list[list] = []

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

    def finish(self) -> None:
        header = bytearray(_HEADER)
        header[:8] = _MAGIC
        struct.pack_into("<I", header, 8, len(self._entries))
        for i, entry in enumerate(self._entries):
            _ENTRY.pack_into(header, 16 + i * _ENTRY.size, *entry)
        struct.pack_into("<I", header, _HEADER - 4, zlib.crc32(header[:-4]))
        self._file.seek(0)
        self._file.write(header)


def in_order(tasks: Iterable[Callable[[], _Made]]) -> Iterator[_Made]:
    """What each of *tasks* makes, one after the other. As many are at work as this processor has threads, but no more than four, and
    what no more than that many made is in memory."""
    at_a_time = min(os.cpu_count() or 1, _MOST_THREADS)
    with ThreadPoolExecutor(at_a_time) as pool:
        started = (pool.submit(task) for task in tasks)
        waiting = deque(islice(started, at_a_time))
        while waiting:
            yield waiting.popleft().result()
            waiting.extend(islice(started, 1))


def small_blocks(weights: np.ndarray) -> Iterator[slice]:
    """Rows of *weights*, so few at a time that what is worked out from them stays in the processor's cache."""
    at_once = max(1, _WEIGHTS_AT_ONCE * len(weights) // max(1, weights.size))
    return (slice(at, at + at_once) for at in range(0, len(weights), at_once))


def rows_in_8_bits(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """*weight* as int8, and one scale per row. It is worked out in the memory of *weight*, which is not to be used after that.

    No weight becomes more than 127, nor do two neighbours of one sign add up to more than 128: AVX2 adds their products in
    16 bits, and 128 times the largest activation, 255, still fits.
    """
    q, scales = np.empty(weight.shape, np.int8), np.empty((len(weight), 1), np.float32)
    for block in small_blocks(weight):
        rows = weight[block]
        pairs = rows[:, :-1:2] + rows[:, 1::2]
        largest = np.maximum.reduce([rows.max(axis=1), -rows.min(axis=1), pairs.max(axis=1, initial=0), -pairs.min(axis=1, initial=0)])
        scales[block, 0] = np.where(largest == 0, 1, largest / 127)
        rows /= scales[block]
        q[block] = np.rint(rows, out=rows)
    return q, scales[:, 0]


@contextmanager
def reading_a_download() -> Iterator[None]:
    """For whatever takes a model out of its download: what goes wrong there comes from damaged bytes, unless it is about the PC."""
    try:
        yield
    except _NOT_THE_FILE:
        raise
    except Exception as exc:
        raise TranscriptionError("The model is damaged. Download it again on the Model page.") from exc


def load_packed(target: Path, write: Callable[[PackWriter], None], load: Callable[[Path], _Loaded]) -> _Loaded:
    """What *load* makes of *target*. A damaged one is made again; when that doesn't help, the download is damaged."""
    is_new = not target.exists()
    try:
        return load(packed_once(target, write))
    except Exception as exc:
        if isinstance(exc, _NOT_THE_FILE) and getattr(exc, "winerror", None) != _FILE_CORRUPT:
            raise
        if is_new:
            raise TranscriptionError("The model is damaged. Download it again on the Model page.") from exc
        # As text: whoever kept the error itself would keep the file mapped, and Windows deletes no mapped file.
        _logger.warning("%s is damaged, so the model is packed again: %s", target, repr(exc))
    target.unlink(missing_ok=True)
    return load_packed(target, write, load)


def packed_once(target: Path, write: Callable[[PackWriter], None]) -> Path:
    """*target*, made by *write* unless an earlier load already did, and again if this version's engine can't read it."""
    with _ONE_PACK_AT_A_TIME:
        if not _is_readable(target):
            started_at = time.monotonic()
            target.unlink(missing_ok=True)  # first, for its room
            with written_whole(target) as staged, staged.open("wb") as file:
                out = PackWriter(file)
                write(out)
                out.finish()
            _logger.info("Packed %s (once per download) in %.1fs", target, time.monotonic() - started_at)
    return target


def fetch(path: Path, since: str | None = None) -> None:
    """Have *path*, or what is in it from tensor *since* on, back in memory where Windows dropped it, on a thread of its own."""
    ThreadedActionDispatcher().dispatch(partial(read_in_one_go, path, since))


def read_in_one_go(path: Path, since: str | None = None) -> bool:
    """A run would read what is missing 32 KB at a time. False if Windows couldn't be asked, which leaves it to the run."""
    skipped = _HEADER if since is None else _place_of(since, path)
    with _mapped(path) as (start, size):
        wanted = (ctypes.c_size_t * 2)(start + skipped, size - skipped)  # a WIN32_MEMORY_RANGE_ENTRY
        if _is_in_memory(*wanted):
            return True
        return bool(ctypes.windll.kernel32.PrefetchVirtualMemory(_THIS_PROCESS, ctypes.c_size_t(1), wanted, 0))


@contextmanager
def _mapped(path: Path) -> Iterator[tuple[int, int]]:
    """Where the bytes of *path* are, and how many. Read them there only with a call that lets go of Python's lock, as
    ctypes.memmove does. NumPy keeps it, in np.memmap too, while Windows waits for the disk, a second on a busy one, and
    nothing in Skryb goes on meanwhile. Windows gives the keyboard hook 0.3 s for each key."""
    import msvcrt

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileMappingW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *[ctypes.c_uint32] * 3, ctypes.c_wchar_p]
    kernel32.CreateFileMappingW.restype = kernel32.MapViewOfFile.restype = ctypes.c_void_p
    kernel32.MapViewOfFile.argtypes = [ctypes.c_void_p, *[ctypes.c_uint32] * 3, ctypes.c_size_t]
    kernel32.UnmapViewOfFile.argtypes = kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    with path.open("rb") as file:
        size = os.fstat(file.fileno()).st_size
        mapping = kernel32.CreateFileMappingW(msvcrt.get_osfhandle(file.fileno()), None, _PAGE_READONLY, 0, 0, None)
    start = kernel32.MapViewOfFile(mapping, _FILE_MAP_READ, 0, 0, 0)
    error = ctypes.get_last_error()
    kernel32.CloseHandle(mapping)
    if start is None:
        raise ctypes.WinError(error)
    try:
        yield start, size
    finally:
        kernel32.UnmapViewOfFile(start)


def _is_in_memory(start: int, size: int) -> bool:
    """Judged by how long one page in every MB takes: Windows tells only administrators where a page is, and asking for all of
    2 GB keeps a core busy for 0.1 s even when all of it is there. A page also takes long while another thread has Python's
    lock, as when a recording begins, so four in an MB have to. That is enough: Windows drops a file in long stretches."""
    end, byte = start + size, ctypes.create_string_buffer(1)

    def takes_long(page: int) -> bool:
        started_at = time.perf_counter()
        ctypes.memmove(byte, page, 1)
        return time.perf_counter() - started_at > _FROM_DISK_SECONDS

    with _ONE_LOOK_AT_A_TIME:
        return not any(all(map(takes_long, range(mb, min(mb + (1 << 20), end), 1 << 18))) for mb in range(start, end, 1 << 20))


def _place_of(tensor: str, path: Path) -> int:
    with path.open("rb") as file:
        header = file.read(_HEADER)
    return next(at for name, at, _ in _entries(header) if name.rstrip(b"\0") == tensor.encode())


def _is_readable(path: Path) -> bool:
    """False when it isn't there, has another version's layout, is damaged or lost its end."""
    if not path.is_file():
        return False
    with path.open("rb") as file:
        header = file.read(_HEADER)
        length = file.seek(0, os.SEEK_END)
    if not header.startswith(_MAGIC) or zlib.crc32(header[:-4]) != int.from_bytes(header[-4:], "little"):
        return False
    return _count(header) <= _MOST_TENSORS and all(at + size <= length for _, at, size in _entries(header))


def _count(header: bytes | np.ndarray) -> int:
    return struct.unpack_from("<I", header, 8)[0]


def _entries(header: bytes | np.ndarray) -> Iterator[tuple[bytes, int, int]]:
    return (_ENTRY.unpack_from(header, 16 + i * _ENTRY.size) for i in range(_count(header)))


def read_pack(path: Path) -> dict[str, np.ndarray]:
    """Every tensor's bytes, still on disk until they are read."""
    raw = np.memmap(path, np.uint8, "r")
    return {name.rstrip(b"\0").decode(): raw[at:at + size] for name, at, size in _entries(raw)}
