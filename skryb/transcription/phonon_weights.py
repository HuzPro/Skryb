"""The weights in a Phonon download: parakeet-tdt-0.6b-v3, most of it at about 2 bits a weight, as Fermion Research packed it.

The download is one zstd tar, which the repo's ``config.json`` names. The first file in it, ``bps_manifest.json``, says how large the
others are and what their SHA-256 is. ``model.fermion`` has all of the tensors: the length of an index in its first 8 bytes, the
index in JSON, and then every tensor as one of these:

* ``five_value``: rows of 0 and two sizes, each of them above or below 0. First the signs, five to a byte to the base of 3, then a bit
  for every weight that isn't 0, which says whether it has the second size, then the first sizes of all rows and the second ones in fp16.
* ``int6``: four weights in 3 bytes, each of them with 32 added, then the scale of every row in fp16.
* ``fp16``.
"""

import hashlib
import json
import math
import re
from pathlib import Path
from typing import BinaryIO

import numpy as np

from skryb.core.exceptions import TranscriptionError
from skryb.transcription.cpu_pack_file import reading_a_download, small_blocks
from skryb.transcription.openvino_graph import widen_bf16
from skryb.transcription.openvino_int8_weights import int8_rows
from skryb.transcription.parakeet_pack import bf16

_INCOMPLETE = "The model isn't completely downloaded. Download it again on the Model page."
_MANIFEST, _CONTAINER = "bps_manifest.json", "model.fermion"
# The real container is 177 MB large, the two lists take 69 KB, and the largest tensor has 5.2 million weights. Whatever asks for far
# more than that isn't this model, and gets no memory.
_MOST_UNPACKED, _LONGEST_LIST, _MOST_WEIGHTS = 1 << 28, 1 << 20, 1 << 24
_READ_AT_ONCE = 1 << 20
_POINTWISE_CONV = re.compile(r"\.conv\.pointwise_conv[12]\.weight$")
# The five weights that share a byte of a packed matrix: 0 for one below 0, 1 for 0, 2 for one above 0.
_FIVE_SIGNS = (np.arange(256)[:, None] // 3 ** np.arange(5) % 3).astype(np.uint8)


def phonon_archive(snapshot: Path) -> Path:
    """The archive that the ``config.json`` in *snapshot* names, or TranscriptionError if this isn't a Phonon download. It can be gone:
    what an engine once made of it does without."""
    try:
        return snapshot / Path(json.loads((snapshot / "config.json").read_text(encoding="utf-8"))["artifact"]["filename"]).name
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise TranscriptionError(_INCOMPLETE) from error


def phonon_weights(snapshot: Path) -> "PhononWeights":
    """The tensors of the Phonon download in *snapshot*. Its 177 MB are in memory for as long as anybody has them."""
    archive = phonon_archive(snapshot)
    if not archive.is_file():
        raise TranscriptionError(_INCOMPLETE)
    with reading_a_download():
        return PhononWeights(_unpacked(archive))


def _unpacked(archive: Path) -> np.ndarray:
    """The bytes of the container in *archive*, checked against its manifest."""
    import tarfile

    import zstandard

    files = {}
    with zstandard.open(archive) as stream, tarfile.open(fileobj=_NoLargerThanThisModel(stream), mode="r|") as members:
        for member in members:
            if member.name == _MANIFEST and member.size <= _LONGEST_LIST:
                files = {file["path"]: file for file in json.load(members.extractfile(member))["files"]}
            elif member.name == _CONTAINER:
                expected = files[_CONTAINER]
                if not member.size == expected["original_bytes"] <= _MOST_UNPACKED:
                    raise ValueError(f"{_CONTAINER} is {member.size} bytes long")
                container = np.empty(member.size, np.uint8)
                content = members.extractfile(member)
                for at in range(0, member.size, _READ_AT_ONCE):
                    container[at:at + _READ_AT_ONCE] = np.frombuffer(content.read(_READ_AT_ONCE), np.uint8)
                if hashlib.sha256(container).hexdigest() != expected["original_sha256"]:
                    raise ValueError(f"{_CONTAINER} isn't what was packed")
                return container
    raise ValueError(f"no {_CONTAINER} in {archive.name}")


class _NoLargerThanThisModel:
    """What *stream* unpacks to. A tar's own headers can be of any size, and are read before anything in them can be checked."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream, self._left = stream, _MOST_UNPACKED

    def read(self, size: int) -> bytes:
        self._left -= size
        if self._left < 0:
            raise ValueError("it unpacks to more than this model")
        return self._stream.read(size)


class PhononWeights:
    """The tensors of *container*, the bytes of a ``model.fermion``, under transformers' ``ParakeetForTDT`` names, in fp32 and each
    expanded only when asked for: all of them at once take about 3.6 GB."""

    def __init__(self, container: np.ndarray) -> None:
        start = 8 + int.from_bytes(container[:8].tobytes(), "little")
        if start > _LONGEST_LIST:
            raise ValueError(f"a list of tensors {start} bytes long")
        self._container = container
        # Each tensor's record and where its bytes start, by transformers' name.
        self.header: dict[str, tuple[dict, int]] = {}
        for record in json.loads(container[8:start].tobytes())["index"]:
            self.header[record["n"] + (".weight" if record["k"] == "five_value" else "")] = record, start
            start += record["b"]

    def __getitem__(self, name: str) -> np.ndarray:
        kind, packed, shape = self._record(name)
        if kind == "five_value":
            codes = np.empty(shape, np.uint8)
            values = _numbers(codes, *_read_codes(packed, codes))
        elif kind == "int6":
            values = _read_six_bits(packed, shape)
        elif kind == "fp16":
            values = packed.view(np.float16).reshape(shape).astype(np.float32)
        else:
            raise ValueError(f"{name} is stored as {kind}")
        return _as_conv(name, values)

    def int8_rows(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The same as ``int8_rows(self[name])`` in a third of the time: a packed row holds five values, so two are rounded."""
        kind, packed, shape = self._record(name)
        if kind != "five_value":
            return int8_rows(self[name])
        codes = np.empty(shape, np.uint8)
        low, high = _read_codes(packed, codes)
        scale = np.maximum(low, high) / 127
        scale[scale == 0] = 1
        rows = _numbers(codes, *(np.round(size / scale).astype(np.int8) for size in (low, high)))
        return _as_conv(name, rows), _as_conv(name, scale[:, None])

    def five_values(self, name: str) -> np.ndarray:
        """A packed matrix a row at a time, without expanding it: each weight's ``code``, which is 0 for 0, 1 for its row's
        ``low`` and 2 for its ``high``, and 8 more below 0. The two in fp32, rounded to bf16. Other tensors as ``self[name]``."""
        kind, packed, shape = self._record(name)
        if kind != "five_value":
            return self[name]
        outputs, inputs = shape
        rows = np.empty(outputs, [("code", np.uint8, inputs), ("low", np.float32), ("high", np.float32)])
        low, high = (widen_bf16(bf16(size)) for size in _read_codes(packed, rows["code"]))
        rows["low"], rows["high"] = low, high
        used = np.bitwise_or.reduce(rows["code"], axis=1)
        others = np.flatnonzero(~((0 < low) & (low < high) & (used & 3 == 3)))
        # These few have fewer sizes than two, or the larger one as the low one: there the numbers themselves tell.
        numbers = _numbers(rows["code"][others], low[others], high[others])
        sizes = np.abs(numbers)
        high = sizes.max(axis=1, keepdims=True)
        low = np.where(sizes < high, sizes, 0).max(axis=1, keepdims=True)
        rows["low"][others], rows["high"][others] = low[:, 0], high[:, 0]
        rows["code"][others] = np.where(sizes == high, 2, 1) * (sizes > 0) + 8 * (numbers < 0)
        return rows

    def _record(self, name: str) -> tuple[str, np.ndarray, tuple[int, ...]]:
        record, start = self.header[name]
        shape = tuple(record["shape"])
        if math.prod(shape) > _MOST_WEIGHTS:
            raise ValueError(f"{name} is {shape}")
        return record["k"], self._container[start:start + record["b"]], shape


def _as_conv(name: str, values: np.ndarray) -> np.ndarray:
    """transformers has these matrices as convolutions over one frame."""
    return values[:, :, None] if _POINTWISE_CONV.search(name) else values


def _read_codes(packed: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill in the *codes* of a packed matrix, as ``five_values`` has them, and return the first and the second size of its rows in fp32."""
    outputs, inputs = codes.shape
    signs, is_second, sizes = np.split(packed, [outputs * -(-inputs // 5), -4 * outputs])
    signs, is_second = signs.reshape(outputs, -1), np.unpackbits(is_second, bitorder="little")
    read = 0
    for block in small_blocks(codes):
        sign = np.take(_FIVE_SIGNS, signs[block], axis=0).reshape(-1, 5 * signs.shape[1])[:, :inputs]
        there = np.flatnonzero(sign != 1)
        code = np.zeros(sign.size, np.uint8)
        code[there] = 1 + is_second[read:read + len(there)]  # only the weights that aren't 0 have a bit for their size
        read += len(there)
        codes[block] = code.reshape(sign.shape) | (sign == 0).view(np.uint8) << 3
    if not 0 <= len(is_second) - read < 8:
        raise ValueError(f"{len(is_second)} bits for {read} weights")
    first, second = both = sizes.view(np.float16).reshape(2, outputs).astype(np.float32)
    if not ((0 <= both) & (both < np.inf)).all():
        raise ValueError("a row's sizes are below 0 or no numbers")
    return first, second


def _numbers(codes: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """What *codes* stand for in rows with these sizes."""
    of_its_row = np.zeros((len(codes), 11), low.dtype)
    of_its_row[:, 1], of_its_row[:, 2], of_its_row[:, 8 + 1], of_its_row[:, 8 + 2] = low, high, -low, -high
    numbers = np.empty(codes.shape, low.dtype)
    for block in small_blocks(codes):
        numbers[block] = np.take_along_axis(of_its_row[block], codes[block].astype(np.intp), axis=1)
    return numbers


def _read_six_bits(packed: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    outputs, size = shape[0], int(np.prod(shape))
    threes, scale = packed[:-2 * outputs].reshape(-1, 3), packed[-2 * outputs:].view(np.float16)
    first, second, third = threes.T
    weights = np.empty((len(threes), 4), np.uint8)
    weights[:, 0], weights[:, 1] = first & 63, first >> 6 | (second & 15) << 2
    weights[:, 2], weights[:, 3] = second >> 4 | (third & 3) << 4, third >> 2
    values = weights.reshape(-1)[:size].reshape(outputs, -1).astype(np.float32) - 32
    values *= scale.astype(np.float32)[:, None]
    return values.reshape(shape)
