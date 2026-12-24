"""Phonon (2 and 2.5 English) on the CPU, through Fermion Research's own CPU engine.

Phonon is parakeet-tdt-0.6b-v3 with its encoder stored at about 2.1 bits
per weight. Fermion's engine (the pinned ``fermion-research`` package) runs
the matrix maths on those packed weights with native AVX2 / AVX-512 / NEON
kernels; expanding them back to full size, as nano-parakeet would, costs
as much as Parakeet v3 itself.

The repo ships the model as one zstd tar, named with the profile Fermion's
engine needs in the repo's ``config.json`` ("artifact"). The engine loads the
unpacked directory, so the archive is unpacked once, inside the snapshot
it came from (``snapshots/<sha>/.phonon2``), the way the CTranslate2 build
is keyed to its snapshot. Fermion's unpacker verifies every member's
SHA-256, stages under a sibling name and renames into place last, so an
interrupted unpack never leaves a directory that looks finished.
"""

import json
import logging
import os
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from skryb.core.exceptions import TranscriptionError
from skryb.downloads.failure import in_words
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.backend_imports import (
    make_engine_dependency_error,
)
from skryb.transcription.cpu_pack_file import small_blocks
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.openvino_graph import widen_bf16
from skryb.transcription.openvino_int8_weights import int8_rows
from skryb.transcription.parakeet_pack import bf16
from skryb.transcription.result import TranscriptionResult


_logger = logging.getLogger(__name__)

# Dot-prefixed so it can never collide with a directory the upstream repo
# ships at the pinned commit.
_UNPACKED_DIRECTORY_NAME = ".phonon2"
_CONTAINER_FILENAME = "model.fermion"
_POINTWISE_CONV = re.compile(r"\.conv\.pointwise_conv[12]\.weight$")
# The five weights that share a byte of a packed matrix: 0 for one below 0, 1 for 0, 2 for one above 0.
_FIVE_SIGNS = (np.arange(256)[:, None] // 3 ** np.arange(5) % 3).astype(np.uint8)
_THREADS_ENV = "FERMION_CPU_THREADS"
_MAX_THREADS = 16
# Fermion reads this many and leaves out the rest.
_MOST_HOTWORDS = 25
_INSTALL_HINT = (
    "Phonon needs Fermion's CPU engine. Install it with: "
    "pip install fermion-research==0.2.15"
)


def unpacked_model_dir(snapshot: Path) -> Path:
    """Where the unpacked Phonon model for *snapshot* lives."""
    return snapshot / _UNPACKED_DIRECTORY_NAME


class Phonon2CpuAdapter(TranscriptionEngine):
    """Phonon on Fermion's CPU engine. It never uses the GPU."""

    encoder_device = "CPU"

    def __init__(self, snapshot: Path) -> None:
        self._snapshot = snapshot
        self._model: object | None = None
        self._hotwords: tuple[str, ...] = ()

    def load_model(self) -> None:
        started_at = time.monotonic()
        engine, fetch = _import_backend()
        artifact = read_artifact(self._snapshot)
        model_dir = _ensure_unpacked(fetch, self._snapshot, artifact["filename"])
        _set_thread_count_without_powershell()
        try:
            self._model = _load_model_from_disk(engine, model_dir, artifact)
        except SystemExit as refusal:
            # Fermion refuses with SystemExit, which would otherwise end the
            # engine-load thread without a word.
            raise TranscriptionError(f"Phonon didn't start. {in_words(refusal)}") from refusal
        _logger.info(
            "[load_model phonon] %s complete in %.2fs on %s threads", artifact["profile"],
            time.monotonic() - started_at, os.environ.get(_THREADS_ENV, "default"),
        )

    def is_model_loaded(self) -> bool:
        return self._model is not None

    def set_hotwords(self, words: Sequence[str]) -> None:
        """Names the decoder favours when the audio is close; rebuilt only when they change."""
        words = words[-_MOST_HOTWORDS:]
        if self._model is None or tuple(words) == self._hotwords:
            return
        self._model.set_hotwords(list(words))
        self._hotwords = tuple(words)

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        if self._model is None:
            raise TranscriptionError("The model isn't loaded. Pick one on the Model page.")
        start = time.monotonic()
        # Fermion cuts audio over 35 s into windows at pauses itself.
        text, _decode_seconds, _audio_seconds = self._model.transcribe_array(audio.data)
        return TranscriptionResult(
            text=str(text).strip(),
            language="en",
            language_probability=0.0,
            transcription_seconds=time.monotonic() - start,
        )

    def dispose(self) -> None:
        self._model = None


def _import_backend() -> tuple[object, object]:
    try:
        return _import_fermion_modules()
    except ImportError as exc:
        raise make_engine_dependency_error(
            package_name="fermion", install_hint=_INSTALL_HINT, underlying=exc,
        ) from exc


def _import_fermion_modules() -> tuple[object, object]:
    from fermion._speech import engine_phonon2_cpu, fetch

    return engine_phonon2_cpu, fetch


def phonon_container(snapshot: Path) -> Path:
    """*snapshot*'s unpacked ``model.fermion``, unpacking the archive first if that hasn't happened yet."""
    _, fetch = _import_backend()
    return _ensure_unpacked(fetch, snapshot, read_artifact(snapshot)["filename"]) / _CONTAINER_FILENAME


class PhononWeights:
    """The tensors of *container* (a Phonon ``model.fermion``) in fp32 under transformers' ``ParakeetForTDT`` names, each
    expanded only when asked for, as Fermion's own reader does it: all of them at once take about 3.6 GB."""

    def __init__(self, container: Path) -> None:
        from fermion._speech import _engine_phonon2

        self._reader = _engine_phonon2.load("fermion_container")
        with open(container, "rb") as file:
            size = int.from_bytes(file.read(8), "little")
            records = json.loads(file.read(size))["index"]
            start = file.tell()
        self._container = container
        # Each tensor's record and where in the file its bytes start, by transformers' name.
        self.header: dict[str, tuple[dict, int]] = {}
        for record in records:
            self.header[record["n"] + (".weight" if record["k"] == "five_value" else "")] = record, start
            start += record["b"]

    def int8_rows(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The same as ``int8_rows(self[name])`` in a third of the time: a packed row holds five values, so two are rounded."""
        record, packed, shape = self._record(name)
        if record["k"] != "five_value":
            return int8_rows(self[name])
        raw = self._reader._five_value_raw(packed, shape)
        low, high = raw["lo"].astype(np.float32), raw["hi"].astype(np.float32)
        scale = np.maximum(low, high) / 127
        scale[scale == 0] = 1
        low, high = (np.round(level / scale).astype(np.int8)[:, None] for level in (low, high))
        rows, scale = raw["sign"] * np.where(raw["is_hi"], high, low), scale[:, None]
        return (rows[:, :, None], scale[:, :, None]) if _POINTWISE_CONV.search(name) else (rows, scale)

    def five_values(self, name: str) -> np.ndarray:
        """A packed matrix a row at a time, without expanding it: each weight's ``code``, which is 0 for 0, 1 for its row's
        ``low`` and 2 for its ``high``, and 8 more below 0. The two in fp32, rounded to bf16. Other tensors as ``self[name]``."""
        record, packed, shape = self._record(name)
        if record["k"] != "five_value":
            return self[name]
        outputs, inputs = shape
        signs, is_high, sizes = np.split(np.frombuffer(packed, np.uint8), [outputs * -(-inputs // 5), -4 * outputs])
        signs, is_high = signs.reshape(outputs, -1), np.unpackbits(is_high, bitorder="little")
        rows = np.empty(outputs, [("code", np.uint8, inputs), ("low", np.float32), ("high", np.float32)])
        low, high = widen_bf16(bf16(sizes.view(np.float16).reshape(2, outputs)))
        read = 0
        for block in small_blocks(rows["code"]):
            sign = np.take(_FIVE_SIGNS, signs[block], axis=0).reshape(-1, 5 * signs.shape[1])[:, :inputs]
            there = np.flatnonzero(sign != 1)
            code = np.zeros(sign.size, np.uint8)
            code[there] = 1 + is_high[read:read + len(there)]  # only the weights that aren't 0 have a bit for their size
            read += len(there)
            rows["code"][block] = code.reshape(sign.shape) | (sign == 0).view(np.uint8) << 3
        assert 0 <= len(is_high) - read < 8, f"{name} is damaged"
        rows["low"], rows["high"] = low, high
        used = np.bitwise_or.reduce(rows["code"], axis=1)
        others = np.flatnonzero(~((0 < low) & (low < high) & (used & 3 == 3)))
        # These few have fewer sizes than two, or the larger one as the low one: there the numbers themselves tell.
        code = rows["code"][others]
        numbers = np.take_along_axis(np.stack([0 * low, low, high], axis=1)[others], code & 7, axis=1) * np.where(code & 8, -1, 1)
        sizes = np.abs(numbers)
        high = sizes.max(axis=1, keepdims=True)
        low = np.where(sizes < high, sizes, 0).max(axis=1, keepdims=True)
        rows["low"][others], rows["high"][others] = low[:, 0], high[:, 0]
        rows["code"][others] = np.where(sizes == high, 2, 1) * (sizes > 0) + 8 * (numbers < 0)
        return rows

    def _record(self, name: str) -> tuple[dict, bytes, tuple[int, ...]]:
        record, start = self.header[name]
        with open(self._container, "rb") as file:  # from a memory map, everything in Skryb would wait for a slow disk
            file.seek(start)
            return record, file.read(record["b"]), tuple(record["shape"])

    def __getitem__(self, name: str) -> np.ndarray:
        record, packed, shape = self._record(name)
        kind = record["k"]
        if kind == "five_value":
            # As the reader's own _five_value, which multiplies in fp16: no processor does that quickly.
            raw = self._reader._five_value_raw(packed, shape)
            low, high = (raw[size].astype(np.float32)[:, None] for size in ("lo", "hi"))
            values = np.where(raw["is_hi"], high, low)
            values *= raw["sign"]
        elif kind == "fp16":
            values = np.frombuffer(packed, np.float16).reshape(shape)
        else:
            values = self._reader._intn(packed, shape, int(kind.removeprefix("int")))
        values = np.ascontiguousarray(values, np.float32)
        return values[:, :, None] if values.ndim == 2 and _POINTWISE_CONV.search(name) else values


def read_artifact(snapshot: Path) -> dict:
    """The archive's file name and Fermion's profile and backend for it, from the repo's config.json."""
    try:
        artifact = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))["artifact"]
        return {key: str(artifact[key]) for key in ("filename", "profile", "backend")}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise TranscriptionError("The model isn't completely downloaded. Download it again on the Model page.") from error


def _ensure_unpacked(fetch: object, snapshot: Path, archive: str) -> Path:
    model_dir = unpacked_model_dir(snapshot)
    if (model_dir / _CONTAINER_FILENAME).is_file():
        return model_dir
    _logger.info("Unpacking %s into %s", archive, model_dir)
    fetch._unpack(snapshot / archive, model_dir)
    return model_dir


def _load_model_from_disk(engine: object, model_dir: Path, artifact: dict) -> object:
    return engine.load(model_dir, profile=artifact["profile"], backend=artifact["backend"], quiet=True)


def _set_thread_count_without_powershell() -> None:
    """Pick Fermion's thread count for it, on Windows.

    Fermion counts physical cores by starting PowerShell, which flashes a
    console window under the windowless launcher on every load. This is
    the same rule it applies to the count: one thread per physical core
    from six cores up, every logical CPU below that, at most sixteen. A
    value already in the environment wins.
    """
    if sys.platform != "win32" or os.environ.get(_THREADS_ENV):
        return
    import psutil

    logical = os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) or logical
    threads = physical if physical >= 6 else logical
    os.environ[_THREADS_ENV] = str(max(1, min(threads, _MAX_THREADS)))
