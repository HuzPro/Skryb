"""Greedy TDT decoding through ``tdt_cpu`` (``native/tdt``): the walk, the LSTM and the joint in one native call.

The library also makes the log-mel features in front of the encoder: the FFT on eight frames at a time in
AVX2 lanes, the mel filters' nonzero weights only, the frames split among the same threads.

The same int8 weight rows as ``openvino_tdt_decoder``, with each product's input rounded to int8 per vector,
run as int8 dot products (AVX-VNNI-INT8, or AVX2). OpenVINO spent 140-290 us on each of the two small
products per token on a Core 5 320; here the whole clip is one call.
"""

import ctypes
import re
import sys
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np

from skryb.transcription.openvino_int8_weights import int8_rows
from skryb.transcription.parakeet_numpy import _filterbank, _window, log_mel_features

KERNEL_AUTO, KERNEL_SCALAR, KERNEL_SSE41, KERNEL_AVX2, KERNEL_VNNI, KERNEL_VNNI_INT8 = range(6)
KERNEL_NAMES = {
    KERNEL_SCALAR: "C", KERNEL_SSE41: "SSE4.1", KERNEL_AVX2: "AVX2", KERNEL_VNNI: "VNNI", KERNEL_VNNI_INT8: "AVX-VNNI-INT8",
}
_MAX_SYMBOLS_PER_FRAME = 10
_BLANK = 8192
_WORD_MARK = "\u2581"
# What may follow a listed name inside the same word: "Ngozis", "Slacked".
_ENDINGS = frozenset({"s", "es", "ed", "er", "ing"})
_HOP = 160
_MELS = 128
_ARRAY = np.ctypeslib.ndpointer(flags="C_CONTIGUOUS")


class NativeTdtDecoder:
    """``parakeet_numpy.TdtDecoder``'s decoding with int8 products, in one native call per clip."""

    def __init__(
        self, library_path: Path, tensors: dict[str, np.ndarray], kernel: int = KERNEL_AUTO, threads: int = 3,
    ) -> None:
        self.names: tuple[str, ...] = ()
        # How many of them the last clip got that the model alone would have written otherwise.
        self.names_heard = 0
        self._library = _load(library_path)
        self._enc = (
            np.ascontiguousarray(tensors["joint.enc.weight"], np.float32).T.copy(),
            np.asarray(tensors["joint.enc.bias"], np.float32),
        )
        # Kept alive beside the handle: the library copies them, but only once tdt_create returns.
        arrays = [np.ascontiguousarray(tensors["decoder.embed.weight"], np.float32)]
        for layer in (0, 1):
            weight = np.concatenate(
                [tensors[f"decoder.lstm.weight_ih_l{layer}"], tensors[f"decoder.lstm.weight_hh_l{layer}"]], axis=1,
            )
            bias = tensors[f"decoder.lstm.bias_ih_l{layer}"] + tensors[f"decoder.lstm.bias_hh_l{layer}"]
            arrays += _rows(weight, bias)
        arrays += _rows(tensors["joint.pred.weight"], tensors["joint.pred.bias"])
        arrays += _rows(tensors["joint.joint_net.2.weight"], tensors["joint.joint_net.2.bias"])
        self._handle = self._library.tdt_create(kernel, threads, *arrays)
        if not self._handle:
            raise OSError(f"tdt_cpu refused kernel {kernel}: this CPU lacks it, or memory ran out")
        if not self._library.tdt_set_mel(self._handle, _window(), np.ascontiguousarray(_filterbank())):
            raise OSError("tdt_cpu ran out of memory for the mel filters")

    @property
    def kernel(self) -> str:
        """Which dot product runs: "AVX-VNNI-INT8", "AVX2" or "C"."""
        return KERNEL_NAMES[self._library.tdt_kernel(self._handle)]

    def log_mel(self, samples: np.ndarray) -> np.ndarray:
        """``parakeet_numpy.log_mel_features``, natively: ``[1, 128, frames]``."""
        samples = np.ascontiguousarray(samples, np.float32)
        frames = 1 + len(samples) // _HOP
        features = np.empty((1, _MELS, frames), np.float32)
        if self._library.tdt_log_mel(self._handle, samples, len(samples), features) != frames:
            return log_mel_features(samples)
        return features

    def set_names(self, names: Sequence[str], pieces: Sequence[str]) -> None:
        """Names the next clips may hold (none for an empty list), spelled with the vocabulary's *pieces*.

        Where one could start, the decoder tries spelling it and keeps it when the model barely objects.
        """
        tables = name_tables(names, pieces)
        if not self._library.tdt_set_names(self._handle, len(tables[0]) - 1, *tables):
            raise MemoryError("tdt_cpu ran out of memory for the names")
        self.names = tuple(names)

    def decode(self, encoded: np.ndarray) -> list[int]:
        """Token ids for ``[frames, 1024]`` encoder output."""
        return self.decode_projected(encoded.astype(np.float32) @ self._enc[0] + self._enc[1])

    def decode_projected(self, projected: np.ndarray) -> list[int]:
        """Token ids for ``[frames, 640]`` encoder output the joint has projected already."""
        enc = np.ascontiguousarray(projected, np.float32)
        tokens = np.empty(max(1, 3 * len(enc) * _MAX_SYMBOLS_PER_FRAME), np.int32)  # see tdt_decode
        count = self._library.tdt_decode(self._handle, enc, len(enc), tokens, len(tokens))
        self.names_heard = self._library.tdt_names_heard(self._handle)
        if count < 0:
            raise RuntimeError("tdt_cpu ran out of room for tokens")
        return tokens[:count].tolist()

    def __del__(self) -> None:
        handle, self._handle = getattr(self, "_handle", None), None
        if handle:
            self._library.tdt_destroy(handle)


def name_tables(names: Sequence[str], pieces: Sequence[str]) -> list[np.ndarray]:
    """*names* as tdt_set_names takes them: at each letter, the piece that goes on from there, if one of the name's starts there.

    Only the pieces the tokenizer cuts a name into: the model learned to write no others. Given the choice at each letter it
    likes "action" in "transactions", and then the "s" behind it costs more than the name may. A name the vocabulary can't
    spell is left out.
    """
    ids = {piece: token for token, piece in enumerate(pieces[:_BLANK]) if piece}
    first, at, token, length = [0], [0], [], []
    for name in names:
        cut = _as_the_tokenizer_cuts("".join(_WORD_MARK + word for word in name.split()).replace("ς", "<unk>"), ids)  # see in_known_letters
        if not cut or any(piece not in ids for piece in cut):
            continue
        for piece in cut:
            token.append(ids[piece])
            length.append(len(piece))
            at += [len(token)] * len(piece)
        first.append(len(at) - 1)
    flags = [np.zeros(_BLANK + 1, np.uint8) for _ in range(2)]
    for piece, index in ids.items():
        flags[0][index] = piece.startswith(_WORD_MARK)
        flags[1][index] = piece[0].isalpha() and piece not in _ENDINGS
    return [np.array(values, np.int32) for values in (first, at, token, length)] + flags


def _as_the_tokenizer_cuts(text: str, ids: dict[str, int]) -> list[str]:
    """Letter by letter at first, then the two neighbours joined that make the piece with the lowest number, again and again."""
    cut = re.findall("<unk>|.", text)
    while joined := [(ids[one + other], at) for at, (one, other) in enumerate(pairwise(cut)) if one + other in ids]:
        at = min(joined)[1]
        cut[at:at + 2] = [cut[at] + cut[at + 1]]
    return cut


def library_name() -> str:
    return "tdt_cpu.dll" if sys.platform == "win32" else "libtdt_cpu.so"


def _rows(weight: np.ndarray, bias: np.ndarray) -> list[np.ndarray]:
    """*weight* as int8 rows with one scale each, and the bias, laid out for tdt_create."""
    q, scale = int8_rows(np.asarray(weight, np.float32))
    return [np.ascontiguousarray(q), np.ascontiguousarray(scale.reshape(-1)), np.ascontiguousarray(bias, np.float32)]


def _load(path: Path) -> ctypes.CDLL:
    library = ctypes.CDLL(str(path))
    library.tdt_create.restype = ctypes.c_void_p
    library.tdt_create.argtypes = [ctypes.c_int, ctypes.c_int] + [_ARRAY] * 13
    library.tdt_kernel.restype = ctypes.c_int
    library.tdt_kernel.argtypes = [ctypes.c_void_p]
    library.tdt_decode.restype = ctypes.c_int
    library.tdt_decode.argtypes = [ctypes.c_void_p, _ARRAY, ctypes.c_int, _ARRAY, ctypes.c_int]
    library.tdt_set_mel.restype = ctypes.c_int
    library.tdt_set_mel.argtypes = [ctypes.c_void_p, _ARRAY, _ARRAY]
    library.tdt_log_mel.restype = ctypes.c_int
    library.tdt_log_mel.argtypes = [ctypes.c_void_p, _ARRAY, ctypes.c_int, _ARRAY]
    library.tdt_set_names.restype = ctypes.c_int
    library.tdt_set_names.argtypes = [ctypes.c_void_p, ctypes.c_int] + [_ARRAY] * 6
    library.tdt_names_heard.restype = ctypes.c_int
    library.tdt_names_heard.argtypes = [ctypes.c_void_p]
    library.tdt_destroy.restype = None
    library.tdt_destroy.argtypes = [ctypes.c_void_p]
    return library
