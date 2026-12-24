"""The native CPU decoder (native/tdt) against NumPy doing the same int8 arithmetic.

Needs the library built (``python native/tdt/build.py``; CI builds it) and is skipped where it isn't.
Small random weights, as the other decoder tests use. The integer products are exact and the float steps
are done in the same order, so the tokens must match one for one; NumPy's walk over the frames is the
reference for the native one.
"""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE

from skryb.transcription.native_engine_dll import DEV_BUILD_TDT_DLL
from skryb.transcription.openvino_int8_weights import int8_rows
from skryb.transcription.parakeet_numpy import greedy_tdt_walk
from tests.transcription.test_parakeet_numpy import _random_decoding_parts

pytestmark = pytest.mark.skipif(not DEV_BUILD_TDT_DLL.is_file(), reason="native/tdt is not built")

from skryb.transcription.native_tdt_decoder import (  # noqa: E402
    KERNEL_AVX2,
    KERNEL_SCALAR,
    KERNEL_SSE41,
    KERNEL_VNNI,
    KERNEL_VNNI_INT8,
    NativeTdtDecoder,
    name_tables,
)

_F = np.float32
_HIDDEN = 640
_TOKENS = 8193
_BLANK = 8192
_WORD_MARK = "\u2581"


def _quantize(x: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """As tdt_cpu rounds a product's input: one scale per vector, half to even."""
    largest = _F(np.abs(x).max())
    if largest == 0:
        return np.zeros(x.shape, np.int32), _F(0)
    return np.rint(x * (_F(127) / largest)).astype(np.int32), largest / _F(127)


class _Int8Reference:
    """tdt_cpu's arithmetic in NumPy: int8 weight rows, int8 inputs, int32 sums, float32 for the rest."""

    def __init__(self, tensors: dict[str, np.ndarray]) -> None:
        self._embed = tensors["decoder.embed.weight"].astype(_F)
        self._lstm = []
        for layer in (0, 1):
            weight = np.concatenate(
                [tensors[f"decoder.lstm.weight_ih_l{layer}"], tensors[f"decoder.lstm.weight_hh_l{layer}"]], axis=1,
            )
            q, scale = int8_rows(weight.astype(_F))
            bias = (tensors[f"decoder.lstm.bias_ih_l{layer}"] + tensors[f"decoder.lstm.bias_hh_l{layer}"]).astype(_F)
            self._lstm.append((q.astype(np.int32), scale.reshape(-1), bias))
        self._pred = self._rows(tensors, "joint.pred")
        self._out = self._rows(tensors, "joint.joint_net.2")
        self._enc = (tensors["joint.enc.weight"].astype(_F).T, tensors["joint.enc.bias"].astype(_F))

    @staticmethod
    def _rows(tensors: dict[str, np.ndarray], name: str) -> tuple:
        q, scale = int8_rows(tensors[f"{name}.weight"].astype(_F))
        return q.astype(np.int32), scale.reshape(-1), tensors[f"{name}.bias"].astype(_F)

    def decode(self, encoded: np.ndarray) -> list[int]:
        enc = encoded.astype(_F) @ self._enc[0] + self._enc[1]
        zeros = np.zeros(_HIDDEN, _F)
        return greedy_tdt_walk(enc, self._step, self._score, [zeros] * 4)

    def _step(self, label: int, state: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
        x, new_state = self._embed[label], []
        for layer, (q, scale, bias) in enumerate(self._lstm):
            h, c = state[2 * layer], state[2 * layer + 1]
            xq, sx = _quantize(x)
            hq, sh = _quantize(h)
            gates = (q[:, :_HIDDEN] @ xq).astype(_F) * (sx * scale) + (q[:, _HIDDEN:] @ hq).astype(_F) * (sh * scale) + bias
            i, f, g, o = gates.reshape(4, _HIDDEN)
            c = _sigmoid(f) * c + _sigmoid(i) * _tanh(g)
            h = _sigmoid(o) * _tanh(c)
            new_state += [h, c]
            x = h
        q, scale, bias = self._pred
        hq, s = _quantize(x)
        return (q @ hq).astype(_F) * (s * scale) + bias, new_state

    def _score(self, enc: np.ndarray, pred: np.ndarray) -> list[tuple[int, int]]:
        rows = [self._logits(frame, pred) for frame in enc]
        return [(int(row[:_TOKENS].argmax()), int(row[_TOKENS:].argmax())) for row in rows]

    def _logits(self, frame: np.ndarray, pred: np.ndarray) -> np.ndarray:
        q, scale, bias = self._out
        joined, s = _quantize(np.maximum(frame + pred, _F(0)))
        return (q @ joined).astype(_F) * (s * scale) + bias

    def decode_with_names(self, encoded: np.ndarray, names: list[str], pieces: list[str]) -> list[int]:
        """The walk that tries each name wherever a word starts, one frame and one name at a time."""
        enc, zeros = encoded.astype(_F) @ self._enc[0] + self._enc[1], np.zeros(_HIDDEN, _F)
        spellings = [_cut(_WORD_MARK + name, pieces) for name in names]
        pred, state = self._step(_BLANK, [zeros] * 4)
        tokens: list[int] = []
        self.names_within_a_frame = 0
        t = 0
        while t < len(enc):
            frame_start, symbols, need_loop = t, 0, True
            while need_loop and symbols < 10 and t < len(enc):
                row = self._logits(enc[t], pred)
                token, skip = int(row[:_TOKENS].argmax()), int(row[_TOKENS:].argmax())
                if token != _BLANK and (not tokens or pieces[token].startswith(_WORD_MARK)):
                    named = self._best_name(enc, t, pred, state, spellings, pieces, row, float(row[token]))
                    if named is not None:
                        spelled, t, pred, state = named
                        tokens += spelled
                        if t > frame_start:
                            break
                        self.names_within_a_frame += 1
                        symbols += len(spelled)
                        continue
                if token == _BLANK:
                    need_loop = False
                else:
                    tokens.append(token)
                    pred, state = self._step(token, state)
                symbols, t = symbols + 1, t + skip
                need_loop = need_loop and skip == 0
            t = max(t, frame_start + 1) if t <= frame_start else t
        return tokens

    def _best_name(self, enc, t, pred, state, spellings, pieces, row, top) -> tuple | None:
        best, cost = None, np.inf
        for cut in spellings:
            if row[cut[0]] < top - 5:
                continue
            letters = sum(len(pieces[token]) for token in cut)
            tried = self._spell(enc, t, pred, state, cut, pieces, min(cost, max(letters, 8), 20))
            if tried is not None:
                best, cost = tried[1:], tried[0]
        return best if best is not None and cost > 0 else None

    def _spell(self, enc, start, pred, state, cut, pieces, limit) -> tuple | None:
        t, at, cost, waited, symbols = start, 0, _F(0), 0, 0
        while t < len(enc):
            row = self._logits(enc[t], pred)
            token, skip = int(row[:_TOKENS].argmax()), int(row[_TOKENS:].argmax())
            loss = row[token] - row[cut[at]]
            if token == _BLANK and loss > 2.5:
                t, waited, symbols = t + max(skip, 1), waited + max(skip, 1), 0
                if waited > 10:
                    return None
                continue
            cost += loss
            if cost >= limit:
                return None
            pred, state = self._step(cut[at], state)
            at += 1
            waited, symbols = 0, symbols + 1
            if skip or symbols >= 10:
                t, symbols = t + max(skip, 1), 0
            if at == len(cut):
                if t < len(enc):
                    following = int(self._logits(enc[t], pred)[:_TOKENS].argmax())
                    if following != _BLANK and pieces[following][:1].isalpha() and pieces[following] not in ("s", "es", "ed", "er", "ing"):
                        return None
                return float(cost), cut, t, pred, state
        return None


def _exp(x: np.ndarray) -> np.ndarray:
    """tdt_cpu's, step by step. NumPy's own differs in the last bit from one processor to another, enough to tip a tie."""
    x = np.clip(x, _F(-87), _F(87))
    n = np.rint(x * _F(1.44269504))
    x = x - n * _F(0.693359375)
    x = x + n * _F(2.12194440e-4)
    y = _F(1.9875691500e-4)
    for c in (1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1):
        y = y * x + _F(c)
    return np.ldexp(y * x * x + x + _F(1), n.astype(np.int32))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return _F(1) / (_F(1) + _exp(-x))


def _tanh(x: np.ndarray) -> np.ndarray:
    return _F(1) - _F(2) / (_F(1) + _exp(x + x))


def _parts(seed: int, frames: int = 150) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    encoded = torch.randn(frames, 1024, generator=torch.Generator().manual_seed(seed))
    _, _, tensors = _random_decoding_parts(seed, encoded)
    return encoded.numpy(), tensors


def _kernels_this_cpu_has(tensors: dict[str, np.ndarray]) -> list[int]:
    kernels = []
    for kernel in (KERNEL_SCALAR, KERNEL_SSE41, KERNEL_AVX2, KERNEL_VNNI, KERNEL_VNNI_INT8):
        try:
            NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors, kernel=kernel, threads=1)
        except OSError:
            continue
        kernels.append(kernel)
    return kernels


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_native_decoder_gives_numpys_int8_tokens_one_for_one(seed: int) -> None:
    encoded, tensors = _parts(seed)

    expected = _Int8Reference(tensors).decode(encoded)
    tokens = NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors).decode(encoded)

    assert len(expected) > 20
    assert tokens == expected


def test_every_kernel_this_cpu_has_gives_the_same_tokens() -> None:
    encoded, tensors = _parts(4)

    results = {kernel: NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors, kernel=kernel).decode(encoded)
               for kernel in _kernels_this_cpu_has(tensors)}

    assert KERNEL_SCALAR in results
    assert len({tuple(tokens) for tokens in results.values()}) == 1


@pytest.mark.parametrize("threads", [1, 2, 3, 7, 16])
def test_sharing_the_work_among_threads_changes_no_token(threads: int) -> None:
    encoded, tensors = _parts(5)

    alone = NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors, threads=1).decode(encoded)
    shared = NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors, threads=threads).decode(encoded)

    assert shared == alone


def test_one_decoder_gives_the_same_tokens_every_time_over_a_hundred_clips() -> None:
    encoded, tensors = _parts(6, frames=60)
    decoder = NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors)

    first = decoder.decode(encoded)

    assert all(decoder.decode(encoded) == first for _ in range(100))


def test_ten_minutes_of_frames_decode_without_running_out_of_room() -> None:
    encoded, tensors = _parts(7, frames=7500)

    tokens = NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors).decode(encoded)

    assert len(tokens) > 100
    assert all(0 <= token < _TOKENS - 1 for token in tokens)


def test_an_empty_encoding_and_a_single_frame_decode_cleanly() -> None:
    encoded, tensors = _parts(8, frames=1)
    decoder = NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors)

    assert decoder.decode(np.zeros((0, 1024), np.float32)) == []
    assert decoder.decode(encoded) == _Int8Reference(tensors).decode(encoded)


def _vocabulary() -> list[str]:
    """8,192 pieces: every letter and pair of letters, bare and at a word's start, the word mark, then fillers."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    pieces = [start + piece for start in ("", _WORD_MARK) for piece in (*letters, *(a + b for a in letters for b in letters))]
    return pieces + [_WORD_MARK] + [f"{_WORD_MARK}filler{index}" for index in range(8191 - len(pieces))]


def _cut(text: str, pieces: list[str]) -> list[int]:
    """By the tokenizers library: neighbours joined in the order of the pieces they make."""
    vocabulary = {piece: index for index, piece in enumerate(pieces) if piece}
    joins = [(piece[:at], piece[at:]) for piece in vocabulary for at in range(1, len(piece))]
    return Tokenizer(BPE(vocabulary, [pair for pair in joins if vocabulary.keys() >= set(pair)])).encode(text).ids


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_names_are_tried_and_kept_exactly_as_the_numpy_walk_does(seed: int) -> None:
    encoded, tensors = _parts(seed, frames=60)
    # The same tokens as the greedy tests get, with closer scores, so that some names pass and some don't.
    for part in ("weight", "bias"):
        tensors[f"joint.joint_net.2.{part}"] = tensors[f"joint.joint_net.2.{part}"] * _F(0.3)
    names, pieces = ["ngozi", "qwerty", "ab", "zoe", "ngozi okonjo", "transactions"], _vocabulary()

    expected = _Int8Reference(tensors).decode_with_names(encoded, names, pieces)
    decoder = NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors)
    plain = decoder.decode(encoded)
    assert decoder.names_heard == 0
    decoder.set_names(names, pieces)

    assert decoder.decode(encoded) == expected
    assert expected != plain and decoder.names_heard > 0
    assert any(name in "".join(pieces[token] for token in expected) for name in names)


@pytest.mark.parametrize(("name", "limit"), [
    ("ngozi", 8), ("ngoziok", 8), ("ngoziokonjo", 12), ("ngozi okonjo iweala", 20), ("ngozi okonjo iweala adaeze", 20),
])
def test_a_name_may_cost_one_for_each_of_its_letters_but_eight_at_least_and_twenty_at_most(name: str, limit: int) -> None:
    encoded, tensors = _parts(0, frames=60)
    pieces = _vocabulary()
    cut = _cut("".join(_WORD_MARK + word for word in name.split()), pieces)

    def is_written(cost: float) -> bool:
        """With a model that wants to write another word in every frame, whatever it hears, and minds the name's pieces equally."""
        weight, bias = (np.zeros_like(tensors[f"joint.joint_net.2.{part}"]) for part in ("weight", "bias"))
        bias[:_TOKENS] = -30
        bias[cut] = -cost / len(cut)
        bias[pieces.index(f"{_WORD_MARK}filler0")] = 0
        bias[_TOKENS + 1] = 9  # one frame a token
        decoder = NativeTdtDecoder(DEV_BUILD_TDT_DLL, {**tensors, "joint.joint_net.2.weight": weight, "joint.joint_net.2.bias": bias})
        decoder.set_names([name], pieces)
        return name.replace(" ", "") in "".join(pieces[token] for token in decoder.decode(encoded)).replace(_WORD_MARK, "")

    assert is_written(limit - 0.1) and not is_written(limit + 0.1)


@pytest.mark.parametrize("seed", [4, 5])
def test_a_name_of_one_piece_is_kept_too_where_the_model_has_more_to_write_at_the_same_moment(seed: int) -> None:
    encoded, tensors = _parts(seed, frames=60)
    for part in ("weight", "bias"):
        tensors[f"joint.joint_net.2.{part}"] = tensors[f"joint.joint_net.2.{part}"] * _F(0.3)
    names, pieces = list("abcdefghijklmnopqrstuvwxyz"), _vocabulary()

    reference = _Int8Reference(tensors)
    expected = reference.decode_with_names(encoded, names, pieces)
    decoder = NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors)
    decoder.set_names(names, pieces)

    assert decoder.decode(encoded) == expected
    assert reference.names_within_a_frame > 0


def test_names_the_speech_does_not_hold_change_nothing_and_an_empty_list_clears_them() -> None:
    encoded, tensors = _parts(11, frames=60)
    pieces = _vocabulary()
    decoder = NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors)
    plain = decoder.decode(encoded)
    tensors["joint.joint_net.2.bias"][:1405] -= 1000  # no letter is ever close to what the model hears
    deaf = NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors)
    unnamed = deaf.decode(encoded)

    deaf.set_names([f"{a}{b}ngozi" for a in "abcdefghijklmnopqrstuvwxyz" for b in "abcdefghijklmnopqrstuvwxyz"] * 3, pieces)
    decoder.set_names(["ngozi"], pieces)
    decoder.set_names([], pieces)

    assert deaf.decode(encoded) == unnamed and deaf.names_heard == 0
    assert decoder.decode(encoded) == plain and decoder.names_heard == 0


@pytest.mark.parametrize("name", ["ngozi", "qwerty", "ab", "zoe", "transactions", "ngozi okonjo iweala", "a b c"])
def test_a_name_is_listened_for_in_the_pieces_the_tokenizer_cuts_it_into(name: str) -> None:
    pieces = _vocabulary()

    first, at, token, length, _, _ = name_tables([name], pieces)

    text = "".join(_WORD_MARK + word for word in name.split())
    assert token.tolist() == _cut(text, pieces)
    assert "".join(pieces[one] for one in token) == text
    # One piece at the letter it starts with, none at those it covers.
    assert first.tolist() == [0, len(text)] and at.tolist()[-1] == len(token)
    assert np.flatnonzero(np.diff(at)).tolist() == [0, *np.cumsum(length)[:-1].tolist()]


def test_a_name_with_a_letter_no_piece_has_is_left_out_and_an_empty_one_too() -> None:
    pieces = [_WORD_MARK, "Z", "o", "e", f"{_WORD_MARK}Z", "oe", "", "\u00eb"]

    first, _, token, length, starts_word, goes_on = name_tables(["Zoe", "Zo\u00eb", "Zorro", "", "  "], pieces)

    assert first.tolist() == [0, 4, 8]
    assert [pieces[one] for one in token] == [f"{_WORD_MARK}Z", "oe", f"{_WORD_MARK}Z", "o", "\u00eb"]
    assert length.tolist() == [2, 2, 2, 1, 1]
    assert starts_word[:8].tolist() == [1, 0, 0, 0, 1, 0, 0, 0]
    assert goes_on[:8].tolist() == [0, 1, 1, 1, 0, 1, 0, 1]


def test_a_greek_name_that_ends_in_a_sigma_can_be_listened_for() -> None:
    pieces = ["<unk>", _WORD_MARK, *"Μάρτο", f"{_WORD_MARK}Μ", f"{_WORD_MARK}Μά", "ρτ", "ρτο"]

    first, _, token, length, _, _ = name_tables(["Μάρτος"], pieces)

    # Parakeet has no word piece for the final sigma: what it writes there is its first one, "<unk>".
    assert first.tolist() == [0, len("▁Μάρτο<unk>")]
    assert [pieces[one] for one in token] == [f"{_WORD_MARK}Μά", "ρτο", "<unk>"]
    assert length.tolist() == [3, 3, 5]


def test_an_impossible_thread_count_is_refused() -> None:
    _, tensors = _parts(9, frames=1)

    with pytest.raises(OSError, match="refused"):
        NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors, threads=0)


def test_the_npu_engine_decodes_natively_when_the_library_is_there_and_through_openvino_when_not(
    tmp_path, monkeypatch,
) -> None:
    openvino = pytest.importorskip("openvino")
    from skryb.transcription import openvino_parakeet_adapter as adapter
    from skryb.transcription.openvino_tdt_decoder import OpenVinoTdtDecoder

    _, tensors = _parts(10, frames=1)
    np.savez(tmp_path / "decoder.npz", **tensors)

    monkeypatch.setenv("TDT_CPU_DLL", str(DEV_BUILD_TDT_DLL))
    assert isinstance(adapter._load_decoder(openvino, tmp_path / "decoder.npz"), NativeTdtDecoder)
    monkeypatch.setenv("TDT_CPU_DLL", str(tmp_path / "missing.dll"))
    assert isinstance(adapter._load_decoder(openvino, tmp_path / "decoder.npz"), OpenVinoTdtDecoder)


def _speechlike(seconds: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    count = int(seconds * 16000)
    envelope = 0.5 + 0.5 * np.sin(np.linspace(0, seconds * 6, count))
    return (rng.normal(0, 0.1, count) * envelope).astype(np.float32)


@pytest.mark.parametrize("seconds", [257 / 16000, 0.5, 3.0, 10.23, 30.7])
def test_the_native_features_match_numpys_to_float_rounding(seconds: float) -> None:
    from skryb.transcription.parakeet_numpy import log_mel_features

    _, tensors = _parts(11, frames=1)
    samples = _speechlike(seconds, seed=int(seconds * 100))

    native = NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors).log_mel(samples)
    expected = log_mel_features(samples)

    assert native.shape == expected.shape
    assert np.abs(native - expected).max() < 1e-3


def test_every_kernel_and_thread_count_gives_the_same_features_bit_for_bit() -> None:
    _, tensors = _parts(12, frames=1)
    samples = _speechlike(7.3, seed=3)

    results = [
        NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors, kernel=kernel, threads=threads).log_mel(samples)
        for kernel in _kernels_this_cpu_has(tensors) for threads in (1, 3)
    ]

    assert all(np.array_equal(features, results[0]) for features in results)


def test_audio_too_short_for_a_frame_on_each_side_gets_numpys_features() -> None:
    from skryb.transcription.parakeet_numpy import log_mel_features

    _, tensors = _parts(13, frames=1)
    samples = _speechlike(256 / 16000, seed=4)

    assert np.array_equal(NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors).log_mel(samples), log_mel_features(samples))


def test_silence_and_ten_minutes_of_speech_give_finite_features_of_the_right_shape() -> None:
    _, tensors = _parts(14, frames=1)
    decoder = NativeTdtDecoder(DEV_BUILD_TDT_DLL, tensors)

    silence = decoder.log_mel(np.zeros(16000, np.float32))
    long = decoder.log_mel(_speechlike(600, seed=5))

    assert silence.shape == (1, 128, 101) and np.isfinite(silence).all()
    assert long.shape == (1, 128, 60001) and np.isfinite(long).all()
