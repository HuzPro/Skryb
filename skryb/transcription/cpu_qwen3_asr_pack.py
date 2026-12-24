"""Pack a Qwen3-ASR download for the processor engine (``native/cpu/qasr_cpu.c``): int8 weights, one scale per output.

The blocks are ``cpu_parakeet_pack``'s, with inputs in groups of 64 whose weight sums are kept, so that every group of
activations can have a scale of its own. Only a few thousand rows are in memory at a time.
"""

import json
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np

from skryb.transcription.cpu_pack_file import PackWriter, in_order, rows_in_8_bits
from skryb.transcription.openvino_graph import open_checkpoint
from skryb.transcription.openvino_qwen3_asr_graph import EMBEDDING, TOKENS_PER_CHUNK, _sinusoids

_GROUP, _BLOCK = 64, 64
_CHANNELS = 512  # the convolutions' 480, padded to whole groups
_ROWS_AT_ONCE = 256
_AUDIO, _TEXT, _PROJECTOR = "model.audio_tower.", "model.language_model.", "model.multi_modal_projector."


def pack(snapshot: Path, out: PackWriter) -> None:
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    audio, text = config["audio_config"], config["text_config"]
    weights = open_checkpoint(snapshot)
    out.tensor("config", np.array([
        text["num_hidden_layers"], text["hidden_size"], text["num_attention_heads"], text["num_key_value_heads"],
        text["intermediate_size"], text["vocab_size"], audio["encoder_layers"], audio["d_model"],
        audio["encoder_attention_heads"], audio["encoder_ffn_dim"], int(text["rope_parameters"]["rope_theta"]),
    ], np.int32))
    _pack_convolutions(weights, out)
    out.tensor("sin13", _sinusoids(TOKENS_PER_CHUNK, audio["d_model"]))
    for i in range(audio["encoder_layers"]):
        _pack_audio_layer(weights, f"{_AUDIO}layers.{i}.", f"A{i}.", out)
    out.tensor("post.w", weights[_AUDIO + "ln_post.weight"])
    out.tensor("post.b", weights[_AUDIO + "ln_post.bias"])
    _dense(weights, _PROJECTOR + "linear_1", "proj1", out)
    _dense(weights, _PROJECTOR + "linear_2", "proj2", out)
    for i in range(text["num_hidden_layers"]):
        _pack_text_layer(weights, f"{_TEXT}layers.{i}.", f"T{i}.", out)
    out.tensor("norm", weights[_TEXT + "norm.weight"])
    linear("head", [Matrix(weights, EMBEDDING)], None, out)


def _pack_convolutions(weights: object, out: PackWriter) -> None:
    out.tensor("conv1.w", weights[_AUDIO + "conv2d1.weight"].reshape(-1, 9).T)
    out.tensor("conv1.b", weights[_AUDIO + "conv2d1.bias"])
    for i in (2, 3):  # [out, in, 3, 3] -> [out, the nine pixels side by side]
        kernel = weights[f"{_AUDIO}conv2d{i}.weight"].transpose(0, 2, 3, 1)
        linear(f"conv{i}", [_padded_channels(kernel)], weights[f"{_AUDIO}conv2d{i}.bias"], out)
    kernel = weights[_AUDIO + "conv_out.weight"]  # [out, channel * 16 + bin] -> [out, bin, channel]
    linear("conv_out", [_padded_channels(kernel.reshape(len(kernel), -1, 16).transpose(0, 2, 1))], None, out)


def _padded_channels(kernel: np.ndarray) -> np.ndarray:
    missing = _CHANNELS - kernel.shape[-1]
    return np.pad(kernel, [(0, 0)] * (kernel.ndim - 1) + [(0, missing)]).reshape(len(kernel), -1)


def _pack_audio_layer(weights: object, source: str, name: str, out: PackWriter) -> None:
    for short, norm in ("n1", "self_attn_layer_norm"), ("n2", "final_layer_norm"):
        out.tensor(f"{name}{short}.w", weights[f"{source}{norm}.weight"])
        out.tensor(f"{name}{short}.b", weights[f"{source}{norm}.bias"])
    qkv = [f"{source}self_attn.{x}_proj" for x in "qkv"]
    linear(name + "qkv", matrices(weights, qkv), np.concatenate([weights[each + ".bias"] for each in qkv]), out)
    _dense(weights, source + "self_attn.out_proj", name + "out", out)
    _dense(weights, source + "fc1", name + "fc1", out)
    _dense(weights, source + "fc2", name + "fc2", out)


def _pack_text_layer(weights: object, source: str, name: str, out: PackWriter) -> None:
    for short, norm in (
        ("n1", "input_layernorm"), ("n2", "post_attention_layernorm"), ("qn", "self_attn.q_norm"),
        ("kn", "self_attn.k_norm"),
    ):
        out.tensor(name + short, weights[f"{source}{norm}.weight"])
    linear(name + "qkv", matrices(weights, [f"{source}self_attn.{x}_proj" for x in "qkv"]), None, out)
    linear(name + "out", matrices(weights, [source + "self_attn.o_proj"]), None, out)
    linear(name + "gu", [Halves(*matrices(weights, [source + "mlp.up_proj", source + "mlp.gate_proj"]))], None, out)
    linear(name + "down", matrices(weights, [source + "mlp.down_proj"]), None, out)


def _dense(weights: object, source: str, name: str, out: PackWriter) -> None:
    linear(name, matrices(weights, [source]), weights[source + ".bias"], out)


def matrices(weights: object, names: Sequence[str], times: float = 1) -> "list[Matrix]":
    return [Matrix(weights, name + ".weight", times) for name in names]


class Matrix:
    """A matrix of the download in fp32, *times* as large. Its rows are read when asked for: by the threads that pack them."""

    def __init__(self, weights: object, name: str, times: float = 1) -> None:
        self._rows, self._count, self._times = partial(weights.rows, name), weights.shape(name)[0], times

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, rows: slice) -> np.ndarray:
        read = self._rows(rows.start, rows.stop)
        read *= self._times
        return read.reshape(len(read), -1)


class Halves:
    """The two matrices of a SwiGLU, 32 rows of each by turns: they share a block, so the kernel can multiply what comes out of
    them while both are in registers."""

    def __init__(self, *halves: Matrix | np.ndarray) -> None:
        self._halves = halves

    def __len__(self) -> int:
        return 2 * len(self._halves[0])

    def __getitem__(self, rows: slice) -> np.ndarray:
        """*rows*: whole blocks."""
        both = [half[rows.start // 2:rows.stop // 2] for half in self._halves]
        return np.stack([half.reshape(-1, _BLOCK // 2, half.shape[1]) for half in both], axis=1).reshape(-1, both[0].shape[1])


def linear(name: str, parts: Sequence[Matrix | Halves | np.ndarray], bias: np.ndarray | None, out: PackWriter) -> None:
    """*parts*: the weight matrix from top to bottom, in whole blocks of 64 rows except the last."""
    sums, scales = [], []
    out.begin(name + ".q")
    for blocks, group_sums, scale in in_order(
        partial(_in_8_bits, part, slice(at, at + _ROWS_AT_ONCE)) for part in parts for at in range(0, len(part), _ROWS_AT_ONCE)
    ):
        out.add(blocks)
        sums.append(group_sums)
        scales.append(scale)
    out.tensor(name + ".z", np.concatenate(sums))
    out.tensor(name + ".s", np.concatenate(scales))
    if bias is not None:
        out.tensor(name + ".b", np.pad(bias, (0, -len(bias) % _BLOCK)))


def _in_8_bits(weight: Matrix | Halves | np.ndarray, rows: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The bytes in blocks, minus each group's sum, and one scale per output."""
    q, scale = rows_in_8_bits(weight[rows])
    q = np.pad(q, ((0, -len(q) % _BLOCK), (0, -q.shape[1] % _GROUP)))
    sums = -q.reshape(len(q), -1, _GROUP).sum(axis=2, dtype=np.int16)
    # [output][input] -> [block of 64 outputs][4 inputs][output][input]
    fours = q.view(np.uint32).reshape(-1, _BLOCK, q.shape[1] // 4)
    return (np.ascontiguousarray(fours.transpose(0, 2, 1)),
            np.ascontiguousarray(sums.reshape(-1, _BLOCK, sums.shape[1]).transpose(0, 2, 1)),
            np.pad(scale, (0, len(q) - len(scale))))
