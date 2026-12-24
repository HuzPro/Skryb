"""Pack a Cohere Transcribe 2.0 download, of either size, for its two engines: ``native/cpu/ct_cpu.c`` and ``native/engine/cohere.hip``.

Both read the same file: int8 weights with one scale per output, in ``cpu_qwen3_asr_pack``'s blocks. The tables the processor's engine would
have to work out at every start are in there too, and so are the word pieces. In the model's own 16 bits it is a file for a card alone.
"""

import json
from pathlib import Path

import numpy as np

from skryb.transcription.cpu_pack_file import PackWriter
from skryb.transcription.cpu_qwen3_asr_pack import _stacked, linear
from skryb.transcription.openvino_graph import open_checkpoint
from skryb.transcription.parakeet_numpy import _filterbank, _window
from skryb.transcription.parakeet_pack import bf16

# What the engine makes of its longest piece, 35 s, and the most tokens it reads.
_ROWS_HEARD, _TOKENS = 448, 512
_CHANNELS, _HEAD, _HALF_WINDOW, _BINS, _FFT = 256, 128, 200, 256, 512
_BATCH_NORM_EPS = 1e-5
_FRONT, _DECODER = "encoder.pre_encode.", "transf_decoder._decoder."
# The model's norms add 1e-6 / 64² instead of the usual 1e-6, because what they are given is 64 times as small as usual. In the file it has
# the usual size, for the card's norms, which always add 1e-6. As 64 is a power of two, every score stays the same to the last bit.
_LOUDER = 64


class _Pack:
    """The file, with its matrices in 8 bits or in 16."""

    def __init__(self, file: PackWriter, bits: int) -> None:
        self.tensor, self._file, self._bits = file.tensor, file, bits

    def matrix(self, name: str, weight: np.ndarray, bias: np.ndarray | None = None, gated: bool = False) -> None:
        """*gated*: what comes out of the first half of the rows is multiplied by what comes out of the second. In 8 bits 32 of each share a
        block, for the processor to do it on the way. In 16 the second half comes first, as the card wants it."""
        if gated:
            halves = np.arange(len(weight)).reshape(2, -1)
            rows = halves[::-1].ravel() if self._bits == 16 else halves.reshape(2, -1, 32).transpose(1, 0, 2).ravel()
            weight, bias = weight[rows], bias if bias is None else bias[rows]
        if self._bits == 8:
            return linear(name, [weight], bias, self._file)
        self.tensor(name + ".bf16", bf16(weight))
        if bias is not None:
            self.tensor(name + ".b", bias)


def unpacked(packed: dict[str, np.ndarray], name: str, inputs: int, gated: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """A matrix as it was before ``_Pack.matrix`` put it in blocks, in 8 bits; a scale for each of its rows; and what comes on top of their outputs."""
    blocks, halves = packed[name + ".q"].view(np.uint32), 2 if gated else 1
    together = 64 // halves  # rows of one half in a block
    rows = blocks.reshape(-1, inputs // 4, halves, together).transpose(2, 0, 3, 1)
    in_order = lambda each: each.view(np.float32).reshape(-1, halves, together).transpose(1, 0, 2).ravel()
    return (np.ascontiguousarray(rows).view(np.int8).reshape(-1, inputs), in_order(packed[name + ".s"]),
            in_order(packed[name + ".b"]) if name + ".b" in packed else None)


def pack(snapshot: Path, file: PackWriter, bits: int = 8) -> None:
    out = _Pack(file, bits)
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    encoder, decoder = config["encoder_config"], config["decoder_config"]
    width, heads = encoder["hidden_size"], encoder["num_attention_heads"]
    thetas = [half["rope_parameters"]["rope_theta"] for half in (encoder, decoder)]
    weights = open_checkpoint(snapshot)
    out.tensor("config", np.array([
        decoder["num_hidden_layers"], decoder["hidden_size"], decoder["num_attention_heads"], decoder["num_key_value_heads"],
        decoder["intermediate_size"], decoder["vocab_size"], encoder["num_hidden_layers"], width, heads, encoder["intermediate_size"],
        np.float32(_LOUDER**2 * encoder["rms_norm_eps"]).view(np.int32),
    ], np.int32))
    out.tensor("thetas", np.array(thetas, np.float32))
    out.tensor("vocab", _pieces(snapshot, decoder["vocab_size"]))
    _pack_sound_features(out)
    _pack_front(weights, out)
    out.tensor("turn.heard", _turns(_ROWS_HEARD, width // heads, thetas[0]))
    for i in range(encoder["num_hidden_layers"]):
        _pack_encoder_layer(weights, f"encoder.layers.{i}.", f"A{i}.", out)
    out.tensor("heard.n", weights["encoder.final_norm.weight"])
    out.matrix("bridge", weights[_DECODER + "encoder_bridge.weight"])
    out.tensor("turn.text", _turns(_TOKENS, _HEAD, thetas[1]))
    for i in range(decoder["num_hidden_layers"]):
        _pack_decoder_layer(weights, f"{_DECODER}layers.{i}.", f"T{i}.", out)
    out.tensor("text.n", weights[_DECODER + "final_norm.weight"] / _LOUDER)
    words = _LOUDER * weights[_DECODER + "embedding.token_embedding.weight"]
    out.tensor("words", bf16(words))
    if bits == 8:  # a card takes the scores from the words themselves
        out.matrix("head", words)


def _pieces(snapshot: Path, count: int) -> np.ndarray:
    """What each token stands for, control tokens included, as a JSON list."""
    tokenizer = json.loads((snapshot / "tokenizer.json").read_text(encoding="utf-8"))
    pieces = [""] * count
    for piece, token in tokenizer["model"]["vocab"].items():
        pieces[token] = piece
    return np.frombuffer(json.dumps(pieces).encode(), np.uint8)


def _pack_sound_features(out: _Pack) -> None:
    """A frame's Fourier transform from its middle outwards, with the window in it. The highest bin counts in no band."""
    window = _window()[_FFT // 2:_FFT // 2 + _HALF_WINDOW, None]
    angles = 2 * np.pi * (np.arange(_HALF_WINDOW)[:, None] + 0.5) * np.arange(_BINS) / _FFT
    out.tensor("cosines", (window * np.cos(angles)).astype(np.float32))
    out.tensor("sines", (window * np.sin(angles)).astype(np.float32))
    out.tensor("filters", _filterbank()[:, :_BINS].T)


def _turns(rows: int, head: int, theta: float) -> np.ndarray:
    """[position][cosines, then sines], for the two halves of a head."""
    angles = np.arange(rows)[:, None] * theta ** (-2 * np.arange(head // 2) / head)
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)


def _pack_front(weights: object, out: _Pack) -> None:
    for name, i in ("conv0", 0), ("dw1", 2), ("dw2", 5):
        out.tensor(name + ".w", weights[f"{_FRONT}conv.{i}.weight"].reshape(_CHANNELS, 9).T)
        out.tensor(name + ".b", weights[f"{_FRONT}conv.{i}.bias"])
    for name, i in ("pw1", 3), ("pw2", 6):
        _dense(weights, f"{_FRONT}conv.{i}", name, out)
    last = weights[_FRONT + "out.weight"]  # [out][channel * 16 + bin] -> [out][bin * 256 + channel]
    last = last.reshape(len(last), _CHANNELS, 16).transpose(0, 2, 1).reshape(len(last), -1)
    out.matrix("sub", _LOUDER * last, _LOUDER * weights[_FRONT + "out.bias"])


def _pack_encoder_layer(weights: object, source: str, name: str, out: _Pack) -> None:
    att, conv = source + "self_attn.", source + "conv."
    for i in (1, 2):
        out.tensor(f"{name}ff{i}.n", weights[f"{source}norm_feed_forward{i}.weight"])
        ups = [f"{source}feed_forward{i}.{half}_proj" for half in ("up", "gate")]
        out.matrix(f"{name}ff{i}.gu", _stacked(weights, ups, ".weight"), _stacked(weights, ups, ".bias"), gated=True)
        _dense(weights, f"{source}feed_forward{i}.down_proj", f"{name}ff{i}.down", out, _LOUDER / 2)  # a layer adds half of each
    _pack_attention(weights, source + "norm_self_att", att, ["linear_q", "linear_k", "linear_v"], name + "att", out)
    out.matrix(name + "att.out", weights[att + "linear_out.weight"], _LOUDER * weights[att + "linear_out.bias"])
    out.tensor(name + "conv.n", weights[source + "norm_conv.weight"])
    first = conv + "pointwise_conv1"
    out.matrix(name + "pw1", _flat(weights[first + ".weight"]), weights[first + ".bias"], gated=True)
    norm = {part: weights[f"{conv}batch_norm.{part}"] for part in ("weight", "bias", "running_mean", "running_var")}
    scale = norm["weight"] / np.sqrt(norm["running_var"] + _BATCH_NORM_EPS)
    out.tensor(name + "dw.w", (_flat(weights[conv + "depthwise_conv.weight"]) * scale[:, None]).T)
    out.tensor(name + "dw.b", (weights[conv + "depthwise_conv.bias"] - norm["running_mean"]) * scale + norm["bias"])
    _dense(weights, conv + "pointwise_conv2", name + "pw2", out, _LOUDER)


def _pack_decoder_layer(weights: object, source: str, name: str, out: _Pack) -> None:
    itself, sound = source + "self_attention.", source + "cross_attention."
    _pack_attention(weights, source + "self_norm", itself, ["q_proj", "k_proj", "v_proj"], name + "self", out)
    out.matrix(name + "self.out", weights[itself + "o_proj.weight"])
    _pack_attention(weights, source + "cross_norm", sound, ["q_proj"], name + "cross", out)
    out.matrix(name + "cross.out", weights[sound + "o_proj.weight"])
    out.matrix(name + "cross.kv", _LOUDER * _stacked(weights, [sound + "k_proj", sound + "v_proj"], ".weight"))
    out.tensor(name + "ff.n", weights[source + "ffn_norm.weight"])
    out.matrix(name + "ff.gu", _stacked(weights, [source + "ffn.up_proj", source + "ffn.gate_proj"], ".weight"), gated=True)
    out.matrix(name + "ff.down", _LOUDER * weights[source + "ffn.down_proj.weight"])


def _pack_attention(weights: object, norm: str, source: str, parts: list[str], name: str, out: _Pack) -> None:
    """The values come out louder with the queries and keys, whose norms want it, so what *name*.out makes of them needs no more."""
    for short, row in ("n", norm), ("qn", source + "q_norm"), ("kn", source + "k_norm"):
        out.tensor(f"{name}.{short}", weights[row + ".weight"])
    out.matrix(name + ".in", _LOUDER * _stacked(weights, [source + part for part in parts], ".weight"))


def _dense(weights: object, source: str, name: str, out: _Pack, share: float = 1) -> None:
    out.matrix(name, share * _flat(weights[source + ".weight"]), share * weights[source + ".bias"])


def _flat(weight: np.ndarray) -> np.ndarray:
    return weight.reshape(len(weight), -1)
