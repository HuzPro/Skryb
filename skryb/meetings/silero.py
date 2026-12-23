"""Silero's 16 kHz speech detector in NumPy, from the model file its package ships, so no meeting loads PyTorch for it.

A window is 512 samples with the 64 before it. Everything up to the LSTM depends on the sound alone and runs for all
windows of a push at once; the LSTM then steps through them.
"""

import importlib.util
import zipfile
from pathlib import Path

import numpy as np

WINDOW = 512
_CONTEXT = 64
_HOP, _FFT = 128, 256
# silero_vad.jit is a zip file that keeps the 16 kHz model in its entries 2 to 16, in this order. The package's
# safetensors file has the same layout but the numbers of an older version.
_SHAPES = {
    "stft": (258, 1, 256), "conv1": (128, 129, 3), "bias1": (128,), "conv2": (64, 128, 3), "bias2": (64,),
    "conv3": (64, 64, 3), "bias3": (64,), "conv4": (128, 64, 3), "bias4": (128,), "lstm_in": (512, 128),
    "lstm_state": (512, 128), "lstm_bias_in": (512,), "lstm_bias_state": (512,), "out": (128,), "out_bias": (1,),
}


class Silero:
    def __init__(self) -> None:
        w = _read(_model_file())
        self._stft = w["stft"][:, 0].T
        self._convs = [(_kernel(w[f"conv{i}"]), w[f"bias{i}"], stride) for i, stride in ((1, 1), (2, 2), (3, 2), (4, 1))]
        self._lstm = np.concatenate([w["lstm_in"], w["lstm_state"]], axis=1)
        self._lstm_bias = w["lstm_bias_in"] + w["lstm_bias_state"]
        self._out, self._out_bias = w["out"], w["out_bias"][0]
        self._context = np.zeros(_CONTEXT, np.float32)
        self._state = np.zeros(256, np.float32)  # the LSTM's input of this step, then its output of the last one
        self._cell = np.zeros(128, np.float32)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        """The chance of speech in each 512-sample window of *audio*, a whole number of windows."""
        count = len(audio) // WINDOW
        if not count:
            return np.zeros(0, np.float32)
        joined = np.concatenate([self._context, audio])
        self._context = joined[-_CONTEXT:].copy()
        rows = np.lib.stride_tricks.sliding_window_view(joined, _CONTEXT + WINDOW)[::WINDOW]
        rows = np.concatenate([rows, rows[:, -2:-_CONTEXT - 2:-1]], axis=1)  # reflected past the end
        frames = np.lib.stride_tricks.sliding_window_view(rows, _FFT, axis=1)[:, ::_HOP]
        spectrum = frames @ self._stft
        x = np.sqrt(spectrum[..., :129] ** 2 + spectrum[..., 129:] ** 2)
        for kernel, bias, stride in self._convs:
            padded = np.zeros((count, x.shape[1] + 2, x.shape[2]), np.float32)
            padded[:, 1:-1] = x
            taps = np.lib.stride_tricks.sliding_window_view(padded, 3, axis=1)[:, ::stride]
            x = np.maximum(taps.reshape(count, taps.shape[1], -1) @ kernel + bias, 0.0)
        return np.fromiter((self._step(features) for features in x[:, 0]), np.float32, count)

    def _step(self, features: np.ndarray) -> float:
        self._state[:128] = features
        gates = self._lstm @ self._state + self._lstm_bias
        keep = 1.0 / (1.0 + np.exp(-gates))
        self._cell = keep[128:256] * self._cell + keep[:128] * np.tanh(gates[256:384])
        self._state[128:] = keep[384:] * np.tanh(self._cell)
        score = float(np.maximum(self._state[128:], 0.0) @ self._out + self._out_bias)
        return 1.0 / (1.0 + np.exp(-score))


def _kernel(weight: np.ndarray) -> np.ndarray:
    """[out][in][3] as one matrix over a frame's channels and their three taps."""
    return weight.reshape(len(weight), -1).T


def _model_file() -> Path:
    # Found without importing the package: its __init__ imports PyTorch.
    spec = importlib.util.find_spec("silero_vad")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("silero_vad")
    return Path(next(iter(spec.submodule_search_locations))) / "data" / "silero_vad.jit"


def _read(path: Path) -> dict[str, np.ndarray]:
    with zipfile.ZipFile(path) as file:
        entries = {name.rpartition("/")[2]: name for name in file.namelist() if "/data/" in name}
        return {
            name: np.frombuffer(file.read(entries[str(number)]), np.float32).reshape(shape)
            for number, (name, shape) in enumerate(_SHAPES.items(), start=2)
        }
