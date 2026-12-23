"""The NumPy speech detector against the PyTorch model its package ships."""

import numpy as np
import pytest

from skryb.meetings.silero import WINDOW, Silero

_RATE = 16000


def _hush(seconds: float) -> np.ndarray:
    return np.random.default_rng(1).normal(0, 0.002, int(_RATE * seconds))


def _vowels(seconds: float, pitch: float) -> np.ndarray:
    """A voice made of harmonics, loudest where a mouth would make them, coming and going four times a second."""
    t = np.arange(int(_RATE * seconds)) / _RATE
    harmonics = np.arange(1, 30)
    loudness = sum(level * np.exp(-((harmonics * pitch - peak) / 150) ** 2) for peak, level in ((500, 1), (1500, 0.5), (2500, 0.25)))
    voice = loudness @ np.sin(2 * np.pi * pitch * harmonics[:, None] * (t + 0.01 * np.sin(6 * np.pi * t)))
    return 0.2 * np.clip(np.sin(8 * np.pi * t), 0, 1) * voice


@pytest.fixture
def sound() -> np.ndarray:
    audio = np.concatenate([_hush(1), _vowels(2, 120), _hush(1), _vowels(1, 210)]).astype(np.float32)
    return audio[:len(audio) // WINDOW * WINDOW]


@pytest.mark.filterwarnings("ignore:.torch.jit.load. is")  # deprecated, but how the package loads its model
def test_it_hears_what_the_package_s_own_model_hears(sound: np.ndarray) -> None:
    import torch

    threads = torch.get_num_threads()
    from silero_vad import load_silero_vad

    model = load_silero_vad()
    torch.set_num_threads(threads)  # its import leaves PyTorch on one
    with torch.no_grad():
        theirs = [model(torch.from_numpy(window), _RATE).item() for window in sound.reshape(-1, WINDOW)]

    ours = Silero()(sound)

    assert min(theirs) < 0.1 and max(theirs) > 0.9
    assert ours == pytest.approx(theirs, abs=1e-3)


def test_it_hears_the_same_however_the_sound_is_cut_up(sound: np.ndarray) -> None:
    whole = Silero()(sound)

    detector = Silero()
    windows = [detector(sound[at:at + WINDOW]) for at in range(0, len(sound), WINDOW)]

    assert np.concatenate(windows) == pytest.approx(whole, abs=1e-5)
    assert len(Silero()(sound[:0])) == 0
