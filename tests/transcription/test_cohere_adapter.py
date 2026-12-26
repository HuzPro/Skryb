"""Cohere Transcribe from a recording to its text, whatever its network runs on.

It reads a long one in parts and ends each like a finished text. The whole still reads on as it was said.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.cohere_adapter import CohereAdapter
from skryb.transcription.cohere_writer import Written
from skryb.transcription.work_ahead import TextSoFar

_RATE = 16_000
_SECONDS = 100  # cut after 31, 62 and 93 of them: behind a comma, inside a sentence and at the end of one
_SAID = [("W" if at % 3 == 0 else "w") + str(at) + (",", "", ".")[at % 3] for at in range(_SECONDS - 1)] + ["end."]


class _Listener(CohereAdapter):
    """Hears one word in every second, and begins and ends whatever it hears like a finished text. It doubts the second part."""

    def __init__(self) -> None:
        super().__init__(Path("not read"), "en")
        self._engine, self._writer = SimpleNamespace(), SimpleNamespace(names=(), text=self._text)
        self.read: list[int] = []  # the seconds of every sound it was given
        self.told: list[str | None] = []  # and in which language that probably is

    def load_model(self) -> None:
        """It is there from the start."""

    def _written(self, samples: np.ndarray, language: str | None, *_: object) -> Written:
        self.read.append(samples.size // _RATE)
        self.told.append(language)
        words = [round(float(loudness) * 1000) - 1 for loudness in samples[::_RATE]]
        return Written(words, "de", unsure=31 in words, log_chance=-0.2, steps=len(words), language_chance=0.995)

    def _text(self, tokens: list[int]) -> str:
        text = " ".join(_SAID[at] for at in tokens)
        return text[:1].upper() + text[1:].rstrip(".,") + "."


def _spoken(seconds: int = _SECONDS) -> AudioSegment:
    """How loud a second is says which word it holds, and it ends in a pause."""
    words = np.repeat(np.arange(1, seconds + 1, dtype=np.float32) / 1000, _RATE).reshape(-1, _RATE)
    words[:, -_RATE // 10:] = 0
    return AudioSegment(words.ravel(), _RATE)


def test_the_marks_and_capitals_at_the_cuts_are_the_ones_of_the_whole_sentence() -> None:
    assert _Listener().transcribe(_spoken()).text == " ".join(_SAID)


def test_read_along_the_text_is_the_same_and_nothing_finished_is_read_twice() -> None:
    listener, so_far = _Listener(), TextSoFar()

    texts = [listener.transcribe(_spoken(seconds), so_far).text for seconds in (20, 36, 68, _SECONDS, _SECONDS)]

    assert texts == [_Listener().transcribe(_spoken(seconds)).text for seconds in (20, 36, 68, _SECONDS, _SECONDS)]
    assert listener.read == [20, 31, 5, 10, 31, 6, 10, 31, 7, 10]


@pytest.mark.parametrize(("since", "until", "unsure"), [(0, 20, False), (31, 60, True), (0, 60, False)])
def test_only_a_recording_read_in_one_go_is_unsure(since: int, until: int, unsure: bool) -> None:
    """Another model would have to read all of a longer one for the part in doubt, and does no better with it as a whole."""
    whole = _spoken(until)

    result = _Listener().transcribe(AudioSegment(whole.data[since * _RATE:], _RATE))

    assert (result.unsure, result.language) == (unsure, "de")
    in_one_go = until - since <= 35
    assert (result.log_chance, result.pieces, result.language_probability) == ((-0.2, until - since, 0.995) if in_one_go else (0.0, 0, 1.0))


def test_a_later_part_is_probably_in_the_language_of_the_one_before_it() -> None:
    """It can hold too little to tell. What is heard across the cut comes last."""
    listener = _Listener()

    listener.transcribe(_spoken(60))

    assert listener.told == ["en", "de", "de"]


def test_finished_parts_stay_cached_when_uniform_gain_changes() -> None:
    listener, so_far = _Listener(), TextSoFar()
    clip = _spoken(70)

    first = listener.transcribe(clip, so_far).text
    assert listener.read == [31, 31, 8, 10, 10]
    listener.read.clear()

    # Uniformly scaling the recording (as boost_quiet_speech does when a louder syllable arrives) reuses every finished part.
    scaled = AudioSegment(clip.data * np.float32(0.85), _RATE)
    second = listener.transcribe(scaled, so_far).text

    assert second == first
    assert listener.read == []


def test_dropping_mid_multi_part_cancels_the_first_part_and_does_not_cache_it() -> None:
    class _DroppingListener(_Listener):
        def __init__(self) -> None:
            super().__init__()
            self.saw_drop: list[bool] = []

        def _written(self, samples: np.ndarray, language: str | None, clean: bool, draft: list[int], drop: object) -> Written:
            self.saw_drop.append(drop is so_far.drop)
            so_far.drop.value = 1
            return Written([])

    listener, so_far = _DroppingListener(), TextSoFar()

    listener.transcribe(_spoken(70), so_far)

    assert listener.saw_drop == [True]
    assert so_far.finished == {}
