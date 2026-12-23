"""A long recording is read in parts, and a model ends each of them like a finished text. The whole still reads on as it was said."""

import ctypes
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.cuts import mended
from skryb.transcription.native_qwen3_asr_adapter import NativeQwen3AsrAdapter
from skryb.transcription.openvino_qwen3_asr_adapter import OpenVinoQwen3AsrAdapter
from skryb.transcription.work_ahead import TextSoFar

_RATE = 16_000
# One word a second. Where the engines cut it, there is a comma, the end of a sentence or neither.
_SAID = [("W" if at % 3 == 0 else "w") + str(at) + (",", "", ".")[at % 3] for at in range(139)] + ["end."]


def _spoken(seconds: int) -> AudioSegment:
    """How loud a second is says which word it holds, and it ends in a pause."""
    words = np.repeat(np.arange(1, seconds + 1, dtype=np.float32) / 1000, _RATE).reshape(-1, _RATE)
    words[:, -_RATE // 10:] = 0
    return AudioSegment(words.ravel(), _RATE)


def _finished_text(sound: np.ndarray) -> str:
    """What a model makes of a sound, whether or not the sentence ends there."""
    text = " ".join(_SAID[round(float(loudness) * 1000) - 1] for loudness in sound[::_RATE])
    return text[:1].upper() + text[1:].rstrip(".,") + "."


class _Card:
    """Stands in for qasr.dll."""

    def __init__(self) -> None:
        self.heard: list[int] = []  # the seconds of every sound it was given

    def _write(self, samples: object, count: int, buffer: object) -> int:
        self.heard.append(count // _RATE)
        text = _finished_text(np.ctypeslib.as_array(samples, (count,))).encode()
        ctypes.memmove(buffer, text, len(text))
        return len(text)

    def qasr_stats(self, _handle: int) -> bytes:
        return b"{}"

    def qasr_transcribe(self, _handle: int, samples: object, count: int, buffer: object, _size: int) -> int:
        return self._write(samples, count, buffer)

    def qasr_transcribe_prompted(self, _handle: int, samples: object, count: int, *rest: object) -> int:
        return self._write(samples, count, rest[-2])

    def qasr_transcribe_guess(self, _handle: int, samples: object, count: int, *rest: object) -> int:
        return self._write(samples, count, rest[-2])


def _on_a_card(card: _Card) -> NativeQwen3AsrAdapter:
    adapter = NativeQwen3AsrAdapter(Path("not read"))
    adapter._lib, adapter._handle, adapter._tokenizer = card, 1, lambda text: [1] * len(text)  # type: ignore[assignment]
    return adapter


def _dictated(audio: AudioSegment) -> str:
    return _on_a_card(_Card()).transcribe(audio).text


def _with_names(audio: AudioSegment) -> str:
    return _on_a_card(_Card()).transcribe_prompted(audio, "Names: Northwind.", "en").text


def _read_along(audio: AudioSegment) -> str:
    return _on_a_card(_Card()).transcribe_prompted(audio, None, "en", TextSoFar()).text


def _without_a_card(audio: AudioSegment) -> str:
    adapter = OpenVinoQwen3AsrAdapter(Path("not read"), "Qwen/Qwen3-ASR-1.7B-hf")
    adapter._decoder = object()  # type: ignore[assignment]
    adapter._transcribe_piece = lambda sound, *_: _finished_text(sound)  # type: ignore[method-assign]
    return adapter.transcribe(audio).text


@pytest.mark.parametrize("written", [_dictated, _with_names, _read_along, _without_a_card])
def test_the_marks_and_capitals_at_the_cuts_are_the_ones_of_the_whole_sentence(written: Callable[[AudioSegment], str]) -> None:
    assert written(_spoken(len(_SAID))) == " ".join(_SAID)


def test_read_along_nothing_finished_is_heard_twice() -> None:
    card, so_far = _Card(), TextSoFar()
    adapter = _on_a_card(card)

    for seconds in (20, 48, 80, 80):
        text = adapter.transcribe_prompted(_spoken(seconds), None, "en", so_far).text

    assert text == _read_along(_spoken(80))
    assert card.heard == [20, 26, 22, 10, 26, 28, 10]


def test_a_reading_nobody_needs_any_more_hears_nothing_across_its_cuts() -> None:
    card, so_far = _Card(), TextSoFar()

    class _Stopped(_Card):
        def qasr_transcribe_guess(self, *args: object) -> int:
            so_far.drop.value = len(card.heard) == 1
            return card.qasr_transcribe_guess(*args)

    _on_a_card(_Stopped()).transcribe_prompted(_spoken(80), None, "en", so_far)

    assert card.heard == [26, 26]


def _meeting(before: str, after: str, heard: str) -> tuple[str, str]:
    sound = np.zeros(30 * _RATE, np.float32)
    first, second = mended([before, after], [sound, sound], lambda *_: heard)
    return first, second


@pytest.mark.parametrize(("before", "after", "heard", "meet"), [
    ("We met at the old station.", "And then we left.", "at the old station and then we", "station and"),
    ("We met at the old station.", "And then we left.", "At the old station, and then we left.", "station, and"),
    ("Is that the old station.", "It is closed.", "that the old station? It is", "station? It"),
    ("Er wartet vor dem Haus.", "Übrigens nicht allein.", "wartet vor dem Haus, übrigens nicht", "Haus, übrigens"),
    ("We came and we saw and.", "We left again.", "we came and we saw, and we left again", "saw and we left"),
    ("نراجع الأرقام مع الفريق.", "بعد الغداء.", "الأرقام مع الفريق بعد الغداء.", "الفريق بعد"),
])
def test_what_is_heard_across_the_cut_decides_how_the_texts_meet(before: str, after: str, heard: str, meet: str) -> None:
    text = " ".join(_meeting(before, after, heard))

    assert meet in text
    assert text.casefold().replace(",", "").replace("?", "") == f"{before[:-1]} {after}".casefold()


_BEFORE, _AFTER = "We met at the old station.", "And then we left."


@pytest.mark.parametrize("heard", ["Trains are late today.", "a new station and trains", ""])
def test_where_the_words_at_the_cut_are_not_heard_again_the_texts_stay(heard: str) -> None:
    assert _meeting(_BEFORE, _AFTER, heard) == (_BEFORE, _AFTER)


@pytest.mark.parametrize("texts", [["駅で会いました。", "それから帰りました。"], [_BEFORE, ""], ["", _AFTER]])
def test_where_there_are_no_words_to_look_for_nothing_is_heard_again(texts: list[str]) -> None:
    sound = np.zeros(30 * _RATE, np.float32)

    assert mended(texts, [sound, sound], lambda *_: pytest.fail("heard again")) == texts
