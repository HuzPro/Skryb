"""Cohere Transcribe 2.0 on the graphics card, over a made-up card: its model writes one word for every second it hears."""

import ctypes
import json
import logging
import random
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.core.exceptions import GpuEngineError, ModelReloadError, TranscriptionError
from skryb.core.host_bridge import PreloadedQasr
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription import cohere_adapter, native_cohere_adapter
from skryb.transcription.native_cohere_adapter import NativeCohereAdapter
from skryb.transcription.work_ahead import TextSoFar

_RATE = 16_000
_CONTROL = ["<unk>", "<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>", "<|startofcontext|>", "<|unklang|>", "<|en|>", "<|ja|>",
            "<|verbatim|>", "<|clean|>", "▁"]
_WORDS = [f"▁{number}" for number in range(1, 41)]
_PIECES = [*_CONTROL, *(f"<0x{byte:02X}>" for byte in range(256)), *_WORDS, "Z", "o", "ë", "▁Z", "▁Zo"]
_END, _FIRST_WORD, _PROMPT = _PIECES.index("<|endoftext|>"), _PIECES.index("▁1"), 6


class _Card:
    """The engine's library, as ctypes would hand it over."""

    def __init__(self) -> None:
        self.opened: list[Path] = []
        self.closed: list[int] = []
        self.reads: list[int] = []  # how many tokens each pass read
        self.trouble: list[bytes] = []  # why the next loads fail
        self.broken = False
        self._words = 0
        self.lines: dict[int, _LineOnCard] = {}  # by their places
        self.begun: list[int] = []  # the words of each line, in the order they were listened to
        self.passes = self.lines_freed = 0
        self.has_room, self.after_reading = True, lambda: None
        calls = (self._open, self._listen, self._read, self._line_listen, self._lines_read, self._lines_free, self._vocabulary, self._error,
                 self._close)
        self.lib = SimpleNamespace(**{f"ct{call.__name__}": _as_function(call) for call in calls})

    def _open(self, path: bytes, why: object, _size: int) -> int | None:
        self.opened.append(Path(path.decode()))
        if self.trouble:
            why.value = self.trouble.pop(0)
            return None
        return len(self.opened)

    def _listen(self, _handle: int, _samples: np.ndarray, count: int, _out: object, drop: object) -> int:
        if self.broken:
            return -1
        self._words = count // _RATE
        return 0 if drop is not None and drop.value else count // 1280

    def _read(self, _handle: int, tokens: np.ndarray, count: int, start: int, wanted: int, scores: np.ndarray) -> int:
        self.reads.append(count)
        for row in range(wanted):
            at = count - wanted + row
            scores[row] = _what_comes_next(self._words, tokens[at], start + at)
        return wanted

    def _line_listen(self, _handle: int, place: int, _samples: np.ndarray, count: int, drop: object) -> int:
        if not self.has_room:
            return -2
        heard = 0 if drop.value or count < 320 else count // 1280 + 1
        if heard:
            self.lines[place] = _LineOnCard(count // _RATE)
            self.begun.append(count // _RATE)
        return heard

    def _lines_read(self, _handle: int, rows: np.ndarray, count: int, scores: np.ndarray) -> int:
        if self.broken:
            return -1
        assert 0 < count <= 64
        self.passes += -(-count // 8)
        for row, (place, token, position) in enumerate(rows):
            line = self.lines[place]
            assert position <= len(line.tokens)  # nothing is left out
            line.tokens[position:] = [token]
            scores[row] = _what_comes_next(line.words, token, position)
        self.after_reading()
        return count

    def _lines_free(self, _handle: int) -> int:
        self.lines_freed += 1
        self.lines.clear()
        return 0

    def _vocabulary(self, _handle: int) -> int:
        return len(_PIECES)

    def _error(self, _handle: int) -> bytes:
        return b"The card was reset."

    def _close(self, handle: int) -> None:
        self.closed.append(handle)


class _LineOnCard:
    def __init__(self, words: int) -> None:
        self.words, self.tokens = words, []


def _what_comes_next(words: int, token: int, position: int) -> np.ndarray:
    scores = np.full(len(_PIECES), -20, np.float32)  # it has no doubt about its words, so nobody asks whether there is a voice
    written = position + 1 - _PROMPT
    scores[_FIRST_WORD + written if written < words else _END] = 9
    scores[_PIECES.index("▁Zo")] = 7
    if token == _PIECES.index("▁Zo"):
        scores[_PIECES.index("ë")] = 10
    return scores


def _as_function(call: object) -> object:
    return lambda *args: call(*args)  # which takes the types ctypes is told, as a method doesn't


@pytest.fixture
def card(monkeypatch: pytest.MonkeyPatch) -> _Card:
    made_up = _Card()
    monkeypatch.setattr(native_cohere_adapter, "_open_library", lambda _path: made_up.lib)
    return made_up


@pytest.fixture
def packed(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The bits of every file that was packed."""
    kinds = []

    def pack(_snapshot: Path, out: object, bits: int) -> None:
        kinds.append(bits)
        out.tensor("vocab", np.frombuffer(json.dumps(_PIECES).encode(), np.uint8))

    monkeypatch.setattr(cohere_adapter, "pack", pack)
    return kinds


def _speech(seconds: float) -> AudioSegment:
    random = np.random.default_rng(7)
    return AudioSegment(random.normal(0, 0.1, int(seconds * _RATE)).astype(np.float32), _RATE)


def _loaded(snapshot: Path, language: str = "en", **options: object) -> NativeCohereAdapter:
    adapter = NativeCohereAdapter(snapshot, language, **options)
    adapter.load_model()
    return adapter


def test_a_dictation_becomes_text(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    result = _loaded(tmp_path).transcribe(_speech(4.2))

    assert (result.text, result.language) == ("1 2 3 4", "en")


@pytest.mark.parametrize(("language", "between"), [("en", " "), ("ja", "")])
def test_a_long_recording_is_read_in_pieces_and_they_are_joined_as_the_language_does(
    tmp_path: Path, card: _Card, packed: list[int], language: str, between: str,
) -> None:
    sound = _speech(66)
    sound.data[33 * _RATE:34 * _RATE] = 0

    text = _loaded(tmp_path, language).transcribe(sound).text

    assert text == between.join(" ".join(word[1:] for word in _WORDS[:count]) for count in (33, 32))


def test_a_recording_too_short_for_the_model_has_no_text(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    assert _loaded(tmp_path).transcribe(_speech(0.01)).text == ""
    assert card.reads == []


def test_what_was_read_while_the_recording_was_made_is_checked_in_one_pass(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    adapter, so_far = _loaded(tmp_path), TextSoFar()
    adapter.transcribe(_speech(9), so_far)
    card.reads.clear()

    text = adapter.transcribe(_speech(11), so_far).text

    assert text == adapter.transcribe(_speech(11)).text
    assert card.reads[0] == _PROMPT + 9 + 1  # with the end it had then


def test_a_reading_nobody_needs_any_more_ends_and_the_next_one_is_whole(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    adapter, so_far = _loaded(tmp_path), TextSoFar()
    so_far.drop.value = 1
    assert adapter.transcribe(_speech(5), so_far).text == ""

    so_far.drop.value = 0

    assert adapter.transcribe(_speech(5), so_far).text == "1 2 3 4 5"


def test_after_a_rest_the_next_recording_has_the_model_back_with_the_names_given_meanwhile(
    tmp_path: Path, card: _Card, packed: list[int],
) -> None:
    adapter = _loaded(tmp_path)
    adapter.set_hotwords(["Ada"])
    adapter.rest()
    assert (adapter.is_resting(), adapter.is_model_loaded(), card.closed) == (True, True, [1])

    adapter.set_hotwords(["Zoë"])
    text = adapter.transcribe(_speech(2)).text

    assert "Zoë" in text
    assert (adapter.is_resting(), len(card.opened), packed) == (False, 2, [8])


def test_who_reads_after_it_stays_while_it_only_rests(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    adapter = _loaded(tmp_path)
    adapter.second_reader = MagicMock()

    adapter.rest()

    assert adapter.is_resting()
    adapter.second_reader.dispose.assert_not_called()


def test_the_memory_is_given_back_once(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    adapter = _loaded(tmp_path)

    adapter.dispose()
    adapter.dispose()

    assert (card.closed, adapter.is_model_loaded()) == ([1], False)
    with pytest.raises(TranscriptionError, match="isn't loaded"):
        adapter.transcribe(_speech(1))


def test_each_kind_of_weights_is_packed_once_into_a_file_of_its_own(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    for bits in (8, 16, 8, 16):
        _loaded(tmp_path, bits=bits)

    assert packed == [8, 16]
    assert [file.name for file in card.opened] == ["cohere.bin", "cohere-16.bin"] * 2
    assert {file.parent for file in card.opened} == {tmp_path / ".native-cpu"}


def test_a_damaged_file_is_packed_again_and_the_model_loads(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    _loaded(tmp_path)
    card.trouble.append(b"damaged: T0.self.in.q")

    assert _loaded(tmp_path).transcribe(_speech(1)).text == "1"

    assert packed == [8, 8]


def test_where_a_file_is_damaged_as_soon_as_it_is_packed_the_download_is(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    card.trouble.append(b"damaged: config")

    with pytest.raises(TranscriptionError, match="Download it again"):
        _loaded(tmp_path)


def test_a_card_without_room_for_the_model_is_an_error_the_loader_retries_on_the_processor_and_the_file_stays(
    tmp_path: Path, card: _Card, packed: list[int],
) -> None:
    card.trouble.append(b"hipMalloc: out of memory")

    with pytest.raises(GpuEngineError, match="didn't start on your graphics card. hipMalloc: out of memory"):
        _loaded(tmp_path)

    assert (tmp_path / ".native-cpu" / "cohere.bin").is_file()


def test_a_card_that_stops_in_the_middle_says_why(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    adapter = _loaded(tmp_path)
    card.broken = True

    with pytest.raises(GpuEngineError, match="stopped with an error. The card was reset."):
        adapter.transcribe(_speech(1))


def test_a_model_that_can_not_come_back_after_a_rest_says_so_and_is_tried_again(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    adapter = _loaded(tmp_path)
    adapter.rest()
    card.trouble.append(b"no room")

    with pytest.raises(ModelReloadError):
        adapter.transcribe(_speech(1))

    assert adapter.transcribe(_speech(1)).text == "1"


def test_the_model_skryb_exe_began_to_load_is_used_once_and_loads_as_ever_after_a_rest(
    tmp_path: Path, card: _Card, packed: list[int], monkeypatch: pytest.MonkeyPatch,
) -> None:
    early = {tmp_path / ".native-cpu" / "cohere.bin": PreloadedQasr(dll_handle=111, engine_handle=222, load_ms=420.0)}
    monkeypatch.setattr(native_cohere_adapter, "take_preloaded_qasr", lambda file: early.pop(file, None))
    monkeypatch.setattr(ctypes, "CDLL", lambda _name, handle: card.lib if handle == 111 else None)

    adapter = _loaded(tmp_path)

    assert (adapter.transcribe(_speech(2)).text, adapter.load_seconds, card.opened) == ("1 2", 0.42, [])
    adapter.rest()
    assert (adapter.transcribe(_speech(3)).text, card.closed, len(card.opened)) == ("1 2 3", [222], 1)


def test_packing_a_new_download_does_not_count_as_loading(tmp_path: Path, card: _Card, monkeypatch: pytest.MonkeyPatch) -> None:
    """It takes half a minute, once. Counted, the model would keep its graphics memory until the next start."""
    now = [0.0]
    monkeypatch.setattr(native_cohere_adapter, "time", SimpleNamespace(perf_counter=lambda: now[0]))

    def pack(_snapshot: Path, out: object, bits: int) -> None:
        now[0] += 30
        out.tensor("vocab", np.frombuffer(json.dumps(_PIECES).encode(), np.uint8))

    monkeypatch.setattr(cohere_adapter, "pack", pack)

    adapter = _loaded(tmp_path)

    assert adapter.load_seconds == 0
    adapter.rest()
    assert adapter.is_resting()


def test_on_nvidia_it_looks_for_the_nvidia_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, app_caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setenv("QASR_CUDA_DLL", str(tmp_path / "missing.dll"))
    adapter = NativeCohereAdapter(tmp_path, cuda=True)

    with app_caplog.at_level(logging.WARNING), pytest.raises(GpuEngineError, match="native/cuda/build.py for NVIDIA"):
        adapter.load_model()

    assert "qasr_cuda.dll" in app_caplog.text


def _lines(*seconds: float) -> list[AudioSegment]:
    return [_speech(length) for length in seconds]


def _asked_for(
    adapter: NativeCohereAdapter, lines: Sequence[AudioSegment], so_far: TextSoFar | None = None, names: Sequence[str] = (),
) -> list[str]:
    """Every line's text, asked for one after the other the way a file's lines are."""
    texts = []
    for at, line in enumerate(lines):
        adapter.set_hotwords(names)
        adapter.set_language("en")
        adapter.expect([(known, None, "en") for known in lines[at:at + 1 + adapter.lines_ahead]])
        texts.append(adapter.transcribe(line, so_far).text)
    return texts


def _alone(snapshot: Path, lines: Sequence[AudioSegment], names: Sequence[str] = ()) -> list[str]:
    adapter = _loaded(snapshot)
    adapter.set_hotwords(names)
    return [adapter.transcribe(line).text for line in lines]


def test_eight_lines_are_written_in_as_many_passes_as_the_longest_one_needs(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    lines = _lines(4, 9, 1, 7, 9, 2, 6, 3)

    texts = _asked_for(_loaded(tmp_path), lines)

    assert card.reads == [] and card.passes == 8 * _PROMPT // 8 + 9
    assert texts == _alone(tmp_path, lines)


def test_two_hundred_lines_come_out_in_order_and_once_each_from_passes_that_are_mostly_full(
    tmp_path: Path, card: _Card, packed: list[int],
) -> None:
    seconds = random.Random(4).choices(range(1, 9), k=200)
    lines = _lines(*seconds)

    texts = _asked_for(_loaded(tmp_path), lines)

    assert card.begun == seconds and card.reads == []
    assert sum(_PROMPT + words for words in seconds) / card.passes > 6.5
    assert texts == _alone(tmp_path, lines)


@pytest.mark.parametrize("name", ["Zoë", "Zoë" + "o" * 20, "Ngozi"])
def test_lines_written_at_once_try_the_listed_names_as_they_do_alone(tmp_path: Path, card: _Card, packed: list[int], name: str) -> None:
    """The long one makes the lines want more tokens than the card reads in one call."""
    lines = _lines(3, 5, 2, 8, 8, 1, 4, 6, 7, 2)

    texts = _asked_for(_loaded(tmp_path), lines, names=["Ada", name])

    assert card.reads == []
    assert texts == _alone(tmp_path, lines, ["Ada", name])
    assert any("Zoë" in text for text in texts) == (name == "Zoë")


def test_a_dictation_goes_first_with_its_own_names_and_the_lines_go_on_with_theirs(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    lines, waits = _lines(6, 6, 6), TextSoFar()
    adapter = _loaded(tmp_path)
    in_two_readings = iter((0, 1))
    card.after_reading = lambda: setattr(waits.drop, "value", next(in_two_readings, 0))
    adapter.set_hotwords(["Zoë"])
    adapter.expect([(line, None, "en") for line in lines])

    adapter.transcribe(lines[0], waits)
    assert waits.drop.value and len(card.begun) == 3

    adapter.set_hotwords(["Ada"])
    assert adapter.transcribe(_speech(5)).text == "1 2 3 4 5"
    waits.drop.value = 0
    assert _asked_for(adapter, lines, waits, ["Zoë"]) == _alone(tmp_path, lines, ["Zoë"])
    assert card.begun == [6, 6, 6]


def test_no_line_is_begun_while_a_dictation_waits(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    adapter, lines, waits = _loaded(tmp_path), _lines(6, 6, 6), TextSoFar()
    adapter.expect([(line, None, "en") for line in lines])
    waits.drop.value = 1

    assert adapter.transcribe(lines[0], waits).text == ""
    assert card.begun == [] and card.reads == []


def test_on_a_card_without_memory_for_several_lines_each_is_written_alone(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    card.has_room = False

    assert _asked_for(_loaded(tmp_path), _lines(2, 1, 3)) == ["1 2", "1", "1 2 3"]


def test_a_line_that_is_read_in_parts_and_one_without_a_sound_hold_up_no_other(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    lines = _lines(3, 40, 0.01, 5)

    texts = _asked_for(_loaded(tmp_path), lines)

    assert card.begun == [3, 5] and texts[2] == ""
    assert texts == _alone(tmp_path, lines)


def test_a_single_line_needs_no_memory_for_several(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    assert _asked_for(_loaded(tmp_path), _lines(4)) == ["1 2 3 4"]
    assert card.begun == [] and card.passes == 0


def test_lines_under_way_when_the_model_rests_are_begun_again_once_it_is_back(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    adapter, lines = _loaded(tmp_path), _lines(3, 9, 9)
    adapter.expect([(line, None, "en") for line in lines])
    adapter.transcribe(lines[0])

    adapter.rest()
    card.lines.clear()

    assert _asked_for(adapter, lines[1:]) == [" ".join(map(str, range(1, 10)))] * 2
    assert card.begun == [3, 9, 9, 9, 9]


def test_a_line_written_ahead_is_written_again_once_the_list_of_names_has_changed(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    adapter, lines = _loaded(tmp_path), _lines(2, 5, 5)
    adapter.expect([(line, None, "en") for line in lines])
    adapter.transcribe(lines[0])

    assert _asked_for(adapter, lines[1:], names=["Zoë"]) == _alone(tmp_path, lines[1:], ["Zoë"])
    assert card.begun == [2, 5, 5, 5, 5]


def test_when_nothing_more_is_expected_the_memory_for_the_lines_goes_back(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    adapter = _loaded(tmp_path)
    _asked_for(adapter, _lines(2, 5))
    assert card.lines_freed == 0

    adapter.expect(())

    assert card.lines_freed == 1
    adapter.dispose()
    adapter.expect(())  # it went with the model
    assert card.lines_freed == 1


def test_a_card_that_stops_in_the_middle_of_several_lines_says_why(tmp_path: Path, card: _Card, packed: list[int]) -> None:
    adapter, lines = _loaded(tmp_path), _lines(3, 3)
    adapter.expect([(line, None, "en") for line in lines])
    card.after_reading = lambda: setattr(card, "broken", True)

    with pytest.raises(GpuEngineError, match="stopped with an error. The card was reset."):
        adapter.transcribe(lines[0])
