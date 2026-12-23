"""Several lines of a recording at once through the native Qwen3-ASR adapter. The engine is a stand-in: no DLL, no GPU."""

import ctypes
import random
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from skryb.core.exceptions import GpuEngineError
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.native_jais_asr_adapter import NativeJaisAsrAdapter
from skryb.transcription.native_qwen3_asr_adapter import NativeQwen3AsrAdapter
from skryb.transcription.work_ahead import TextSoFar

_WORD = 100  # samples


class _PlainQasr:
    """A qasr.dll from before it could write several lines at once: a line has one word for every 100 samples."""

    def __init__(self) -> None:
        self.alone: list[int] = []  # the words of each line transcribed on its own
        self.freed = 0

    def qasr_transcribe_prompted(self, handle, samples, count, prefix, prefix_len, suffix, suffix_len, buffer, size) -> int:  # noqa: ANN001, PLR0913
        self.alone.append(count // _WORD)
        return self._answer(count // _WORD, buffer)

    def qasr_stats(self, handle) -> bytes:  # noqa: ANN001
        return b"{}"

    def qasr_free(self, handle) -> None:  # noqa: ANN001
        self.freed += 1

    @staticmethod
    def _answer(words: int, buffer) -> int:  # noqa: ANN001
        text = _text(words).encode()
        ctypes.memmove(buffer, text, len(text))
        return len(text)


class _LinesQasr(_PlainQasr):
    """One with places for eight lines, where every pass writes the next word of each."""

    def __init__(self, room: int = 1000) -> None:
        super().__init__()
        self.room = room  # words that fit a place
        self.under_way: dict[int, list[int]] = {}  # by its number: the words of a line, and how many are written
        self.begun: list[int] = []
        self.passes = self.lines_freed = 0
        self.after_pass: Callable[[], object] = lambda: None
        self.fails = False

    def qasr_transcribe_guess(  # noqa: PLR0913
        self, handle, samples, count, prefix, prefix_len, suffix, suffix_len, guess, guess_len, guess_cap, stop, buffer, size,  # noqa: ANN001
    ) -> int:
        return self.qasr_transcribe_prompted(handle, samples, count, prefix, prefix_len, suffix, suffix_len, buffer, size)

    def qasr_line_begin(self, handle, number, samples, count, prefix, prefix_len, suffix, suffix_len, error, size) -> int:  # noqa: ANN001, PLR0913
        if not self.room:
            return -2
        if len(self.under_way) == 8:
            return 0
        self.begun.append(count // _WORD)
        self.under_way[number] = [count // _WORD, 0]
        return 1

    def qasr_line_next(self, handle, until, number, buffer, size) -> int:  # noqa: ANN001
        while True:
            for at, (words, written) in self.under_way.items():
                if written in (words, self.room):
                    del self.under_way[at]
                    number._obj.value = at
                    return self._answer(words, buffer) if written == words else -2
            number._obj.value = -1
            if self.fails:
                return -1
            if not self.under_way or (until is not None and until._obj.value):
                return 0
            self.passes += 1
            for line in self.under_way.values():
                line[1] += 1
            self.after_pass()

    def qasr_lines_free(self, handle) -> None:  # noqa: ANN001
        self.lines_freed += 1
        self.under_way.clear()


class _PlacesForThePrompt(_LinesQasr):
    """Its places fit the longest prompt so far. For a longer one it makes new places, once the lines in the old ones have ended."""

    longest = 0

    def qasr_line_begin(self, handle, number, samples, count, prefix, prefix_len, *more) -> int:  # noqa: ANN001, ANN002
        if prefix_len > self.longest and self.under_way:
            return 0
        self.longest = max(self.longest, prefix_len)
        return super().qasr_line_begin(handle, number, samples, count, prefix, prefix_len, *more)


def _text(words: int) -> str:
    return " ".join(str(word) for word in range(words))


def _lines(*words: int) -> list[AudioSegment]:
    return [AudioSegment(np.zeros(count * _WORD, np.float32), 16000) for count in words]


def _adapter(tmp_path: Path, lib: _PlainQasr) -> NativeQwen3AsrAdapter:
    adapter = NativeQwen3AsrAdapter(tmp_path)
    adapter._lib, adapter._handle = lib, 1  # type: ignore[assignment]
    adapter._tokenizer = lambda text: [ord(character) for character in text]
    return adapter


def _written(adapter: NativeQwen3AsrAdapter, lines: Sequence[AudioSegment], ahead: int = 15, drop: TextSoFar | None = None) -> list[str]:
    """Every line's text, asked for one after the other the way a file's lines are."""
    texts = []
    for at, line in enumerate(lines):
        adapter.expect([(known, None, "en") for known in lines[at:at + 1 + ahead]])
        texts.append(adapter.transcribe_prompted(line, None, "en", drop).text)
    return texts


def test_eight_lines_are_written_in_as_many_passes_as_the_longest_one_needs(tmp_path: Path) -> None:
    lib = _LinesQasr()

    texts = _written(_adapter(tmp_path, lib), _lines(4, 9, 1, 7, 9, 2, 6, 3))

    assert texts == [_text(words) for words in (4, 9, 1, 7, 9, 2, 6, 3)]
    assert lib.passes == 9 and lib.alone == []


def test_two_thousand_lines_come_out_in_order_and_once_each_from_passes_that_are_nearly_always_full(tmp_path: Path) -> None:
    lengths = random.Random(4).choices(range(1, 100), k=2000)
    lib = _LinesQasr()

    texts = _written(_adapter(tmp_path, lib), _lines(*lengths))

    assert texts == [_text(words) for words in lengths]
    assert sorted(lib.begun) == sorted(lengths) and lib.alone == []
    assert sum(lengths) / lib.passes > 7.5


def test_a_dictation_that_waits_gets_the_engine_after_the_pass_under_way_and_no_written_word_is_lost(tmp_path: Path) -> None:
    lib, waits = _LinesQasr(), TextSoFar()
    adapter, lines = _adapter(tmp_path, lib), _lines(6, 6, 6)
    adapter.expect([(line, None, "en") for line in lines])
    lib.after_pass = lambda: setattr(waits.drop, "value", int(lib.passes == 2))

    adapter.transcribe_prompted(lines[0], None, "en", waits)
    assert waits.drop.value and lib.passes == 2

    assert adapter.transcribe_prompted(_lines(5)[0], None, "en").text == _text(5)  # the dictation
    waits.drop.value = 0
    assert _written(adapter, lines, drop=waits) == [_text(6)] * 3
    assert lib.passes == 6 and lib.begun == [6, 6, 6]


def test_no_more_lines_are_read_in_while_a_dictation_waits(tmp_path: Path) -> None:
    lib, waits = _LinesQasr(), TextSoFar()
    adapter, lines = _adapter(tmp_path, lib), _lines(6, 6, 6)
    adapter.expect([(line, None, "en") for line in lines])
    waits.drop.value = 1

    assert adapter.transcribe_prompted(lines[0], None, "en", waits).is_empty
    assert lib.begun == [] and lib.alone == []


def test_lines_with_a_long_names_list_wait_for_longer_places_and_none_of_them_goes_alone(tmp_path: Path) -> None:
    lib, names = _PlacesForThePrompt(), f"Names: {', '.join(f'Northwind {at}' for at in range(90))}."
    lengths = [3, 5, 2, *random.Random(6).choices(range(1, 60), k=300)]
    lines = [(line, names if words > 5 else None, "en") for line, words in zip(_lines(*lengths), lengths, strict=True)]
    adapter, texts = _adapter(tmp_path, lib), []

    for at, line in enumerate(lines):
        adapter.expect(lines[at:at + 16])
        texts.append(adapter.transcribe_prompted(*line).text)

    assert texts == [_text(words) for words in lengths]
    assert sorted(lib.begun) == sorted(lengths) and lib.alone == []
    assert sum(lengths) / lib.passes > 7


def test_on_a_card_without_room_for_eight_lines_each_is_transcribed_alone(tmp_path: Path) -> None:
    lib = _LinesQasr(room=0)

    assert _written(_adapter(tmp_path, lib), _lines(4, 2, 8)) == [_text(4), _text(2), _text(8)]
    assert lib.alone == [4, 2, 8]


def test_a_line_that_outgrows_its_place_is_transcribed_alone_and_holds_up_no_other(tmp_path: Path) -> None:
    lib = _LinesQasr(room=20)

    assert _written(_adapter(tmp_path, lib), _lines(4, 30, 8, 5)) == [_text(words) for words in (4, 30, 8, 5)]
    assert lib.alone == [30] and lib.passes == 20


def test_a_line_of_over_45_seconds_goes_the_way_that_cuts_it_at_pauses(tmp_path: Path) -> None:
    lib = _LinesQasr(room=100_000)
    long = AudioSegment(np.zeros(46 * 16000, np.float32), 16000)

    texts = _written(_adapter(tmp_path, lib), [*_lines(3), long, *_lines(5)])

    assert texts[0] == _text(3) and texts[2] == _text(5)
    assert len(lib.alone) == 2 + 1 and sum(lib.alone[:2]) == 46 * 160  # and what is heard across the cut
    assert lib.begun == [3, 5]


def test_a_single_line_takes_the_quicker_way_alone(tmp_path: Path) -> None:
    lib = _LinesQasr()

    assert _written(_adapter(tmp_path, lib), _lines(4)) == [_text(4)]
    assert lib.alone == [4] and lib.passes == 0


def test_lines_under_way_when_the_model_goes_are_begun_again_once_it_is_back(tmp_path: Path) -> None:
    lib = _LinesQasr()
    adapter, lines = _adapter(tmp_path, lib), _lines(3, 9, 9)
    adapter.expect([(line, None, "en") for line in lines])
    adapter.transcribe_prompted(lines[0], None, "en")

    adapter.dispose()
    back = _LinesQasr()
    adapter._lib, adapter._handle = back, 2  # type: ignore[assignment]

    assert _written(adapter, lines[1:]) == [_text(9)] * 2
    assert lib.freed == 1 and back.begun == [9, 9]


def test_a_line_written_ahead_is_written_again_once_the_names_list_has_changed(tmp_path: Path) -> None:
    lib = _LinesQasr()
    adapter, lines = _adapter(tmp_path, lib), _lines(2, 5, 5)
    adapter.expect([(line, "Names: Northwind.", "en") for line in lines])
    adapter.transcribe_prompted(lines[0], "Names: Northwind.", "en")

    adapter.expect([(line, "Names: Northwind, Ngozi Adébáyọ̀.", "en") for line in lines[1:]])
    text = adapter.transcribe_prompted(lines[1], "Names: Northwind, Ngozi Adébáyọ̀.", "en").text

    assert text == _text(5) and lib.begun == [2, 5, 5, 5, 5]


def test_when_nothing_more_is_expected_the_lines_graphics_memory_goes_back(tmp_path: Path) -> None:
    lib = _LinesQasr()
    adapter = _adapter(tmp_path, lib)
    _written(adapter, _lines(2, 5))
    assert lib.lines_freed == 0

    adapter.expect(())

    assert lib.lines_freed == 1
    adapter.dispose()
    adapter.expect(())  # the memory went with the model
    assert lib.lines_freed == 1


def test_an_engine_that_stops_with_an_error_in_the_middle_of_several_lines_says_so(tmp_path: Path) -> None:
    lib = _LinesQasr()
    adapter, lines = _adapter(tmp_path, lib), _lines(3, 3)
    adapter.expect([(line, None, "en") for line in lines])
    lib.after_pass = lambda: setattr(lib, "fails", True)

    with pytest.raises(GpuEngineError, match="Qwen3-ASR stopped with an error"):
        adapter.transcribe_prompted(lines[0], None, "en")


def test_an_older_engine_transcribes_the_lines_one_by_one(tmp_path: Path) -> None:
    lib = _PlainQasr()
    adapter = _adapter(tmp_path, lib)

    assert _written(adapter, _lines(4, 2, 8)) == [_text(4), _text(2), _text(8)]
    adapter.expect(())
    assert lib.alone == [4, 2, 8]


def test_jais_goes_on_line_by_line(tmp_path: Path) -> None:
    assert NativeQwen3AsrAdapter(tmp_path).lines_ahead > 7
    assert NativeJaisAsrAdapter(tmp_path).lines_ahead == 0
