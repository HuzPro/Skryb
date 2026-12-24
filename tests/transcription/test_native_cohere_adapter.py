"""Cohere Transcribe 2.0 on the graphics card, over a made-up card: its model writes one word for every second it hears."""

import ctypes
import json
import logging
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
        calls = (self._open, self._listen, self._read, self._vocabulary, self._error, self._close)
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
        scores[:] = -20  # it has no doubt about its words, so nobody asks whether there is a voice
        for row in range(wanted):
            written = start + count - wanted + row + 1 - _PROMPT
            scores[row, _FIRST_WORD + written if written < self._words else _END] = 9
            scores[row, _PIECES.index("▁Zo")] = 7
            if tokens[count - wanted + row] == _PIECES.index("▁Zo"):
                scores[row, _PIECES.index("ë")] = 10
        return wanted

    def _vocabulary(self, _handle: int) -> int:
        return len(_PIECES)

    def _error(self, _handle: int) -> bytes:
        return b"The card was reset."

    def _close(self, handle: int) -> None:
        self.closed.append(handle)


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


def test_on_nvidia_it_looks_for_the_nvidia_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setenv("QASR_CUDA_DLL", str(tmp_path / "missing.dll"))
    adapter = NativeCohereAdapter(tmp_path, cuda=True)

    with caplog.at_level(logging.WARNING), pytest.raises(GpuEngineError, match="native/cuda/build.py for NVIDIA"):
        adapter.load_model()

    assert "qasr_cuda.dll" in caplog.text
