"""A second model reads what the first is unsure of. It is loaded only for that, gone soon after, and nobody waits long for it."""

import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.recording.audio_segment import AudioSegment
from skryb.transcription import engine_factory, native_engine_dll, second_reader
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.engine_factory import (
    _build_cpu_cohere_engine,
    _build_native_cohere_engine,
    _build_qwen_beside_another,
    _build_qwen_without_drafts,
)
from skryb.transcription.engine_registry import EngineBuilder, EngineSpec
from skryb.transcription.model_info import get_model_info
from skryb.transcription.native_qwen3_asr_adapter import packed_model_path
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.second_reader import SecondReader
from tests.fakes.transcription import FakeTranscriptionEngine

_SOUND = AudioSegment(np.zeros(16_000, np.float32), 16_000)


class _Model(FakeTranscriptionEngine):
    def __init__(self) -> None:
        super().__init__()
        self.will_return(TranscriptionResult("Kal subah milte hain.", "hi", 0.0, 0.1))


class _Shelf:
    """Gives a new model every time one is asked for."""

    def __init__(self, *first: FakeTranscriptionEngine) -> None:
        self.given: list[FakeTranscriptionEngine] = []
        self._first = list(first)

    def __call__(self) -> FakeTranscriptionEngine:
        self.given.append(self._first.pop(0) if self._first else _Model())
        return self.given[-1]


class _Slow(_Model):
    """Takes as long to read as the test wants."""

    def __init__(self) -> None:
        super().__init__()
        self.began, self.may_end = threading.Event(), threading.Event()

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        self.began.set()
        self.may_end.wait(10)
        return super().transcribe(audio)


class _OnADisk(_Model):
    def packed_file(self) -> Path:
        return Path("qwen3-asr.bin")


def _on_a_slow_disk(monkeypatch) -> threading.Event:
    """Every file takes longer than anybody waits, until the event is set."""
    is_there = threading.Event()

    def pieces(_file: Path, _slow: float) -> Iterator[float]:
        while not is_there.wait(0.01):
            yield 1000.0

    monkeypatch.setattr(second_reader, "read_from_a_slow_disk", pieces)
    return is_there


def _read(model: TranscriptionEngine) -> TranscriptionResult:
    return model.transcribe(_SOUND)


def _comes_true(what: Callable[[], object]) -> bool:
    until = time.monotonic() + 10
    while not what() and time.monotonic() < until:
        time.sleep(0.005)
    return bool(what())


def test_readings_that_follow_each_other_load_it_once_and_after_a_while_it_is_gone() -> None:
    shelf = _Shelf()
    reader = SecondReader(shelf, lambda: True, patience=10, kept=1)

    texts = [reader.read(_read).text for _ in range(3)]

    assert texts == ["Kal subah milte hain."] * 3
    assert [model.load_model_calls for model in shelf.given] == [1]
    assert _comes_true(lambda: shelf.given[0].dispose_called)
    assert reader.read(_read).text == "Kal subah milte hain."
    assert len(shelf.given) == 2


def test_nobody_waits_for_a_model_that_comes_from_a_slow_disk_but_once_it_is_there_it_reads(monkeypatch) -> None:
    is_there, model = _on_a_slow_disk(monkeypatch), _OnADisk()
    reader = SecondReader(_Shelf(model), lambda: True, patience=60)
    began = time.monotonic()

    assert [reader.read(_read) for _ in range(3)] == [None] * 3
    assert time.monotonic() - began < 30 and model.load_model_calls == 0
    is_there.set()
    assert _comes_true(lambda: model.load_model_calls) and reader.read(_read).text == "Kal subah milte hain."


def test_a_model_that_has_to_go_while_it_comes_from_a_slow_disk_is_not_loaded_any_more(monkeypatch) -> None:
    is_there, shelf = _on_a_slow_disk(monkeypatch), _Shelf(_OnADisk())
    reader = SecondReader(shelf, lambda: True, patience=60)

    assert [reader.read(_read) for _ in range(2)] == [None] * 2
    reader.rest()
    is_there.set()

    assert reader.read(_read).text == "Kal subah milte hain."
    assert [model.load_model_calls for model in shelf.given] == [0, 1]


def test_a_model_that_has_to_go_while_it_loads_reads_nothing_any_more_and_the_next_recording_gets_a_new_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(second_reader, "_LAST_READING_SECONDS", 60)
    loads, may_be_loaded, read = threading.Event(), threading.Event(), []

    class _TakesItsTime(_Model):
        def load_model(self) -> None:
            loads.set()
            may_be_loaded.wait(10)
            super().load_model()

    shelf = _Shelf(_TakesItsTime())
    reader = SecondReader(shelf, lambda: True, patience=60)
    noted = lambda model: read.append(model) or _read(model)

    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(reader.read, noted)
        assert loads.wait(10)
        second = pool.submit(reader.read, noted)
        assert _comes_true(lambda: not reader._asked.empty())
        rest = pool.submit(reader.rest)
        assert _comes_true(lambda: reader._has_to_go)
        may_be_loaded.set()

        assert (first.result(10), second.result(10)) == (None, None)
        rest.result(10)

    assert read == [] and shelf.given[0].dispose_called
    assert reader.read(_read).text == "Kal subah milte hain."
    assert len(shelf.given) == 2


def test_nobody_waits_longer_than_the_patience_and_the_next_one_finds_it_loaded() -> None:
    loaded, read = threading.Event(), []

    class _OnASlowDisk(_Model):
        def load_model(self) -> None:
            loaded.wait(10)
            super().load_model()

    def noted(name: str) -> Callable[[TranscriptionEngine], TranscriptionResult]:
        return lambda model: read.append(name) or _read(model)

    shelf = _Shelf(_OnASlowDisk())
    reader = SecondReader(shelf, lambda: True, patience=0.2)

    assert reader.read(noted("first")) is None
    loaded.set()
    assert _comes_true(lambda: reader.read(noted("later")))
    assert "first" not in read and len(shelf.given) == 1


def test_a_reading_nobody_needs_any_more_ends_at_once() -> None:
    stuck = threading.Event()

    class _Stuck(_Model):
        def load_model(self) -> None:
            stuck.wait(10)

    started_at = time.monotonic()

    assert SecondReader(_Stuck, lambda: True, patience=60).read(_read, dropped=lambda: True) is None
    assert time.monotonic() - started_at < 5
    stuck.set()


@pytest.mark.parametrize("fails", ["load_model", "transcribe"])
def test_where_it_fails_there_is_no_second_text_and_the_next_recording_gets_a_new_one(fails: str) -> None:
    broken = _Model()

    def fail(*_: object) -> None:
        raise RuntimeError("the graphics driver was reset")

    setattr(broken, fails, fail)
    shelf = _Shelf(broken)
    reader = SecondReader(shelf, lambda: True, patience=10)

    assert reader.read(_read) is None
    assert broken.dispose_called
    assert reader.read(_read).text == "Kal subah milte hain."


def test_when_it_does_not_even_end_well_the_next_recording_still_gets_a_new_one() -> None:
    broken = _Model()
    broken.transcribe = broken.dispose = MagicMock(side_effect=OSError("access violation"))
    reader = SecondReader(_Shelf(broken), lambda: True, patience=10)

    assert reader.read(_read) is None
    assert reader.read(_read).text == "Kal subah milte hain."


def test_its_end_waits_for_what_it_is_reading_and_nothing_is_read_after_that(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(second_reader, "_LAST_READING_SECONDS", 60)
    slow, too_late = _Slow(), []
    shelf = _Shelf(slow)
    reader = SecondReader(shelf, lambda: True, patience=60)

    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(reader.read, _read)
        assert slow.began.wait(10)
        second = pool.submit(reader.read, lambda model: too_late.append(model) or _read(model))
        end = pool.submit(reader.dispose)
        assert _comes_true(lambda: reader._is_over)
        assert not (end.done() or slow.dispose_called)
        slow.may_end.set()

        assert first.result(10).text == "Kal subah milte hain."
        assert second.result(10) is None
        end.result(10)

    assert slow.dispose_called
    assert reader.read(_read) is None
    assert (too_late, len(shelf.given)) == ([], 1)


def test_nobody_is_held_up_for_long_by_its_last_reading_and_it_goes_after_that_by_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(second_reader, "_LAST_READING_SECONDS", 0.05)
    slow = _Slow()
    reader = SecondReader(_Shelf(slow), lambda: True, patience=60)
    assert reader.read(_read, dropped=slow.began.is_set) is None

    reader.dispose()

    assert not slow.dispose_called
    slow.may_end.set()
    assert _comes_true(lambda: slow.dispose_called)


def test_it_makes_room_at_once_and_is_back_for_the_next_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(second_reader, "_LAST_READING_SECONDS", 60)
    shelf = _Shelf()
    reader = SecondReader(shelf, lambda: True, patience=60)

    reader.rest()
    assert reader.read(_read).text == "Kal subah milte hain."
    reader.rest()
    assert shelf.given[0].dispose_called

    assert reader.read(_read).text == "Kal subah milte hain."
    assert len(shelf.given) == 2


def test_a_disk_that_does_not_answer_has_no_second_model() -> None:
    reader = SecondReader(_Shelf(), MagicMock(side_effect=PermissionError("the drive was taken out")), patience=10)

    assert not reader.is_there()
    assert reader.read(_read) is None


def test_where_it_is_not_installed_or_has_no_room_the_first_text_stays() -> None:
    asked = []

    assert SecondReader(lambda: asked.append("for one"), lambda: False, patience=10).read(_read) is None
    assert asked == []
    assert SecondReader(lambda: asked.append("for room"), lambda: True, patience=10).read(_read) is None
    assert asked == ["for room"]


_QWEN = get_model_info("qwen3-asr-1.7b")


def _download(models: Path, repo_id: str, revision: str) -> Path:
    """Puts a model on disk as far as Skryb looks before it loads it."""
    repo = models / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo / "snapshots" / revision
    snapshot.mkdir(parents=True)
    for file in ("config.json", "model.safetensors"):
        (snapshot / file).write_bytes(b"{}")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(revision)
    return snapshot


def _spec(models: Path, repo_id: str, revision: str) -> EngineSpec:
    return EngineSpec("a model", repo_id, "auto", "en", 1, models, revision, hardware_kind="amd_rocm")


@pytest.fixture
def with_avx2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_factory, "native_cpu_dll", lambda engine: Path(f"{engine}_cpu_avx2.dll"))


@pytest.mark.usefixtures("with_avx2")
@pytest.mark.parametrize("build", [_build_native_cohere_engine, _build_cpu_cohere_engine])
def test_cohere_has_qwen_as_its_second_model_as_soon_as_that_is_downloaded(tmp_path: Path, build: EngineBuilder) -> None:
    _download(tmp_path, "example/cohere", "1")
    second = build(_spec(tmp_path, "example/cohere", "1")).second_reader

    assert not second.is_there()
    _download(tmp_path, _QWEN.repo_id, _QWEN.revision)
    assert second.is_there()


def test_on_a_processor_without_avx2_cohere_has_no_second_model_because_qwens_engine_does_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_factory, "native_cpu_dll", {"ct": Path("ct_cpu_sse41.dll")}.get)
    for repo_id, revision in (("example/cohere", "1"), (_QWEN.repo_id, _QWEN.revision)):
        _download(tmp_path, repo_id, revision)

    assert _build_cpu_cohere_engine(_spec(tmp_path, "example/cohere", "1")).second_reader is None


@pytest.mark.usefixtures("with_avx2")
@pytest.mark.parametrize(("build", "seconds"), [(_build_native_cohere_engine, 2.0), (_build_cpu_cohere_engine, 3.0)])
def test_a_text_of_qwen_is_waited_for_2_s_on_a_card_and_3_s_on_the_processor(tmp_path: Path, build: EngineBuilder, seconds: float) -> None:
    _download(tmp_path, "example/cohere", "1")

    assert build(_spec(tmp_path, "example/cohere", "1")).second_reader._patience == seconds


@pytest.mark.parametrize("build", [_build_native_cohere_engine, _build_cpu_cohere_engine])
def test_it_ends_with_cohere(tmp_path: Path, build: EngineBuilder) -> None:
    _download(tmp_path, "example/cohere", "1")
    cohere = build(_spec(tmp_path, "example/cohere", "1"))
    cohere.second_reader = MagicMock()

    cohere.dispose()

    cohere.second_reader.dispose.assert_called_once_with()


@pytest.mark.parametrize(("free", "comes"), [(400_000_000, False), (500_000_000, True), (None, True)])
def test_qwen_only_comes_beside_another_model_where_the_card_has_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free: int | None, comes: bool,
) -> None:
    """An engine from before it could tell doesn't stand in the way."""
    packed = packed_model_path(_download(tmp_path, _QWEN.repo_id, _QWEN.revision))
    packed.parent.mkdir()
    packed.write_bytes(b"weights")
    engine = SimpleNamespace() if free is None else SimpleNamespace(qasr_has_room_for=lambda size: size.value <= free)
    monkeypatch.setattr(native_engine_dll, "open_native_engine", lambda _dll: engine)

    assert (_build_qwen_beside_another(_spec(tmp_path, _QWEN.repo_id, _QWEN.revision)) is not None) is comes


@pytest.mark.parametrize(("free", "comes"), [(2_400_000_000, False), (2_600_000_000, True)])
def test_on_a_processor_qwen_only_comes_where_other_programs_leave_the_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free: int, comes: bool,
) -> None:
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=free)))

    assert (_build_qwen_without_drafts(_spec(tmp_path, _QWEN.repo_id, _QWEN.revision)) is not None) is comes
