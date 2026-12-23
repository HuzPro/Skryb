"""A second model reads what the first is unsure of. It is loaded only for that, gone soon after, and nobody waits long for it."""

import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from skryb.recording.audio_segment import AudioSegment
from skryb.transcription import native_engine_dll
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


@pytest.mark.parametrize("build", [_build_native_cohere_engine, _build_cpu_cohere_engine])
def test_cohere_has_qwen_as_its_second_model_as_soon_as_that_is_downloaded(tmp_path: Path, build: EngineBuilder) -> None:
    _download(tmp_path, "example/cohere", "1")
    second = build(_spec(tmp_path, "example/cohere", "1")).second_reader

    assert not second.is_there()
    _download(tmp_path, _QWEN.repo_id, _QWEN.revision)
    assert second.is_there()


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
