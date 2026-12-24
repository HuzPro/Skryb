"""Voice notes come several at a time: the Urdu model stays for the next one, and goes as soon as its memory is needed."""

import gc
import threading
import weakref
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import skryb.meetings.asr as asr
import skryb.meetings.models as models
from skryb.meetings.asr import MeetingModels
from skryb.meetings.models import KeptUrduModel
from skryb.transcription.engine_turns import EngineTurns
from tests.meetings.fakes import LevelLabeller
from tests.meetings.test_asr import FakeQwen

VOICE_NOTE = np.full(3 * 16000, 0.1, np.float32)
URDU = "Kal subah nau baje tak bhej dena, theek hai na."


class Urdu:
    """Stands in for the model on the graphics card."""

    loads = 0

    def __init__(self, _snapshot: Path) -> None:
        Urdu.loads += 1

    def transcribe(self, _audio: np.ndarray) -> str:
        return URDU


@pytest.fixture(autouse=True)
def graphics_card(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What happened to the memory: a note for each time it was given back."""
    given_back: list[str] = []
    monkeypatch.setattr(asr, "Vad", lambda: LevelLabeller(0.032, speech_only=True))
    monkeypatch.setattr(asr, "Diarizer", lambda snapshot: LevelLabeller(0.01))
    monkeypatch.setattr(asr, "gpu_available", lambda: True)
    monkeypatch.setattr(asr, "release_gpu", lambda: None)
    monkeypatch.setattr(models, "release_gpu", lambda: given_back.append("given back"))
    monkeypatch.setattr(asr, "RomanUrduAsr", Urdu)
    Urdu.loads = 0
    return given_back


@pytest.fixture
def kept() -> Iterator[KeptUrduModel]:
    built = KeptUrduModel()
    yield built
    built.let_go()


def _models(kept: KeptUrduModel, language: str = "ur") -> MeetingModels:
    return MeetingModels(
        language=language, dictation_engine=lambda: FakeQwen("Haan theek hai, main kal aata hoon aur bhej deta hoon."),
        turn=EngineTurns().meeting, asr_model=lambda _dictation: FakeQwen.model_name, build_asr=lambda **_: FakeQwen(),
        diarizer_snapshot=lambda: Path("diarizer"), roman_urdu_snapshot=lambda: Path("urdu"), kept_urdu=kept,
    )


def _transcribe(kept: KeptUrduModel, language: str = "ur", live: bool = False) -> str:
    meeting = _models(kept, language)
    meeting.speaker_labeller(finished=not live)
    try:
        return meeting.transcribe(VOICE_NOTE, ())
    finally:
        meeting.release()


@pytest.mark.parametrize("language", ["ur", "auto", "en"])
def test_five_urdu_voice_notes_one_after_another_load_the_model_once(kept: KeptUrduModel, language: str) -> None:
    lines = [_transcribe(kept, language) for _ in range(5)]

    assert Urdu.loads == 1
    assert len(set(lines)) == 1 and "bhej" in lines[0]


def test_it_goes_after_its_quiet_minutes_and_its_memory_with_it(graphics_card: list[str]) -> None:
    kept = KeptUrduModel(seconds=0.05)
    model = Urdu(Path("urdu"))
    gone = threading.Event()
    weakref.finalize(model, gone.set)
    kept.keep(model)  # type: ignore[arg-type]
    del model

    assert gone.wait(5)
    for _ in range(100):
        if graphics_card:
            break
        threading.Event().wait(0.01)
    assert graphics_card == ["given back"] and kept.take() is None


def test_the_next_voice_note_starts_the_quiet_minutes_again() -> None:
    kept = KeptUrduModel(seconds=0.3)
    model = Urdu(Path("urdu"))
    for _ in range(4):
        kept.keep(model)  # type: ignore[arg-type]
        threading.Event().wait(0.15)
        assert kept.take() is model


@pytest.mark.parametrize(("language", "live"), [("en", True), ("ar", True), ("ar", False)])
def test_a_meeting_or_file_that_has_no_use_for_it_gets_its_memory_before_loading_anything(
    kept: KeptUrduModel, graphics_card: list[str], monkeypatch: pytest.MonkeyPatch, language: str, live: bool,
) -> None:
    _transcribe(kept)
    loading: list[list[str]] = []
    monkeypatch.setattr(asr, "Diarizer", lambda snapshot: loading.append(list(graphics_card)) or LevelLabeller(0.01))

    _models(kept, language).speaker_labeller(finished=not live)

    assert loading == [["given back"]] and kept.take() is None


def test_a_live_urdu_meeting_takes_it_over_and_keeps_nothing_when_it_ends(kept: KeptUrduModel) -> None:
    _transcribe(kept)

    _transcribe(kept, live=True)

    assert Urdu.loads == 1 and kept.take() is None


def test_without_a_graphics_card_it_goes_with_the_file_as_it_would_fill_the_computers_memory(
    kept: KeptUrduModel, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(asr, "gpu_available", lambda: False)
    monkeypatch.setattr(asr.importlib.util, "find_spec", lambda _name: None)

    _transcribe(kept)

    assert kept.take() is None


def test_a_graphics_card_in_trouble_does_not_stop_the_dictation_that_waits_for_the_room(
    kept: KeptUrduModel, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def in_trouble() -> None:
        raise RuntimeError("HIP error: the device was lost")

    monkeypatch.setattr(models, "release_gpu", in_trouble)
    kept.keep(Urdu(Path("urdu")))  # type: ignore[arg-type]

    kept.let_go()

    gc.collect()
    assert kept.take() is None
