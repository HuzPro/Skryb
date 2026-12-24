"""What a meeting loads, how it shares a model with dictation, and which model writes each line, without torch or a GPU."""

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from skryb.meetings import asr
from skryb.meetings.asr import ONE_SPEAKER_WARNING, MeetingModels
from skryb.people.terms import Term
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.engine_turns import EngineTurns
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.work_ahead import TextSoFar
from tests.meetings.fakes import LevelLabeller

_CLIP = np.full(16000 * 3, 0.2, np.float32)


class FakeQwen(TranscriptionEngine):
    model_name = asr.QWEN3_ASR

    def __init__(self, text: str = "Haan theek hai.") -> None:
        self.text = text
        self.calls: list[tuple[float, str | None, str | None]] = []
        self.loaded = False
        self.disposed = False
        self.hold: threading.Event | None = None

    def load_model(self) -> None:
        self.loaded = True

    def is_model_loaded(self) -> bool:
        return self.loaded

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        raise AssertionError("meetings always pass their prompt")

    def transcribe_prompted(self, audio: AudioSegment, context: str | None, language: str | None) -> TranscriptionResult:
        if self.hold is not None:
            self.hold.wait(5)
        self.calls.append((audio.duration_seconds, context, language))
        return TranscriptionResult(self.text, language or "", 0.0, 0.01)

    def dispose(self) -> None:
        self.disposed = True


class FakeApex:
    """The Roman Urdu model: hands back its lines in order, one per utterance."""

    built: list["FakeApex"] = []
    lines: list[str] = []

    def __init__(self, snapshot: Path) -> None:
        self.snapshot = snapshot
        self.heard: list[float] = []
        FakeApex.built.append(self)

    def transcribe(self, audio: np.ndarray) -> str:
        assert audio.dtype == np.float32 and audio.flags.c_contiguous
        self.heard.append(len(audio) / 16000)
        return FakeApex.lines.pop(0)


class FakeParakeet(TranscriptionEngine):
    model_name = "parakeet-ultra"

    def load_model(self) -> None: ...
    def is_model_loaded(self) -> bool:
        return True

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        return TranscriptionResult("dictated", "en", 1.0, 0.01)

    def dispose(self) -> None: ...


@pytest.fixture(autouse=True)
def no_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asr, "Vad", lambda: LevelLabeller(0.032, speech_only=True))
    monkeypatch.setattr(asr, "Diarizer", lambda snapshot: LevelLabeller(0.01))
    monkeypatch.setattr(asr, "release_gpu", lambda: None)
    monkeypatch.setattr(asr, "gpu_available", lambda: True)
    monkeypatch.setattr(asr, "has_intel_npu", lambda: True)
    monkeypatch.setattr(asr, "CpuDiarizer", _FakeProcessorDiarizer)
    monkeypatch.setattr(asr, "RomanUrduAsr", FakeApex)
    FakeApex.built, FakeApex.lines = [], []


def _qwen_writes_them(_dictation: str) -> str:
    return asr.QWEN3_ASR


def _models(
    dictation: TranscriptionEngine, own: FakeQwen | None = None, language: str = "en", turns: EngineTurns | None = None,
) -> tuple[MeetingModels, list[FakeQwen]]:
    built: list[FakeQwen] = []

    def build(model: str, on_the_processor: bool) -> FakeQwen:
        assert (model, on_the_processor) == (asr.QWEN3_ASR, False)
        built.append(own or FakeQwen("own copy"))
        return built[-1]

    return MeetingModels(
        language=language, dictation_engine=lambda: dictation, turn=(turns or EngineTurns()).meeting, asr_model=_qwen_writes_them,
        build_asr=build, diarizer_snapshot=lambda: Path("snapshot"), roman_urdu_snapshot=lambda: Path("apex"),
    ), built


def test_a_meeting_borrows_dictations_qwen3_asr_instead_of_loading_a_second_copy() -> None:
    dictation = FakeQwen("from the shared model")
    models, built = _models(dictation)

    models.speaker_labeller()
    text = models.transcribe(_CLIP, [Term("Northwind")])

    assert text == "from the shared model"
    assert built == []
    assert dictation.calls == [(3.0, "Names and terms that may come up: Northwind.", "en")]
    models.release()
    assert not dictation.disposed


def test_when_dictation_uses_another_model_the_meeting_loads_its_own_and_unloads_it_at_the_end() -> None:
    models, built = _models(FakeParakeet())

    models.speaker_labeller()
    assert len(built) == 1 and built[0].loaded

    assert models.transcribe(_CLIP, ()) == "own copy"
    models.release()
    assert built[0].disposed


class FakeDraftingQwen(FakeQwen):
    """Like the NPU engine: takes a drafter, and asks it for a draft of each clip."""

    def __init__(self) -> None:
        super().__init__("own copy")
        self.drafter = None
        self.had_a_drafter_when_it_loaded = False
        self.drafts: list[str] = []

    def load_model(self) -> None:
        super().load_model()
        self.had_a_drafter_when_it_loaded = self.drafter is not None

    def transcribe_prompted(self, audio: AudioSegment, context: str | None, language: str | None) -> TranscriptionResult:
        self.drafts.append(self.drafter(audio))
        return super().transcribe_prompted(audio, context, language)


def test_a_meetings_own_npu_engine_drafts_each_clip_with_dictations_engine_in_its_turn() -> None:
    turns = EngineTurns()
    dictation = FakeParakeet()
    dictation.transcribe = lambda audio: (TranscriptionResult("dictated", "en", 1.0, 0.01) if turns._busy else
                                          pytest.fail("drafted outside the meeting's turn"))
    own = FakeDraftingQwen()
    models, _ = _models(dictation, own=own, turns=turns)

    models.speaker_labeller()
    text = models.transcribe(_CLIP, ())

    assert text == "own copy"
    assert own.drafts == ["dictated"]


def test_a_meetings_own_npu_engine_knows_its_drafter_before_it_loads_so_it_loads_none_of_its_own() -> None:
    own = FakeDraftingQwen()
    models, _ = _models(FakeParakeet(), own=own)

    models.speaker_labeller()

    assert own.had_a_drafter_when_it_loaded


@pytest.mark.parametrize("setting", ["en", "ur", "auto", "klingon", "", "AR"])
def test_qwen3_asr_is_asked_for_english_in_every_meeting_but_an_arabic_one(setting: str) -> None:
    dictation = FakeQwen()
    models, _built = _models(dictation, language=setting)
    FakeApex.lines = ["Let's look at the quarterly numbers."]

    models.transcribe(_CLIP, ())

    assert dictation.calls[0][2] == "en"


def test_an_english_meeting_never_loads_the_roman_urdu_model() -> None:
    dictation = FakeQwen("Let's look at the quarterly numbers.")
    models, _built = _models(dictation, language="en")

    models.speaker_labeller()
    text = models.transcribe(_CLIP, ())

    assert text == "Let's look at the quarterly numbers."
    assert FakeApex.built == []


@pytest.mark.parametrize("setting", ["ur", "auto"])
def test_an_urdu_meeting_keeps_the_roman_urdu_line_spelled_the_urdu_way(setting: str) -> None:
    dictation = FakeQwen("should never be asked")
    models, _built = _models(dictation, language=setting)
    FakeApex.lines = ["Vah kah rahe the ki yah free text box basically kaam nahin karta."]

    text = models.transcribe(_CLIP, [Term("Northwind")])

    assert text == "Woh kah rahe the ki yeh free text box basically kaam nahin karta."
    assert dictation.calls == []
    assert FakeApex.built[0].snapshot == Path("apex") and FakeApex.built[0].heard == [3.0]


@pytest.mark.parametrize("apex_line", [
    "So the rota goes into LedgerLine first.",
    "nan",
    " NaN ",
    "",
    "haan haan haan haan haan haan haan",
    "Theek hai.",
])
def test_an_urdu_meeting_hands_english_empty_and_runaway_lines_to_qwen3_asr_with_the_vocabulary(apex_line: str) -> None:
    dictation = FakeQwen("So the rota goes into LedgerLine first.")
    models, _built = _models(dictation, language="ur")
    FakeApex.lines = [apex_line]

    text = models.transcribe(_CLIP, [Term("LedgerLine")])

    assert text == "So the rota goes into LedgerLine first."
    assert dictation.calls == [(3.0, "Names and terms that may come up: LedgerLine.", "en")]


def test_an_urdu_meeting_loads_the_roman_urdu_model_once_at_the_start_and_lets_go_of_it_at_the_end() -> None:
    models, _built = _models(FakeQwen(), language="ur")
    FakeApex.lines = ["Main kal tak woh sheet bhej dunga, theek hai?"] * 3

    models.speaker_labeller()
    for _ in range(3):
        models.transcribe(_CLIP, ())
    assert len(FakeApex.built) == 1
    models.release()

    assert models._roman_urdu is None


@pytest.mark.parametrize(("line", "urdu"), [
    ("Haan theek hai, main kal tak woh sheet bhej dunga.", True),
    ("Aap ka experience kya raha?", True),
    ("Yah sahi hai.", True),  # two Urdu words: the least that counts
    ("Theek hai.", False),  # one is not enough
    ("The main point is that we ship on Friday.", False),
    ("Bachon ko pata hai ke unhein kya karna hai, you know, in the first place.", True),
    ("Pakistan versus wahan par?", False),
    ("nan", False),
    ("NaN", False),
    ("", False),
    ("   ", False),
    ("hai hai hai hai hai hai", False),  # six in a row is a runaway loop
    ("hai hai hai hai hai", True),  # five is still speech
    ("Café naïve résumé, Zoë's ka matlab hai", True),
    ("وہاں پر کیا ہو رہا ہے", False),  # Urdu script has no Roman words to count
])
def test_a_roman_urdu_line_is_kept_only_when_it_reads_as_urdu(line: str, urdu: bool) -> None:
    assert asr.reads_as_urdu(line) is urdu


def test_judging_a_runaway_line_thousands_of_words_long_stays_fast() -> None:
    line = " ".join(["main", "kal", "tak", "woh", "sheet", "bhej", "dunga"] * 700)
    started = time.monotonic()

    assert asr.reads_as_urdu(line)
    assert not asr.reads_as_urdu(line + " theek" * 3000)
    assert time.monotonic() - started < 1.0


def test_a_meeting_clip_waits_while_a_dictation_is_decoding_on_the_shared_model() -> None:
    turns = EngineTurns()
    dictation = FakeQwen()
    models, _built = _models(dictation, turns=turns)
    finished = threading.Event()

    with turns.dictation():
        clip = threading.Thread(target=lambda: (models.transcribe(_CLIP, ()), finished.set()))
        clip.start()
        time.sleep(0.05)
        assert not finished.is_set()
    clip.join(5)
    assert finished.is_set()


def test_a_meeting_with_its_own_copy_never_holds_up_dictation() -> None:
    turns = EngineTurns()
    own = FakeQwen("own copy")
    own.hold = threading.Event()
    models, _built = _models(FakeParakeet(), own=own, turns=turns)
    models.speaker_labeller()
    clip = threading.Thread(target=models.transcribe, args=(_CLIP, ()))
    clip.start()
    time.sleep(0.05)

    started = time.monotonic()
    with turns.dictation():
        waited = time.monotonic() - started
    own.hold.set()
    clip.join(5)

    assert waited < 0.5


class _SteppingQwen(FakeQwen):
    """Like the native engine on a graphics card: it stops between two steps for a dictation."""

    works_ahead = True

    def __init__(self, text: str = "Let's begin.") -> None:
        super().__init__(text)
        self.on_step: Callable[[], object] = lambda: None

    def transcribe_prompted(
        self, audio: AudioSegment, context: str | None, language: str | None, so_far: TextSoFar | None = None,
    ) -> TranscriptionResult:
        self.on_step()
        if so_far is not None and so_far.drop.value:
            return TranscriptionResult("", language or "", 0.0, 0.0)
        return super().transcribe_prompted(audio, context, language)


def test_a_dictation_gets_the_shared_model_in_the_middle_of_a_meetings_line_which_is_finished_afterwards() -> None:
    turns, dictation, log = EngineTurns(), _SteppingQwen("Let's look at the numbers."), []
    models, _ = _models(dictation, turns=turns)

    def dictate() -> None:
        with turns.dictation():
            log.append("dictated")

    def somebody_dictates() -> None:
        log.append("a step of the line")
        if len(log) == 1:
            threading.Thread(target=dictate, daemon=True).start()
            deadline = time.monotonic() + 5
            while not turns._dictations_waiting.value and time.monotonic() < deadline:
                time.sleep(0.001)

    dictation.on_step = somebody_dictates

    assert models.transcribe(_CLIP, ()) == "Let's look at the numbers."
    assert log == ["a step of the line", "dictated", "a step of the line"]


class _LinesQwen(_SteppingQwen):
    """Like the native engine, too: it hears which lines of a file come next."""

    lines_ahead = 15

    def __init__(self, text: str = "Let's begin.") -> None:
        super().__init__(text)
        self.expected: list[list[tuple[float, str | None, str | None]]] = []

    def expect(self, lines: Sequence[tuple[AudioSegment, str | None, str | None]]) -> None:
        self.expected.append([(audio.duration_seconds, context, language) for audio, context, language in lines])


def test_an_engine_that_writes_several_lines_at_once_hears_of_those_that_follow_with_the_names_from_two_seconds_up() -> None:
    dictation, hint = _LinesQwen(), "Names and terms that may come up: Northwind, Ngozi Adébáyọ̀."
    models, _ = _models(dictation)
    assert models.lines_ahead() == 15

    models.expect([np.full(16000, 0.2, np.float32), np.full(32000, 0.2, np.float32)])
    models.transcribe(_CLIP, [Term("Northwind"), Term("Ngozi Adébáyọ̀")])

    assert dictation.expected == [[(3.0, hint, "en"), (1.0, None, "en"), (2.0, hint, "en")]]


@pytest.mark.parametrize(("dictation", "language"), [(FakeQwen(), "en"), (_LinesQwen(), "ur"), (_LinesQwen(), "auto")])
def test_lines_wait_for_no_others_with_an_engine_that_writes_one_at_a_time_or_when_urdu_is_tried_first(
    dictation: FakeQwen, language: str,
) -> None:
    assert _models(dictation, language=language)[0].lines_ahead() == 0


def test_after_a_file_dictations_engine_keeps_none_of_its_lines_nor_their_memory() -> None:
    turns = EngineTurns()
    dictation = _LinesQwen()
    models, _ = _models(dictation, turns=turns)
    models.expect([_CLIP])
    models.transcribe(_CLIP, ())
    expect = dictation.expect
    dictation.expect = lambda lines: expect(lines) if turns._busy else pytest.fail("outside the meeting's turn")

    models.release()

    assert dictation.expected[-1] == [] and not dictation.disposed


def test_a_live_meeting_asks_for_no_turn_on_the_shared_model_once_it_has_ended() -> None:
    turns = EngineTurns()
    models, _ = _models(_LinesQwen(), turns=turns)
    models.transcribe(_CLIP, ())
    turns.close()

    models.release()  # would wait for ever


def test_a_model_picked_for_dictation_in_the_middle_of_a_file_hears_of_every_line_that_waits() -> None:
    engines: list[TranscriptionEngine] = [_LinesQwen("from the first"), FakeParakeet(), _LinesQwen("from the third")]
    own = _LinesQwen("from the meeting's own")
    models = MeetingModels(
        language="en", dictation_engine=lambda: engines[0], turn=EngineTurns().meeting, asr_model=_qwen_writes_them,
        build_asr=lambda **_: own,
        diarizer_snapshot=lambda: Path("snapshot"), roman_urdu_snapshot=lambda: Path("apex"),
    )
    third, texts = engines[2], []
    for behind in (2, 1, 0):
        models.expect([_CLIP] * behind)
        texts.append(models.transcribe(_CLIP, ()))
        engines.pop(0)
        engines.append(third)

    assert texts == ["from the first", "from the meeting's own", "from the third"]
    assert [len(lines) for lines in (own.expected[-1], third.expected[-1])] == [2, 1]
    models.release()
    assert own.disposed and not third.disposed


class _FakeProcessorDiarizer(LevelLabeller, asr.CpuDiarizer):
    def __init__(self, snapshot: Path, finished: bool = False) -> None:
        super().__init__(0.01)
        self.snapshot, self.finished, self.disposed = snapshot, finished, False

    def dispose(self) -> None:
        self.disposed = True


class _FakeNpuDiarizer(LevelLabeller):
    def __init__(self, snapshot: Path, finished: bool = False, device: str = "NPU", fail: bool = False) -> None:
        if fail:
            raise RuntimeError("the NPU driver is too old")
        super().__init__(0.01)
        self.snapshot, self.finished, self.device, self.disposed = snapshot, finished, device, False

    def dispose(self) -> None:
        self.disposed = True


def test_without_a_gpu_the_npu_diarizer_tells_the_speakers_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asr, "gpu_available", lambda: False)
    monkeypatch.setattr(asr, "OpenVinoDiarizer", _FakeNpuDiarizer)
    models, _built = _models(FakeQwen())

    labeller, warning = models.speaker_labeller()

    assert isinstance(labeller, _FakeNpuDiarizer) and labeller.snapshot == Path("snapshot")
    assert warning is None
    models.release()
    assert labeller.disposed


@pytest.mark.parametrize("npu", [
    lambda *given: _FakeNpuDiarizer(*given, fail=True),
    lambda *given: _FakeNpuDiarizer(*given, device="CPU"),
    None,
], ids=["one that fails", "one that refuses", "none"])
def test_without_a_gpu_or_a_working_npu_the_processor_tells_the_speakers_apart(monkeypatch: pytest.MonkeyPatch, npu) -> None:
    monkeypatch.setattr(asr, "gpu_available", lambda: False)
    monkeypatch.setattr(asr, "has_intel_npu", lambda: npu is not None)
    monkeypatch.setattr(asr, "OpenVinoDiarizer", npu or (lambda *_: pytest.fail("prepared the NPU's files on a PC without one")))
    models, _built = _models(FakeQwen())

    labeller, warning = models.speaker_labeller(finished=True)

    assert isinstance(labeller, _FakeProcessorDiarizer)
    assert (labeller.snapshot, labeller.finished, warning) == (Path("snapshot"), True, None)
    models.release()
    assert labeller.disposed


def test_on_a_processor_the_engine_cannot_use_voices_are_not_told_apart_and_the_window_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_given: object) -> None:
        raise OSError("Skryb's fast engine needs a newer processor, or part of Skryb is missing.")

    monkeypatch.setattr(asr, "gpu_available", lambda: False)
    monkeypatch.setattr(asr, "has_intel_npu", lambda: False)
    monkeypatch.setattr(asr, "CpuDiarizer", refuse)
    models, _built = _models(FakeQwen())

    labeller, warning = models.speaker_labeller()

    assert labeller.frame_seconds == 0.032
    assert warning == ONE_SPEAKER_WARNING
    models.release()


def test_hearing_speech_and_ending_a_meeting_never_load_pytorch() -> None:
    import subprocess
    import sys

    probe = (
        "import sys, numpy; from skryb.meetings.models import Vad, release_gpu;"
        "Vad().push(numpy.zeros(16000, numpy.float32)); release_gpu();"
        "print('torch' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "False"


class _FakeNativeDiarizer(LevelLabeller):
    def __init__(self, snapshot: Path, dll: Path | None = None, finished: bool = False, fail: bool = False) -> None:
        if fail:
            raise asr.TranscriptionError("hipMalloc: out of memory")
        super().__init__(0.01)
        self.snapshot, self.dll, self.finished, self.disposed = snapshot, dll, finished, False

    def dispose(self) -> None:
        self.disposed = True


def test_on_an_rx_9060_xt_the_native_diarizer_tells_the_speakers_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asr, "NativeDiarizer", _FakeNativeDiarizer)
    monkeypatch.setattr(asr, "gpu_available", lambda: pytest.fail("the GPU check imports torch"))
    models, _built = _models(FakeQwen())
    models._native_diarizer = lambda: Path("nd.dll")

    labeller, warning = models.speaker_labeller()

    assert isinstance(labeller, _FakeNativeDiarizer) and labeller.snapshot == Path("snapshot")
    assert labeller.dll == Path("nd.dll")
    assert warning is None


@pytest.mark.parametrize("finished", [True, False])
@pytest.mark.parametrize("dll", [Path("nd.dll"), None], ids=["graphics card", "NPU"])
def test_the_diarizer_is_told_whether_the_recording_is_finished(
    monkeypatch: pytest.MonkeyPatch, dll: Path | None, finished: bool,
) -> None:
    monkeypatch.setattr(asr, "NativeDiarizer", _FakeNativeDiarizer)
    monkeypatch.setattr(asr, "OpenVinoDiarizer", _FakeNpuDiarizer)
    monkeypatch.setattr(asr, "gpu_available", lambda: False)
    models, _built = _models(FakeQwen())
    models._native_diarizer = lambda: dll

    labeller, _ = models.speaker_labeller(finished=finished)

    assert labeller.finished is finished


def test_a_native_diarizer_that_fails_to_load_leaves_the_pytorch_one_to_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asr, "NativeDiarizer", lambda *given: _FakeNativeDiarizer(*given, fail=True))
    models, _built = _models(FakeQwen())
    models._native_diarizer = lambda: Path("nd.dll")

    labeller, warning = models.speaker_labeller()

    assert not isinstance(labeller, _FakeNativeDiarizer) and labeller.frame_seconds == 0.01
    assert warning is None


@pytest.mark.parametrize("native", [Path("nd.dll"), None], ids=["a new card", "a card that only PyTorch runs on"])
def test_on_a_card_that_is_full_or_has_stopped_answering_the_processor_tells_the_speakers_apart(
    monkeypatch: pytest.MonkeyPatch, native: Path | None,
) -> None:
    def refuse(_snapshot: Path) -> None:
        raise RuntimeError("CUDA error: unspecified launch failure")

    monkeypatch.setattr(asr, "NativeDiarizer", lambda *given: _FakeNativeDiarizer(*given, fail=True))
    monkeypatch.setattr(asr, "Diarizer", refuse)
    monkeypatch.setattr(asr, "has_intel_npu", lambda: False)
    models, _built = _models(FakeQwen())
    models._native_diarizer = lambda: native

    labeller, warning = models.speaker_labeller()

    assert isinstance(labeller, _FakeProcessorDiarizer) and warning is None


def test_the_native_diarizer_lets_go_of_the_gpu_when_the_meeting_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asr, "NativeDiarizer", _FakeNativeDiarizer)
    models, _built = _models(FakeQwen())
    models._native_diarizer = lambda: Path("nd.dll")
    labeller, _ = models.speaker_labeller()

    models.release()

    assert labeller.disposed


@pytest.mark.parametrize(("kind", "gfx_arch", "installed", "chosen"), [
    ("amd_rocm", "gfx1200", True, "nd.dll"),
    ("amd_rocm", "gfx1036", True, None),
    ("amd_rocm", "gfx1200", False, None),
    ("nvidia_cuda", "sm_120", True, "nd_cuda.dll"),
    ("nvidia_cuda", "sm_86", True, "nd_cuda.dll"),
    ("nvidia_cuda", "sm_52", True, None),
    ("nvidia_cuda", "sm_120", False, None),
])
def test_the_native_diarizer_runs_on_a_card_it_has_code_for_when_its_dll_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, gfx_arch: str, installed: bool, chosen: str | None,
) -> None:
    from skryb.transcription.engine_types import HardwareProfile
    from tests.fakes.hardware import FakeHardwareDetector

    def installed_dll(cuda: bool = False) -> Path | None:
        return tmp_path / ("nd_cuda.dll" if cuda else "nd.dll") if installed else None

    monkeypatch.setattr(asr, "native_diarizer_dll", installed_dll)
    detector = FakeHardwareDetector(HardwareProfile(kind=kind, device_name="GPU", gfx_arch=gfx_arch))

    assert asr.native_diarizer_for(detector) == (None if chosen is None else tmp_path / chosen)


def test_an_arabic_meeting_is_written_on_the_processor_beside_a_card_that_skrybs_own_engine_doesnt_know(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from skryb.core.paths import AppPaths
    from skryb.transcription import engine_factory
    from skryb.transcription.engine_types import HardwareProfile
    from skryb.transcription.openvino_jais_asr_adapter import OpenVinoJaisAsrAdapter
    from tests.fakes.hardware import FakeHardwareDetector
    from tests.fakes.licensing import AllowAllLicensePolicy

    monkeypatch.setattr(engine_factory, "FOR_THIS_PYTHON", True)
    card = FakeHardwareDetector(HardwareProfile("nvidia_cuda", "NVIDIA GeForce GTX 970", "sm_52"))

    engine = asr.build_meeting_asr(
        AppPaths(base=tmp_path), engine_factory.build_engine_registry(), card, AllowAllLicensePolicy(), model=asr.JAIS_ASR,
    )

    assert isinstance(engine, OpenVinoJaisAsrAdapter)


class _FakeNpuApex(FakeApex):
    def __init__(self, snapshot: Path) -> None:
        super().__init__(snapshot)
        self.disposed = False

    def dispose(self) -> None:
        self.disposed = True


def _without_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asr, "gpu_available", lambda: False)
    monkeypatch.setattr(asr, "OpenVinoDiarizer", _FakeNpuDiarizer)


def test_without_a_gpu_an_urdu_meeting_runs_the_roman_urdu_model_on_the_npu_and_lets_go_of_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _without_a_gpu(monkeypatch)
    monkeypatch.setattr(asr, "NpuRomanUrduAsr", _FakeNpuApex)
    monkeypatch.setattr(asr, "RomanUrduAsr", lambda snapshot: pytest.fail("loaded PyTorch's copy"))
    FakeApex.lines = ["Haan theek hai, kal milte hain."]
    models, _built = _models(FakeQwen(), language="ur")

    models.speaker_labeller()
    models.transcribe(_CLIP, ())
    npu = FakeApex.built[0]
    models.release()

    assert isinstance(npu, _FakeNpuApex) and npu.heard == [3.0] and npu.disposed


def test_a_meeting_lets_go_of_every_model_and_ends_although_each_of_them_fails_at_that(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, fake in (("NativeDiarizer", _FakeNativeDiarizer), ("RomanUrduAsr", _FakeNpuApex), ("NpuRomanUrduAsr", _FakeNpuApex)):
        monkeypatch.setattr(asr, name, fake)
    FakeApex.lines = ["So the rota goes into LedgerLine first."] * 2
    dictation, own, tried = _LinesQwen(), FakeQwen("own copy"), []
    models, _ = _models(dictation, own=own, language="ur")
    models._native_diarizer = lambda: Path("nd.dll")
    labeller, _ = models.speaker_labeller()
    models.expect([_CLIP])
    models.transcribe(_CLIP, ())
    models._dictation_engine = FakeParakeet
    models.transcribe(_CLIP, ())

    def failing(what: str) -> Callable[..., None]:
        def let_go(*_: object) -> None:
            tried.append(what)
            raise RuntimeError("hipStreamSynchronize(s): the graphics driver was reset")

        return let_go

    labeller.dispose, FakeApex.built[0].dispose = failing("the speaker labels"), failing("the Urdu model")
    dictation.expect, own.dispose = failing("the lines dictation's model had"), failing("its own copy")
    monkeypatch.setattr(asr, "release_gpu", failing("PyTorch's memory"))

    models.release()

    assert tried == ["the speaker labels", "the Urdu model", "the lines dictation's model had", "its own copy", "PyTorch's memory"]


def test_a_roman_urdu_model_that_fails_on_the_npu_runs_on_pytorch_instead(monkeypatch: pytest.MonkeyPatch) -> None:
    _without_a_gpu(monkeypatch)

    def refuse(snapshot: Path) -> None:
        raise RuntimeError("NPU compiler crashed")

    monkeypatch.setattr(asr, "NpuRomanUrduAsr", refuse)
    FakeApex.lines = ["Haan theek hai, kal milte hain."]
    models, _built = _models(FakeQwen(), language="ur")

    models.speaker_labeller()

    assert len(FakeApex.built) == 1 and type(FakeApex.built[0]) is FakeApex


def test_an_arabic_meeting_asks_qwen3_asr_for_arabic_and_never_loads_the_roman_urdu_model() -> None:
    dictation = FakeQwen("خلنا نراجع الـ budget قبل الاجتماع.")
    models, _built = _models(dictation, language="ar")
    FakeApex.built.clear()

    models.speaker_labeller()
    texts = [models.transcribe(_CLIP, [Term("Northwind")]) for _ in range(3)]

    assert texts == ["خلنا نراجع الـ budget قبل الاجتماع."] * 3
    assert [call[2] for call in dictation.calls] == ["ar"] * 3
    assert FakeApex.built == []


def test_an_arabic_meeting_asks_its_own_qwen3_asr_for_arabic_when_dictation_uses_another_model() -> None:
    own = FakeQwen("الوقت ضيق.")
    models, built = _models(FakeParakeet(), own=own, language="ar")

    models.speaker_labeller()
    models.transcribe(_CLIP, ())

    assert built == [own] and own.calls[0][2] == "ar"


class _ScriptedQwen(FakeQwen):
    """Returns a scripted sequence of transcripts from Qwen3-ASR."""

    def __init__(self, texts: list[str]) -> None:
        super().__init__()
        self._texts = list(texts)

    def transcribe_prompted(self, audio: AudioSegment, context: str | None, language: str | None) -> TranscriptionResult:
        self.text = self._texts.pop(0)
        return super().transcribe_prompted(audio, context, language)


def test_an_english_meeting_lazily_loads_apex_on_urdu_and_promotes_after_two_confirmed_turns() -> None:
    dictation = _ScriptedQwen([
        "Let's check the quarterly numbers.",
        "Vah keh rahe the ke kal meeting hai.",
        "Sounds good, send the deck over.",
        "Main kal tak woh sheet bhej dunga.",
        "Sure, let's ship it on Friday.",
    ])
    models, _built = _models(dictation, language="en")
    FakeApex.lines = [
        "Vah kah rahe the ki kal meeting hai.",
        "Main kal tak vah sheet bhej dunga.",
        "Achchha, kyonki hum pahle bhi yeh kar chuke hain.",
        "Sure, let's ship it on Friday.",
    ]

    models.speaker_labeller()
    assert FakeApex.built == []

    # Turn 1: pure English stays Qwen-only, zero Apex load.
    assert models.transcribe(_CLIP, ()) == "Let's check the quarterly numbers."
    assert FakeApex.built == []

    # Turn 2: first Urdu turn lazily loads Apex and re-transcribes with Urdu spelling.
    assert models.transcribe(_CLIP, ()) == "Woh kah rahe the ki kal meeting hai."
    assert len(FakeApex.built) == 1

    # Turn 3: still Qwen-first after only 1 Urdu turn, so English skips Apex.
    assert models.transcribe(_CLIP, ()) == "Sounds good, send the deck over."
    assert len(FakeApex.built[0].heard) == 1

    # Turn 4: second confirmed Urdu turn promotes the rest of the meeting to Apex-first.
    assert models.transcribe(_CLIP, ()) == "Main kal tak woh sheet bhej dunga."
    assert len(FakeApex.built[0].heard) == 2

    # Turn 5: now Apex-first, so Urdu does not even call Qwen3-ASR.
    qwen_calls_before = len(dictation.calls)
    assert models.transcribe(_CLIP, ()) == "Acha, kyunke hum pehle bhi yeh kar chuke hain."
    assert len(dictation.calls) == qwen_calls_before

    # Turn 6: Apex-first falls back to Qwen3-ASR with vocabulary hints on English turns.
    assert models.transcribe(_CLIP, [Term("Northwind")]) == "Sure, let's ship it on Friday."
    assert dictation.calls[-1] == (3.0, "Names and terms that may come up: Northwind.", "en")

    models.release()
    assert models._roman_urdu is None


def test_an_english_meeting_without_apex_installed_stays_on_qwen_without_downloading(tmp_path: Path) -> None:
    dictation = _ScriptedQwen([
        "हम काम कर रहे हैं।",
        "Main kal tak woh sheet bhej dunga.",
    ])
    checked = 0

    def missing_snapshot() -> Path:
        nonlocal checked
        checked += 1
        return asr.roman_urdu_snapshot(tmp_path)

    models = MeetingModels(
        language="en", dictation_engine=lambda: dictation, turn=EngineTurns().meeting, asr_model=_qwen_writes_them,
        build_asr=lambda **_: FakeQwen(), diarizer_snapshot=lambda: Path("snapshot"),
        roman_urdu_snapshot=missing_snapshot,
    )

    assert models.transcribe(_CLIP, ()) == "hum kaam kar rahe hain."
    assert models.transcribe(_CLIP, ()) == "Main kal tak woh sheet bhej dunga."
    assert FakeApex.built == []
    assert checked == 1  # checked once on disk, then cached as unavailable


def test_an_english_meeting_ignores_an_incomplete_apex_snapshot_on_disk(tmp_path: Path) -> None:
    repo_dir = tmp_path / f"models--{asr.ROMAN_URDU.repo_id.replace('/', '--')}"
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text(asr.ROMAN_URDU.revision, encoding="utf-8")
    (repo_dir / "snapshots" / asr.ROMAN_URDU.revision).mkdir(parents=True)  # no config or weights

    dictation = FakeQwen("Main kal tak woh sheet bhej dunga.")
    models = MeetingModels(
        language="en", dictation_engine=lambda: dictation, turn=EngineTurns().meeting, asr_model=_qwen_writes_them,
        build_asr=lambda **_: FakeQwen(), diarizer_snapshot=lambda: Path("snapshot"),
        roman_urdu_snapshot=lambda: asr.roman_urdu_snapshot(tmp_path),
    )

    assert models.transcribe(_CLIP, ()) == "Main kal tak woh sheet bhej dunga."
    assert FakeApex.built == []


def test_a_false_positive_where_apex_hears_english_does_not_promote_an_english_meeting() -> None:
    dictation = _ScriptedQwen([
        "The main par value is fine.",
        "Another main par check.",
        "Regular English line.",
    ])
    models, _built = _models(dictation, language="en")
    FakeApex.lines = ["nan", "Another market check."]

    assert models.transcribe(_CLIP, ()) == "The main par value is fine."
    assert models.transcribe(_CLIP, ()) == "Another main par check."
    assert models.transcribe(_CLIP, ()) == "Regular English line."
    assert not models._urdu
    assert len(FakeApex.built) == 1 and len(FakeApex.built[0].heard) == 2


def test_a_lazy_apex_load_failure_keeps_an_english_meeting_running_on_qwen(monkeypatch: pytest.MonkeyPatch) -> None:
    def oom(snapshot: Path) -> None:
        raise RuntimeError("out of GPU memory")

    monkeypatch.setattr(asr, "RomanUrduAsr", oom)
    dictation = FakeQwen("Main kal tak woh sheet bhej dunga.")
    models, _built = _models(dictation, language="en")

    assert models.transcribe(_CLIP, ()) == "Main kal tak woh sheet bhej dunga."
    assert models.transcribe(_CLIP, ()) == "Main kal tak woh sheet bhej dunga."
    assert not models._urdu


def test_an_arabic_meeting_never_triggers_lazy_apex_even_on_roman_urdu_words() -> None:
    dictation = FakeQwen("Main kal tak woh sheet bhej dunga.")
    models, _built = _models(dictation, language="ar")

    models.speaker_labeller()
    assert models.transcribe(_CLIP, ()) == "Main kal tak woh sheet bhej dunga."
    assert FakeApex.built == []
