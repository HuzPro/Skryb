"""Meetings written down by a Cohere model: dictation's own, shared, or one the meeting loads. Without weights or a GPU."""

import ctypes
import itertools
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from skryb.core.exceptions import ConfigurationError, GpuEngineError, ModelReloadError
from skryb.core.paths import AppPaths
from skryb.downloads.failure import in_words
from skryb.meetings import asr
from skryb.meetings.asr import ONE_SPEAKER_WARNING, MeetingModels, build_meeting_asr
from skryb.people.hints import read_again
from skryb.people.terms import Term
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.engine_registry import EngineRegistry, EngineSpec
from skryb.transcription.engine_turns import EngineTurns
from skryb.transcription.engine_types import EngineDescriptor, HardwareProfile
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.second_reader import SecondReader
from skryb.transcription.work_ahead import TextSoFar
from tests.fakes.hardware import FakeHardwareDetector
from tests.fakes.licensing import AllowAllLicensePolicy
from tests.meetings.fakes import LevelLabeller
from tests.meetings.test_asr import FakeApex, FakeParakeet, FakeQwen, _FakeNativeDiarizer
from tests.meetings.test_file_session import Rig, _two_people
from tests.transcription.test_native_cohere_adapter import _loaded, _speech, card, packed  # noqa: F401

BIG, NANO, QWEN, JAIS = "cohere-transcribe-2.0", "cohere-transcribe-2.0-nano", "qwen3-asr-1.7b", "jais-asr"
_CLIP = np.full(16000 * 3, 0.2, np.float32)
_FULL = GpuEngineError("Qwen3-ASR didn't start on your graphics card. hipMalloc: out of memory")
_TOOK_OVER = (
    "Your graphics card couldn't run the model, so your processor took over. "
    "There isn't enough graphics memory. Close a game or another program that uses it, then try again."
)
_FINE = ("Let's look at the quarterly numbers.", -0.03, 20)  # a line, how likely Cohere finds it, and its pieces
_MADE_UP = ("Cull suba no budget take bridge day now.", -0.4, 20)  # what it makes of a sentence in Urdu
_IN_URDU = "Main kal tak woh sheet bhej dunga."
_IN_ARABIC_LETTERS = ("مين كل تك وه شيت بهيج دونغا.", -0.1, 12)


class FakeCohere(TranscriptionEngine):
    """Writes one line after the other, and the last one again and again."""

    works_ahead = True

    def __init__(self, *lines: tuple[str, float, int] | str, model: str = NANO, language: str = "en") -> None:
        self.model_name, self._writes_in = model, language
        self._lines = [line if isinstance(line, tuple) else (line, *_FINE[1:]) for line in lines or (_FINE,)]
        self.names: list[str] = []
        self.language: str | None = None
        self.told: list[tuple[list[str], str | None]] = []  # the names and the language it had for each line
        self.known: list[TextSoFar | None] = []
        self.loaded = self.disposed = False
        self.before_it_writes: Callable[[TextSoFar | None], object] = lambda _so_far: None

    def load_model(self) -> None:
        self.loaded = True

    def is_model_loaded(self) -> bool:
        return self.loaded

    def set_hotwords(self, words: Sequence[str]) -> None:
        self.names = list(words)

    def set_language(self, language: str | None) -> None:
        self.language = language

    def transcribe(self, audio: AudioSegment, so_far: TextSoFar | None = None) -> TranscriptionResult:
        self.known.append(so_far)
        self.before_it_writes(so_far)
        if so_far is not None and so_far.drop.value:
            return TranscriptionResult("", self._writes_in, 0.0, 0.0)
        self.told.append((self.names, self.language))
        text, log_chance, pieces = self._lines.pop(0) if len(self._lines) > 1 else self._lines[0]
        return TranscriptionResult(text, self._writes_in, 0.995, 0.0, log_chance=log_chance, pieces=pieces)

    def dispose(self) -> None:
        self.disposed = True


class _ReadsAgain(FakeQwen):
    """Qwen3-ASR as the second reader: it is told when nobody waits for its text any more."""

    hears = ""

    def transcribe_prompted(
        self, audio: AudioSegment, context: str | None, language: str | None, so_far: TextSoFar | None = None,
    ) -> TranscriptionResult:
        return replace(super().transcribe_prompted(audio, context, language), language=language or self.hears)


class _SlowQwen(FakeQwen):
    """Reads what it hears first until nobody waits for that any more, or for 30 s, and the rest at once."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.reads = threading.Event()

    def transcribe_prompted(
        self, audio: AudioSegment, context: str | None, language: str | None, so_far: TextSoFar | None = None,
    ) -> TranscriptionResult:
        result, until = super().transcribe_prompted(audio, context, language), time.monotonic() + 30
        self.reads.set()
        while len(self.calls) == 1 and not so_far.drop.value and time.monotonic() < until:
            time.sleep(0.005)
        return result


@pytest.fixture(autouse=True)
def no_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asr, "NativeDiarizer", _FakeNativeDiarizer)
    monkeypatch.setattr(asr, "Vad", lambda: LevelLabeller(0.032, speech_only=True))
    monkeypatch.setattr(asr, "release_gpu", lambda: None)
    monkeypatch.setattr(asr, "gpu_available", lambda: True)
    monkeypatch.setattr(asr, "RomanUrduAsr", FakeApex)
    FakeApex.built, FakeApex.lines = [], []


def _dictations_model_or_qwen(dictation: str) -> str:
    return dictation if dictation in (BIG, NANO) else QWEN


class Meeting:
    """The models of one meeting beside a *dictation* engine. Its own, if it asks for any, come from *own* in their order."""

    def __init__(
        self, dictation: TranscriptionEngine, *own: TranscriptionEngine, language: str = "en", urdu_model: bool = True,
        asr_model: Callable[[str], str] = _dictations_model_or_qwen, turn: object = None,
    ) -> None:
        self.dictation, self._own, self.built = dictation, list(own), []
        self.models = MeetingModels(
            language=language, dictation_engine=lambda: self.dictation, turn=turn or EngineTurns().meeting, asr_model=asr_model,
            build_asr=self._build, diarizer_snapshot=lambda: Path("snapshot"),
            roman_urdu_snapshot=lambda: Path("apex") if urdu_model else asr.roman_urdu_snapshot(Path("nowhere")),
            native_diarizer=lambda: Path("nd.dll"),
        )

    def _build(self, model: str, on_the_processor: bool) -> TranscriptionEngine:
        self.built.append((model, "processor" if on_the_processor else "card"))
        return self._own.pop(0)

    def write(self, *names: str) -> str:
        return self.models.transcribe(_CLIP, [Term(name) for name in names])


# -- one model for dictation and meetings -------------------------------------------


@pytest.mark.parametrize("model", [BIG, NANO])
@pytest.mark.parametrize("language", ["en", "ur", "auto", "ar"])
def test_a_meeting_borrows_dictations_cohere_model_and_loads_none_of_its_own(model: str, language: str) -> None:
    meeting = Meeting(FakeCohere("Bake Board first, then the seed swap.", model=model), language=language)
    FakeApex.lines = ["Bake Board first."]

    _labeller, warning = meeting.models.speaker_labeller()

    assert meeting.write("Bake Board") == "Bake Board first, then the seed swap."
    assert meeting.built == [] and warning is None
    meeting.models.release()
    assert not meeting.dictation.disposed


def test_each_line_is_written_with_the_names_of_the_meeting_although_a_dictation_had_others_in_between() -> None:
    cohere = FakeCohere()
    meeting = Meeting(cohere)

    meeting.write("Northwind", "Ngozi Adébáyọ̀")
    cohere.set_hotwords(["Zürich"])
    cohere.set_language("de")
    meeting.write("Northwind", "Ngozi Adébáyọ̀")

    assert cohere.told == [(["Northwind", "Ngozi Adébáyọ̀"], "en")] * 2


def test_picking_another_model_for_dictation_in_the_middle_of_a_meeting_loads_a_copy_only_where_the_new_one_cant_write_it() -> None:
    own = FakeQwen("From the meeting's own.")
    meeting = Meeting(FakeCohere("From Nano."), own)
    texts = []

    for engine in (meeting.dictation, FakeQwen("From Qwen."), FakeCohere("From the big one.", model=BIG), FakeParakeet(), FakeCohere("From Nano.")):
        meeting.dictation = engine
        texts.append(meeting.write())

    assert texts == ["From Nano.", "From Qwen.", "From the big one.", "From the meeting's own.", "From Nano."]
    assert meeting.built == [(QWEN, "card")]


def test_the_meetings_own_copy_goes_as_soon_as_dictation_has_a_model_that_can_write_it_and_that_one_says_how_many_lines_it_takes() -> None:
    own, another = FakeQwen("From its own."), FakeQwen("From another one.")
    meeting = Meeting(FakeParakeet(), own, another)
    assert (meeting.write(), own.disposed, meeting.models.lines_ahead()) == ("From its own.", False, 0)

    meeting.dictation = _AtOnce("From Nano.")
    assert (meeting.write(), own.disposed, meeting.models.lines_ahead()) == ("From Nano.", True, 15)

    meeting.dictation = FakeParakeet()
    assert (meeting.write(), another.disposed) == ("From another one.", False)


def test_a_line_that_a_dictation_cut_short_is_begun_anew_when_another_model_is_there_afterwards() -> None:
    waiting = ctypes.c_int(0)

    @contextmanager
    def turn() -> Iterator[ctypes.c_int]:
        waiting.value = 0
        yield waiting

    def stop_for_a_dictation_and_another_model(so_far: TextSoFar) -> None:
        so_far.guesses[0] = [151_000]  # a token the other model doesn't have
        waiting.value = 1
        meeting.dictation = other

    first, other = FakeCohere(), FakeCohere("From the big one.", model=BIG)
    first.before_it_writes = stop_for_a_dictation_and_another_model
    meeting = Meeting(first, turn=turn)

    assert meeting.write() == "From the big one."
    assert other.known[0] is not first.known[0] and other.known[0].guesses == {}


def test_a_line_that_a_dictation_cut_short_goes_on_from_there_with_the_same_model() -> None:
    waiting = ctypes.c_int(0)

    @contextmanager
    def turn() -> Iterator[ctypes.c_int]:
        waiting.value = 0
        yield waiting

    cohere = FakeCohere()
    cohere.before_it_writes = lambda _so_far: setattr(waiting, "value", int(len(cohere.known) == 1))

    assert Meeting(cohere, turn=turn).write() == _FINE[0]
    assert len(cohere.known) == 2 and cohere.known[0] is cohere.known[1]


@pytest.mark.usefixtures("card", "packed")
def test_each_line_of_a_file_comes_out_as_it_does_alone_although_dictations_with_other_names_come_in_between(tmp_path: Path) -> None:
    waiting, turns = ctypes.c_int(0), itertools.count()

    @contextmanager
    def turn() -> Iterator[ctypes.c_int]:
        waiting.value = int(next(turns) % 3 == 1)
        yield waiting

    shared, alone = _loaded(tmp_path), _loaded(tmp_path)
    shared.model_name = BIG
    alone.set_hotwords(["Zoë"])
    meeting = Meeting(shared, turn=turn)
    lines = [_speech(seconds).data for seconds in (3, 1, 8, 2, 5, 40, 1, 4, 0.01, 6, 2, 9, 3, 1, 7, 2, 5, 3, 1, 8, 2)]
    written, dictated = [], []

    for n, line in enumerate(lines, 1):
        meeting.models.expect(lines[n:n + meeting.models.lines_ahead()])
        written.append(meeting.models.transcribe(line, [Term("Zoë")]))
        shared.set_hotwords([])
        shared.set_language("ja")
        dictated.append(shared.transcribe(_speech(4)).text)

    assert written == [alone.transcribe(AudioSegment(line, 16_000)).text for line in lines]
    assert "Zoë" in written[0] and dictated == ["1 2 3 4"] * len(lines)


# -- ums ---------------------------------------------------------------------------


@pytest.mark.parametrize(("engine", "written"), [
    (FakeCohere("So the, uh, rota goes into LedgerLine first. Mm-hmm."), "So the rota goes into LedgerLine first. Mm-hmm."),
    (FakeCohere("Um."), ""),
    (FakeCohere("Wir treffen uns um acht.", language="de"), "Wir treffen uns um acht."),
    (FakeQwen("So the, uh, rota goes into LedgerLine first."), "So the, uh, rota goes into LedgerLine first."),
])
def test_the_ums_a_cohere_model_writes_in_english_are_left_out_and_nothing_else_is(engine: TranscriptionEngine, written: str) -> None:
    assert Meeting(engine).write() == written


# -- Urdu in an English meeting --------------------------------------------------------


def _with_qwen(cohere: FakeCohere, text: str, kept: float = 0.1) -> FakeQwen:
    qwen = _ReadsAgain(text)
    cohere.second_reader = SecondReader(lambda: qwen, is_there=lambda: True, patience=0, kept=kept)
    return qwen


def _doubted(log_chance: float, pieces: int) -> tuple[str, float, int]:
    return (_MADE_UP[0], log_chance, pieces)


def test_a_doubted_line_is_read_by_qwen_and_when_that_finds_urdu_the_urdu_model_writes_it() -> None:
    cohere = FakeCohere(_FINE, _MADE_UP)
    qwen = _with_qwen(cohere, "Main kal tak voh sheet bhej dunga, thik hai.")
    meeting = Meeting(cohere)
    FakeApex.lines = [_IN_URDU]

    assert [meeting.write("Northwind") for _ in range(2)] == [_FINE[0], _IN_URDU]
    assert qwen.calls == [(3.0, "Names and terms that may come up: Northwind.", "en")]


def test_qwen_is_gone_from_memory_before_the_urdu_model_comes(monkeypatch: pytest.MonkeyPatch) -> None:
    cohere = FakeCohere(_MADE_UP)
    qwen, was_gone = _with_qwen(cohere, _IN_URDU, kept=60), []
    monkeypatch.setattr(asr, "RomanUrduAsr", lambda snapshot: was_gone.append(qwen.disposed) or FakeApex(snapshot))
    FakeApex.lines = [_IN_URDU]

    assert Meeting(cohere).write() == _IN_URDU
    assert was_gone == [True]


def test_without_the_urdu_model_doubted_lines_stay_the_way_qwen_hears_them_and_qwen_stays_for_the_next() -> None:
    cohere = FakeCohere(_MADE_UP)
    qwen = _with_qwen(cohere, _IN_URDU, kept=60)
    meeting = Meeting(cohere, urdu_model=False)

    assert [meeting.write() for _ in range(3)] == [_IN_URDU] * 3
    assert not qwen.disposed
    cohere.second_reader.dispose()


def test_without_qwen_and_the_urdu_model_a_doubted_line_stays_as_it_came() -> None:
    meeting = Meeting(FakeCohere(_MADE_UP), urdu_model=False)

    assert [meeting.write() for _ in range(3)] == [_MADE_UP[0]] * 3


def test_as_long_as_qwen_hears_english_no_number_of_doubted_lines_loads_the_urdu_model() -> None:
    cohere = FakeCohere(_MADE_UP)
    qwen = _with_qwen(cohere, "Call Sue by noon, the budget takes the bridge day now.")
    meeting = Meeting(cohere)

    assert {meeting.write() for _ in range(30)} == {"Call Sue by noon, the budget takes the bridge day now."}
    assert len(qwen.calls) == 30 and FakeApex.built == []


def test_without_qwen_the_second_doubted_line_among_twenty_loads_the_urdu_model_and_two_in_urdu_switch_the_meeting() -> None:
    meeting = Meeting(FakeCohere(_MADE_UP, *[_FINE] * 18, _MADE_UP, _FINE, _MADE_UP, _FINE))

    assert [meeting.write() for _ in range(19)] == [_MADE_UP[0], *[_FINE[0]] * 18]
    assert FakeApex.built == []
    FakeApex.lines = [_IN_URDU, _IN_URDU, "Achchha, kyonki hum pahle bhi yeh kar chuke hain."]
    assert [meeting.write() for _ in range(4)] == [_IN_URDU, _FINE[0], _IN_URDU, "Acha, kyunke hum pehle bhi yeh kar chuke hain."]
    assert len(FakeApex.built) == 1


def test_where_qwen_gives_no_text_in_time_the_second_doubted_line_loads_the_urdu_model() -> None:
    cohere = FakeCohere(_MADE_UP)
    cohere.second_reader = SecondReader(lambda: None, is_there=lambda: True, patience=0, kept=0.1)  # there is no room for it now
    meeting = Meeting(cohere)
    FakeApex.lines = [_IN_URDU]

    assert [meeting.write() for _ in range(2)] == [_MADE_UP[0], _IN_URDU]


def test_cancelling_a_file_ends_what_qwen_reads_and_keeps_the_text_there_was(tmp_path: Path) -> None:
    cohere, qwen = FakeCohere(_MADE_UP), _SlowQwen(_IN_URDU)
    cohere.second_reader = SecondReader(lambda: qwen, is_there=lambda: True, patience=0, kept=0.1)
    file = Rig(tmp_path, _two_people(2), models=Meeting(cohere).models)
    file.session.start()
    file.session.begin()
    assert qwen.reads.wait(10)
    cancelled_at = time.monotonic()

    file.session.stop()

    assert time.monotonic() - cancelled_at < 15
    assert [entry.text for entry in file.session.transcript.entries] == [_MADE_UP[0]]


def test_a_dictation_that_needs_qwen_goes_before_the_line_it_is_reading_and_that_one_is_begun_anew() -> None:
    cohere, qwen = FakeCohere(_MADE_UP), _SlowQwen("Call Sue by noon, the budget takes the bridge day now.")
    cohere.second_reader = SecondReader(lambda: qwen, is_there=lambda: True, patience=10, kept=0.1)
    dictation, doubted = AudioSegment(np.full(16000, 0.2, np.float32), 16000), TranscriptionResult(_MADE_UP[0], "en", 0.0, 0.0)

    with ThreadPoolExecutor(1) as pool:
        line = pool.submit(Meeting(cohere).write)
        assert qwen.reads.wait(10)
        dictated = read_again(cohere, dictation, (), doubted)
        assert (dictated.text, line.result(30)) == (qwen.text, qwen.text)

    assert [seconds for seconds, _context, _language in qwen.calls] == [3.0, 1.0, 3.0]


def test_once_cancelled_no_number_of_doubted_lines_loads_the_urdu_model() -> None:
    meeting = Meeting(FakeCohere(_MADE_UP))
    meeting.models.cancel()

    assert [meeting.write() for _ in range(3)] == [_MADE_UP[0]] * 3
    assert FakeApex.built == []


def test_doubted_lines_far_apart_load_nothing() -> None:
    meeting = Meeting(FakeCohere(*[_MADE_UP, *[_FINE] * 19] * 50))

    for _ in range(1000):
        meeting.write()

    assert FakeApex.built == []


@pytest.mark.parametrize("line", [_doubted(-2.0, 15), _doubted(-0.19, 40)])
def test_a_short_line_or_a_likely_one_loads_nothing(line: tuple[str, float, int]) -> None:
    cohere = FakeCohere(line)
    qwen = _with_qwen(cohere, _IN_URDU)
    meeting = Meeting(cohere)

    assert {meeting.write() for _ in range(100)} == {_MADE_UP[0]}
    assert qwen.calls == [] and FakeApex.built == []


def test_once_the_urdu_model_is_there_it_hears_lines_with_less_doubt_too_and_qwen_none() -> None:
    cohere = FakeCohere(_MADE_UP, _doubted(-0.16, 8), _doubted(-0.16, 7), _doubted(-0.14, 40))
    qwen = _with_qwen(cohere, "Main kal tak voh sheet bhej dunga, thik hai.")
    meeting = Meeting(cohere)
    FakeApex.lines = ["The Urdu model hears no Urdu."] * 4

    for _ in range(4):
        meeting.write()

    assert len(qwen.calls) == 1 and len(FakeApex.built[0].heard) == 2


@pytest.mark.parametrize(("hears", "text", "asked", "loaded"), [("hi", _IN_URDU, 1, 1), ("", _IN_ARABIC_LETTERS[0], 3, 0)])
def test_a_line_in_arabic_letters_goes_to_the_urdu_model_once_qwen_finds_out_by_itself_that_it_is_urdu(
    hears: str, text: str, asked: int, loaded: int,
) -> None:
    cohere = FakeCohere(_IN_ARABIC_LETTERS, language="ar")
    qwen = _with_qwen(cohere, _IN_URDU)
    qwen.hears = hears
    meeting = Meeting(cohere)
    FakeApex.lines = [_IN_URDU] * 3

    assert [meeting.write() for _ in range(3)] == [text] * 3
    assert qwen.calls == [(3.0, None, None)] * asked and len(FakeApex.built) == loaded


def test_a_doubted_line_in_which_the_urdu_model_hears_no_urdu_stays_as_it_came() -> None:
    meeting = Meeting(FakeCohere(_MADE_UP))
    FakeApex.lines = ["nan"] * 3

    assert [meeting.write() for _ in range(4)] == [_MADE_UP[0]] * 4
    assert len(FakeApex.built[0].heard) == 3


def test_in_an_urdu_meeting_a_line_the_urdu_model_leaves_is_not_read_a_third_time() -> None:
    cohere = FakeCohere(_MADE_UP)
    qwen = _with_qwen(cohere, "never asked")
    meeting = Meeting(cohere, language="ur")
    FakeApex.lines = ["The numbers look fine to me."] * 3

    assert [meeting.write() for _ in range(3)] == [_MADE_UP[0]] * 3
    assert qwen.calls == [] and len(FakeApex.built[0].heard) == 3


def test_an_arabic_meeting_tells_cohere_so_and_no_other_model_hears_its_lines() -> None:
    line = ("خلنا نراجع الـ budget قبل الاجتماع.", -0.4, 20)
    cohere = FakeCohere(line, language="ar")
    qwen = _with_qwen(cohere, "never asked")
    meeting = Meeting(cohere, language="ar")

    assert [meeting.write("Northwind") for _ in range(3)] == [line[0]] * 3
    assert cohere.told == [(["Northwind"], "ar")] * 3
    assert qwen.calls == [] and FakeApex.built == []


# -- a card that doesn't run the meeting's own model -------------------------------------


def _refuse(*_: object, **__: object) -> None:
    raise _FULL


class _Refused(FakeQwen):
    def __init__(self, at: str) -> None:
        super().__init__("From the card.")
        setattr(self, at, _refuse)


def test_where_the_card_has_no_room_the_processor_writes_the_meeting_and_the_window_is_told() -> None:
    meeting = Meeting(FakeParakeet(), _Refused("load_model"), FakeQwen("From the processor."))

    _labeller, warning = meeting.models.speaker_labeller()

    assert warning == _TOOK_OVER
    assert [meeting.write() for _ in range(3)] == ["From the processor."] * 3
    assert meeting.built == [(QWEN, "card"), (QWEN, "processor")]
    assert meeting.models.take_news() is None


def test_where_the_card_fails_at_a_line_the_processor_writes_that_one_and_the_rest() -> None:
    refused, on_the_processor = _Refused("transcribe_prompted"), FakeQwen("From the processor.")
    meeting = Meeting(FakeParakeet(), refused, on_the_processor)
    assert meeting.models.speaker_labeller()[1] is None

    assert [meeting.write() for _ in range(3)] == ["From the processor."] * 3
    assert (meeting.models.take_news(), meeting.models.take_news()) == (_TOOK_OVER, None)
    assert refused.disposed and len(on_the_processor.calls) == 3
    meeting.models.release()
    assert on_the_processor.disposed


def test_both_things_to_say_when_a_meeting_starts_are_said(monkeypatch: pytest.MonkeyPatch) -> None:
    meeting = Meeting(FakeParakeet(), _Refused("load_model"), FakeQwen())
    monkeypatch.setattr(meeting.models, "_labeller_for_this_pc", lambda _finished: (LevelLabeller(0.032), ONE_SPEAKER_WARNING))

    assert meeting.models.speaker_labeller()[1] == f"{_TOOK_OVER} {ONE_SPEAKER_WARNING}"


@pytest.mark.parametrize(("at", "dictates"), [("load_model", False), ("transcribe_prompted", False), ("transcribe_prompted", True)])
def test_jais_asr_never_moves_to_the_processor_where_a_meeting_would_take_hours(at: str, dictates: bool) -> None:
    refused = _Refused(at)
    refused.model_name = JAIS
    engines = [refused] if dictates else [FakeParakeet(), refused]
    meeting = Meeting(*engines, language="ar", asr_model=lambda _dictation: JAIS)

    with pytest.raises(GpuEngineError):
        meeting.models.speaker_labeller()
        meeting.write()

    assert meeting.built == ([] if dictates else [(JAIS, "card")])


def _failing_from_line(number: int, cohere: FakeCohere) -> FakeCohere:
    cohere.before_it_writes = lambda _so_far: _refuse() if len(cohere.known) >= number else None
    return cohere


def test_where_the_card_fails_at_a_line_with_dictations_model_the_processor_writes_that_one_and_the_rest() -> None:
    shared, on_the_processor = _failing_from_line(2, FakeCohere("From the card.")), FakeCohere("From the processor.")
    meeting = Meeting(shared, on_the_processor)

    texts = [meeting.write() for _ in range(3)]
    meeting.dictation = FakeCohere("From another one on that card.", model=BIG)
    texts.append(meeting.write())

    assert texts == ["From the card.", *["From the processor."] * 3]
    assert meeting.built == [(NANO, "processor")] and len(shared.known) == 2
    assert (meeting.models.take_news(), meeting.models.take_news()) == (_TOOK_OVER, None)
    meeting.models.release()
    assert on_the_processor.disposed and not shared.disposed


def _does_not_come_back(cohere: FakeCohere, why: str, times: int = 1_000) -> FakeCohere:
    """Dictation's model, which rests. The first *times* it is asked for, the card refuses it as :class:`NativeGpuEngine` tells it."""

    def come_back(_so_far: TextSoFar | None) -> None:
        if len(cohere.known) > times:
            return
        refused = GpuEngineError(f"Cohere Transcribe didn't start on your graphics card. {why}")
        raise ModelReloadError(in_words(refused)) from refused

    cohere.before_it_writes = come_back
    return cohere


def test_where_the_card_was_lost_while_dictations_model_rested_the_processor_writes_the_whole_meeting() -> None:
    shared = _does_not_come_back(FakeCohere("From the card."), "hipStreamCreateWithFlags(&s, hipStreamNonBlocking): unspecified launch failure")
    meeting = Meeting(shared, FakeCohere("From the processor."))

    assert [meeting.write() for _ in range(3)] == ["From the processor."] * 3
    assert meeting.built == [(NANO, "processor")] and len(shared.known) == 1
    assert meeting.models.take_news() == (
        "Your graphics card couldn't run the model, so your processor took over. What went wrong is in Skryb's logs. You can open them in Settings."
    )


def test_where_a_game_has_the_cards_memory_a_line_still_waits_for_dictations_model_which_rested() -> None:
    meeting = Meeting(_does_not_come_back(FakeCohere("From the card."), "hipMalloc: out of memory", times=2))

    for _ in range(2):
        with pytest.raises(ModelReloadError):
            meeting.write()

    assert meeting.write() == "From the card."
    assert meeting.built == [] and meeting.models.take_news() is None


def test_a_dictation_does_not_wait_until_the_processor_has_the_model_that_failed_on_the_card() -> None:
    turns, dictated = EngineTurns(), threading.Event()

    def dictate() -> None:
        with turns.dictation():
            dictated.set()

    class _TakesItsTime(FakeCohere):
        def load_model(self) -> None:
            threading.Thread(target=dictate, daemon=True).start()
            assert dictated.wait(10)

    meeting = Meeting(_failing_from_line(1, FakeCohere()), _TakesItsTime("From the processor."), turn=turns.meeting)

    assert meeting.write() == "From the processor."


def test_on_the_processor_a_meeting_gets_no_drafts_from_the_model_that_failed_on_the_card() -> None:
    on_the_processor = FakeQwen("From the processor.")
    on_the_processor.drafter = None
    meeting = Meeting(_Refused("transcribe_prompted"), on_the_processor)

    assert meeting.write() == "From the processor."
    assert on_the_processor.drafter is None


class _AtOnce(FakeCohere):
    """The graphics card's, which hears which lines of a file come next."""

    lines_ahead = 15

    def expect(self, lines: Sequence[object]) -> None: ...


@pytest.mark.parametrize(("from_the_card", "warning"), [(6, None), (2, _TOOK_OVER)])
def test_a_card_that_fails_costs_a_file_no_line_and_it_ends_as_saved_although_its_memory_stays_taken(
    tmp_path: Path, from_the_card: int, warning: str | None,
) -> None:
    cohere = _failing_from_line(from_the_card + 1, _AtOnce("From the card."))
    cohere.expect = lambda lines: None if lines else _refuse()
    file = Rig(tmp_path, _two_people(6), models=Meeting(cohere, FakeCohere("From the processor.")).models)

    file.run()

    written = [entry.text for entry in file.session.transcript.entries]
    assert written == ["From the card."] * from_the_card + ["From the processor."] * (6 - from_the_card)
    assert (file.session.status, file.session.warning) == ("Saved", warning)


# -- which engine runs it ---------------------------------------------------------------


@pytest.mark.parametrize(("hardware", "on_the_processor", "engine"), [
    (HardwareProfile("amd_rocm", "AMD Radeon RX 9060 XT", "gfx1200"), False, ("native_cohere", "cuda", "amd_rocm")),
    (HardwareProfile("amd_rocm", "AMD Radeon RX 9060 XT", "gfx1200"), True, ("cpu_cohere", "cpu", "cpu")),
    (HardwareProfile("nvidia_cuda", "NVIDIA GeForce RTX 3060", "sm_86"), True, ("cpu_cohere", "cpu", "cpu")),
    (HardwareProfile("cpu", "Intel(R) Core(TM) i5-10210U", None), False, ("cpu_cohere", "cpu", "cpu")),
])
def test_the_meetings_own_model_runs_on_the_card_unless_the_processor_has_to(
    tmp_path: Path, hardware: HardwareProfile, on_the_processor: bool, engine: tuple[str, str, str],
) -> None:
    built = []

    def builder(name: str) -> Callable[[EngineSpec], FakeCohere]:
        return lambda spec: built.append((name, spec.device, spec.hardware_kind)) or FakeCohere(model="not named yet")

    registry = EngineRegistry(
        [EngineDescriptor("native_cohere", "Graphics card", ("amd_rocm", "nvidia_cuda"), 1),
         EngineDescriptor("cpu_cohere", "Processor", ("cpu",), 1)],
        {name: builder(name) for name in ("native_cohere", "cpu_cohere")},
    )

    made = build_meeting_asr(AppPaths(base=tmp_path), registry, FakeHardwareDetector(hardware), AllowAllLicensePolicy(), NANO, on_the_processor)

    assert built == [engine] and made.model_name == NANO


def test_a_model_that_nothing_here_can_run_is_named(tmp_path: Path) -> None:
    old_pc = FakeHardwareDetector(HardwareProfile("cpu", "Intel(R) Core(TM) i7-2600K", None))

    with pytest.raises(ConfigurationError, match=r"^Cohere Transcribe 2\.0 Nano can't run on this PC\."):
        build_meeting_asr(AppPaths(base=tmp_path), EngineRegistry([], {}), old_pc, AllowAllLicensePolicy(), NANO)
