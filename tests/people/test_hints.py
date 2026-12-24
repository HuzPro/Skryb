from collections.abc import Sequence

import numpy as np
import pytest

from skryb.people.hints import (
    MIN_HINT_SECONDS, echoes_hint, expect_with_terms, hint_text, may_be_urdu, read_again, transcribe_with_hint, transcribe_with_terms,
    with_names,
)
from skryb.people.terms import Term
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.qwen3_asr_prompt import ExpectedLine
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.second_reader import SecondReader
from skryb.transcription.work_ahead import TextSoFar

_RATE = 16000
_TERMS = (Term("Skryb", note="the app I'm building"), Term("Ngozi Adébáyọ̀"), Term("QuoteDesk"))
_HINT = "Names and terms that may come up: Skryb (the app I'm building), Ngozi Adébáyọ̀, QuoteDesk."


def _clip(seconds: float) -> AudioSegment:
    return AudioSegment(np.full(int(seconds * _RATE), 0.01, dtype=np.float32), _RATE)


def _result(text: str, language: str = "en", language_probability: float = 0.0, unsure: bool = False) -> TranscriptionResult:
    return TranscriptionResult(text, language, language_probability, transcription_seconds=0.1, unsure=unsure)


class FakeQwen(TranscriptionEngine):
    """Answers with what was said, or with *with_a_hint* when it gets one."""

    heard = "en"

    def __init__(self, said: str = "Skryb pasted it.", with_a_hint: str | None = None) -> None:
        self.said, self.with_a_hint = said, said if with_a_hint is None else with_a_hint
        self.calls: list[tuple[float, str | None, str | None]] = []

    def load_model(self) -> None:
        return None

    def is_model_loaded(self) -> bool:
        return True

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        raise AssertionError("Qwen3-ASR is always asked with its prompt")

    def transcribe_prompted(self, audio: AudioSegment, context: str | None, language: str | None) -> TranscriptionResult:
        self.calls.append((round(audio.duration_seconds, 2), context, language))
        return _result(self.with_a_hint if context else self.said, self.heard)

    def dispose(self) -> None:
        return None


class QwenReadingAhead(FakeQwen):
    def transcribe_prompted(
        self, audio: AudioSegment, context: str | None, language: str | None, so_far: TextSoFar | None = None,
    ) -> TranscriptionResult:
        self.known = so_far
        return super().transcribe_prompted(audio, context, language)


class FakePhonon(TranscriptionEngine):
    def __init__(self) -> None:
        self.hotwords: list[list[str]] = []

    def load_model(self) -> None:
        return None

    def is_model_loaded(self) -> bool:
        return True

    def set_hotwords(self, words: Sequence[str]) -> None:
        self.hotwords.append(list(words))

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        return _result("Ngozi said hi.")

    def dispose(self) -> None:
        return None


def test_the_hint_lists_every_entry_with_its_note_then_new_speaker_names() -> None:
    names = ["", "  ", "ngozi adébáyọ̀", "Omar Haddad", " Omar Haddad", "نادیہ رحمان"]
    assert hint_text(with_names(_TERMS, names)) == (
        "Names and terms that may come up: Skryb (the app I'm building), Ngozi Adébáyọ̀, QuoteDesk, Omar Haddad, نادیہ رحمان."
    )


def test_an_empty_list_and_no_names_give_no_hint() -> None:
    assert hint_text(with_names((), ["", " "])) is None


@pytest.mark.parametrize("text", [
    _HINT,
    "Lorem and terms that may come up and terms that may come up.",
    "Skryb (the app I'm building), Ngozi Adébáyọ̀, QuoteDesk.",
])
def test_a_transcript_that_reads_the_hint_back_is_an_echo(text: str) -> None:
    assert echoes_hint(text, _HINT)


@pytest.mark.parametrize("text", [
    "Problems that may come up later are mine.",
    "Ngozi Adébáyọ̀, QuoteDesk is broken again.",
    "Skryb pasted it into QuoteDesk for Ngozi Adébáyọ̀.",
    "",
])
def test_ordinary_speech_naming_entries_is_not_an_echo(text: str) -> None:
    assert not echoes_hint(text, _HINT)


def test_a_clip_shorter_than_the_threshold_is_decoded_without_the_hint() -> None:
    engine = FakeQwen()

    transcribe_with_hint(engine, _clip(MIN_HINT_SECONDS - 0.01), _HINT, "en")
    transcribe_with_hint(engine, _clip(MIN_HINT_SECONDS), _HINT, "en")

    assert engine.calls == [(MIN_HINT_SECONDS - 0.01, None, "en"), (MIN_HINT_SECONDS, _HINT, "en")]


@pytest.mark.parametrize("with_a_hint", [_HINT, ""])
def test_a_clip_that_gives_only_the_hint_or_nothing_is_decoded_again_without_it(with_a_hint: str) -> None:
    engine = FakeQwen(said="Ship it on Friday.", with_a_hint=with_a_hint)

    result = transcribe_with_hint(engine, _clip(3.3), _HINT, "en")

    assert result.text == "Ship it on Friday."
    assert engine.calls == [(3.3, _HINT, "en"), (3.3, None, "en")]


def test_a_run_dropped_before_it_wrote_anything_is_not_started_again() -> None:
    engine, so_far = QwenReadingAhead(with_a_hint=""), TextSoFar()
    so_far.drop.value = 1

    assert transcribe_with_hint(engine, _clip(3.3), _HINT, "en", so_far).text == ""
    assert engine.calls == [(3.3, _HINT, "en")]


@pytest.mark.parametrize(("language", "told"), [("hi", "hi"), ("de", None)])
def test_dictation_hands_qwen_the_list_in_the_language_set_if_it_is_one_it_can_be_held_to(language: str, told: str | None) -> None:
    engine = FakeQwen()

    result = transcribe_with_terms(engine, _clip(4.0), _TERMS, language)

    assert result.text == "Skryb pasted it."
    assert engine.calls == [(4.0, _HINT, told)]


def test_what_is_known_of_a_recording_still_being_made_goes_to_the_engine_that_reads_along() -> None:
    class PhononReadingAhead(FakePhonon):
        def transcribe(self, audio: AudioSegment, so_far: TextSoFar | None = None) -> TranscriptionResult:
            self.known = so_far
            return super().transcribe(audio)

    qwen, phonon, so_far = QwenReadingAhead(), PhononReadingAhead(), TextSoFar()

    assert transcribe_with_terms(qwen, _clip(3), _TERMS, "en", so_far).text == "Skryb pasted it."
    assert qwen.known is so_far
    assert transcribe_with_terms(phonon, _clip(3), _TERMS, "en", so_far).text == "Ngozi said hi."
    assert phonon.known is so_far


def test_an_engine_that_writes_many_languages_is_told_before_every_dictation_which_one_is_set() -> None:
    class FakeCohere(FakePhonon):
        def set_language(self, language: str) -> None:
            self.language = language

    engine = FakeCohere()

    for language in ("de", "ar"):
        transcribe_with_terms(engine, _clip(3), _TERMS, language)
        assert engine.language == language


def test_an_engine_that_writes_several_lines_at_once_gets_the_names_and_the_language_before_it_hears_of_them() -> None:
    class CohereKnowingAhead(FakePhonon):
        def set_language(self, language: str) -> None:
            self.language = language

        def expect(self, lines: Sequence[ExpectedLine]) -> None:
            self.expected = [(line.duration_seconds, hint, language, self.language, self.hotwords[-1]) for line, hint, language in lines]

    class QwenKnowingAhead(FakeQwen):
        def expect(self, lines: Sequence[ExpectedLine]) -> None:
            self.expected = [(line.duration_seconds, hint, language) for line, hint, language in lines]

    cohere, qwen, names = CohereKnowingAhead(), QwenKnowingAhead(), ["Skryb", "Ngozi Adébáyọ̀", "QuoteDesk"]
    transcribe_with_terms(cohere, _clip(3), [Term("Nur Haddad")], "de")  # a dictation in between

    for engine in (cohere, qwen):
        expect_with_terms(engine, [_clip(4), _clip(0.5)], _TERMS, "en")

    assert cohere.expected == [(4.0, None, "en", "en", names), (0.5, None, "en", "en", names)]
    assert qwen.expected == [(4.0, _HINT, "en"), (0.5, None, "en")]


def test_what_is_in_doubt_is_read_again_with_the_same_names_in_the_same_language_and_stays_where_nobody_can() -> None:
    engine, qwen, doubted = FakePhonon(), QwenReadingAhead("Skryb pasted it."), _result("Scribe basted it.")

    assert read_again(engine, _clip(3), _TERMS, doubted) is doubted

    engine.second_reader = SecondReader(lambda: qwen, is_there=lambda: True, patience=0, kept=0.1)
    assert read_again(engine, _clip(3), _TERMS, doubted, patience=10).text == "Skryb pasted it."
    assert qwen.calls == [(3.0, _HINT, "en")]

    engine.second_reader = SecondReader(lambda: qwen, is_there=lambda: False, patience=10)
    assert read_again(engine, _clip(3), _TERMS, doubted) is doubted


@pytest.mark.parametrize(("language", "chance", "is_set", "maybe"), [
    ("ar", 0.995, "en", True), ("ar", 0.99995, "en", False), ("ar", 0.995, "ar", False), ("de", 0.995, "en", False),
])
def test_arabic_the_model_is_not_quite_sure_of_may_be_urdu_unless_it_is_the_language_that_is_set(
    language: str, chance: float, is_set: str, maybe: bool,
) -> None:
    assert may_be_urdu(_result("كال صباح ملته هين.", language, chance), is_set) is maybe


@pytest.mark.parametrize(("heard", "of_arabic", "text"), [
    ("hi", 0.995, "Kal subah milte hain."),
    ("", 0.995, "كال صباح ملته هين."),  # it was Arabic after all, or anything but Urdu
    ("", 0.11, "كال صباح ملته هين."),
    ("", 0.09, "Kal subah milte hain."),  # only in Arabic because that is set
])
def test_a_text_in_arabic_letters_stays_where_arabic_was_heard_unless_qwen_finds_out_by_itself_that_it_was_urdu(
    heard: str, of_arabic: float, text: str,
) -> None:
    qwen, engine = QwenReadingAhead("Kal subah milte hain."), FakePhonon()
    qwen.heard = heard
    engine.second_reader = SecondReader(lambda: qwen, is_there=lambda: True, patience=10, kept=0.1)

    read = read_again(engine, _clip(3), (), _result("كال صباح ملته هين.", "ar", of_arabic, unsure=True))

    assert (read.text, read.unsure) == (text, False)
    assert qwen.calls == [(3.0, None, None)]


def test_dictation_with_an_empty_list_asks_qwen_without_a_hint() -> None:
    engine = FakeQwen()
    transcribe_with_terms(engine, _clip(4.0), (), "en")
    assert engine.calls == [(4.0, None, "en")]


def test_parakeet_and_phonon_favour_the_seventy_newest_entries() -> None:
    engine = FakePhonon()
    terms = tuple(Term(f"Name{index}") for index in range(1000))

    result = transcribe_with_terms(engine, _clip(1.0), terms, "en")

    assert result.text == "Ngozi said hi."
    assert engine.hotwords == [[f"Name{index}" for index in range(930, 1000)]]
