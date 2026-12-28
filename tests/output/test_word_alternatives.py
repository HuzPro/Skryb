"""General word alternative cycling: homophones, digits, context ranking, beam near-misses, and chain memory."""

from functools import partial
from unittest.mock import MagicMock

import numpy as np

from skryb.bootstrap import _has_short_selection
from skryb.core.event_bus import SimpleEventBus
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.diagnostics.session import SessionDiagnostics
from skryb.output.caret_context import PASSWORD_BOX, CaretContext
from skryb.output.dictation_trace import begin_trace, end_trace
from skryb.output.dictionary_config import DictionaryConfig, DictionaryOptions, LiteralRule
from skryb.output.handler import TextOutputHandler
from skryb.output.paste_memory import CaretContextPrefetcher
from skryb.output.text_filter_decorator import TextFilterDecorator
from skryb.output.text_pipeline import TextPipeline
from skryb.output.word_alternatives import RepickMemory
from skryb.people.terms import Term
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.result import TranscriptionResult
from skryb.transcription_use_case import RecordAndTranscribeUseCase
from tests.fakes.dispatcher import InlineActionDispatcher


def _run_pipeline(
    pipeline: TextPipeline,
    text: str,
    *,
    alternatives: tuple[str, ...] = (),
    language: str = "en",
    secret: bool = False,
) -> str:
    begin_trace(language, alternatives).secret = secret
    try:
        return pipeline.process(text, language)
    finally:
        end_trace()


def test_context_picks_best_fit_first_and_repeated_retries_cycle_through_digits_homophones_and_beam_near_misses() -> None:
    """In 'I want [two] go', context jumps straight to 'to'; continuing still cycles 2/too/true without looping back."""
    memory = RepickMemory()
    current = CaretContext("I want ", "two ", "go home.")
    pipeline = TextPipeline.for_batch(
        DictionaryConfig(options=DictionaryOptions(numbers=True)),
        caret_context=lambda: current,
        repick_memory=memory,
        window_hwnd=lambda: 101,
    )
    beam = ("Two", "2", "True", "Too")

    first = _run_pipeline(pipeline, "Two.", alternatives=beam)
    assert first == "to "

    # Double-clicking the pasted word without grabbing the trailing space still matches the same anchor.
    current = CaretContext("I want ", "to", " go home.")
    second = _run_pipeline(pipeline, "Two.", alternatives=beam)
    assert second in ("too", "2")

    current = CaretContext("I want ", second + " ", "go home.")
    third = _run_pipeline(pipeline, "Two.", alternatives=beam)
    assert third.strip() in ({"too", "2"} - {second})

    current = CaretContext("I want ", third, "go home.")
    fourth = _run_pipeline(pipeline, "Two.", alternatives=beam)
    assert fourth == "true "

    # Once all candidates are exhausted, the next retry wraps cleanly back to the original word.
    current = CaretContext("I want ", "true ", "go home.")
    fifth = _run_pipeline(pipeline, "Two.", alternatives=beam)
    assert fifth == "two "


def test_strong_context_for_rejected_word_never_blocks_cycling_away_from_it() -> None:
    """In 'I have [two] days', 'two' is rejected on try 1 -> '2' -> 'to'/'too' -> 'true'."""
    memory = RepickMemory()
    current = CaretContext("I have ", "two ", "days.")
    pipeline = TextPipeline.for_batch(
        DictionaryConfig(options=DictionaryOptions(numbers=True)),
        caret_context=lambda: current,
        repick_memory=memory,
        window_hwnd=lambda: 202,
    )
    beam = ("Two", "2", "True", "Too")

    seen: list[str] = ["two"]
    for _ in range(4):
        out = _run_pipeline(pipeline, "Two.", alternatives=beam)
        word = out.strip()
        assert word not in seen
        seen.append(word)
        current = CaretContext("I have ", word + " ", "days.")

    assert seen[1] == "2"
    assert set(seen) == {"two", "2", "to", "too", "true"}


def test_context_disambiguates_common_homophone_and_contraction_pairs_on_first_try() -> None:
    cases = [
        ("me ", "two", "", "Two.", "too "),
        ("me ", "two", ". Next sentence", "Two.", "too"),
        ("I think ", "there ", "going.", "There.", "they're "),
        ("That is ", "there ", "house.", "There.", "their "),
        ("Walk over ", "their", ".", "There.", "there"),
        ("Done. ", "Your ", "welcome.", "Your.", "You're "),
        ("Better ", "then ", "nothing.", "Then.", "than "),
        ("Clear the ", "cash ", "memory.", "Cash.", "cache "),
        ("It had a big ", "affect ", "on us.", "Affect.", "effect "),
        ("Thanks ", "four ", "helping.", "Four.", "for "),
    ]
    for before, selected, after, spoken, expected in cases:
        pipeline = TextPipeline.for_batch(
            DictionaryConfig(options=DictionaryOptions(numbers=True)),
            caret_context=lambda b=before, s=selected, a=after: CaretContext(b, s, a),
        )
        assert _run_pipeline(pipeline, spoken) == expected


def test_digits_cycle_with_number_words_without_breaking_different_number_replacement() -> None:
    memory = RepickMemory()
    current = CaretContext("Row ", "10 ", "is open.")
    pipeline = TextPipeline.for_batch(
        DictionaryConfig(options=DictionaryOptions(numbers=True)),
        caret_context=lambda: current,
        repick_memory=memory,
    )
    assert _run_pipeline(pipeline, "Ten.") == "ten "

    # Replacing '3' with a different number 'two' still types '2'.
    current = CaretContext("Row ", "3 ", "is open.")
    assert _run_pipeline(pipeline, "Two.") == "2 "


def test_unrelated_word_replacements_are_never_hijacked_and_beam_fixes_near_misses() -> None:
    memory = RepickMemory()
    for before, selected, after, spoken, expected in [
        ("I have ", "two ", "apples.", "Five.", "five "),
        ("The ", "cat ", "ran.", "Hat.", "hat "),
        ("Please ", "do ", "this.", "To.", "to "),
    ]:
        pipeline = TextPipeline.for_batch(
            DictionaryConfig(),
            caret_context=lambda b=before, s=selected, a=after: CaretContext(b, s, a),
            repick_memory=memory,
        )
        assert _run_pipeline(pipeline, spoken) == expected

    # Non-homophone acoustic near-miss from Cohere beam ('side' -> 'site' -> 'sight' -> 'cite').
    current = CaretContext("The web ", "side ", "is down.")
    pipeline = TextPipeline.for_batch(
        DictionaryConfig(),
        caret_context=lambda: current,
        repick_memory=memory,
        window_hwnd=lambda: 303,
    )
    assert _run_pipeline(pipeline, "Side.", alternatives=("Side", "Sight", "Site")) == "site "


def test_people_terms_dictionary_rules_password_boxes_and_learning_guards_stay_intact() -> None:
    learned: list[tuple[str, str]] = []
    rules = (LiteralRule(spoken=("rep",), replacement="Account Manager"),)
    terms = (Term("Skryb", heard_as=("scribe",)),)

    # Explicit dictionary rule wins over general repick.
    dict_pipeline = TextPipeline.for_batch(
        DictionaryConfig(rules=rules),
        caret_context=lambda: CaretContext("Ask the ", "rep ", "today."),
    )
    assert _run_pipeline(dict_pipeline, "Rep.") == "Account Manager "

    # People & Terms repick still runs first.
    people_pipeline = TextPipeline.for_batch(
        DictionaryConfig(),
        caret_context=lambda: CaretContext("I opened ", "scribe ", "again."),
        terms=terms,
    )
    assert _run_pipeline(people_pipeline, "Scribe.") == "Skryb "

    # Homophone repicks never pollute self-learning suggestions.
    hom_pipeline = TextPipeline.for_batch(
        DictionaryConfig(),
        caret_context=lambda: CaretContext("I want ", "two ", "go."),
        on_correction=lambda heard, written: learned.append((heard, written)),
    )
    assert _run_pipeline(hom_pipeline, "Two.") == "to "
    assert learned == []

    # Password boxes never read or store chain memory.
    memory = RepickMemory()
    pw_pipeline = TextPipeline.for_batch(
        DictionaryConfig(),
        caret_context=lambda: PASSWORD_BOX,
        repick_memory=memory,
    )
    assert _run_pipeline(pw_pipeline, "Two.", secret=True) == "Two. "
    assert memory.active((0, "", ""), "to") is None


def test_caret_prefetcher_peek_reuses_in_flight_reading_without_clearing_consume() -> None:
    reads = 0

    def read_box() -> CaretContext:
        nonlocal reads
        reads += 1
        return CaretContext("I want ", "two ", "go.")

    prefetcher = CaretContextPrefetcher(read_box, foreground=lambda: 7, moves=lambda: 1)
    prefetcher.start()

    peeked = prefetcher.peek(timeout=1.0)
    consumed = prefetcher.consume()

    assert peeked == CaretContext("I want ", "two ", "go.")
    assert consumed == peeked
    assert reads == 1


class _BeamStubEngine(TranscriptionEngine):
    supports_alternatives = True

    def __init__(self, text: str, alternatives: tuple[str, ...], *, fail_alternatives: bool = False) -> None:
        self._text = text
        self._alternatives = alternatives
        self._fail = fail_alternatives
        self.alternatives_calls = 0

    def load_model(self) -> None:
        pass

    def is_model_loaded(self) -> bool:
        return True

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        return TranscriptionResult(
            text=self._text,
            language="en",
            language_probability=0.99,
            transcription_seconds=0.05,
        )

    def alternatives_for(self, audio: AudioSegment, language: str = "en", clean: bool = False) -> tuple[str, ...]:
        self.alternatives_calls += 1
        if self._fail:
            raise RuntimeError("beam failed")
        return self._alternatives

    def dispose(self) -> None:
        pass


class _CaptureOutput(TextOutputHandler):
    def __init__(self) -> None:
        self.written: list[str] = []

    def output(self, text: str) -> None:
        self.written.append(text)


def test_use_case_fetches_alternatives_only_for_short_selection_and_flows_them_to_pipeline() -> None:
    current = CaretContext("The web ", "side ", "is down.")
    prefetcher = CaretContextPrefetcher(lambda: current, foreground=lambda: 77, moves=lambda: 1)
    capture = _CaptureOutput()
    pipeline = TextPipeline.for_batch(
        DictionaryConfig(),
        caret_context=lambda: prefetcher.consume() or current,
        repick_memory=RepickMemory(),
        window_hwnd=lambda: 77,
    )
    engine = _BeamStubEngine("Side.", ("Side", "Sight", "Site"))
    event_bus = SimpleEventBus()
    recorder = MagicMock()
    recorder.wait_for_sound.return_value = True
    recorder.stop_recording.return_value = AudioSegment(np.zeros(8000, dtype=np.float32), 16000)

    use_case = RecordAndTranscribeUseCase(
        recorder=recorder,
        engine=engine,
        output=TextFilterDecorator(capture, pipeline),
        state_machine=AppStateMachine(event_bus, initial_state=AppState.IDLE),
        event_bus=event_bus,
        action_dispatcher=InlineActionDispatcher(),
        diagnostics=MagicMock(spec=SessionDiagnostics),
        on_transcription_starting=prefetcher.start,
        has_short_selection=partial(_has_short_selection, prefetcher),
    )

    # Selected single word triggers beam alternatives and delivers the context-ranked near-miss.
    use_case.on_hotkey_activated()
    use_case.on_hotkey_deactivated()
    assert capture.written == ["site "]
    assert engine.alternatives_calls == 1

    # No selection skips alternatives_for completely (zero overhead on normal dictation).
    current = CaretContext("The web ", "", "is down.")
    use_case.on_hotkey_activated()
    use_case.on_hotkey_deactivated()
    assert engine.alternatives_calls == 1

    # Best-effort failure in alternatives_for still delivers the transcript via homophone/context fallback.
    failing_engine = _BeamStubEngine("Two.", (), fail_alternatives=True)
    use_case.set_engine(failing_engine)
    current = CaretContext("I want ", "two ", "go.")
    use_case.on_hotkey_activated()
    use_case.on_hotkey_deactivated()
    assert capture.written[-1] == "to "
    assert failing_engine.alternatives_calls == 1
