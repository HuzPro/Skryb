"""Telling the speech model which names and terms may come up.

Qwen3-ASR reads the list, notes included, as text before the audio, so it
can tell "Skryb (the app I'm building)" from the ordinary word. Parakeet's,
Phonon's and Cohere's decoders favour the 70 newest entries. The other engines
hear nothing of it.
"""

import functools
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from typing import Protocol, cast, runtime_checkable

from skryb.people.terms import Term
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.qwen3_asr_prompt import LANGUAGE_NAMES, LinesTranscriber, PromptedTranscriber
from skryb.transcription.result import TranscriptionResult
from skryb.transcription.work_ahead import TextSoFar

_logger = logging.getLogger(__name__)

_PREAMBLE = "Names and terms that may come up"
# What the model writes when it reads the hint back instead of the speech, with or without the first words.
_ECHO = "terms that may come up"
# On shorter clips the hint makes the model invent words ("Oh." became "Boston.") or read the hint back:
# re-decoding 1,393 of Huz's dictations with it, 39 of 63 clips under 1 s came out as the hint and 4 of
# 145 at 1-1.5 s, none from 2 s up, and under 2 s it changed 3 times as many words as it fixed names.
MIN_HINT_SECONDS = 2.0
# With 69 names Parakeet got 42 of 106 right, with 19 it got 25, and no other word got worse. 330 took twice as long and
# got 37.
HOTWORD_LIMIT = 70
# Cohere doesn't know Urdu and takes 1 to 3 of 100 recordings of it for Arabic. It was this sure in 10 of 120 such cases, and in 1,514 of
# 1,803 that were Arabic.
_SURE_OF_ARABIC = 0.9999
# Told to expect Arabic, Cohere also writes it where it hears something else but isn't sure of that. It then finds Arabic less likely than
# this, as for 76 of 77 doubted pieces of English and French. Of 318 doubted texts that were Arabic it did so for 34.
_HEARS_ARABIC = 0.1


@runtime_checkable
class HotwordTranscriber(Protocol):
    """An engine whose decoder can favour a short list of words (Parakeet, Phonon)."""

    def set_hotwords(self, words: Sequence[str]) -> None: ...


@runtime_checkable
class LanguageTranscriber(Protocol):
    """An engine that is told which language to expect (Cohere)."""

    def set_language(self, language: str) -> None: ...


class _ReadsOn(Protocol):
    """An engine that takes no hint and ``works_ahead``: it goes on from what it made of the recording so far."""

    def transcribe(
        self, audio: AudioSegment, so_far: TextSoFar | None = None, *, alternatives: bool = False,
    ) -> TranscriptionResult: ...


def with_names(terms: Sequence[Term], names: Iterable[str]) -> list[Term]:
    """The list, then any *names* (a meeting's speakers) not in it."""
    known = {term.written.casefold() for term in terms}
    others = dict.fromkeys(name.strip() for name in names)
    return [*terms, *(Term(name) for name in others if name and name.casefold() not in known)]


def hint_text(terms: Sequence[Term]) -> str | None:
    """The hint for one clip: every entry with its note."""
    items = [f"{term.written} ({term.note})" if term.note else term.written for term in terms]
    return f"{_PREAMBLE}: {', '.join(items)}." if items else None


def echoes_hint(text: str, hint: str) -> bool:
    """Whether a transcript is the hint read back: its opening words, or three of its entries in a row."""
    folded = text.casefold()
    if _ECHO in folded:
        return True
    items = hint.partition(": ")[2].rstrip(".").split(", ")
    return any(", ".join(items[at:at + 3]).casefold() in folded for at in range(len(items) - 2))


def transcribe_with_hint(
    engine: PromptedTranscriber, audio: AudioSegment, hint: str | None, language: str | None,
    so_far: TextSoFar | None = None,
) -> TranscriptionResult:
    """Qwen3-ASR told what may come up, except on a clip too short to trust with it or when only the hint or nothing comes out."""
    transcribe = engine.transcribe_prompted
    if so_far is not None:
        transcribe = functools.partial(transcribe, so_far=so_far)
    hint = _hint_for(audio, hint)
    result = transcribe(audio, hint, language)
    dropped = so_far is not None and so_far.drop.value
    # Nothing, because the hint can make the model sure that nobody speaks where somebody does, only very quietly.
    if hint is None or dropped or result.text and not echoes_hint(result.text, hint):
        return result
    _logger.info("The names hint gave %s; transcribing the clip again without it.", "itself back" if result.text else "no text")
    return transcribe(audio, None, language)


def expect_with_terms(engine: LinesTranscriber, lines: Sequence[AudioSegment], terms: Sequence[Term], language: str) -> None:
    """The lines ``transcribe_with_terms`` is called for next, so that *engine* can work on several at once.

    One that takes no hint writes them with the names and the language it has now. Before the next of these calls a dictation may
    have given it others.
    """
    _tell(engine, terms, language)
    hint = hint_text(terms) if isinstance(engine, PromptedTranscriber) else None
    engine.expect([(line, _hint_for(line, hint), language) for line in lines])


def _hint_for(audio: AudioSegment, hint: str | None) -> str | None:
    return None if audio.duration_seconds < MIN_HINT_SECONDS else hint


def transcribe_with_terms(
    engine: TranscriptionEngine, audio: AudioSegment, terms: Sequence[Term], language: str,
    so_far: TextSoFar | None = None, *, alternatives: bool = False,
) -> TranscriptionResult:
    """One dictation, with the list handed to whichever engine can use it, and *so_far* while it is still being made."""
    if isinstance(engine, PromptedTranscriber):
        # In a language it isn't held to it finds out by itself which one it is.
        return transcribe_with_hint(engine, audio, hint_text(terms), language if language in LANGUAGE_NAMES else None, so_far)
    _tell(engine, terms, language)
    if alternatives and getattr(engine, "supports_alternatives", False) is True:
        if so_far is None:
            return cast(_ReadsOn, engine).transcribe(audio, alternatives=True)
        return cast(_ReadsOn, engine).transcribe(audio, so_far, alternatives=True)
    return engine.transcribe(audio) if so_far is None else cast(_ReadsOn, engine).transcribe(audio, so_far)


def _tell(engine: object, terms: Sequence[Term], language: str) -> None:
    """Names and language for an engine that has to know them before it hears anything."""
    if isinstance(engine, HotwordTranscriber):
        # The newest: a name just added because it came out wrong has to work the next time it is said.
        engine.set_hotwords([term.written for term in terms[-HOTWORD_LIMIT:]])
    if isinstance(engine, LanguageTranscriber):
        engine.set_language(language)


def may_be_urdu(result: TranscriptionResult, language: str) -> bool:
    """Whether a text in Arabic may have been Urdu, though its words are in no doubt. Not where Arabic is the *language* that is set."""
    return result.language == "ar" != language and result.language_probability < _SURE_OF_ARABIC


def hears_arabic(result: TranscriptionResult) -> bool:
    """Whether the first model heard Arabic. A text is also in Arabic where that is only the language it was told."""
    return result.language == "ar" and result.language_probability > _HEARS_ARABIC


def read_again(
    engine: TranscriptionEngine, audio: AudioSegment, terms: Sequence[Term], result: TranscriptionResult,
    dropped: Callable[[], bool] = lambda: False, patience: float | None = None,
) -> TranscriptionResult:
    """What *engine*'s second reader makes of *audio*, for a *result* that is in doubt. That stays where there is no such reader or its
    text doesn't come within *patience*.

    Qwen3-ASR is told the language of that text. Only if it is in Arabic it finds out by itself. And where the first model heard Arabic,
    only Urdu counts: in Arabic Qwen3-ASR makes as many mistakes or more.
    """
    if engine.second_reader is None:
        return result
    language, again = "" if result.language == "ar" else result.language, TextSoFar()
    try:
        heard = engine.second_reader.read(lambda other: transcribe_with_terms(other, audio, terms, language, again), dropped, patience)
    finally:
        again.drop.value = 1  # if it still reads, nobody waits for that any more, and it slows the next dictation down
    if heard is not None and heard.language != "hi" and hears_arabic(result):
        return replace(result, unsure=False)
    return heard or result
