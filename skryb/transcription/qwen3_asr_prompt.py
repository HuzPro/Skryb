"""The chat prompt around the audio that Qwen3-ASR transcribes, as its chat template renders it.

The system turn can carry names and terms to spell; the assistant turn can
force the language. Without a forced language the model writes
``language <Name><asr_text>`` itself, and the text after the marker is kept.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.result import TranscriptionResult

if TYPE_CHECKING:
    from skryb.transcription.work_ahead import TextSoFar

# Qwen3-ASR has no Urdu: spoken Urdu is asked for as Hindi, then romanized. Each name is one token, which the engines count on.
LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "ar": "Arabic"}
ASR_TEXT_MARK = "<asr_text>"
# A model that is told the language has to write something, and for silence it makes something up. So the engines look first
# at what it would have named itself: where nobody speaks this, in place of a language.
NOBODY = " None"
SURE_OF_NOBODY = 0.99
_CONTROL_MARKS = ("<|", "|>")


def prompt_text(context: str | None, language: str | None) -> tuple[str, str]:
    """The text before the audio placeholders and the text after them."""
    hint = context or ""
    for mark in _CONTROL_MARKS:
        hint = hint.replace(mark, "")
    prefix = f"<|im_start|>system\n{hint}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
    suffix = "<|audio_end|><|im_end|>\n<|im_start|>assistant\n"
    if language:
        suffix += f"language {LANGUAGE_NAMES[language]}{ASR_TEXT_MARK}"
    return prefix, suffix


@runtime_checkable
class PromptedTranscriber(Protocol):
    """A Qwen3-ASR engine that takes names to spell and a language (a key of LANGUAGE_NAMES) with each clip.

    *so_far* goes only to one that ``works_ahead``, or that reads what another model is unsure of.
    """

    def transcribe_prompted(
        self, audio: AudioSegment, context: str | None, language: str | None, so_far: "TextSoFar | None" = None,
    ) -> TranscriptionResult: ...


# What ``transcribe_prompted`` will be asked for: the sound, the names and terms, and the language.
ExpectedLine = tuple[AudioSegment, str | None, str | None]


class LinesTranscriber(PromptedTranscriber, Protocol):
    """One that writes several lines of a recording at once when it knows them ahead."""

    lines_ahead: int  # how many it wants to know of, besides the one it is asked for

    def expect(self, lines: Sequence[ExpectedLine]) -> None:
        """These come next, in this order, and nothing else that was expected before."""
