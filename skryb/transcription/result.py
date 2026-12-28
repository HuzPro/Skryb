import re
from dataclasses import dataclass

_UNKNOWN = "<unk>"
_GREEK = "[\u0370-\u03ff\u1f00-\u1fff]"
# What the mark stood for where people read 3,400 sentences aloud (FLEURS): at the end of a Greek word, in the middle
# of one after an omicron ("προϋπολογισμός") and elsewhere in it ("Μαΐου").
_GREEK_LETTERS = (
    (re.compile(rf"(?<={_GREEK}){_UNKNOWN}(?!\w)"), "ς"),
    (re.compile(rf"(?<=ο){_UNKNOWN}(?={_GREEK})"), "ϋ"),
    (re.compile(rf"(?<={_GREEK}){_UNKNOWN}(?={_GREEK})"), "ΐ"),
)
_ONLY_IN_MALTESE = re.compile("[ħġċ]", re.IGNORECASE)
_MALTESE_APOSTROPHE = re.compile(rf"(?<=[^\W\d_]){_UNKNOWN}")  # "ta' Malta", "b'kollox"
_WITH_THE_SPACE_BEFORE_IT = re.compile(rf"(?:^|\s+){_UNKNOWN}(?!\w)|{_UNKNOWN}")


def in_known_letters(text: str) -> str:
    """*text* without the mark Parakeet leaves where it heard a letter or sign it has no word piece for.

    Greek and Maltese have such letters in nearly every sentence, and there the place tells which. Elsewhere it is a
    bracket, a quotation mark or a dash, and the mark goes.
    """
    text = re.sub(" ?\u2047 ?", _UNKNOWN, text)  # SentencePiece's way to write it
    if _UNKNOWN not in text:
        return text
    for mark, letter in _GREEK_LETTERS:
        text = mark.sub(letter, text)
    if _ONLY_IN_MALTESE.search(text):
        text = _MALTESE_APOSTROPHE.sub("'", text)
    return _WITH_THE_SPACE_BEFORE_IT.sub("", text).strip()


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str
    language_probability: float
    transcription_seconds: float
    question_probability: float | None = None
    unsure: bool = False  # the model had so much doubt about the words that another may well read them better
    # How likely the model found the text, as the average of the logs, and from how many pieces of it. Of none where it doesn't say.
    log_chance: float = 0.0
    pieces: int = 0
    # Ranked single-word alternatives from the decoder when re-dictating over a short selection.
    alternatives: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", in_known_letters(self.text))

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()
