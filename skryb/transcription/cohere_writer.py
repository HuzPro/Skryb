"""What Cohere Transcribe 2.0 writes, decided from the scores an engine gives every token.

The likeliest token each time, with two things on top. A draft, which is what the same sound came out as before, is checked many tokens
in one pass and changes nothing but the time it takes. And names to listen for, by the rule of Parakeet's decoder (``native/tdt``):
where a word starts, each name with a likely enough beginning is spelled out. What the model would rather have written at each of its
pieces adds up to the name's cost, and the cheapest name below the limit is written.
"""

import logging
import re
from collections.abc import Callable, Sequence

import numpy as np

from skryb.transcription.qwen3_asr_adapter import is_looping
from skryb.transcription.speculative_draft import Draft

LANGUAGES = frozenset({"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"})
# The model reads 512 tokens at most: the prompt, then these, then the rest of a draft or of a name.
MOST_WRITTEN = 442
_IN_ONE_PASS = 32
_LONGEST_NAME = 60
_NAME_START, _NAME_LIMIT = 5.0, 8.0
# Where the model lost what was said, it was 0.52 to 0.996 sure of there being no words. Of silence it is over 0.999 sure.
_SURE_OF_SILENCE = 0.998
_WORD_MARK = "\u2581"
# What may follow a listed name inside the same word: "Ngozis", "Slacked".
_ENDINGS = frozenset({"s", "es", "ed", "er", "ing"})
_CONTROL = re.compile(r"<\|.*\|>|<unk>|<pad>")
_RAW_BYTE = re.compile(r"<0x([0-9A-F]{2})>")

_logger = logging.getLogger(__name__)

# Reads tokens at a position, over what was read there and behind it before, and gives the scores of every token for coming next
# after each of the last so many of them.
Read = Callable[[list[int], int, int], np.ndarray]


class CohereWriter:
    def __init__(self, pieces: Sequence[str]) -> None:
        self.names: tuple[str, ...] = ()
        self._tokens = {piece: token for token, piece in enumerate(pieces)}
        self._bytes = list(map(_as_bytes, pieces))
        self._end, self._verbatim, self._clean = (self._tokens[f"<|{name}|>"] for name in ("endoftext", "verbatim", "clean"))
        self._no_words = [token for piece, token in self._tokens.items() if piece == _WORD_MARK or _CONTROL.fullmatch(piece)]
        written_out = lambda piece: not (_CONTROL.fullmatch(piece) or _RAW_BYTE.fullmatch(piece))
        self._spoken = {piece: token for piece, token in self._tokens.items() if written_out(piece)}
        self._starts_word = {token for piece, token in self._spoken.items() if piece.startswith(_WORD_MARK)}
        self._goes_on = {token for piece, token in self._spoken.items() if piece[:1].isalpha() and piece not in _ENDINGS}
        self._longest_piece = max(map(len, self._spoken))
        self._spellings: list[list[_Letter]] = []

    def prompt(self, language: str | None, clean: bool) -> list[int]:
        """*clean* leaves out ums, false starts and "you know". Without a language the model works it out."""
        mode, spoken = "clean" if clean else "verbatim", language if language in LANGUAGES else "unklang"
        parts = (_WORD_MARK, "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", f"<|{mode}|>", f"<|{spoken}|>")
        return [self._tokens[part] for part in parts]

    def text(self, tokens: Sequence[int]) -> str:
        return b"".join(self._bytes[token] for token in tokens).decode("utf-8", "replace").strip()

    def listen_for(self, names: Sequence[str]) -> None:
        """Names the next recordings may hold, in place of the last ones."""
        self.names = tuple(names)
        self._spellings = list(filter(None, map(self._spelling, names)))
        firsts = [on[0].tokens for on in self._spellings]
        self._firsts = np.concatenate(firsts) if firsts else np.empty(0, np.intp)
        self._first_at = np.cumsum([0, *map(len, firsts)])[:-1]

    def write(
        self, read: Read, prompt: list[int], budget: int, draft: Sequence[int] = (), dropped: Callable[[], bool] = lambda: False,
        speech: Callable[[], bool] = lambda: False,
    ) -> list[int]:
        """The tokens after *prompt*, at most *budget* and until the model ends them, or *dropped*.

        Once in about 1,500 recordings the model writes nothing for something that was said, often a whole sentence. Where there is
        *speech*, which is only asked then, and it isn't sure of silence, it has to begin with a word, and what was said comes out.
        """
        written = self._write(read, prompt, budget, draft, dropped)
        if self.text(written) or dropped() or not speech():
            return written
        if self._clean in prompt:
            word_for_word = [self._verbatim if token == self._clean else token for token in prompt]
            if self.text(self._write(read, word_for_word, budget, (), dropped)):  # nothing but ums, so rightly left out
                return written
        return self._write(read, prompt, budget, (), dropped, again=True)

    def _write(
        self, read: Read, prompt: list[int], budget: int, draft: Sequence[int], dropped: Callable[[], bool], again: bool = False,
    ) -> list[int]:
        ahead = Draft([*draft, self._end] if draft else [])
        written: list[int] = []
        held = 0  # how much of the prompt and the text the engine still has as it is

        def read_behind(guess: list[int], wanted: int) -> np.ndarray:
            """The last *wanted* scores with *guess* behind the text so far."""
            nonlocal held
            text = [*prompt, *written]
            start, held = min(held, len(text)), len(text)
            return read([*text[start:], *guess], start, wanted)

        while not dropped():
            guesses, began = ahead.propose(_IN_ONE_PASS), len(written)
            rows = read_behind(guesses, 1 + len(guesses))
            held += len(guesses)
            as_guessed = True
            while as_guessed:
                at = len(written)
                scores = rows[at - began]
                if again and not written:
                    chances = np.exp(scores - scores.max())
                    sure = float(chances[self._no_words].sum() / chances.sum())
                    if sure > _SURE_OF_SILENCE:
                        return []
                    _logger.info("Nothing written, though only %.4f sure of silence. Written again, from a word on.", sure)
                    scores[self._no_words] = -np.inf
                best = int(scores.argmax())
                likely = self._likely_names(scores) if not written or best in self._starts_word else []
                for token in self._best_name(read_behind, scores, likely, written) or [best]:
                    if token == self._end:
                        return written
                    written.append(token)
                    if len(written) == budget or is_looping(written, budget):
                        return written
                as_guessed = written[at:] == guesses[at - began:len(written) - began]
                if not as_guessed:
                    held = min(held, len(prompt) + at)
            ahead.advance(written[began:])
        return written

    def _likely_names(self, scores: np.ndarray) -> list["list[_Letter]"]:
        if not self._spellings:
            return []
        beginnings = np.maximum.reduceat(scores[self._firsts], self._first_at)
        return [self._spellings[i] for i in np.flatnonzero(beginnings >= scores.max() - _NAME_START)]

    def _best_name(
        self, read_behind: Callable[[list[int], int], np.ndarray], scores: np.ndarray, likely: list["list[_Letter]"], written: list[int],
    ) -> list[int] | None:
        """One pass reads a name to its end as it is usually cut. Another one is only needed where the model prefers another cut.

        A name isn't taken from the list twice in a row: behind it the model still wants to write what it heard, and the name fits again.
        """
        after = {(): scores}
        best, limit = None, _NAME_LIMIT
        for on in likely:
            cost, letter, tokens = 0.0, 0, []
            while True:
                if tuple(tokens) not in after:
                    guess = [*tokens, *on[letter].usual]
                    after |= {tuple(guess[:end]): row for end, row in enumerate(read_behind(guess, len(guess)), start=1)}
                now = after[tuple(tokens)]
                if not on[letter].ends:
                    if int(now.argmax()) not in self._goes_on and tokens != written[-len(tokens):]:
                        best, limit = tokens, cost
                    break
                pick = int(now[on[letter].tokens].argmax())
                tokens.append(int(on[letter].tokens[pick]))
                cost += float(now.max() - now[tokens[-1]])
                if cost >= limit:
                    break
                letter = on[letter].ends[pick]
        return best

    def _spelling(self, name: str) -> "list[_Letter] | None":
        """At each letter, the pieces that spell on from there to the whole name; None if none do from the first."""
        text = "".join(_WORD_MARK + word for word in name.split())
        on = [_Letter([], [], [])] * (len(text) + 1)
        for start in reversed(range(len(text))):
            ends = range(start + 1, min(len(text), start + self._longest_piece) + 1)
            ends = [end for end in ends if text[start:end] in self._spoken and (end == len(text) or on[end].ends)]
            tokens = [self._spoken[text[start:end]] for end in ends]
            on[start] = _Letter(tokens, ends, [tokens[-1], *on[ends[-1]].usual] if ends else [])
        return on if 0 < len(text) <= _LONGEST_NAME and on[0].ends else None


class _Letter:
    """The pieces a name can go on with from one of its letters, the letter each of them leads to, and the usual way to the end: the
    longest piece each time."""

    def __init__(self, tokens: list[int], ends: list[int], usual: list[int]) -> None:
        self.tokens, self.ends, self.usual = np.array(tokens, np.intp), ends, usual


def _as_bytes(piece: str) -> bytes:
    if raw := _RAW_BYTE.fullmatch(piece):
        return bytes.fromhex(raw[1])
    return b"" if _CONTROL.fullmatch(piece) else piece.replace(_WORD_MARK, " ").encode()
