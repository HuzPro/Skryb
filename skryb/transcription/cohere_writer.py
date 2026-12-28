"""What Cohere Transcribe 2.0 writes, decided from the scores an engine gives every token.

The likeliest token each time, with two things on top. A draft, which is what the same sound came out as before, is checked many tokens
in one pass and changes nothing but the time it takes. And names to listen for, much as Parakeet's decoder does (``native/tdt``):
where a word starts, each name with a likely enough beginning is spelled out, in the pieces the tokenizer cuts it into. What the model
would rather have written at each of them adds up to the name's cost, and the cheapest name below its limit is written.
"""

import logging
import math
import re
from collections.abc import Callable, Generator, Sequence
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from skryb.transcription.qwen3_asr_adapter import is_looping
from skryb.transcription.speculative_draft import Draft

LANGUAGES = frozenset({"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"})
# Told another language than the one that is spoken, it writes little that is right. So where it is this sure of the one it would name
# itself, it writes in that: right for 336 of 338 public recordings in 13 other languages. A name or a greeting said alone passes for
# another one, too: 9 times in 3,675 English dictations read by both sizes, with at most 1 s of a voice in them. So it takes 1.5 s of
# one, in windows of 32 ms, or a short answer in a language that somebody has spoken here for 3 s at a time.
_SURE_OF_A_LANGUAGE, _LONG_ENOUGH, _SPOKEN_HERE = 0.99, 47, 94
# How likely it found each step of a text, as the average of the logs. Below this it mostly doesn't know the language. So it was for
# 341 of 394 public recordings in 15 languages it can't write, for none of 400 in those it can and for 40 of 3,675 dictations.
_DOUBTED, _FEWEST_STEPS = -0.25, 5
# The model reads 512 tokens at most: the prompt, then these, then the rest of a draft or of a name.
MOST_WRITTEN = 442
_IN_ONE_PASS = 32
_LONGEST_NAME = 60
# A name may cost one point a letter, at least 8 and at most 20: a long one is hardly ever near by chance.
_NAME_START, _LOWEST_LIMIT, _HIGHEST_LIMIT = 5.0, 8, 20
# So many tokens behind itself a name isn't taken from the list again, nor is another one in its place. The model still wants to write
# what it heard there, so the names that sound like it ("EUR", "Euro", "European Union") would take turns until the text is full.
_NOT_AGAIN_WITHIN = 8
# With this much doubt whether anything was said the detector is asked, for 4 in 100 dictations. Where it never finds a voice this
# likely, nobody speaks. That is wrong for 1 of 20,000 public recordings with words, very quiet and whispered ones among them.
_DOUBT, _MAYBE_A_VOICE = 0.0001, 0.3
# A text that came out empty is written again where a voice is sure for so many windows of 32 ms and the model isn't this sure of
# silence, as it is where there is none. It loses whole sentences. In laughter it only finds "Thank you." or "Ha ha ha".
_SURELY_A_VOICE, _FEWEST_WINDOWS, _SURE_OF_SILENCE, _FEWEST_WORDS = 0.8, 12, 0.998, 4
_WORD_MARK = "\u2581"
# It sets commas round every "uh", whether the sentence has one there ("fine, uh, but late") or not ("open the, uh, gate"). Where it finds
# the next word so much likelier (in logs) without the comma than behind it, the commas go: 471 of 776 in 537 dictations.
_HESITATION, _NO_COMMA_THERE = re.compile(r"\u2581?(?:um|uh)", re.IGNORECASE), 3.0
# What may follow a listed name inside the same word: "Ngozis", "Slacked".
_ENDINGS = frozenset({"s", "es", "ed", "er", "ing"})
_CONTROL = re.compile(r"<\|.*\|>|<unk>|<pad>")
_LANGUAGE = re.compile(r"<\|([a-z]{2}|unklang)\|>")
_RAW_BYTE = re.compile(r"<0x([0-9A-F]{2})>")
_WORD = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]|[\w'\u2019-]+")  # Japanese and Chinese have no spaces, so each letter counts
_ALT_EDGES = " \t\r\n.,;:!?\"'()[]{}-。\u2026"
_ALT_WORD = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'\u2019-]*$")
_ALT_FIRST = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'\u2019-]*$")
_ALT_CONT = re.compile(r"^[A-Za-z0-9'\u2019-]+$")
_ALT_PUNCT = frozenset({".", "?", "!", "..."})
_ALT_BEAM_WIDTH = 12
_ALT_MAX_TOKENS = 6
_ALT_TOP_EXPAND = 8
# A real standalone word's EOS penalty can reach ~-4 (e.g. "To"), while a cut-off subword fragment is far lower.
_ALT_MIN_EOS_DELTA = -5.5
_ALT_EOS_WEIGHT = 0.25
_ALT_MAX_GAP = 14.0

_logger = logging.getLogger(__name__)

# Tokens to read, the position to read them at, over what was read there and behind it before, and after how many of the last of them
# the scores of every token for coming next are wanted.
Asked = tuple[list[int], int, int]
Read = Callable[[list[int], int, int], np.ndarray]


class Written(NamedTuple):
    tokens: list[int]
    language: str | None = None  # None where the model was left to find out
    unsure: bool = False  # so much in doubt that another model may well do better
    draft: Sequence[int] = ()  # what the model would write again for the same sound, with the commas that were left out
    log_chance: float = 0.0  # how likely it found the text, as the average of the logs
    steps: int = 0  # of so many steps
    language_chance: float = 1.0  # how likely it finds that this language is spoken


class Listed(NamedTuple):
    """The names to listen for: the tokens of each and its limit, and every token that one of them may begin with."""

    names: Sequence[tuple[list[int], int]] = ()
    firsts: np.ndarray = np.empty(0, np.intp)
    first_at: np.ndarray = np.empty(0, np.intp)

    def likely(self, scores: np.ndarray) -> list[tuple[list[int], int]]:
        """Each one whose beginning is likely here, whichever piece the model would begin it with."""
        if not self.names:
            return []
        beginnings = np.maximum.reduceat(scores[self.firsts], self.first_at)
        return [self.names[i] for i in np.flatnonzero(beginnings >= scores.max() - _NAME_START)]


class CohereWriter:
    def __init__(self, pieces: Sequence[str]) -> None:
        self.names: tuple[str, ...] = ()
        self.listed = Listed()  # the same names
        self._tokens = {piece: token for token, piece in enumerate(pieces)}
        self._bytes = list(map(_as_bytes, pieces))
        self._end, self._verbatim, self._clean = (self._tokens[f"<|{name}|>"] for name in ("endoftext", "verbatim", "clean"))
        self._no_words = [token for piece, token in self._tokens.items() if piece == _WORD_MARK or _CONTROL.fullmatch(piece)]
        self._languages = {token: named[1] for piece, token in self._tokens.items() if (named := _LANGUAGE.fullmatch(piece))}
        self._spoken_here: set[int] = set()
        written_out = lambda piece: not (_CONTROL.fullmatch(piece) or _RAW_BYTE.fullmatch(piece))
        self._spoken = {piece: token for piece, token in self._tokens.items() if written_out(piece)}
        self._starts_word = {token for piece, token in self._spoken.items() if piece.startswith(_WORD_MARK)}
        self._comma = self._tokens.get(",")
        self._hesitations = {token for piece, token in self._spoken.items() if _HESITATION.fullmatch(piece)}
        self._goes_on = {token for piece, token in self._spoken.items() if piece[:1].isalpha() and piece not in _ENDINGS}
        self._single_word_masks: tuple[np.ndarray, np.ndarray, frozenset[int]] | None = None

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
        spelled = ("".join(_WORD_MARK + word for word in name.split()) for name in names)
        cuts = {text: cut for text in spelled if 0 < len(text) <= _LONGEST_NAME and len(cut := self._cut(text)) <= _LONGEST_NAME}
        firsts = [[self._spoken[text[:end]] for end in range(1, len(text) + 1) if text[:end] in self._spoken] for text in cuts]
        self.listed = Listed(
            [(cut, min(max(len(text), _LOWEST_LIMIT), _HIGHEST_LIMIT)) for text, cut in cuts.items()],
            np.array([token for tokens in firsts for token in tokens], np.intp), np.cumsum([0, *map(len, firsts)])[:-1],
        )

    def write(
        self, read: Read, prompt: list[int], budget: int, draft: Sequence[int] = (), dropped: Callable[[], bool] = lambda: False,
        voice: Callable[[], np.ndarray] = lambda: np.full(1, 0.5),
    ) -> Written:
        """The tokens after *prompt*, at most *budget* and until the model ends them, or *dropped*.

        *voice* gives the chance of a voice in each 32 ms of the sound. It is only asked where the model hears another language than it is
        told, or isn't sure that there are words. Those it finds without a voice are made up. And once in about 1,500 recordings it writes
        nothing for a whole sentence. Where somebody speaks, it then has to begin with a word, and what was said comes out.
        """
        text = self.steps(prompt, budget, voice, self.listed, draft, dropped)
        step = next(text)
        while not isinstance(step, Written):
            step = text.send(read(*step))
        return step

    def steps(
        self, prompt: list[int], budget: int, voice: Callable[[], np.ndarray], listed: Listed, draft: Sequence[int] = (),
        dropped: Callable[[], bool] = lambda: False,
    ) -> Generator[Asked | Written, np.ndarray, None]:
        """``write`` for who reads for several texts at once: what it wants to read next, each time it gets the scores, and at last the text."""
        yield (yield from self._write_or_again(prompt, budget, voice, listed, draft, dropped))

    def _write_or_again(
        self, prompt: list[int], budget: int, voice: Callable[[], np.ndarray], listed: Listed, draft: Sequence[int],
        dropped: Callable[[], bool],
    ) -> Generator[Asked, np.ndarray, Written]:
        written = yield from self._write(prompt, budget, draft, dropped, voice, listed)
        if self.text(written.tokens) or dropped() or (voice() > _SURELY_A_VOICE).sum() < _FEWEST_WINDOWS:
            return written
        if self._clean in prompt:
            word_for_word = [self._verbatim if token == self._clean else token for token in prompt]
            heard = yield from self._write(word_for_word, budget, (), dropped, voice, listed)
            if self.text(heard.tokens):  # nothing but ums, so rightly left out
                return written
        found = yield from self._write(prompt, budget, (), dropped, voice, listed, again=True)
        return found if len(set(_WORD.findall(self.text(found.tokens).casefold()))) >= _FEWEST_WORDS else written

    def _write(
        self, prompt: list[int], budget: int, draft: Sequence[int], dropped: Callable[[], bool], voice: Callable[[], np.ndarray],
        listed: Listed, again: bool = False,
    ) -> Generator[Asked, np.ndarray, Written]:
        ahead = Draft([*draft, self._end] if draft else [])
        written: list[int] = []
        steps: list[float] = []  # the log of the likeliest token's chance at each, but for names from the list
        halts: dict[int, np.ndarray] = {}  # the scores at each comma and "uh"
        held = 0  # how much of the prompt and the text the engine still has as it is
        language_chance = 1.0

        def read_behind(guess: list[int], wanted: int) -> Generator[Asked, np.ndarray, np.ndarray]:
            """The last *wanted* scores with *guess* behind the text so far."""
            nonlocal held
            text = [*prompt, *written]
            start, held = min(held, len(text)), len(text)
            return (yield [*text[start:], *guess], start, wanted)

        def so_far() -> Written:
            language, log_chance = self._languages.get(prompt[-1]), sum(steps) / max(len(steps), 1)
            surely_arabic = language == "ar" and language_chance > _SURE_OF_A_LANGUAGE  # no other model here does better in that
            unsure = len(steps) >= _FEWEST_STEPS and log_chance < _DOUBTED and not surely_arabic
            tokens = self._without_spare_commas(written, halts) if language == "en" else written  # "um" is a word in German
            return Written(
                tokens, language if language in LANGUAGES else None, unsure, written, log_chance, len(steps), language_chance,
            )

        while not dropped():
            guesses, began, opening = ahead.propose(_IN_ONE_PASS), len(written), not held
            rows = yield from read_behind(guesses, opening + 1 + len(guesses))
            if opening:
                named, likely = self._surely_named(rows[0])
                if named is not None and named != prompt[-1] and self._counts(named, (voice() > _SURELY_A_VOICE).sum()):
                    prompt, held, language_chance = [*prompt[:-1], named], len(prompt) - 1, likely[named]
                    continue
                rows, language_chance = rows[1:], likely.get(prompt[-1], 1.0)
            held += len(guesses)
            as_guessed = True
            while as_guessed:
                at = len(written)
                scores = rows[at - began]
                if again and not written:
                    if (sure := self._sure_of_silence(scores)) > _SURE_OF_SILENCE:
                        return Written([])
                    _logger.info("Nothing written though somebody speaks, only %.4f sure of silence. Written again, from a word on.", sure)
                    scores[self._no_words] = -np.inf
                best = int(scores.argmax())
                if best not in self._no_words and all(token in self._no_words for token in written):  # its first word
                    if self._sure_of_silence(scores) > _DOUBT and voice().max(initial=0) < _MAYBE_A_VOICE:
                        return Written([])
                likely = listed.likely(scores) if not written or best in self._starts_word else []
                if not written and best in self._no_words:  # nobody speaks, or a text whose first word has no piece with the mark
                    likely = [(name, limit) for name, limit in likely if name[0] == best]
                name = yield from self._best_name(read_behind, scores, likely, written)
                if not name:
                    steps.append(_log_chance(scores, best))
                for token in name or [best]:
                    if token == self._end:
                        return so_far()
                    if token == self._comma or token in self._hesitations:
                        halts[len(written)] = scores.copy()
                    written.append(token)
                    if len(written) == budget or is_looping(written, budget):
                        return so_far()
                as_guessed = written[at:] == guesses[at - began:len(written) - began]
                if not as_guessed:
                    held = min(held, len(prompt) + at)
            ahead.advance(written[began:])
        return so_far()

    def _without_spare_commas(self, written: list[int], halts: dict[int, np.ndarray]) -> list[int]:
        spare: set[int] = set()
        for at in halts:
            if at - 1 not in halts or written[at - 1] != self._comma or written[at] == self._comma:
                continue
            next_word = next((place for place in range(at, len(written)) if place not in halts), None)
            if next_word is None:
                break
            without, behind = (_log_chance(halts[place], written[next_word]) for place in (at - 1, at))
            if without - behind > _NO_COMMA_THERE:
                spare |= {place for place in range(at - 1, next_word) if written[place] == self._comma}
        return [token for place, token in enumerate(written) if place not in spare]

    def _surely_named(self, scores: np.ndarray) -> tuple[int | None, dict[int, float]]:
        """The language the model would name here, if it is one it writes and there is hardly a doubt, and how likely it finds each."""
        known = list(self._languages)
        chances = np.exp(scores[known] - scores[known].max())
        likely = dict(zip(known, (chances / chances.sum()).tolist(), strict=True))
        likeliest = max(likely, key=likely.__getitem__)
        return likeliest if self._languages[likeliest] in LANGUAGES and likely[likeliest] > _SURE_OF_A_LANGUAGE else None, likely

    def _counts(self, language: int, windows: int) -> bool:
        """Whether there is so much of a voice that this language isn't just a name or a greeting."""
        if windows >= _SPOKEN_HERE:
            self._spoken_here.add(language)
        return windows >= (_FEWEST_WINDOWS if language in self._spoken_here else _LONG_ENOUGH)

    def _sure_of_silence(self, scores: np.ndarray) -> float:
        chances = np.exp(scores - scores.max())
        return float(chances[self._no_words].sum() / chances.sum())

    def _best_name(
        self, read_behind: Callable[[list[int], int], Generator[Asked, np.ndarray, np.ndarray]], scores: np.ndarray,
        likely: list[tuple[list[int], int]], written: list[int],
    ) -> Generator[Asked, np.ndarray, list[int]]:
        """The tokens of the cheapest name, none if no name is near enough. One pass reads a name to its end."""
        best, cheapest = [], math.inf
        for name, limit in likely:
            cost, most = float(scores.max() - scores[name[0]]), min(limit, cheapest)
            if cost >= most:
                continue
            behind = yield from read_behind(name, len(name))
            cost += sum(float(row.max() - row[token]) for row, token in zip(behind, name[1:], strict=False))
            if cost < most and int(behind[-1].argmax()) not in self._goes_on:
                best, cheapest = name, cost
        lately = written[-len(best) - _NOT_AGAIN_WITHIN:]
        return [] if any(lately[at:at + len(best)] == best for at in range(len(lately))) else best

    def single_word_alternatives(
        self,
        read: Read,
        prompt: list[int],
        *,
        limit: int = 8,
        beam_width: int = _ALT_BEAM_WIDTH,
        max_tokens: int = _ALT_MAX_TOKENS,
        dropped: Callable[[], bool] = lambda: False,
    ) -> tuple[str, ...]:
        """Ranked single-word spellings the model considers for the already-listened clip.

        Masks out multi-word phrases, fillers, non-ASCII scripts and ALL-CAPS gibberish, and discounts
        the standalone-sentence EOS penalty so clause-incomplete words stay reachable.
        """
        if dropped() or limit <= 0:
            return ()
        first_mask, cont_mask, punct_ids = self._word_beam_masks()
        lp0 = _log_softmax(read(prompt, 0, 1)[0])
        masked0 = np.where(first_mask, lp0, -np.inf)
        plen = len(prompt)
        # (sort_score, word_score, tokens, ended_punct, punct_lp)
        beams: list[tuple[float, float, list[int], bool, float]] = []
        finished: list[tuple[float, float, list[int]]] = []  # (ranked_score, word_score, tokens)

        for token in np.argsort(-masked0)[:beam_width * 2]:
            score = float(masked0[int(token)])
            if not math.isfinite(score):
                break
            beams.append((score, score, [int(token)], False, 0.0))
            if len(beams) == beam_width:
                break

        for _ in range(1, max_tokens):
            if not beams or dropped():
                break
            next_beams: list[tuple[float, float, list[int], bool, float]] = []
            for _sort_score, word_score, tokens, ended_punct, punct_lp in beams:
                if dropped():
                    break
                lp = _log_softmax(read(tokens, plen, 1)[0])
                if ended_punct:
                    terminal_delta = punct_lp + float(lp[self._end])
                    if terminal_delta >= _ALT_MIN_EOS_DELTA:
                        finished.append((word_score + _ALT_EOS_WEIGHT * terminal_delta, word_score, tokens))
                    continue
                masked = np.where(cont_mask, lp, -np.inf)
                best_punct: tuple[float, int] | None = None
                for token in np.argsort(-masked)[:_ALT_TOP_EXPAND]:
                    tid = int(token)
                    step_lp = float(masked[tid])
                    if not math.isfinite(step_lp):
                        break
                    if tid == self._end:
                        if step_lp >= _ALT_MIN_EOS_DELTA:
                            finished.append((word_score + _ALT_EOS_WEIGHT * step_lp, word_score, tokens))
                    elif tid in punct_ids:
                        if step_lp >= _ALT_MIN_EOS_DELTA and (best_punct is None or step_lp > best_punct[0]):
                            best_punct = (step_lp, tid)
                    else:
                        new_word_score = word_score + step_lp
                        next_beams.append((new_word_score, new_word_score, [*tokens, tid], False, 0.0))
                if best_punct is not None:
                    p_lp, p_tid = best_punct
                    next_beams.append((word_score + _ALT_EOS_WEIGHT * p_lp, word_score, [*tokens, p_tid], True, p_lp))
            next_beams.sort(key=lambda item: -item[0])
            beams = next_beams[:beam_width]

        finished.sort(key=lambda item: -item[0])
        if not finished:
            return ()
        best_word_score = max(item[1] for item in finished)
        seen: set[str] = set()
        results: list[str] = []
        for _ranked, word_score, tokens in finished:
            if word_score < best_word_score - _ALT_MAX_GAP:
                continue
            cleaned = self.text(tokens).strip(_ALT_EDGES)
            key = cleaned.casefold()
            if not key or key in seen or not _ALT_WORD.fullmatch(cleaned):
                continue
            seen.add(key)
            results.append(cleaned)
            if len(results) >= limit:
                break
        return tuple(results)

    def _word_beam_masks(self) -> tuple[np.ndarray, np.ndarray, frozenset[int]]:
        if self._single_word_masks is not None:
            return self._single_word_masks
        vocab = len(self._bytes)
        first = np.zeros(vocab, dtype=bool)
        cont = np.zeros(vocab, dtype=bool)
        punct: set[int] = set()
        no_words = set(self._no_words)
        for tid, raw in enumerate(self._bytes):
            if tid == self._end:
                cont[tid] = True
                continue
            if tid in no_words:
                continue
            piece = raw.decode("utf-8", "replace")
            if piece in _ALT_PUNCT:
                cont[tid] = True
                punct.add(tid)
                continue
            if not piece.isascii():
                continue
            stripped = piece.lstrip(" ")
            if not stripped or (len(stripped) >= 3 and stripped.isupper()):
                continue
            if piece.startswith(" ") and _ALT_FIRST.fullmatch(stripped):
                first[tid] = True
            elif not piece.startswith(" ") and _ALT_CONT.fullmatch(piece):
                cont[tid] = True
        self._single_word_masks = (first, cont, frozenset(punct))
        return self._single_word_masks

    def _cut(self, text: str) -> list[int]:
        """The tokenizer's own pieces, the ones the model learned to write a name in: the two neighbours that make the piece with the
        lowest number are joined, again and again. A letter that is in no piece, like the "ø" of "Søren", is spelled in its bytes."""
        in_bytes = lambda letter: [f"<0x{byte:02X}>" for byte in letter.encode()]
        parts = [part for letter in text for part in ([letter] if letter in self._spoken else in_bytes(letter))]
        while joined := [(self._spoken[one + two], at) for at, (one, two) in enumerate(pairwise(parts)) if one + two in self._spoken]:
            at = min(joined)[1]
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        return [self._tokens[part] for part in parts]


def _log_chance(scores: np.ndarray, token: int) -> float:
    return float(scores[token] - scores.max()) - math.log(np.exp(scores - scores.max()).sum())


def _log_softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - float(scores.max())
    return shifted - math.log(float(np.exp(shifted).sum()))


def _as_bytes(piece: str) -> bytes:
    if raw := _RAW_BYTE.fullmatch(piece):
        return bytes.fromhex(raw[1])
    return b"" if _CONTROL.fullmatch(piece) else piece.replace(_WORD_MARK, " ").encode()
