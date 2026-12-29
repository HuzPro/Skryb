"""General word alternative cycling and context ranking for select-and-re-dictate.

Selecting a word the model got wrong (or repeating the same word over an
already-tried choice) cycles through homophones, digit/word equivalents, and
phonetically close decoder alternatives. Surrounding text from the caret orders
the remaining untried options without ever pulling the user back to a word
already rejected at that spot.
"""

from __future__ import annotations

import importlib.resources
import json
import logging
import re
import struct
import threading
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

from skryb.output.caret_context import CaretContext, PASSWORD_BOX

_logger = logging.getLogger(__name__)

_ASSET_NAME = "word_alternatives.zlib"
_ASSET_MAGIC = b"SKWA"
_ASSET_VERSION = 1

_EDGES = " \t\r\n.,;:!?\"'“”‘’()[]{}\u2026"
_POSSESSIVE = re.compile(r"['’]s$", re.IGNORECASE)
_WORD_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")
_CHAIN_TTL_SECONDS = 45.0

_TIER_EXACT_BONUS = 2.5
_TIER_NEAR_BONUS = 2.0
_TIER_BEAM_BASE = 1.2
_TIER_BEAM_STEP = 0.15
_MIN_BEAM_BONUS = 0.1

_DIGIT_TO_WORD: dict[str, str] = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
    "14": "fourteen", "15": "fifteen", "16": "sixteen", "17": "seventeen",
    "18": "eighteen", "19": "nineteen", "20": "twenty", "30": "thirty",
    "40": "forty", "50": "fifty", "60": "sixty", "70": "seventy",
    "80": "eighty", "90": "ninety", "100": "hundred",
}
_WORD_TO_DIGIT: dict[str, str] = {word: digit for digit, word in _DIGIT_TO_WORD.items()}
# A letter that ends a label, like the "A" of "1A", and what may stand after it. "I" is a word and "O" a spoken zero.
LABEL_LETTER = r"[A-HJ-NP-Za-hj-np-z](?![\w'’-])"
LABEL_END = r"(?!\.[ ]?\w\b)(?!,[ ]*an?\b)(?=[ \t]*(?:$|[\r\n.,;:!?)])|[ ]+(?:and|or|through|versus|vs)\b)"
_LABEL_LETTER_NEXT = re.compile(rf"[ \t]*{LABEL_LETTER}{LABEL_END}")
_DIGIT_IN_A_LABEL_BONUS = 10.0
_PRONOUN_I = frozenset({"i", "i'm", "i'll", "i've", "i'd"})


class WordAlternativesLexicon:
    """Compact pronunciation, homophone, and bigram context table."""

    def __init__(
        self,
        words: Sequence[str],
        prons: dict[str, list[str]],
        homophones: dict[str, list[str]],
        near: dict[str, list[str]],
        uni: Sequence[int],
        bow: Sequence[int],
        bigrams: dict[int, int],
    ) -> None:
        self._word_id = {word: idx for idx, word in enumerate(words)}
        self._prons = {word: tuple(codes) for word, codes in prons.items()}
        self._homophones = {code: tuple(members) for code, members in homophones.items()}
        self._near = {word: tuple(members) for word, members in near.items()}
        self._uni = tuple(uni)
        self._bow = tuple(bow)
        self._bigrams = bigrams

    @classmethod
    def empty(cls) -> WordAlternativesLexicon:
        return cls((), {}, {}, {}, (), (), {})

    @classmethod
    def from_compressed_bytes(cls, compressed: bytes) -> WordAlternativesLexicon:
        raw = zlib.decompress(compressed)
        magic, meta_len, n_words, n_bi, version = struct.unpack_from("<4sIIII", raw, 0)
        if magic != _ASSET_MAGIC or version != _ASSET_VERSION:
            raise ValueError(f"Unsupported word_alternatives asset header: {magic!r} v{version}")
        pos = 20
        meta = json.loads(raw[pos:pos + meta_len].decode("utf-8"))
        pos += meta_len
        uni = struct.unpack_from(f"<{n_words}h", raw, pos)
        pos += n_words * 2
        bow = struct.unpack_from(f"<{n_words}h", raw, pos)
        pos += n_words * 2
        bigrams: dict[int, int] = {}
        for left_id, right_id, score in struct.iter_unpack("<HHh", raw[pos:pos + n_bi * 6]):
            bigrams[(left_id << 16) | right_id] = score
        return cls(
            meta["words"], meta["prons"], meta["hom"], meta["near"], uni, bow, bigrams,
        )

    def is_known_word(self, word: str) -> bool:
        key = _normalize_word(word)
        return key in self._word_id or key in _DIGIT_TO_WORD

    def pronunciations(self, word: str) -> tuple[str, ...]:
        key = _spoken_key(word)
        return self._prons.get(key, ())

    def exact_homophones(self, word: str) -> tuple[str, ...]:
        """All common English homophones and digit/word forms sharing a sound with *word*."""
        key = _normalize_word(word)
        spoken = _spoken_key(key)
        seen: set[str] = {key}
        ordered: list[str] = []

        def add(item: str) -> None:
            if item and item not in seen:
                seen.add(item)
                ordered.append(item)

        if spoken != key:
            add(spoken)
        if spoken in _WORD_TO_DIGIT:
            add(_WORD_TO_DIGIT[spoken])
        for code in self._prons.get(spoken, ()):
            for member in self._homophones.get(code, ()):
                add(member)
                if member in _WORD_TO_DIGIT:
                    add(_WORD_TO_DIGIT[member])
        return tuple(ordered)

    def near_homophones(self, word: str) -> tuple[str, ...]:
        key = _normalize_word(word)
        spoken = _spoken_key(key)
        return tuple(item for item in self._near.get(spoken, ()) if item != key)

    def shares_exact_sound(self, first: str, second: str) -> bool:
        a, b = _normalize_word(first), _normalize_word(second)
        if not a or not b:
            return False
        if a == b:
            return True
        sa, sb = _spoken_key(a), _spoken_key(b)
        if sa == sb:
            return True
        pa, pb = self._prons.get(sa, ()), self._prons.get(sb, ())
        return bool(pa and pb and not set(pa).isdisjoint(pb))

    def sounds_close(self, first: str, second: str, *, allow_beam_slack: bool = False) -> bool:
        """Whether *first* and *second* sound close enough to be a re-dictation of the same word."""
        a, b = _normalize_word(first), _normalize_word(second)
        if not a or not b:
            return False
        if self.shares_exact_sound(a, b):
            return True
        sa, sb = _spoken_key(a), _spoken_key(b)
        if sb in self._near.get(sa, ()) or sa in self._near.get(sb, ()):
            return True
        pa, pb = self._prons.get(sa, ()), self._prons.get(sb, ())
        if pa and pb:
            return _phonemes_close(pa, pb, allow_beam_slack=allow_beam_slack)
        return _spelling_close(sa, sb)

    def context_score(self, before: str, candidate: str, after: str) -> float:
        """Katz-backoff bigram log10 score of *candidate* between *before* and *after*."""
        prev_word = _edge_word(before, take_last=True)
        next_word = _edge_word(after, take_last=False)
        spoken = _spoken_key(candidate)
        pid = self._word_id.get(prev_word)
        cid = self._word_id.get(spoken)
        nid = self._word_id.get(next_word)
        c_uni = self._uni[cid] if cid is not None else -750
        c_bow = self._bow[cid] if cid is not None else -35
        p_bow = self._bow[pid] if pid is not None else -35
        n_uni = self._uni[nid] if nid is not None else -750

        left_key = (pid << 16) | cid if pid is not None and cid is not None else -1
        s_left = (self._bigrams[left_key] if left_key in self._bigrams else (p_bow + c_uni)) / 100.0

        right_key = (cid << 16) | nid if cid is not None and nid is not None else -1
        if right_key in self._bigrams:
            s_right = self._bigrams[right_key] / 100.0
        elif next_word == "</s>":
            s_right = (c_bow - 350) / 100.0
        else:
            s_right = (c_bow + n_uni) / 100.0
        return s_left + s_right


@cache
def default_lexicon() -> WordAlternativesLexicon:
    try:
        return _load_default_lexicon()
    except Exception:  # noqa: BLE001 - a missing asset must never stop dictation
        _logger.warning("Could not load %s; falling back to an empty alternatives table.", _ASSET_NAME, exc_info=True)
        return WordAlternativesLexicon.empty()


def _load_default_lexicon() -> WordAlternativesLexicon:
    compressed = importlib.resources.files(__package__).joinpath(_ASSET_NAME).read_bytes()
    return WordAlternativesLexicon.from_compressed_bytes(compressed)


@dataclass(frozen=True)
class _RepickChain:
    anchor: tuple[int, str, str]
    root_word: str
    tried: tuple[str, ...]
    last_pasted: str
    expires_at: float


class RepickMemory:
    """Short-lived per-spot memory of words already tried while cycling alternatives.

    Kept strictly in memory and skipped for password boxes.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic, ttl_seconds: float = _CHAIN_TTL_SECONDS) -> None:
        self._clock = clock
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._chain: _RepickChain | None = None

    def active(self, anchor: tuple[int, str, str], selected_canon: str) -> _RepickChain | None:
        now = self._clock()
        with self._lock:
            chain = self._chain
            if chain is None or now > chain.expires_at or chain.anchor != anchor:
                return None
            if chain.last_pasted != selected_canon:
                return None
            return chain

    def record(
        self,
        anchor: tuple[int, str, str],
        root_word: str,
        tried: Sequence[str],
        last_pasted: str,
    ) -> None:
        deduped = tuple(dict.fromkeys(tried))
        with self._lock:
            self._chain = _RepickChain(
                anchor=anchor,
                root_word=root_word,
                tried=deduped,
                last_pasted=last_pasted,
                expires_at=self._clock() + self._ttl,
            )

    def clear(self) -> None:
        with self._lock:
            self._chain = None


def label_letter_follows(context: CaretContext) -> bool:
    """Whether the selection is the number of a label, as in "[To] a" or "[One] B, two B"."""
    return _LABEL_LETTER_NEXT.match(context.after) is not None


def repick_word(
    text: str,
    context: CaretContext,
    *,
    alternatives: Sequence[str] = (),
    memory: RepickMemory | None = None,
    hwnd: int = 0,
    lexicon: WordAlternativesLexicon | None = None,
    secret: bool = False,
    numbers: bool = False,
) -> str | None:
    """Return *text* with the next alternative word when re-dictating over a single-word selection.

    With *numbers*, the number of a label ("2a") is tried as digits first.

    Returns ``None`` when the user dictated a different word (normal replacement)
    or when no alternative exists.
    """
    if context is PASSWORD_BOX or not context.selected.strip():
        return None
    said = text.strip(_EDGES)
    chosen = context.selected.strip(_EDGES)
    if not said or not chosen or len(said.split()) != 1 or len(chosen.split()) != 1:
        return None
    said_base, said_tail = _split_possessive(said)
    chosen_base, chosen_tail = _split_possessive(chosen)
    if said_tail.casefold() != chosen_tail.casefold():
        return None

    lex = lexicon or default_lexicon()
    said_canon = _normalize_word(said_base)
    chosen_canon = _normalize_word(chosen_base)
    if not said_canon or not chosen_canon:
        return None

    anchor = _anchor_for(hwnd, context)
    chain = memory.active(anchor, chosen_canon) if memory is not None and not secret else None
    chain_applies = chain is not None and (
        said_canon == chosen_canon
        or said_canon in chain.tried
        or lex.sounds_close(said_canon, chain.root_word, allow_beam_slack=True)
        or lex.sounds_close(said_canon, chosen_canon, allow_beam_slack=True)
    )
    if not chain_applies:
        chain = None

    should_repick = (
        said_canon == chosen_canon
        or (chain is not None and said_canon in chain.tried)
        or lex.shares_exact_sound(said_canon, chosen_canon)
    )
    if not should_repick:
        if memory is not None and not secret:
            if lex.sounds_close(said_canon, chosen_canon):
                tried = (*(chain.tried if chain is not None else (chosen_canon,)), said_canon)
                root = chain.root_word if chain is not None else chosen_canon
                memory.record(anchor, root, tried, said_canon)
            else:
                memory.clear()
        return None

    root_word = chain.root_word if chain is not None else said_canon
    candidates = _collect_candidates(lex, said_canon, chosen_canon, root_word, alternatives)
    if not candidates:
        return None

    tried_before = list(chain.tried) if chain is not None else [chosen_canon]
    if chosen_canon not in tried_before:
        tried_before.append(chosen_canon)
    excluded = set(tried_before)

    untried = [(cand, bonus) for cand, bonus in candidates if cand not in excluded]
    wrapped = False
    if not untried:
        wrapped = True
        untried = [(cand, bonus) for cand, bonus in candidates if cand != chosen_canon]
    if not untried:
        return None

    if wrapped and any(cand == root_word for cand, _ in untried):
        picked = root_word
    else:
        in_label = numbers and label_letter_follows(context)

        def fit(item: tuple[str, float]) -> tuple[float, float]:
            word, bonus = item
            digit_bonus = _DIGIT_IN_A_LABEL_BONUS if in_label and word.isdigit() else 0.0
            return bonus + digit_bonus + lex.context_score(context.before, word, context.after), bonus

        picked = max(untried, key=fit)[0]

    if memory is not None and not secret:
        next_tried = [picked] if wrapped else [*tried_before, picked]
        memory.record(anchor, root_word, next_tried, picked)

    start = text.index(said)
    return text[:start] + _display_word(picked) + said_tail + text[start + len(said):]


def _collect_candidates(
    lex: WordAlternativesLexicon,
    said_canon: str,
    chosen_canon: str,
    root_word: str,
    alternatives: Sequence[str],
) -> list[tuple[str, float]]:
    """Gather deduplicated candidates with tier bonuses: exact homophones/digits > near > ASR beam."""
    best_bonus: dict[str, float] = {}
    roots = tuple(dict.fromkeys((root_word, said_canon, chosen_canon)))

    def add(word: str, bonus: float) -> None:
        key = _normalize_word(word)
        if not key:
            return
        if bonus > best_bonus.get(key, -1e9):
            best_bonus[key] = bonus

    for root in roots:
        add(root, _TIER_EXACT_BONUS)
        for member in lex.exact_homophones(root):
            add(member, _TIER_EXACT_BONUS)
        for member in lex.near_homophones(root):
            add(member, _TIER_NEAR_BONUS)

    for rank, raw_alt in enumerate(alternatives):
        alt_base, alt_tail = _split_possessive(raw_alt.strip(_EDGES))
        if alt_tail:
            continue
        alt = _normalize_word(alt_base)
        if not alt or alt in best_bonus:
            continue
        if not lex.is_known_word(alt):
            continue
        if not any(lex.sounds_close(alt, root, allow_beam_slack=True) for root in roots):
            continue
        bonus = max(_MIN_BEAM_BONUS, _TIER_BEAM_BASE - _TIER_BEAM_STEP * rank)
        add(alt, bonus)
        for member in lex.exact_homophones(alt):
            add(member, max(_MIN_BEAM_BONUS, bonus - 0.1))

    return list(best_bonus.items())


def _anchor_for(hwnd: int, context: CaretContext) -> tuple[int, str, str]:
    return hwnd, context.before.rstrip(), context.after.lstrip()


def _phonemes_close(first: tuple[str, ...], second: tuple[str, ...], *, allow_beam_slack: bool) -> bool:
    import jellyfish

    for p1 in first:
        for p2 in second:
            max_len = max(len(p1), len(p2))
            if max_len == 0:
                continue
            dist = jellyfish.damerau_levenshtein_distance(p1, p2)
            if dist == 0:
                return True
            if max_len <= 2:
                if allow_beam_slack and dist == 1 and p1[0] == p2[0]:
                    return True
                continue
            if max_len == 3:
                if dist == 1:
                    return True
                continue
            ratio = dist / max_len
            if ratio <= (0.50 if allow_beam_slack else 0.35):
                return True
    return False


def _spelling_close(first: str, second: str) -> bool:
    if not first or not second or max(len(first), len(second)) < 3:
        return False
    import jellyfish

    k1, k2 = jellyfish.metaphone(first), jellyfish.metaphone(second)
    if k1 and k1 == k2 and len(k1) >= 2:
        return True
    return jellyfish.damerau_levenshtein_distance(first, second) / max(len(first), len(second)) <= 0.34


_BEFORE_BREAK = frozenset(".!?\n\r;:")
_AFTER_BREAK = frozenset(".!?,;:\n\r)]}\"")
_EDGE_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+")


def _edge_word(text: str, *, take_last: bool) -> str:
    if take_last:
        trimmed = text.rstrip(" \t")
        if not trimmed or trimmed[-1] in _BEFORE_BREAK:
            return "<s>"
        tokens = _EDGE_TOKEN.findall(trimmed.replace("\u2019", "'").lower())
        return _DIGIT_TO_WORD.get(tokens[-1], tokens[-1]) if tokens else "<s>"
    trimmed = text.lstrip(" \t")
    if not trimmed or trimmed[0] in _AFTER_BREAK:
        return "</s>"
    tokens = _EDGE_TOKEN.findall(trimmed.replace("\u2019", "'").lower())
    return _DIGIT_TO_WORD.get(tokens[0], tokens[0]) if tokens else "</s>"


def _normalize_word(word: str) -> str:
    return word.strip(_EDGES).replace("\u2019", "'").casefold()


def _spoken_key(word: str) -> str:
    key = _normalize_word(word)
    return _DIGIT_TO_WORD.get(key, key)


def _split_possessive(word: str) -> tuple[str, str]:
    match = _POSSESSIVE.search(word)
    if match is None or match.start() == 0:
        return word, ""
    base = word[:match.start()]
    # Keep contractions like "it's", "who's", "there's" intact instead of splitting off "'s".
    if word.replace("\u2019", "'").casefold() in (
        "it's", "that's", "what's", "who's", "he's", "she's", "there's", "where's", "let's", "here's",
    ):
        return word, ""
    return base, word[match.start():]


def _display_word(word: str) -> str:
    if word in _PRONOUN_I:
        return "I" + word[1:]
    return word
