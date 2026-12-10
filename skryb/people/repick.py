"""Dictating over a selection that already says what was dictated picks the other spelling.

Selecting a name the engine got wrong (a double click takes the word and the
space after it) and saying it again asks for a different spelling, not the
same one back. The spellings to cycle through are the entries that sound
like the selection, two people called Mikaela and Michaela say, and the
ordinary word when the entry is a name like "Skryb" that is also "scribe".
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from skryb.output.caret_context import (
    CaretContext,
    at_sentence_start,
    is_multi_word_proper_title,
)
from skryb.people.terms import Term, suggest

_logger = logging.getLogger(__name__)

_MOST_WORDS = 4
_MAX_LEARN_WORDS = 3
# The share of letters two spellings may differ by and still be one name said twice.
_SOUND_DISTANCE = 0.34
_PHONETIC_LEARN_MAX_DISTANCE = 0.50
_CLOSE_EDIT_LEARN_DISTANCE = 0.25
_EDGES = " \t\r\n.,;:!?\"“”()[]{}…"
_POSSESSIVE = re.compile(r"['’]s$", re.IGNORECASE)
_ORDINAL = re.compile(r"\d+(?:st|nd|rd|th)$", re.IGNORECASE)
_URL_PREFIX = re.compile(r"^(?:https?://|www\.)", re.IGNORECASE)
_TECH_SYMBOLS = ("_", "/", "::", "++", "#", "@", ".")

_FUNCTION_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "nor", "for", "yet", "so",
    "as", "at", "by", "from", "in", "into", "of", "off", "on", "onto",
    "out", "over", "to", "up", "with", "about", "after", "before", "between",
    "under", "through", "during", "without", "within", "near", "than", "like",
    "if", "unless", "while", "when", "where", "why", "how", "because", "since",
    "until", "although", "though", "whether",
    "this", "that", "these", "those", "what", "which", "who", "whom", "whose",
    "i", "i'm", "i'll", "i've", "i'd",
    "me", "my", "mine", "we", "we're", "we've", "we'll", "we'd", "us", "our", "ours",
    "you", "you're", "you've", "you'll", "you'd", "your", "yours",
    "he", "he's", "he'll", "he'd", "him", "his", "she", "she's", "she'll", "she'd", "her", "hers",
    "it", "its", "it's", "it'll",
    "they", "they're", "they've", "they'll", "they'd", "them", "their", "theirs",
    "there", "there's", "here", "here's", "that's", "what's", "who's", "let's", "then", "now",
    "is", "isn't", "am", "are", "aren't", "was", "wasn't", "were", "weren't", "be", "been", "being",
    "have", "haven't", "has", "hasn't", "had", "hadn't",
    "do", "don't", "does", "doesn't", "did", "didn't", "done",
    "can", "cannot", "can't", "could", "couldn't", "will", "won't", "would", "wouldn't",
    "shall", "should", "shouldn't", "may", "might", "must", "ain't",
    "not", "no", "yes", "yeah", "yep", "nope", "ok", "okay",
    "just", "only", "also", "very", "too", "all", "any", "some", "each", "every",
    "more", "most", "much", "many", "few", "other", "another", "such", "own", "same",
    "one", "two", "three",
})
_LEADING_DETERMINERS = frozenset({
    "a", "an", "the", "my", "our", "your", "his", "her", "their", "its",
    "this", "that", "these", "those",
})


@dataclass(frozen=True)
class Repick:
    text: str
    # The spellings that were dictated over, to suggest as heard-as when *written* is an entry.
    heard: tuple[str, ...]
    written: str | None


def repick(text: str, selected: str, terms: Sequence[Term]) -> Repick | None:
    """*text* with the next spelling after the selection's, or None when it says something else."""
    said, chosen = text.strip(_EDGES), selected.strip(_EDGES)
    if not said or not chosen or len(chosen.split()) > _MOST_WORDS or len(said.split()) > _MOST_WORDS:
        return None
    start = text.index(said)
    direct = _repick_span(text, start, said, chosen, terms)
    if direct is not None:
        return direct
    return _repick_trimmed(text, start, said, chosen, terms)


def _repick_span(
    text: str, span_start: int, said: str, chosen: str, terms: Sequence[Term],
) -> Repick | None:
    said_base, tail = _split_possessive(said)
    chosen_base, chosen_tail = _split_possessive(chosen)
    group = [term for term in terms if _covers(term, chosen_base)]
    if tail.casefold() != chosen_tail.casefold() or not group:
        return None
    if not (_same(said_base, chosen_base) or any(_covers(term, said_base) for term in group)):
        return None
    names = [term.written for term in group]
    pick = _choose_spelling(names, group, terms, chosen_base, said_base)
    if pick is None:
        return None
    is_name = pick in {term.written for term in terms}
    changed = (
        text[:span_start]
        + (pick if is_name else _ordinary_case(pick))
        + tail
        + text[span_start + len(said):]
    )
    heard = tuple(word for word in _distinct([said_base, chosen_base]) if not _same_words(word, pick))
    return Repick(changed, heard, pick if is_name else None)


def _choose_spelling(
    names: list[str],
    group: list[Term],
    terms: Sequence[Term],
    chosen_base: str,
    said_base: str,
) -> str | None:
    # When the new dictation already landed on a different entry in the list, keep that entry.
    other_said = next(
        (term.written for term in terms if _same(said_base, term.written) and not _same(chosen_base, term.written)),
        None,
    )
    if other_said is not None:
        return other_said
    # A selection matching an entry only in the wrong case or spacing snaps straight to its exact spelling.
    wrong_form = next((name for name in names if _same(chosen_base, name) and chosen_base != name), None)
    if wrong_form is not None:
        return wrong_form
    # A mishearing (not already one of the entries) snaps straight to the entry instead of another mishearing.
    if not any(_same(chosen_base, name) for name in names):
        return names[0]
    # Two people with one name cycle between them; one entry also gives back the ordinary word it is heard as.
    others = (said_base, *group[0].heard_as) if len(names) == 1 else ()
    spellings = _distinct(names + [word for word in others if not any(_same(word, term.written) for term in terms)])
    if len(spellings) < 2:
        return None
    at = next(index for index, spelling in enumerate(spellings) if _same(spelling, chosen_base))
    return spellings[(at + 1) % len(spellings)]


def _repick_trimmed(
    text: str, span_start: int, said: str, chosen: str, terms: Sequence[Term],
) -> Repick | None:
    """Retry repick after stripping identical surrounding words (e.g. 'the Castrol' -> 'the Kestril')."""
    said_tokens = list(re.finditer(r"\S+", said))
    chosen_tokens = chosen.split()
    if len(said_tokens) < 2 or len(chosen_tokens) < 2:
        return None
    prefix, suffix = _shared_edge_counts([token.group(0) for token in said_tokens], chosen_tokens)
    if prefix == 0 and suffix == 0:
        return None
    inner_tokens = said_tokens[prefix:len(said_tokens) - suffix]
    inner_start = span_start + inner_tokens[0].start()
    inner_said = text[inner_start:span_start + inner_tokens[-1].end()].strip(_EDGES)
    inner_chosen = " ".join(chosen_tokens[prefix:len(chosen_tokens) - suffix]).strip(_EDGES)
    if not inner_said or not inner_chosen:
        return None
    inner_offset = text.index(inner_said, inner_start)
    return _repick_span(text, inner_offset, inner_said, inner_chosen, terms)


def correction_pair(
    context: CaretContext,
    raw_text: str,
    fitted_text: str,
    terms: Sequence[Term] = (),
) -> tuple[str, str] | None:
    """Detect a likely ``(heard, written)`` ASR correction when a short selection is re-dictated.

    Returns ``None`` for ordinary prose rewrites, single function-word swaps,
    grammar inflections, numeric swaps and case-only changes.
    """
    chosen = context.selected.strip(_EDGES)
    fitted = fitted_text.strip(_EDGES)
    raw = raw_text.strip(_EDGES)
    if not chosen or not fitted:
        return None
    chosen_words, fitted_words = chosen.split(), fitted.split()
    if len(chosen_words) > _MAX_LEARN_WORDS or len(fitted_words) > _MAX_LEARN_WORDS:
        return None
    prefix, suffix = _shared_edge_counts(fitted_words, chosen_words)
    heard_words = chosen_words[prefix:len(chosen_words) - suffix]
    written_words = fitted_words[prefix:len(fitted_words) - suffix]
    if not heard_words or not written_words:
        return None
    heard = " ".join(heard_words).strip(_EDGES)
    written = " ".join(written_words).strip(_EDGES)
    raw_words = raw.split()
    raw_inner = (
        " ".join(raw_words[prefix:len(raw_words) - suffix]).strip(_EDGES)
        if len(raw_words) == len(fitted_words)
        else raw
    )
    heard, written, raw_inner = _strip_matching_possessive(heard, written, raw_inner)
    if not _is_learnable_pair(heard, written):
        return None
    known_term = next((term for term in terms if _same_words(written, term.written)), None)
    if known_term is not None:
        written = known_term.written
    is_phonetic = _phonetically_similar(heard, written)
    # A mid-sentence capitalized proper noun like "Tarik" -> "Tariq" not yet in terms gets lowercased
    # by caret fitting; preserve the dictated capital when the replaced name was already capitalized.
    if (
        is_phonetic
        and known_term is None
        and heard[:1].isupper()
        and not heard.isupper()
        and written[:1].islower()
        and raw_inner[:1].isupper()
    ):
        written = raw_inner
    non_initial = prefix > 0
    is_known = known_term is not None
    is_technical = _is_technical_token(written)
    is_proper = _is_capitalized_proper_noun(written, context.before, non_initial)
    if is_phonetic:
        return heard, written
    if not (is_known or is_technical or is_proper):
        return None
    if not _passes_non_phonetic_shape(heard, written):
        return None
    return heard, written


def suggest_heard_as(people: Path, picked: Repick) -> None:
    """Offer what was dictated over as a heard-as spelling of the entry picked instead."""
    _logger.info("Dictating over a selection picked another spelling.")
    if picked.written:
        for heard in picked.heard:
            suggest(people, heard, picked.written)


def suggest_correction(people: Path, heard: str, written: str) -> None:
    """Offer a re-dictated selection as a swap suggestion."""
    _logger.info("Dictating over a selection suggested a swap.")
    suggest(people, heard, written)


def keep_written_case(text: str, written: str) -> str:
    """*text* with *written* spelt as the entry is, after fitting it mid-sentence lowered or raised its first letter."""
    return re.sub(rf"(?<!\w){re.escape(written)}(?!\w)", lambda _match: written, text, count=1, flags=re.IGNORECASE)


def _distinct(words: list[str]) -> list[str]:
    kept: list[str] = []
    for word in words:
        if not any(_same(word, other) for other in kept):
            kept.append(word)
    return kept


def _covers(term: Term, word: str) -> bool:
    return (
        _same(word, term.written)
        or any(_same(word, spelling) or _sounds_closely_alike(word, spelling) for spelling in term.heard_as)
        or _sounds_alike(word, term.written)
    )


def _same(first: str, second: str) -> bool:
    return _squashed(first) == _squashed(second)


def _same_words(first: str, second: str) -> bool:
    return " ".join(first.split()).casefold() == " ".join(second.split()).casefold()


def _sounds_alike(first: str, second: str) -> bool:
    a, b = _squashed(first), _squashed(second)
    if not a or not b:
        return False
    import jellyfish

    first_key, second_key = jellyfish.metaphone(a), jellyfish.metaphone(b)
    if first_key and first_key == second_key:
        return True
    return jellyfish.damerau_levenshtein_distance(a, b) / max(len(a), len(b)) <= _SOUND_DISTANCE


def _sounds_closely_alike(first: str, second: str) -> bool:
    a, b = _squashed(first), _squashed(second)
    if len(a) < 3 or len(b) < 3:
        return False
    import jellyfish

    first_key, second_key = jellyfish.metaphone(a), jellyfish.metaphone(b)
    if not first_key or first_key != second_key:
        return False
    return jellyfish.damerau_levenshtein_distance(a, b) / max(len(a), len(b)) <= _SOUND_DISTANCE


def _phonetically_similar(heard: str, written: str) -> bool:
    a, b = _squashed(heard), _squashed(written)
    if not a or not b:
        return False
    if a == b:
        return True
    import jellyfish

    distance = jellyfish.damerau_levenshtein_distance(a, b) / max(len(a), len(b))
    first_key, second_key = jellyfish.metaphone(a), jellyfish.metaphone(b)
    if first_key and first_key == second_key and len(first_key) >= 2 and distance <= _PHONETIC_LEARN_MAX_DISTANCE:
        return True
    return max(len(a), len(b)) >= 5 and a[0] == b[0] and distance <= _CLOSE_EDIT_LEARN_DISTANCE


def _is_learnable_pair(heard: str, written: str) -> bool:
    if not heard or not written:
        return False
    if _URL_PREFIX.match(heard) or _URL_PREFIX.match(written):
        return False
    if not any(char.isalpha() for char in heard) or not any(char.isalpha() for char in written):
        return False
    if _same_words(heard, written):
        return False
    if len(_squashed(heard)) < 2:
        return False
    heard_words, written_words = heard.split(), written.split()
    if len(heard_words) == 1 and heard_words[0].replace("’", "'").casefold() in _FUNCTION_WORDS:
        return False
    if len(written_words) == 1 and written_words[0].replace("’", "'").casefold() in _FUNCTION_WORDS:
        return False
    if len(heard_words) == 1 and len(written_words) == 1 and _is_plain_inflection(heard, written):
        return False
    return True


def _is_plain_inflection(first: str, second: str) -> bool:
    if any(char.isupper() for char in first + second):
        return False
    short, long = sorted((first.casefold(), second.casefold()), key=len)
    if len(short) < 3:
        return False
    if long in (short + "s", short + "es", short + "d", short + "ed", short + "ing", short + "er", short + "ly"):
        return True
    return (
        (short.endswith("y") and long in (short[:-1] + "ies", short[:-1] + "ied"))
        or (short.endswith("e") and long == short[:-1] + "ing")
    )


def _is_technical_token(text: str) -> bool:
    for token in text.split():
        clean = token.strip(_EDGES)
        if not clean or not any(char.isalpha() for char in clean):
            continue
        base, _ = _split_possessive(clean)
        if sum(char.isupper() for char in base) >= 2 and base == base.upper():
            return True
        if any(char.isupper() for char in base[1:]):
            return True
        if any(char.isdigit() for char in base) and not _ORDINAL.fullmatch(base):
            return True
        if any(symbol in base for symbol in _TECH_SYMBOLS):
            return True
    return False


def _is_capitalized_proper_noun(written: str, before: str, non_initial: bool) -> bool:
    if is_multi_word_proper_title(written):
        return True
    if not written[:1].isupper():
        return False
    return non_initial or (bool(before) and not at_sentence_start(before))


def _passes_non_phonetic_shape(heard: str, written: str) -> bool:
    heard_words, written_words = heard.split(), written.split()
    if abs(len(heard_words) - len(written_words)) > 1:
        return False
    if len(heard_words) > len(written_words) and heard_words[0].casefold() in _LEADING_DETERMINERS:
        return False
    return True


def _shared_edge_counts(first: list[str], second: list[str]) -> tuple[int, int]:
    prefix = 0
    while (
        prefix < len(first) - 1
        and prefix < len(second) - 1
        and first[prefix].casefold() == second[prefix].casefold()
    ):
        prefix += 1
    suffix = 0
    while (
        suffix < len(first) - prefix - 1
        and suffix < len(second) - prefix - 1
        and first[len(first) - 1 - suffix].casefold() == second[len(second) - 1 - suffix].casefold()
    ):
        suffix += 1
    return prefix, suffix


def _strip_matching_possessive(heard: str, written: str, raw: str) -> tuple[str, str, str]:
    heard_base, heard_tail = _split_possessive(heard)
    written_base, written_tail = _split_possessive(written)
    if heard_tail and heard_tail.casefold() == written_tail.casefold():
        raw_base, raw_tail = _split_possessive(raw)
        return heard_base, written_base, raw_base if raw_tail else raw
    return heard, written, raw


def _squashed(text: str) -> str:
    return re.sub(r"[\s-]+", "", text).casefold()


def _split_possessive(word: str) -> tuple[str, str]:
    match = _POSSESSIVE.search(word)
    if match is None or match.start() == 0:
        return word, ""
    return word[:match.start()], word[match.start():]


def _ordinary_case(word: str) -> str:
    """The ordinary word in lower case, for the caret to capitalise at a sentence start; acronyms keep theirs."""
    if word == "I" or any(character.isupper() for character in word[1:]):
        return word
    return word[:1].lower() + word[1:]
