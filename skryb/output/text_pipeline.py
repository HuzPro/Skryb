import logging
import re
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import partial
from pathlib import Path

from skryb.output.caret_context import (
    NO_CONTEXT,
    CaretContext,
    fit_to_context,
    text_follows_on_the_line,
)
from skryb.output.dictation_trace import current_trace
from skryb.output.dictionary_config import (
    DictionaryConfig,
    DictionaryRule,
    LiteralRule,
    RegexRule,
    texting_words,
)
from skryb.output.punctuation_stage import (
    PunctuationBackend,
    PunctuationStage,
    create_punctuation_backend,
)
from skryb.output.word_alternatives import LABEL_END, LABEL_LETTER, RepickMemory, label_letter_follows, repick_word
from skryb.people.repick import Repick, correction_pair, keep_written_case, repick
from skryb.people.terms import Term, people_rules

FiredRules = Callable[[Sequence[DictionaryRule]], None]

_logger = logging.getLogger(__name__)


class PipelineMode(Enum):
    BATCH = "batch"
    STREAMING = "streaming"


class TokenKind(Enum):
    WORD = "word"
    WHITESPACE = "whitespace"
    PUNCTUATION = "punctuation"


@dataclass(frozen=True)
class TextToken:
    text: str
    start: int
    end: int
    kind: TokenKind


@dataclass(frozen=True)
class _Replacement:
    start: int
    end: int
    value: str
    priority: int
    glue_left: bool = False
    glue_right: bool = False
    consumed_period: bool = False


@dataclass(frozen=True)
class _PhoneticRule:
    replacement: str
    targets_by_key: dict[str, tuple[str, ...]]
    priority: int


@dataclass(frozen=True)
class _Command:
    spoken: str
    replacement: str
    spacing: str
    capitalize_after: bool = False


_SENTENCE_ENDINGS = (".", "?", "!", "؟")
_SPOKEN_MARKS = ".,;:!?"
_STRAY_MARKS = _SPOKEN_MARKS + " \t"
_TOKEN_PATTERN = re.compile(r"\w+|\s+|[^\w\s]+", re.UNICODE)
_FILLER = r"(?<!\w)(?<!\w-)(?:um+|uh+|erm+)(?!\w|-\w)"  # not the one in "uh-huh"
_FILLER_PATTERN = re.compile(rf"{_FILLER}(?:,?[ \t]+{_FILLER})*", re.IGNORECASE)
# "ah" is a filler only set off by a comma or a sentence edge: in 1,378 of Huz's dictations 54 of its 62
# appearances were, and the rest sat inside a sentence.
_AH_PATTERN = re.compile(r"(?<![\w'’-])ah+(?![\w'’-])", re.IGNORECASE)
_COMMA_BEFORE_FILLER = re.compile(r",[ \t]*$")
_WORD_BEFORE = re.compile(r"[\w'’]+$")
_CONTRACTIONS = frozenset({
    "i'm", "i've", "i'd", "i'll", "you're", "you've", "you'd", "you'll", "we're", "we've", "we'd", "we'll",
    "they're", "they've", "they'd", "they'll", "he's", "he'll", "she's", "she'll", "it's", "it'll",
    "that's", "there's", "here's", "what's", "who's", "let's",
})
# No clause ends on these, so the commas around a filler go with it: "the, uh, engine" is "the engine". After any other word one
# comma stays, as it is right about as often as not.
_ENDS_NO_CLAUSE = _CONTRACTIONS | frozenset({
    "a", "an", "the", "my", "your", "our", "their", "his", "its", "whose", "some", "any", "every", "another", "other", "very", "just",
    "of", "for", "with", "from", "to", "into", "onto", "at", "by", "per", "between", "among", "during", "without", "against",
    "toward", "towards", "than", "as", "and", "or", "but", "if", "because", "unless", "although", "while", "whether", "since",
    "that", "which", "who", "what", "how", "when", "where", "why", "like", "i", "we", "they", "he", "she",
})
# Short words said twice by accident ("the the", "I I"). Doubles that can be meant are left out:
# "had had", "that that", "is is" ("what it is is"), "her her" ("gave her her keys"), "so so", "very very".
_STUTTER_WORDS = frozenset({
    "a", "an", "the", "i", "you", "we", "they", "he", "she", "it", "me", "my", "your", "our", "their", "his",
    "its", "and", "or", "but", "if", "to", "of", "in", "on", "at", "for", "with", "from", "this", "what",
    "which", "where", "when", "how", "why", "who", "like", "can", "just", "was", "are",
})
_STUTTER = re.compile(r"(?<![\w'’-])(\w+(?:['’]\w+)?)(?:,?[ \t]+\1)+(?![\w'’-])", re.IGNORECASE)
# With a comma between them these are a restart too ("it's, it's late"). Words said twice on purpose ("no, no") are left out.
_RESTARTED_OVER_A_COMMA = _CONTRACTIONS | frozenset({
    "as", "by", "about", "without", "some", "another", "other", "even", "also", "not", "were", "would", "should", "might",
})
# Where "it" opens a sentence, "it, it" is a stutter ("then it, it plays"). Anywhere else the first one closes a sentence: "when you
# click on it, it plays".
_OPENS_A_SENTENCE = re.compile(
    r"(?:^|[^\w\s'’]|(?:^|[^\w\s'’][ \t]*)like|\b(?:and|but|or|so|then|as|if|when|because|that|than|since|while|until|whether"
    r"|how|where|why|would|will|can|could|does|did|should|though|although|yeah|yes|no|well|okay|oh|now|maybe))[ \t]*$",
    re.IGNORECASE,
)
# Short spoken phrase restarts ("we were working on we were working on", "I don't, I don't think",
# "for the, for the team"): kept once when the phrase starts with and leans on function/starter words,
# leaving deliberate emphasis ("very, very", "really, really", "no, no, no", "I know, I know") alone.
_PHRASE_STUTTER_WORDS = _STUTTER_WORDS | frozenset({
    "is", "were", "be", "been", "being", "am", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "might", "may", "must", "shall",
    "don't", "doesn't", "didn't", "won't", "wouldn't", "couldn't", "shouldn't",
    "can't", "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't",
    "i'm", "i've", "i'd", "i'll", "you're", "you've", "you'd", "you'll",
    "we're", "we've", "we'd", "we'll", "they're", "they've", "they'd", "they'll",
    "he's", "she's", "it's", "that's", "there's", "here's", "what's", "who's",
    "that", "these", "those", "there", "then", "than", "so", "into", "about", "by", "as",
    "because", "while", "since", "until", "unless", "not", "also", "still",
})
_PHRASE_WORD = r"[^\W\d_][\w'’]*"
# Where fewer than one word in so many is one of those or a number, and there is one of these or a letter with an accent, the text
# isn't English.
_ENGLISH_IS_ONE_IN = 4
_NOT_ENGLISH = frozenset(
    "der die das und den ich sie wir es ist ein eine nicht zu mit auf de het een van dat niet zijn ik je le la les un une des et est "
    "nous vous il pas que pour dans el los las por una con para di che non sono o os da em uma com w z na nie jest se og och det som "
    "az hogy ja ir bir ve".split())
# What a model may name of the languages in the same letters.
_SAME_LETTERS = frozenset({"de", "es", "fr", "it", "nl", "pl", "pt", "vi"})
_ACCENT = re.compile("[\u00c0-\u024f\u1e00-\u1eff]")
# Any 1-4 word repeat said straight after itself ("I want, I want to go"), past the lists above. Tuned on
# 3,095 of Huz's dictations (2026-12): it left all 500 plain ones alone. Every guard below came from a
# real harm. Repeats that are grammatical or deliberate stay ("no no", "so so", "haan haan").
_KEPT_REPEATS = frozenset({
    "that", "had", "is", "her", "very", "no", "yeah", "yes", "ok", "okay", "bye", "ha", "so", "really", "go", "come", "on",
    "super", "blah", "et", "cetera", "etc", "hmm", "la", "ji", "haan", "acha", "chalo", "balley", "something", "what",
})
_NUMBER_WORD = re.compile(
    r"^(\d[\d.,]*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|twenty|thirty"
    r"|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|point|oh)$"
)
# After a comma only these single words repeat by accident; "click on it, it plays" is grammatical.
_SEAM_STUTTER_WORDS = frozenset({"the", "a", "an", "to", "and", "of", "in", "for", "with", "my"})
_REPEAT_WORD = re.compile(r"[\w']+")
_PHRASE_STUTTER = re.compile(
    rf"(?<![\w'’-])({_PHRASE_WORD}(?:[ \t]+{_PHRASE_WORD}){{1,3}})(?:,?[ \t]+\1)+(?![\w'’-])",
    re.IGNORECASE,
)


def _phrase_pattern(phrase: str) -> str:
    return r"\s+".join(re.escape(word) for word in phrase.split())


_COMMANDS = (
    _Command("question mark", "?", "punctuation", True),
    _Command("exclamation mark", "!", "punctuation", True),
    _Command("new paragraph", "\n\n", "break", True),
    _Command("open paren", "(", "opener"),
    _Command("close paren", ")", "punctuation"),
    _Command("open quote", '"', "opener"),
    _Command("close quote", '"', "punctuation"),
    _Command("new line", "\n", "break"),
    _Command("semicolon", ";", "punctuation"),
    _Command("period", ".", "punctuation", True),
    _Command("comma", ",", "punctuation"),
    _Command("colon", ":", "punctuation"),
    _Command("tab", "\t", "break"),
    _Command("dash", "-", "punctuation"),
)
_COMMAND_BY_SPOKEN = {command.spoken: command for command in _COMMANDS}
_COMMAND_PATTERN = re.compile(
    r"(?<!\w)(?:"
    + "|".join(_phrase_pattern(command.spoken) for command in _COMMANDS)
    + r")(?!\w)",
    re.IGNORECASE,
)
_LITERAL_PATTERN = re.compile(r"(?<!\w)literal(?!\w)\s+", re.IGNORECASE)
_WORD_PATTERN = re.compile(r"\w+", re.UNICODE)
_NUMBER = r"\d+(?:\.\d+)?"
_PERCENT_PATTERN = re.compile(
    rf"\b({_NUMBER})\s+percent\b", re.IGNORECASE,
)
_DOLLARS_AND_CENTS_PATTERN = re.compile(
    rf"\b({_NUMBER})\s+dollars\s+and\s+(\d+)\s+cents\b", re.IGNORECASE,
)
_DOLLARS_PATTERN = re.compile(
    rf"\b({_NUMBER})\s+dollars\b", re.IGNORECASE,
)
_UNIT_WORDS = "one|two|three|four|five|six|seven|eight|nine"
_PART = (
    r"(?:\d+(?:\.\d+)*"
    rf"|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:{_UNIT_WORDS}))?"
    r"|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
    rf"|zero|{_UNIT_WORDS})"
)
_SEPARATOR_PATTERN = re.compile(r"\s+(point|dot)\s+", re.IGNORECASE)
# Spoken version numbers: "zero point three point one", "Python three dot
# twelve". alpha2digit reads a lone "point" as a decimal, with the digits
# after it one by one ("three point one four" is 3.14), so a word and a
# single digit around one "point" are left to it.
_DOTTED_NUMBER_PATTERN = re.compile(
    rf"(?<![\w.]){_PART}(?:\s+(?:point|dot)\s+{_PART})+(?!\w|\.\d)", re.IGNORECASE,
)
_DIGIT_WORDS = frozenset({"zero", *_UNIT_WORDS.split("|")})
_TWO_DIGITS = (
    rf"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:{_UNIT_WORDS}))?"
    r"|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
)
# One number read in two halves: "fourteen forty" is 1440, "twenty twenty six" 2026, "one thirty one" 131.
# alpha2digit reads each half on its own ("14 40").
_NUMBER_IN_HALVES = re.compile(
    rf"(?P<before>(?:[\w'’]+[ ]+)?)(?<![\w.-])(?P<a>{_TWO_DIGITS}|{_UNIT_WORDS})[ ]+(?P<b>{_TWO_DIGITS})(?![\w-])"
    rf"(?![ ]+(?:hundred|thousand|million|billion|point|dot|{_UNIT_WORDS}|{_TWO_DIGITS})(?!\w))(?=(?P<after>[ ]*[\w.]*))",
    re.IGNORECASE,
)
_NUMBER_WORD_BEFORE = re.compile(rf"(?:{_TWO_DIGITS}|{_UNIT_WORDS}|zero|hundred|thousand|million|point|dot)[ ]*$", re.IGNORECASE)
_CLOCK_BEFORE = frozenset({"at", "by", "until", "till", "to", "from", "around", "before", "after", "about"})
_ONE_THING_BEFORE = frozenset({"a", "an", "the", "my", "your", "his", "her", "this", "that", "number", "rtx", "gtx", "rx"})
_CLOCK_AFTER = re.compile(r"[ap]\.?m\b", re.IGNORECASE)
_SINGULAR_UNITS = frozenset({
    "second", "minute", "hour", "day", "week", "month", "year", "dollar", "pound", "euro", "rupee", "cent", "percent",
    "inch", "foot", "yard", "mile", "meter", "metre", "kilometer", "kilometre", "page", "person", "man", "woman",
})
_DIGIT_RUN = re.compile(rf"(?<![\w-])(?:zero|{_UNIT_WORDS})(?:[ ]+(?:zero|oh|{_UNIT_WORDS})){{2,}}(?![\w-])", re.IGNORECASE)
_DIGITS_IN_A_VERSION = re.compile(
    rf"(?<=\b(?:dot) )(?:zero|{_UNIT_WORDS})(?: (?:zero|{_UNIT_WORDS}))+(?= (?:dot|point)\b)"
    rf"|(?<=\bpoint )(?:zero|{_UNIT_WORDS})(?: (?:zero|{_UNIT_WORDS}))+(?= (?:dot|point)\b)", re.IGNORECASE,
)
# "one A" and "two b": the number and letter of an item, typed "1A" and "2b".
_LABEL = re.compile(
    rf"(?<![\w.'’-])(?P<number>\d{{1,2}}|{_TWO_DIGITS}|zero|{_UNIT_WORDS})[ ]+(?P<letter>{LABEL_LETTER}){LABEL_END}", re.IGNORECASE,
)
_LABEL_WORD_BEFORE = re.compile(
    r"\b(?:number|item|option|step|line|row|part|task|rule|section|page|chapter|question|point|phase|figure|table|unit|room)[ ]+$",
    re.IGNORECASE,
)
_LABEL_AT_END = re.compile(r"(?<![\w.])(?P<number>\d{1,2})(?P<letter>[A-Za-z])[.,;:)]*\s*$")
_MISHEARD_LABEL = re.compile(rf"(?P<number>to|too|for|ate)[ ]+(?P<letter>{LABEL_LETTER})(?P<end>[.,!?]?\s*)", re.IGNORECASE)
_SOUNDS_LIKE_A_NUMBER = {"to": 2, "too": 2, "for": 4, "ate": 8}
_SMALL_NUMBER = re.compile(r"(?:zero|one|two)[.!]?\s*", re.IGNORECASE)
_ENDED_BEFORE = re.compile(r"(?:^|[\r\n]|[.!?:)])[ \t]*$")
# Spans shielded from alpha2digit so idioms, plural quantities, and large scale words keep
# readable prose form instead of expanding into bare zero strings ("1.7 1000000000", "100 of emails").
_PROTECTED_NUMBER_SPANS = re.compile(
    rf"("
    rf"(?<![\w'’-])at\s+one\s+point(?!\w)(?!\s+{_PART}\s+(?:point|dot)\s+{_PART})"
    rf"|(?<![\w'’-])(?:tens|hundreds|thousands|millions|billions|trillions)(?!\w)"
    rf"|(?<![\w'’-])(?:million|billion|trillion)(?!\w)"
    rf"|(?<![\w'’-])(?:half\s+a|quarter(?:\s+of)?\s+a|a\s+couple(?:\s+of)?|a\s+few|several|many)\s+(?:hundred|thousand)(?!\w)"
    rf"|(?<=\d)\s+(?:hundred(?!\s+percent\b)|thousand)(?!\w)"
    rf")",
    re.IGNORECASE,
)
# "one point five thousand" -> convert the decimal part alone so "thousand" is not turned into "1000".
_DECIMAL_SCALE = re.compile(
    rf"((?<![\w.]){_PART}\s+point\s+(?:{_UNIT_WORDS}|zero)(?:\s+(?:{_UNIT_WORDS}|zero))*\s+)(hundred|thousand)(?!\w)",
    re.IGNORECASE,
)
# "number ten hundred percent" or "ten hundred percent": split before "hundred percent" so
# "ten" is not multiplied by "hundred" into "1000%".
_LABEL_HUNDRED_PERCENT = re.compile(
    rf"(?<![\w'’-])((?:number|item|option|step|line|row|part|task|rule|section|page|chapter)\s+{_PART}|ten)(\s+)(hundred\s+percent)\b",
    re.IGNORECASE,
)
# "a hundred grams" / "a thousand miles" -> "one hundred ..." so alpha2digit folds the article in
# instead of leaving "a 100 grams". Mid-sentence uppercase "A" ("Option A hundred percent") stays a letter.
_A_SCALE = re.compile(
    r"(?:(?<=^)|(?<=\n)|(?<=[.!?] ))A(\s+)(?=(?:hundred|thousand)(?!\w|-))"
    r"|(?<![\w'’-])a(\s+)(?=(?:hundred|thousand)(?!\w|-))",
)
# A number as it is written: "3", "1,000", "0.17.1".
_WRITTEN_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# Words a sentence never ends on. A full stop or question mark after one is
# the transcriber hearing a pause to think, as in "Make a plan and. Do
# adversarial reviews", so the sentence carries on through it.
_NEVER_FINAL_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "my", "your", "our", "their",
})
# Words that can legitimately end a dictation or a question ("What's it like?",
# "Just because.", "It took a while."), so only a full stop before more words is a pause.
_PAUSE_ONLY_BEFORE_MORE = frozenset({
    "like", "because", "although", "unless", "while", "whether", "whose",
    "into", "onto", "through", "between", "among", "during", "without",
    "against", "toward", "towards", "per", "since", "if",
})
# Preceding words that turn a normally non-final word into a complete ending
# ("It took a while. Next...", "As if. Whatever.", "Ever since. Things improved.").
_VALID_ENDING_PREDECESSORS: dict[str, frozenset[str]] = {
    "while": frozenset({
        "a", "the", "little", "long", "short", "good", "brief", "some", "this", "that", "whole",
    }),
    "if": frozenset({"as"}),
    "since": frozenset({"ever"}),
    "between": frozenset({"in"}),
    # "what it looks like", and "you'd like", whose last word reads as "d".
    "like": frozenset({"look", "looks", "looked", "sound", "sounds", "d"}),
    "through": frozenset({"it", "this", "that", "them", "me", "us", "go", "goes", "going", "went"}),
}
# Words a speaker trails off on without the sentence being broken: "It just... never loads."
_TRAIL_OFF_WORDS = frozenset({"just", "every"})
# Words that open a sentence without being a name, so they can lose their capital after "idk,". Any word
# missing here keeps its capital and the full stop before it.
_ORDINARY_OPENERS = _PHRASE_STUTTER_WORDS | _PAUSE_ONLY_BEFORE_MORE | frozenset({
    "maybe", "perhaps", "probably", "honestly", "actually", "basically", "anyway", "anyways", "either", "whatever",
    "yeah", "yes", "no", "ok", "okay", "well", "please", "let's", "let", "some", "something", "even", "though",
    "now", "him", "her", "them", "us", "only", "really", "all", "any", "both", "each", "every", "never", "always",
    "cuz", "cause", "right", "sure", "good", "great", "nice", "sounds", "seems", "thanks", "thank", "sorry", "man",
    "after", "before", "once", "again", "instead", "otherwise", "except", "besides", "however", "whenever", "here",
    "one", "two", "three", "first", "another", "other", "same", "more", "stuff", "everything", "anything", "nothing",
    "ideally", "essentially", "obviously", "potentially", "apparently", "definitely", "literally", "currently",
    "it'll", "where's", "how's", "kinda", "kind", "sort", "got", "need", "fix", "figure", "give", "make", "look", "go",
    "tell", "try", "use", "ask", "add", "get", "check", "stop", "keep", "think", "wait", "put", "explain", "come",
    "continue", "take", "push", "write", "read", "hold", "send", "draft", "show", "remove", "delete", "build", "start",
    "talk", "see", "update", "set", "search", "pick", "note", "work", "feel", "say", "find", "run", "change", "open",
})
_URL_REPLACEMENT = re.compile(r"^(?:https?://|ftp://|mailto:|www\.)\S+$", re.IGNORECASE)
_EMAIL_REPLACEMENT = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_PAUSE_MARK = re.compile(
    r"(?P<word>(?<![\w'’])[^\W\d_]+)(?P<mark>[.?])(?:[ \t]+(?P<next>\w[\w'’]*)|[ \t]*$)",
)
_SENTENCE_START = re.compile(r"(?:^|[.!?\n])[^.!?\n]*$")
_PHONETIC_PRIORITY_BASE = 1 << 60
_PHONETIC_DISTANCE_LIMIT = 0.34
_MAX_PHONETIC_WORDS = 4
_FUNCTION_WORD_STOPLIST = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for",
    "from", "if", "in", "is", "it", "of", "on", "or", "the", "to",
    "was", "with",
})


def _no_caret_context() -> CaretContext:
    return NO_CONTEXT


def _no_target_app() -> str:
    return ""


def _no_window_hwnd() -> int:
    return 0


# A few words said into a browser or Skryb's own window are a search, an
# address or a form entry far more often than a sentence: Huz deleted the
# full stop from 9 of 20 such dictations in Zen, and almost never in chat
# apps (4 of 118).
_SEARCH_FIELD_APPS = frozenset({
    "zen.exe", "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe",
    "vivaldi.exe", "arc.exe", "librewolf.exe", "floorp.exe", "waterfox.exe", "skryb-ui.exe",
    # An installed copy's own window: a second process of the program the app runs as.
    "skryb.exe",
})
_SEARCH_ENTRY_MAX_WORDS = 4


def drop_search_entry_stop(
    text: str, process: str, context: CaretContext = NO_CONTEXT,
) -> str:
    """No full stop or trailing space after a short entry in a browser or Skryb's own window.

    One sentence of up to four words ("Open data. ") becomes "Open data".
    A question or exclamation keeps its mark, and anything longer is prose.
    Also left alone when the caret sits beside existing prose or inside a
    multi-line / rich-text web editor (newlines or object replacement markers),
    so short sentences at the beginning or end of a message keep their period
    and spacing.
    """
    if process.strip().lower() not in _SEARCH_FIELD_APPS:
        return text
    if _is_prose_context(context):
        return text
    core = text.rstrip()
    if not core.endswith(".") or core.endswith(".."):
        return text
    entry = core[:-1]
    words = len(entry.split())
    if not words or words > _SEARCH_ENTRY_MAX_WORDS or re.search(r"[.!?](?:\s|$)", entry):
        return text
    return text[:len(text) - len(text.lstrip())] + entry.strip()


def _is_prose_context(context: CaretContext) -> bool:
    """True when surrounding text or editor markers show a prose composer, not a search bar."""
    if context == NO_CONTEXT:
        return False
    around = context.before + context.after
    if "\n" in around or "\r" in around or "\ufffc" in around:
        return True
    visible = around.replace("\ufeff", "").replace("\u200b", "").replace("\u200c", "").replace("\u200d", "").replace("\u2060", "")
    return bool(visible.strip())


def _ignore_repick(_picked: Repick) -> None:
    return None


def _ignore_correction(_heard: str, _written: str) -> None:
    return None


def _ignore_fired(_rules: Sequence[DictionaryRule]) -> None:
    return None


def _preserve_case_phrases(rules: Sequence[DictionaryRule], terms: Sequence[Term]) -> tuple[str, ...]:
    phrases: list[str] = []
    seen: set[str] = set()
    for term in terms:
        if any(char.isupper() for char in term.written) and term.written not in seen:
            seen.add(term.written)
            phrases.append(term.written)
    for rule in rules:
        if isinstance(rule, LiteralRule) and rule.enabled and any(char.isupper() for char in rule.replacement):
            replacement = rule.replacement.strip()
            if replacement and replacement not in seen:
                seen.add(replacement)
                phrases.append(replacement)
    return tuple(phrases)


def _texting_pattern(words: frozenset[str]) -> str:
    return r"(?<![\w'’-])(?P<word>" + "|".join(re.escape(word) for word in sorted(words)) + r")(?![\w'’-])"


def join_texting_words(text: str, words: frozenset[str]) -> str:
    """Punctuate "idk" the way it is texted, not as the sentence "I don't know." was.

    Full stops around it become commas: "It broke. idk. Fix this." is "It
    broke, idk, fix this." The second stop stays when the next word may be a
    name. An "idk" still opening a sentence takes its capital.
    """
    if not words:
        return text
    pattern = re.compile(
        r"(?P<before>(?<!\.)\.[ \t]+|[?!][ \t]+)?" + _texting_pattern(words)
        + r"(?P<stop>\.(?!\S)(?:[ \t]+(?P<next>\w[\w'’]*))?)?",
        re.IGNORECASE,
    )
    parts: list[str] = []
    cursor = 0
    while (match := pattern.search(text, cursor)) is not None:
        before, word, following = match["before"] or "", match["word"], match["next"]
        if match["stop"] and before.startswith("."):
            before = "," + before[1:]
        elif before:
            word = word[0].upper() + word[1:]
        parts += [text[cursor:match.start()], before, word]
        cursor = match.end("word")
        if following is not None and (following.casefold() in words or _can_follow_a_comma(following)):
            parts.append(", ")
            cursor = match.start("next")
            if following.casefold() not in words and not _is_deliberate_capital(following):
                parts.append(following[0].lower())
                cursor += 1
    parts.append(text[cursor:])
    return "".join(parts)


def _can_follow_a_comma(word: str) -> bool:
    return word[0].isdigit() or _is_deliberate_capital(word) or word.replace("’", "'").casefold() in _ORDINARY_OPENERS


def _name_after_texting_word(text: str, words: frozenset[str], before: str) -> tuple[str, ...]:
    """The first word of *text* when it may be a name and lands right after an "idk" with no full stop."""
    first = re.search(r"\w[\w'’]*", text)
    if not words or first is None or _can_follow_a_comma(first.group(0)):
        return ()
    return (first.group(0),) if re.search(_texting_pattern(words) + r"\W*$", before, re.IGNORECASE) else ()


def drop_texting_stop(text: str, words: frozenset[str], context: CaretContext = NO_CONTEXT) -> str:
    """No full stop after a closing "idk" or "lmk", unless more text follows it on the line."""
    if not words or text_follows_on_the_line(context):
        return text
    return re.sub(_texting_pattern(words) + r"\.(?P<space>\s*)$", r"\g<word>\g<space>", text, flags=re.IGNORECASE)


def _swapped_leading_capital(before_swap: str, after_swap: str) -> tuple[str, ...]:
    if before_swap == after_swap:
        return ()
    before_match = _WORD_PATTERN.search(before_swap)
    after_match = _WORD_PATTERN.search(after_swap)
    if after_match is None:
        return ()
    word = after_match.group(0)
    if not word[0].isupper():
        return ()
    if before_match is None or before_match.group(0) != word:
        return (word,)
    return ()


def _caret_stage(
    caret_context: Callable[[], CaretContext],
    swap: Callable[[str], str],
    terms: Sequence[Term] = (),
    on_repick: Callable[[Repick], None] = _ignore_repick,
    numbers: bool = False,
    preserve_case: tuple[str, ...] = (),
    on_correction: Callable[[str, str], None] = _ignore_correction,
    target_app: Callable[[], str] = _no_target_app,
    texting: frozenset[str] = frozenset(),
    repick_memory: RepickMemory | None = None,
    window_hwnd: Callable[[], int] = _no_window_hwnd,
) -> Callable[[str], str]:
    memory = repick_memory if repick_memory is not None else RepickMemory()

    def fit(text: str) -> str:
        context = caret_context()
        picked = repick(text, context.selected, terms) if terms and context.selected.strip() else None
        if picked is None:
            swapped = join_texting_words(swap(text), texting)
            trace = current_trace()
            is_english = trace is None or trace.language in (None, "", "en")
            if numbers and is_english and swapped.strip() == text.strip():
                text = swapped = _number_on_its_own(_next_label(swapped, context), context)
            if context.selected.strip() and is_english and swapped.strip() == text.strip():
                alt_text = repick_word(
                    swapped,
                    context,
                    alternatives=trace.alternatives if trace is not None else (),
                    memory=memory,
                    hwnd=window_hwnd(),
                    secret=bool(trace and trace.secret),
                    numbers=numbers,
                )
                if alt_text is not None:
                    fitted = fit_to_context(alt_text, context)
                    return drop_search_entry_stop(fitted, target_app(), context)
            protected = (
                preserve_case + _swapped_leading_capital(text, swapped)
                + _name_after_texting_word(swapped, texting, context.before)
            )
            fitted = fit_to_context(swapped, context, preserve_case=protected)
            # Only here is the selection known, so the numbers stage before this leaves zero to two as words.
            if numbers and context.selected.strip() and (
                _WRITTEN_NUMBER.fullmatch(context.selected.strip()) or is_english and label_letter_follows(context)
            ):
                fitted = _number_over_a_number(fitted)
            fitted = drop_texting_stop(fitted, texting, context)
            fitted = drop_search_entry_stop(fitted, target_app(), context)
            if context.selected.strip():
                pair = correction_pair(context, text, fitted, terms)
                if pair is not None:
                    on_correction(*pair)
            return fitted
        # No swaps after a re-pick: "scribe" is a heard-as spelling of "Skryb", so they would undo it.
        on_repick(picked)
        fitted = fit_to_context(picked.text, context)
        fitted = keep_written_case(fitted, picked.written) if picked.written else fitted
        return drop_search_entry_stop(fitted, target_app(), context)

    return fit


class _InEnglish:
    """A stage that reads English words. Elsewhere they mean something else: "um" is Portuguese for "a", "ten" is Polish for "this", and
    "nous nous" is no stutter."""

    def __init__(self, stage: Callable[[str], str]) -> None:
        self.stage = stage


class TextPipeline:
    def __init__(self, stages: "tuple[Callable[[str], str] | _InEnglish, ...]") -> None:
        self._stages = stages

    @classmethod
    def for_batch(
        cls,
        config: DictionaryConfig,
        punctuation_backend: PunctuationBackend | None = None,
        models_dir: Path | None = None,
        caret_context: Callable[[], CaretContext] = _no_caret_context,
        target_app: Callable[[], str] = _no_target_app,
        terms: Sequence[Term] = (),
        on_repick: Callable[[Repick], None] = _ignore_repick,
        on_fired: FiredRules = _ignore_fired,
        on_correction: Callable[[str, str], None] = _ignore_correction,
        repick_memory: RepickMemory | None = None,
        window_hwnd: Callable[[], int] = _no_window_hwnd,
    ) -> "TextPipeline":
        options = config.options.in_effect()
        stages: list[Callable[[str], str] | _InEnglish] = []
        if options.punctuation_model:
            backend = punctuation_backend
            if backend is None:
                if models_dir is None:
                    from skryb.core.paths import AppPaths

                    models_dir = AppPaths().models_dir
                backend = create_punctuation_backend(models_dir)
            stages.append(PunctuationStage(backend).apply)
        if options.remove_fillers:
            stages.append(_InEnglish(remove_fillers))
            stages.append(_InEnglish(collapse_stutters))
        # Before spoken commands, so a full stop the speaker asked for by
        # saying "period" is never taken for a pause.
        stages.append(_InEnglish(partial(join_pause_breaks, trail_off=options.trailing_off)))
        if options.spoken_commands:
            stages.append(apply_spoken_commands)
        stages.append(add_trailing_sentence_space)
        # Before the dictionary, so rules match what the numbers stage types ("V 3 lab", not "V three lab").
        if options.numbers:
            stages.append(_InEnglish(format_numbers))
        stages.append(_caret_stage(
            caret_context, _RuleStage(config.rules + people_rules(terms), on_fired).apply, terms, on_repick,
            options.numbers, _preserve_case_phrases(config.rules, terms), on_correction, target_app,
            texting_words(config.rules) if options.texting_shortcuts else frozenset(),
            repick_memory=repick_memory,
            window_hwnd=window_hwnd,
        ))
        return cls(tuple(stages))

    @classmethod
    def for_streaming(
        cls, config: DictionaryConfig, terms: Sequence[Term] = (), on_fired: FiredRules = _ignore_fired,
    ) -> "TextPipeline":
        stages: list[Callable[[str], str] | _InEnglish] = []
        if config.options.in_effect().remove_fillers:
            stages.append(_InEnglish(remove_fillers))
            stages.append(_InEnglish(collapse_stutters))
        safe = [
            (safe_rule, rule)
            for rule in config.rules + people_rules(terms)
            if (safe_rule := _streaming_rule(rule)) is not None
        ]
        stages.append(_RuleStage(
            tuple(safe_rule for safe_rule, _ in safe), on_fired, tuple(rule for _, rule in safe),
        ).apply_streaming)
        return cls(tuple(stages))

    def process(self, text: str, language: str | None = None) -> str:
        """*language* is the one the model says it wrote. Many can't tell, or say English for all, so the words count too."""
        result, english = text, language not in _SAME_LETTERS and not _is_another_language(text)
        for stage in self._stages:
            if not isinstance(stage, _InEnglish):
                result = _run_or_keep(stage, result)
            elif english:
                result = _run_or_keep(stage.stage, result)
        return result


def _is_another_language(text: str) -> bool:
    words = [word.replace("’", "'") for word in re.findall(_PHRASE_WORD, text.casefold())]
    if len(words) < 3 or not any(word in _NOT_ENGLISH or _ACCENT.search(word) for word in words):
        return False
    # Not the short numbers: "ten" and "six" are words elsewhere too.
    english = sum(word in _PHRASE_STUTTER_WORDS or (len(word) > 3 and _NUMBER_WORD.match(word) is not None) for word in words)
    return _ENGLISH_IS_ONE_IN * english < len(words)


def _run_or_keep(stage: Callable[[str], str], text: str) -> str:
    """A stage that crashes leaves the text as it was, so the dictation still lands."""
    try:
        return stage(text)
    except Exception as exc:  # noqa: BLE001 - a broken rule must never cost the dictation
        _log_failed_stage(stage, exc)
        return text


def _log_failed_stage(stage: Callable[[str], str], exc: Exception) -> None:
    # The exception's message can quote the dictation, so only its type and where it was raised are logged.
    _logger.error(
        "Text stage %s failed (%s); the text is kept as it was before that stage.\n%s",
        getattr(stage, "__qualname__", type(stage).__name__),
        type(exc).__name__,
        "".join(traceback.format_tb(exc.__traceback__)),
    )


def build_pipeline(
    config: DictionaryConfig,
    mode: PipelineMode,
    punctuation_backend: PunctuationBackend | None = None,
    models_dir: Path | None = None,
    caret_context: Callable[[], CaretContext] = _no_caret_context,
    target_app: Callable[[], str] = _no_target_app,
    terms: Sequence[Term] = (),
    on_repick: Callable[[Repick], None] = _ignore_repick,
    on_fired: FiredRules = _ignore_fired,
    on_correction: Callable[[str, str], None] = _ignore_correction,
    repick_memory: RepickMemory | None = None,
    window_hwnd: Callable[[], int] = _no_window_hwnd,
) -> TextPipeline:
    if mode is PipelineMode.STREAMING:
        return TextPipeline.for_streaming(config, terms, on_fired)
    return TextPipeline.for_batch(
        config, punctuation_backend, models_dir, caret_context, target_app, terms, on_repick, on_fired, on_correction,
        repick_memory=repick_memory,
        window_hwnd=window_hwnd,
    )


def tokenize(text: str) -> tuple[TextToken, ...]:
    return tuple(
        TextToken(
            text=match.group(0),
            start=match.start(),
            end=match.end(),
            kind=_token_kind(match.group(0)),
        )
        for match in _TOKEN_PATTERN.finditer(text)
    )


def remove_fillers(text: str) -> str:
    matches = [*_FILLER_PATTERN.finditer(text), *(m for m in _AH_PATTERN.finditer(text) if _set_off(text, m))]
    if not matches:
        return text
    return _apply_replacements(text, [_filler_replacement(text, match) for match in matches])


def collapse_stutters(text: str) -> str:
    """Collapse accidental single-word ("the the") and short phrase ("for the, for the") stutters."""
    def collapse_word(match: re.Match[str]) -> str:
        word, over_a_comma = match.group(1).replace("’", "'").casefold(), "," in match.group(0)
        if word not in _STUTTER_WORDS and not (over_a_comma and word in _RESTARTED_OVER_A_COMMA):
            return match.group(0)
        if over_a_comma and _closes_and_opens(text, match, word):
            return f"{match.group(1)}, {word}"
        return match.group(1)

    def collapse_phrase(match: re.Match[str]) -> str:
        phrase = match.group(1)
        # "If it's there, it's there." closes on the repeat.
        closes = "," in match.group(0) and match.string[match.end():match.end() + 1] in {".", "?", "!"}
        return phrase if _is_stutter_phrase(phrase) and not closes else match.group(0)

    collapsed = _STUTTER.sub(collapse_word, text)
    return _drop_repeats(_PHRASE_STUTTER.sub(collapse_phrase, collapsed))


def _closes_and_opens(text: str, doubled: re.Match[str], word: str) -> bool:
    """Whether both are meant: "when you click on it, it plays", "unless you, you know, have it"."""
    if word == "you":
        return text.startswith(" know", doubled.end())
    return word == "it" and _OPENS_A_SENTENCE.search(text, max(0, doubled.start() - 14), doubled.start()) is None


def _drop_repeats(text: str) -> str:
    """Drop an accidental immediate repeat of 1-4 words, keeping the second copy."""
    if "\n" in text:
        return "\n".join(_drop_repeats(line) for line in text.split("\n"))
    kept: list[str] = []
    for token in text.split(" "):
        kept.append(token)
        for size in (4, 3, 2, 1):
            if len(kept) >= 2 * size and _is_accidental_repeat(kept, size):
                _drop_first_copy(kept, size)
                break
    return " ".join(kept)


def _repeat_key(token: str) -> str:
    return "".join(_REPEAT_WORD.findall(token.lower()))


def _is_accidental_repeat(tokens: list[str], size: int) -> bool:
    first, second = tokens[-2 * size:-size], tokens[-size:]
    words = [_repeat_key(token) for token in second]
    if [_repeat_key(token) for token in first] != words or not all(words):
        return False
    if any(word in _KEPT_REPEATS or _NUMBER_WORD.match(word) for word in words):
        return False
    # A name said that way ("Bora Bora", "Walla Walla").
    if all(token[:1].isupper() for token in second) and words != ["i"]:
        return False
    if "time to time" in " ".join(_repeat_key(token) for token in tokens[-2 * size - 1:]):
        return False
    # "If it's there, it's there." closes on the repeat; "I want, I want to go" runs on.
    if first[-1][-1:] == "," and second[-1][-1:] in ".?!,":
        return False
    # "It sank lower and lower, and stopped."
    if any(again.endswith(",") and not once.endswith(",") for once, again in zip(first[:-1], second[:-1], strict=True)):
        return False
    if size == 1 and first[0][-1:] in ",;:" and words[0] not in _SEAM_STUTTER_WORDS:
        return False
    # Two sentences that each stand ("That's it. It was"), and spelled letters ("L L M").
    if any(token[-1:] in ".?!\"" for token in first) or any(len(w) == 1 and w not in ("i", "a") for w in words):
        return False
    # Deliberate reduplication in Urdu and Hindi script.
    if any(ord(character) > 0x24F for word in words for character in word):
        return False
    # Three or more in a row is emphasis ("always, always, always").
    return not (len(tokens) > 2 * size and [_repeat_key(token) for token in tokens[-3 * size:-2 * size]] == words)


def _drop_first_copy(tokens: list[str], size: int) -> None:
    """Keep the second copy, which carries the sentence on, with the first copy's capital."""
    opened_sentence = tokens[-2 * size][:1].isupper()
    del tokens[-2 * size:-size]
    if opened_sentence and not tokens[-size][:1].isupper():
        tokens[-size] = tokens[-size][:1].upper() + tokens[-size][1:]


def _is_stutter_phrase(phrase: str) -> bool:
    folded = [word.replace("’", "'").casefold() for word in phrase.split()]
    if len(set(folded)) < 2 or folded[0] not in _PHRASE_STUTTER_WORDS:
        return False
    return sum(word in _PHRASE_STUTTER_WORDS for word in folded) >= 2


def apply_spoken_commands(text: str) -> str:
    actions = _command_actions(text)
    if not actions:
        return text
    formatter = _CommandFormatter()
    cursor = 0
    for action, command in actions:
        formatter.append_text(text[cursor:action.start])
        if command is None:
            formatter.append_text(action.value)
        else:
            formatter.append_command(command)
        cursor = action.end
    formatter.append_text(text[cursor:])
    return formatter.value()


def join_pause_breaks(text: str, trail_off: bool = False) -> str:
    """Carry a sentence on through a mark the transcriber put at a pause.

    Only after a word no sentence ends on, and never after a sentence's
    first word, where "And?" is a question of its own. The next word drops
    its capital unless it is a name: "I", a word with capitals inside it,
    or one written with a capital mid-sentence elsewhere in the dictation.
    At the end of a dictation the mark goes and a space stays, so the next
    dictation carries the sentence on. With *trail_off*, a full stop before
    more words becomes "...", as the pause is typed: "take the... whole thing".
    """
    names = _capitalized_mid_sentence(text)

    def join(match: re.Match[str]) -> str:
        word, following = match["word"], match["next"]
        trails_off = trail_off and match["mark"] == "." and following is not None
        if not _is_pause_mark(text, match) and not (trails_off and _is_trail_off(text, match)):
            return match.group(0)
        if following is None:
            return word + " "
        # After "..." a capital reads fine, so a word that may be a name keeps it.
        may_be_name = trails_off and not _can_follow_a_comma(following)
        if following not in names and not _is_deliberate_capital(following) and not may_be_name:
            following = following[0].lower() + following[1:]
        return f"{word}{'...' if trails_off else ''} {following}"

    return _PAUSE_MARK.sub(join, text)


def _is_trail_off(text: str, match: re.Match[str]) -> bool:
    before = _WORD_PATTERN.findall(text[:match.start()])
    return bool(before) and (match["word"] in _TRAIL_OFF_WORDS or (before[-1].casefold(), match["word"]) == ("and", "then"))


def _is_pause_mark(text: str, match: re.Match[str]) -> bool:
    word = match["word"]
    if match["mark"] == "?" and match["next"] is None:
        # "Do you want tea or?" ends a dictation as a real question.
        return False
    if word in _PAUSE_ONLY_BEFORE_MORE:
        is_pause_word = match["mark"] == "." and match["next"] is not None
    else:
        is_pause_word = word in _NEVER_FINAL_WORDS
    if not is_pause_word:
        return False
    sentence = _SENTENCE_START.search(text, 0, match.start())
    if sentence is None:
        return False
    preceding = _WORD_PATTERN.findall(sentence.group(0))
    if not preceding:
        return False
    blocked = _VALID_ENDING_PREDECESSORS.get(word)
    return blocked is None or preceding[-1].casefold() not in blocked


def _capitalized_mid_sentence(text: str) -> set[str]:
    """Capitalized words that follow another word, so are names, not sentence starts."""
    return {
        match.group(1)
        for match in re.finditer(r"(?<=[\w,;:] )([A-Z][\w'’]*)", text)
    }


def _is_deliberate_capital(word: str) -> bool:
    return word == "I" or word.startswith(("I'", "I’")) or any(
        character.isupper() for character in word[1:]
    )


def add_trailing_sentence_space(text: str) -> str:
    return text + " " if text.endswith(_SENTENCE_ENDINGS) else text


def format_numbers(text: str) -> str:
    text = _join_labels(text)
    # Stretches between shielded idioms/scale words are read apart so alpha2digit never mangles them.
    pieces = _PROTECTED_NUMBER_SPANS.split(text)
    converted = "".join(
        piece if index % 2 else _format_number_piece(piece)
        for index, piece in enumerate(pieces)
    )
    converted = _PERCENT_PATTERN.sub(r"\1%", converted)
    converted = _DOLLARS_AND_CENTS_PATTERN.sub(_format_dollars_and_cents, converted)
    return _DOLLARS_PATTERN.sub(r"$\1", converted)


def _join_labels(text: str) -> str:
    """"One A." as "1A.", and "one a and two a" as "1a and 2a".

    A small "a" after a number can also be a sentence cut short ("I need one a"), so small letters need more to
    go on: two labels or more, a word like "option" before it, or nothing else said.
    """
    labels = [found for found in _LABEL.finditer(text) if not _NUMBER_WORD_BEFORE.search(text[:found.start()])]
    several = len(labels) > 1
    for found in reversed(labels):
        alone = not text[:found.start()].strip() and not text[found.end():].strip(_STRAY_MARKS + "\r\n")
        if several or alone or found["letter"].isupper() or _LABEL_WORD_BEFORE.search(text[:found.start()]):
            text = f"{text[:found.start()]}{_digits_of(found['number'])}{found['letter']}{text[found.end():]}"
    return text


def _next_label(text: str, context: CaretContext) -> str:
    """"To a" said right after "1A" as "2A": the model hears the word, and only the list at the caret tells it is a number."""
    said, last = _MISHEARD_LABEL.fullmatch(text), _LABEL_AT_END.search(context.before)
    if said is None or last is None:
        return text
    number, letter = _SOUNDS_LIKE_A_NUMBER[said["number"].casefold()], said["letter"].casefold()
    steps = number - int(last["number"]), ord(letter) - ord(last["letter"].casefold())
    if steps not in ((1, 0), (0, 1)):
        return text
    return f"{number}{letter.upper() if last['letter'].isupper() else letter}{said['end']}"


def _number_on_its_own(text: str, context: CaretContext) -> str:
    """"Two." as "2." where it is all that was said and it isn't put into a sentence."""
    if (
        context.selected.strip()
        or not _SMALL_NUMBER.fullmatch(text)
        or not _ENDED_BEFORE.search(context.before)
        or text_follows_on_the_line(context)
    ):
        return text
    return _number_over_a_number(text)


def _format_number_piece(piece: str) -> str:
    if not piece:
        return piece
    parts = _DECIMAL_SCALE.split(piece)
    if len(parts) == 1:
        return _convert_plain_numbers(piece)
    return "".join(
        part if index % 3 == 2 else _convert_plain_numbers(part)
        for index, part in enumerate(parts)
    )


def _convert_plain_numbers(piece: str) -> str:
    if not piece:
        return piece
    labeled = _LABEL_HUNDRED_PERCENT.split(piece)
    if len(labeled) > 1:
        return "".join(
            part if index % 4 == 2 else _convert_number_run(part)
            for index, part in enumerate(labeled)
        )
    return _convert_number_run(piece)


def _convert_number_run(piece: str) -> str:
    if not piece:
        return piece
    from text_to_num import alpha2digit

    joined = _DIGIT_RUN.sub(_join_digits, _DIGITS_IN_A_VERSION.sub(_join_digits_always, piece))
    normalized = _A_SCALE.sub(_replace_a_scale, _NUMBER_IN_HALVES.sub(_join_halves, joined))
    return alpha2digit(_DOTTED_NUMBER_PATTERN.sub(_format_dotted_number, normalized), "en")


def _join_halves(match: re.Match[str]) -> str:
    before = match["before"]
    first, second = int(_digits_of(match["a"])), int(_digits_of(match["b"]))
    word = before.strip().casefold()
    if _NUMBER_WORD_BEFORE.search(before) or _counts_things(first, word, match["after"]):
        return match.group(0)
    if first <= 12 and second < 60 and (word in _CLOCK_BEFORE or _CLOCK_AFTER.match(match["after"].strip())):
        return f"{before}{first}:{second}"
    if _are_two_numbers(first, second, word):
        return match.group(0)
    return f"{before}{first}{second}"


def _counts_things(first: int, word_before: str, after: str) -> bool:
    """"two twenty minute sessions" are two of 20 minutes each, but "a two fifty dollar card" is one card."""
    return first <= 12 and word_before not in {"a", "an"} and after.strip(" .").casefold() in _SINGULAR_UNITS


def _are_two_numbers(first: int, second: int, word_before: str) -> bool:
    """"ten twenty hours" and "eight ten people" are guesses, "fifty fifty" odds, "twenty one seventeen" a score."""
    if first == second:
        return first != 20
    if first > 20 and first % 10 and second < first:
        return True
    is_range = first < second <= 2 * first and (first % 5 == second % 5 == 0 or first <= 12 and second - first <= 3)
    is_year = first == 20 and word_before in {"in", "by", "since", "of", "year", "until", "before", "after"}
    return is_range and not is_year and word_before not in _ONE_THING_BEFORE


def _join_digits_always(match: re.Match[str]) -> str:
    return "".join(_digits_of("zero" if word.casefold() == "oh" else word) for word in match.group(0).split())


def _join_digits(match: re.Match[str]) -> str:
    """"four seven one" as 471; counting ("one two three") stays apart."""
    digits = _join_digits_always(match)
    counting = all(int(b) - int(a) == 1 for a, b in zip(digits, digits[1:]))
    return match.group(0) if counting else digits


def _replace_a_scale(match: re.Match[str]) -> str:
    return "one" + (match.group(1) or match.group(2))


def _format_dotted_number(match: re.Match[str]) -> str:
    pieces = _SEPARATOR_PATTERN.split(match.group(0))
    parts, separators = pieces[::2], [piece.casefold() for piece in pieces[1::2]]
    # alpha2digit gets "zero point seventeen" and "two point 5" wrong ("0 point 17"), so only
    # a word and a single digit around one "point" are its to read.
    if separators == ["point"] and not parts[0][0].isdigit() and parts[1].casefold() in _DIGIT_WORDS:
        return match.group(0)
    return ".".join(_digits_of(part) for part in parts)


def _number_over_a_number(text: str) -> str:
    """A number said over a selected number, as digits however small: "two" over "3" types 2.

    Inside a sentence zero, one and two stay words, as alpha2digit leaves
    them, so "one of them" and "one dot com" read as prose.
    """
    from text_to_num import alpha2digit

    digits = alpha2digit(text, "en", threshold=0)
    return digits if _WRITTEN_NUMBER.fullmatch(digits.strip(_STRAY_MARKS + "\r\n")) else text


def _digits_of(part: str) -> str:
    if part[0].isdigit():
        return part
    from text_to_num import text2num

    return str(text2num(part.casefold().replace("-", " "), "en"))


def swap_heard_as(text: str, terms: Sequence[Term]) -> str:
    """*text* with each entry's heard-as spellings written the entry's way; the dictionary's own rules are left out."""
    return _RuleStage(people_rules(terms)).apply(text)


class _RuleStage:
    def __init__(
        self,
        rules: tuple[DictionaryRule, ...],
        on_fired: FiredRules = _ignore_fired,
        counted_as: tuple[DictionaryRule, ...] | None = None,
    ) -> None:
        # Live mode runs single-word copies of the rules; each firing counts for the rule it came from.
        self._counted_as = rules if counted_as is None else counted_as
        self._on_fired = on_fired
        self._glue_next = False
        self._finders = tuple(
            finder
            for index, rule in enumerate(rules)
            if (finder := _make_rule_finder(rule, index)) is not None
        )
        self._phonetic_rules = tuple(
            phonetic_rule
            for index, rule in enumerate(rules)
            if (phonetic_rule := _make_phonetic_rule(rule, index)) is not None
        )

    def apply_streaming(self, text: str) -> str:
        if not text:
            return ""
        if self._glue_next:
            text = text.lstrip(" \t")
            if not text:
                return ""
        return self.apply(text)

    def apply(self, text: str) -> str:
        replacements = [
            replacement
            for finder in self._finders
            for replacement in finder(text)
        ]
        replacements.extend(_phonetic_replacements(text, self._phonetic_rules))
        selected = _select_replacements(replacements)
        self._glue_next = bool(
            selected
            and selected[-1].glue_right
            and not text[selected[-1].end:].strip(" \t")
        )
        for replacement in selected:
            if replacement.priority >= _PHONETIC_PRIORITY_BASE:
                _logger.info(
                    "phonetic replacement applied",
                )
        if selected:
            self._on_fired([self._counted_as[_rule_index(replacement)] for replacement in selected])
        return _render_replacements(text, selected)


class _CommandFormatter:
    def __init__(self) -> None:
        self._parts: list[str] = []
        self._pending_spacing: str | None = None
        self._capitalize_next = False
        self._follows_mark = False
        self._ends_with_text = False

    def append_text(self, text: str) -> None:
        if self._follows_mark:
            text = text.lstrip(_STRAY_MARKS)
        if not text:
            return
        prepared = self._with_pending_spacing(text)
        if not prepared:
            return
        if self._capitalize_next:
            prepared, changed = _capitalize_first_word(prepared)
            self._capitalize_next = not changed
        self._parts.append(prepared)
        self._follows_mark = False
        self._ends_with_text = True

    def append_command(self, command: _Command) -> None:
        is_mark = command.replacement in _SPOKEN_MARKS
        if is_mark and self._ends_with_text:
            self._parts[-1] = self._parts[-1].rstrip(_STRAY_MARKS)
        self._follows_mark = is_mark
        self._ends_with_text = False
        if command.spacing == "opener":
            self._append_opener(command.replacement)
        elif command.spacing == "break":
            self._append_break(command.replacement)
        else:
            self._append_punctuation(command.replacement)
        self._capitalize_next = self._capitalize_next or command.capitalize_after

    def value(self) -> str:
        return "".join(self._parts)

    def _with_pending_spacing(self, text: str) -> str:
        if self._pending_spacing is None:
            return text
        stripped = text.lstrip()
        if not stripped:
            return ""
        prepared = self._pending_spacing + stripped
        self._pending_spacing = None
        return prepared

    def _append_opener(self, value: str) -> None:
        pending = self._pending_spacing
        self._pending_spacing = None
        self._rstrip_horizontal_space()
        current = "".join(self._parts)
        if pending is not None:
            self._parts.append(pending)
        elif current and not current[-1].isspace() and current[-1] not in "([\"":
            self._parts.append(" ")
        self._parts.append(value)
        self._pending_spacing = ""

    def _append_break(self, value: str) -> None:
        self._pending_spacing = None
        self._rstrip_horizontal_space()
        self._parts.append(value)
        self._pending_spacing = ""

    def _append_punctuation(self, value: str) -> None:
        self._pending_spacing = None
        self._rstrip_horizontal_space()
        self._parts.append(value)
        self._pending_spacing = " "

    def _rstrip_horizontal_space(self) -> None:
        if not self._parts:
            return
        self._parts[-1] = self._parts[-1].rstrip(" \t")


def _command_actions(text: str) -> list[tuple[_Replacement, _Command | None]]:
    actions: list[tuple[_Replacement, _Command | None]] = []
    escaped_ranges: list[tuple[int, int]] = []
    for literal_match in _LITERAL_PATTERN.finditer(text):
        escaped = _escaped_text_at(text, literal_match.end())
        if escaped is None:
            continue
        end, value = escaped
        action = _Replacement(literal_match.start(), end, value, -1)
        actions.append((action, None))
        escaped_ranges.append((literal_match.start(), end))
    for match in _COMMAND_PATTERN.finditer(text):
        if any(start <= match.start() < end for start, end in escaped_ranges):
            continue
        spoken = " ".join(match.group(0).casefold().split())
        command = _COMMAND_BY_SPOKEN[spoken]
        actions.append(
            (_Replacement(match.start(), match.end(), command.replacement, 0), command)
        )
    actions.sort(key=lambda item: (item[0].start, item[0].priority))
    selected: list[tuple[_Replacement, _Command | None]] = []
    cursor = 0
    for item in actions:
        if item[0].start < cursor:
            continue
        selected.append(item)
        cursor = item[0].end
    return selected


def _escaped_text_at(text: str, start: int) -> tuple[int, str] | None:
    command_match = _COMMAND_PATTERN.match(text, start)
    if command_match is None:
        return None
    return command_match.end(), command_match.group(0)


def _make_rule_finder(
    rule: DictionaryRule, rule_index: int,
) -> Callable[[str], list[_Replacement]] | None:
    if not rule.enabled:
        return None
    if isinstance(rule, LiteralRule):
        return _literal_finder(rule, rule_index)
    return _regex_finder(rule, rule_index)


def _literal_finder(
    rule: LiteralRule, rule_index: int,
) -> Callable[[str], list[_Replacement]]:
    consume_period = rule.whole_words and _consumes_trailing_period(rule.replacement)
    entries = tuple(
        (
            alias,
            re.compile(
                _literal_pattern(alias, rule.whole_words),
                0 if rule.case_sensitive else re.IGNORECASE,
            ),
            consume_period and not alias[-1:].isspace() and bool(_WORD_PATTERN.match(alias.strip()[-1:])),
        )
        for alias in rule.spoken
    )

    def find(text: str) -> list[_Replacement]:
        replacements: list[_Replacement] = []
        for alias, pattern, may_consume_period in entries:
            glue_left = alias[:1].isspace()
            glue_right = alias[-1:].isspace()
            for match in pattern.finditer(text):
                if match.start() == match.end():
                    continue
                end = match.end()
                consumed_period = False
                if may_consume_period and _has_sentence_final_period(text, end):
                    end += 1
                    consumed_period = True
                replacements.append(
                    _Replacement(
                        match.start(),
                        end,
                        rule.replacement,
                        rule_index,
                        glue_left=glue_left,
                        glue_right=glue_right,
                        consumed_period=consumed_period,
                    )
                )
        return replacements

    return find


def _consumes_trailing_period(replacement: str) -> bool:
    stripped = replacement.strip()
    if not stripped:
        return False
    if _URL_REPLACEMENT.fullmatch(stripped) or _EMAIL_REPLACEMENT.fullmatch(stripped):
        return True
    return _WORD_PATTERN.search(stripped) is None


def _has_sentence_final_period(text: str, index: int) -> bool:
    if text[index:index + 1] != ".":
        return False
    following = text[index + 1:index + 2]
    return not following or following.isspace()


def _regex_finder(
    rule: RegexRule, rule_index: int,
) -> Callable[[str], list[_Replacement]]:
    pattern = re.compile(rule.pattern)

    def find(text: str) -> list[_Replacement]:
        return [
            _Replacement(match.start(), match.end(), match.expand(rule.replacement), rule_index)
            for match in pattern.finditer(text)
            if match.start() != match.end()
        ]

    return find


def _make_phonetic_rule(
    rule: DictionaryRule, rule_index: int,
) -> _PhoneticRule | None:
    if not isinstance(rule, LiteralRule) or not rule.enabled or not rule.phonetic:
        return None
    import jellyfish

    targets: dict[str, list[str]] = {}
    for value in (*rule.spoken, rule.replacement):
        normalized = _normalize_phonetic_text(value)
        key = jellyfish.metaphone(normalized)
        if key:
            targets.setdefault(key, []).append(normalized)
    if not targets:
        return None
    return _PhoneticRule(
        replacement=rule.replacement,
        targets_by_key={key: tuple(values) for key, values in targets.items()},
        priority=_PHONETIC_PRIORITY_BASE + rule_index,
    )


def _phonetic_replacements(
    text: str, rules: tuple[_PhoneticRule, ...],
) -> list[_Replacement]:
    if not rules:
        return []
    import jellyfish

    replacements: list[_Replacement] = []
    for words in _word_runs(text):
        found: list[tuple[float, _Replacement]] = []
        for start_index in range(len(words)):
            upper = min(len(words), start_index + _MAX_PHONETIC_WORDS)
            for end_index in range(start_index + 1, upper + 1):
                ngram = words[start_index:end_index]
                candidate = "".join(token.text for token in ngram).lower()
                if len(ngram) == 1 and candidate in _FUNCTION_WORD_STOPLIST:
                    continue
                key = jellyfish.metaphone(candidate)
                if not key:
                    continue
                for rule in rules:
                    targets = rule.targets_by_key.get(key)
                    if targets is None:
                        continue
                    distance = min(
                        _normalized_distance(candidate, target) for target in targets
                    )
                    if distance <= _PHONETIC_DISTANCE_LIMIT:
                        found.append((distance, _Replacement(ngram[0].start, ngram[-1].end, rule.replacement, rule.priority)))
        replacements += [
            match for distance, match in found
            if not _is_beaten(distance, match, found)
            and _normalize_phonetic_text(text[match.start:match.end]) != _normalize_phonetic_text(match.value)
        ]
    return replacements


def _is_beaten(distance: float, match: _Replacement, found: list[tuple[float, _Replacement]]) -> bool:
    """Whether fewer of these words fit the same rule as well, or these words another one.

    "Thandiwe a" sounds just like "Thandiwe", and so does the end of "there's Sindiwe" like "Sindiwe". The "a" and the "s" would be lost.
    """
    return any(
        other is not match and closeness <= distance
        and match.start <= other.start and other.end <= match.end
        and (other.priority == match.priority or (other.start, other.end) == (match.start, match.end))
        for closeness, other in found
    )


def _rule_index(replacement: _Replacement) -> int:
    if replacement.priority >= _PHONETIC_PRIORITY_BASE:
        return replacement.priority - _PHONETIC_PRIORITY_BASE
    return replacement.priority


def _word_runs(text: str) -> tuple[tuple[TextToken, ...], ...]:
    runs: list[tuple[TextToken, ...]] = []
    current: list[TextToken] = []
    for token in tokenize(text):
        if token.kind is TokenKind.WORD:
            current.append(token)
        elif token.kind is TokenKind.PUNCTUATION and current:
            runs.append(tuple(current))
            current = []
    if current:
        runs.append(tuple(current))
    return tuple(runs)


def _normalize_phonetic_text(text: str) -> str:
    return "".join(text.split()).lower()


def _normalized_distance(left: str, right: str) -> float:
    length = max(len(left), len(right))
    if length == 0:
        return 0.0
    import jellyfish

    return jellyfish.damerau_levenshtein_distance(left, right) / length


def _apply_replacements(text: str, replacements: list[_Replacement]) -> str:
    return _render_replacements(text, _select_replacements(replacements))


def _select_replacements(replacements: list[_Replacement]) -> list[_Replacement]:
    ordered = sorted(
        replacements,
        key=lambda replacement: (
            replacement.priority >= _PHONETIC_PRIORITY_BASE,
            replacement.start,
            -(replacement.end - replacement.start),
            replacement.consumed_period,
            replacement.priority,
        ),
    )
    selected: list[_Replacement] = []
    for replacement in ordered:
        if any(_replacements_overlap(replacement, current) for current in selected):
            continue
        selected.append(replacement)
    return sorted(selected, key=lambda replacement: replacement.start)


def _render_replacements(text: str, replacements: list[_Replacement]) -> str:
    if not replacements:
        return text
    parts: list[str] = []
    cursor = 0
    for replacement in replacements:
        gap = text[cursor:replacement.start]
        parts.append(gap.rstrip(" \t") if replacement.glue_left else gap)
        parts.append(replacement.value)
        cursor = replacement.end
        if replacement.glue_right:
            while cursor < len(text) and text[cursor] in " \t":
                cursor += 1
    parts.append(text[cursor:])
    return "".join(parts)


def _replacements_overlap(left: _Replacement, right: _Replacement) -> bool:
    return left.start < right.end and right.start < left.end


def _literal_pattern(alias: str, whole_words: bool) -> str:
    parts = [
        r"\s+" if token.kind is TokenKind.WHITESPACE else re.escape(token.text)
        for token in tokenize(alias.strip())
    ]
    pattern = "".join(parts)
    if whole_words:
        # Only a word character can split a word, so an alias edge like the
        # comma in ", underscore" may sit right against the word before it.
        core = alias.strip()
        before = r"(?<!\w)" if _WORD_PATTERN.match(core) else ""
        after = r"(?!\w)" if _WORD_PATTERN.match(core[-1:]) else ""
        pattern = before + "(?:" + pattern + ")" + after
    return pattern


def _token_kind(text: str) -> TokenKind:
    if text.isspace():
        return TokenKind.WHITESPACE
    if text[0].isalnum() or text[0] == "_":
        return TokenKind.WORD
    return TokenKind.PUNCTUATION


def _streaming_rule(rule: DictionaryRule) -> DictionaryRule | None:
    if isinstance(rule, RegexRule):
        return rule
    safe_aliases = tuple(
        alias for alias in rule.spoken if len(alias.split()) == 1
    )
    if not safe_aliases:
        return None
    return LiteralRule(
        spoken=safe_aliases,
        replacement=rule.replacement,
        case_sensitive=rule.case_sensitive,
        whole_words=rule.whole_words,
        phonetic=False,
        enabled=rule.enabled,
    )


def _filler_replacement(text: str, match: re.Match[str]) -> _Replacement:
    start = match.start()
    end = match.end()
    if _starts_sentence(text, start):
        return _sentence_start_filler(text, start, end)
    comma_follows = text[end:end + 1] == ","
    preceding_comma = _COMMA_BEFORE_FILLER.search(text, 0, start)
    if preceding_comma is not None and _ends_no_clause(text, preceding_comma.start()):
        return _Replacement(preceding_comma.start(), end + comma_follows, "", 0)
    if comma_follows:
        return _Replacement(start, _past_comma_spacing(text, end + 1), "", 0)
    if preceding_comma is not None and _filler_ends_clause(text, end):
        return _Replacement(preceding_comma.start(), end, "", 0)
    if end < len(text) and text[end] in " \t":
        end += 1
    elif start > 0 and text[start - 1] in " \t":
        start -= 1
    return _Replacement(start, end, "", 0)


def _sentence_start_filler(text: str, start: int, end: int) -> _Replacement:
    """A filler that opens a sentence goes with its mark ("Um. Yeah." is "Yeah."), and the next word takes the capital."""
    stop = _past_comma_spacing(text, end + 1) if text[end:end + 1] in ",.!?" else _past_comma_spacing(text, end)
    following = text[stop:stop + 1]
    if following.islower():
        return _Replacement(start, stop + 1, following.upper(), 0)
    return _Replacement(start, stop, "", 0)


def _starts_sentence(text: str, start: int) -> bool:
    preceding = text[:start].rstrip(" \t")
    return not preceding or preceding[-1] in ".!?\n"


def _set_off(text: str, match: re.Match[str]) -> bool:
    before = text[:match.start()].rstrip(" \t")
    after = text[match.end():].lstrip(" \t")
    return not before or before[-1] in ".!?,\n" or not after or after[0] in ".!?,\n"


def _past_comma_spacing(text: str, index: int) -> int:
    if text[index:index + 1] in (" ", "\t"):
        return index + 1
    return index


def _ends_no_clause(text: str, end: int) -> bool:
    """Whether the word that ends at *end* is one that no clause ends on."""
    word = _WORD_BEFORE.search(text, max(0, end - 12), end)
    return word is not None and word.group(0).replace("’", "'").casefold() in _ENDS_NO_CLAUSE


def _filler_ends_clause(text: str, end: int) -> bool:
    following = text[end:end + 1]
    return not (following.isalnum() or following.isspace())


def _capitalize_first_word(text: str) -> tuple[str, bool]:
    match = _WORD_PATTERN.search(text)
    if match is None:
        return text, False
    word = match.group(0)
    capitalized = word[:1].upper() + word[1:]
    return text[:match.start()] + capitalized + text[match.end():], True


def _format_dollars_and_cents(match: re.Match[str]) -> str:
    cents = int(match.group(2))
    return f"${match.group(1)}.{cents:02d}"
