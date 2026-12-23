import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

_NEWLINES = "\n\r"
# Arabic's own question mark, and its comma and semicolon.
_ARABIC_QUESTION_MARK = "\u061f"
_ARABIC_MID_SENTENCE = "\u060c\u061b"
_SENTENCE_ENDINGS = ".!?" + _ARABIC_QUESTION_MARK + _NEWLINES
_MID_SENTENCE_PUNCTUATION = ",;:)]}" + _ARABIC_MID_SENTENCE
_TERMINAL_PUNCTUATION = ".!?,;:" + _ARABIC_QUESTION_MARK + _ARABIC_MID_SENTENCE
_PUNCTUATION_THAT_FOLLOWS = ".,;:!?)]}\"'" + _ARABIC_QUESTION_MARK + _ARABIC_MID_SENTENCE
_CLOSING_MARKS = ")]}\"'\u201d\u2019"
_SPACED_PUNCTUATION = ".!?,;:\u2026" + _ARABIC_QUESTION_MARK + _ARABIC_MID_SENTENCE
_INVISIBLE_CHARACTERS = "\ufeff\u200b\u200c\u200d\u2060\ufffc"
# Chromium keeps the space at the end of a contenteditable line as a no-break space.
_WITHOUT_INVISIBLE_CHARACTERS = str.maketrans("\u00a0", " ", _INVISIBLE_CHARACTERS)
_WORD_PATTERN = re.compile(r"\w+", re.UNICODE)
_PROSE_WORD_PATTERN = re.compile(r"\w+(?:['’-]\w+)*", re.UNICODE)
# A list item's marker at the start of a line: "3. ", "3) ", "- ", "* " or "• ".
_LIST_MARKER = re.compile(r"^[ \t]*(?:(?P<number>\d+)(?P<dot>[.)])|(?P<bullet>[-*•]))(?:[ \t]+|$)")
# A leading slash command at the start of a line: "/plan ", "/deploy:check ", "/summary ".
_SLASH_COMMAND_LINE = re.compile(r"^[ \t]*/[A-Za-z][\w:.-]*[ \t]*$")
# Tokens whose leading lowercase letter is deliberate (URLs, paths, commands, handles, emails).
_LOWERCASE_TOKEN_PREFIX = re.compile(r"^[ \t]*(?:https?://|www\.|/|@|#|\S+@\S+\.\S+)", re.IGNORECASE)
_INTERNAL_CLAUSE_MARKS = re.compile(r"[,;:.!?\n\r" + _ARABIC_QUESTION_MARK + _ARABIC_MID_SENTENCE + r"]")
# Two or more whole numbers joined by commas at the end of a line: "1, 2, 3".
_NUMBER_LIST_END = re.compile(r"(?<![\d.])\d+(?:[ \t]*,[ \t]*\d+)+[ \t]*$")
_SPOKEN_NUMBER_RUN = re.compile(r"(?P<numbers>\d+(?:(?:[ \t]*,[ \t]*|[ \t]+)\d+)*)(?P<end>[.!?]?)")

# Minimum words for a sentence-ended replacement over an unended fragment at the end of a field
# to keep its trailing full stop, and after a colon to keep sentence-start capitalisation.
_STANDALONE_SENTENCE_WORDS = 6
_COLON_SENTENCE_WORDS = 4
_COLON_EXCLAMATION_WORDS = 2
_TITLE_CONNECTORS = frozenset({
    "of", "the", "and", "for", "in", "on", "at", "to", "by", "a", "an", "&",
    "de", "van", "von", "la", "le", "du", "al",
})
_TITLE_EXCLUDED_FIRST_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "nor", "for", "yet", "so",
    "as", "at", "by", "from", "in", "into", "like", "near", "of", "off", "on",
    "onto", "out", "over", "past", "per", "than", "through", "to", "toward",
    "towards", "under", "until", "up", "upon", "via", "with", "within", "without",
    "about", "above", "across", "after", "against", "along", "among", "around",
    "before", "behind", "below", "beneath", "beside", "between", "beyond",
    "during", "except", "inside", "outside", "since", "throughout", "underneath",
    "if", "unless", "while", "when", "where", "why", "how", "because",
    "although", "though", "whether", "that", "this", "these", "those",
    "what", "which", "who", "whom", "whose",
    "i", "me", "my", "we", "us", "our", "you", "your", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "have", "has", "had", "do", "does", "did",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "not", "no", "yes", "yeah", "yep", "nope", "ok", "okay", "well",
    "just", "only", "even", "also", "still", "already", "always", "never",
    "maybe", "perhaps", "probably", "really", "very", "quite", "too",
    "then", "now", "here", "there", "please", "hi", "hey", "hello", "thanks", "thank", "sorry",
})

CONTEXT_CHARS = 40


class ListLayout(Enum):
    """How a spoken list is laid out at the caret, going by the text already there."""

    INLINE = "inline"
    VERTICAL = "vertical"


@dataclass(frozen=True)
class CaretContext:
    before: str
    selected: str
    after: str


NO_CONTEXT = CaretContext("", "", "")
# Equal to NO_CONTEXT, told apart only by identity: the selection lies outside
# the field, which reading again a moment later has never changed.
SELECTION_OUTSIDE_FIELD = CaretContext("", "", "")
# Told apart the same way: a password box is never read, and what is dictated into one is not kept.
PASSWORD_BOX = CaretContext("", "", "")

_LOGGED_TEXT_CHARS = 20


def _never() -> bool:
    return False


_logs_caret_text: Callable[[], bool] = _never


def log_caret_text_when(enabled: Callable[[], bool]) -> None:
    """Let caret log lines quote the text around the cursor while ``enabled()`` holds.

    That text belongs to whichever app has the focus, so otherwise a log
    line only says how long each part is.
    """
    global _logs_caret_text
    _logs_caret_text = enabled


def caret_log_line(context: CaretContext) -> str:
    if _logs_caret_text():
        return (
            f"before={context.before[-_LOGGED_TEXT_CHARS:]!r} "
            f"selected={context.selected[:_LOGGED_TEXT_CHARS]!r} "
            f"after={context.after[:_LOGGED_TEXT_CHARS]!r}"
        )
    return (
        f"{len(context.before)} characters before, {len(context.selected)} selected, "
        f"{len(context.after)} after"
    )


def fit_to_context(
    text: str, context: CaretContext, preserve_case: Sequence[str] = (),
) -> str:
    if context == NO_CONTEXT:
        return text
    return _fit_to_visible_context(text, _without_invisible_characters(context), tuple(preserve_case))


def text_follows_on_the_line(context: CaretContext) -> bool:
    return bool(_lines(_without_invisible_characters(context).after)[0].strip())


def list_layout(context: CaretContext) -> ListLayout | None:
    """The layout the text at the caret already uses, or ``None`` when it does not say.

    At the end of a numbered or bulleted item, or on the empty line after
    one, a spoken list goes on as more items. Anywhere else inside a line
    it stays on that line. An empty line, an empty box or a line ending in
    a colon leave the choice to the speaker's setting.
    """
    if context == NO_CONTEXT or context.selected.strip():
        return None
    visible = _without_invisible_characters(context)
    if _last_item(visible) is not None:
        return ListLayout.VERTICAL
    line = _current_line(visible.before)
    rest_of_line = _lines(visible.after)[0]
    if (line.strip() and not line.rstrip().endswith(":")) or rest_of_line.strip():
        return ListLayout.INLINE
    return None


@dataclass(frozen=True)
class _ListItem:
    marker: str
    number: int | None
    empty: bool
    on_current_line: bool
    lowercase: bool


def _last_item(context: CaretContext) -> _ListItem | None:
    """The list item the caret sits at the end of, or on the empty line after."""
    if _lines(context.after)[0].strip():
        return None
    lines = _lines(context.before)
    index = len(lines) - 1
    on_current_line = bool(lines[index].strip()) or index == 0
    if not on_current_line:
        index -= 1
    # The first line read may have been cut off mid-line; only when the
    # reading stopped at the start of the field is its start in view.
    if index == 0 and len(context.before) >= CONTEXT_CHARS:
        return None
    match = _LIST_MARKER.match(lines[index])
    if match is None:
        return None
    numbered = match["number"] is not None
    text = lines[index][match.end():].strip()
    return _ListItem(
        marker="{}" + match["dot"] + " " if numbered else match["bullet"] + " ",
        number=int(match["number"]) if numbered else None,
        empty=not text,
        on_current_line=on_current_line,
        lowercase=text[:1].islower(),
    )


def _lines(text: str) -> list[str]:
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _current_line(before: str) -> str:
    return _lines(before)[-1]


def _continue_vertical_list(
    text: str, item: _ListItem, preserve_case: tuple[str, ...] = (),
) -> str:
    """The dictation as the next items of the list the caret is in."""
    entries = [
        line[match.end():].strip() if (match := _LIST_MARKER.match(line)) else line.strip()
        for line in _lines(text)
    ]
    entries = [
        _lowercase_first_word(entry, preserve_case) if item.lowercase else _capitalize_first_word(entry)
        for entry in entries if entry
    ]
    if not entries:
        return text
    fills_empty_slot = item.on_current_line and item.empty
    first = item.number if fills_empty_slot or item.number is None else item.number + 1
    lines = []
    for offset, entry in enumerate(entries):
        number = None if first is None else first + offset
        marker = item.marker.format(number)
        lines.append(entry if offset == 0 and fills_empty_slot else marker + entry)
    return ("\n" if item.on_current_line and not item.empty else "") + "\n".join(lines)


def _continue_number_list(core: str, before: str) -> str | None:
    """Spoken numbers after "1, 2, 3" as ", 4, 5", or ``None`` when that does not apply."""
    if not _NUMBER_LIST_END.search(_current_line(before)):
        return None
    from text_to_num import alpha2digit

    run = _SPOKEN_NUMBER_RUN.fullmatch(alpha2digit(core, "en", threshold=0).strip())
    if run is None:
        return None
    return ", " + ", ".join(re.findall(r"\d+", run["numbers"])) + run["end"]


def _fit_to_visible_context(
    text: str, context: CaretContext, preserve_case: tuple[str, ...] = (),
) -> str:
    item = _last_item(context) if not context.selected.strip() else None
    if item is not None:
        return _continue_vertical_list(text, item, preserve_case)
    following = context.after.lstrip(" \t")
    core = _continue_number_list(text.strip(), context.before) or text.strip()
    core = _match_preceding_case(core, context.before, context.selected, following, preserve_case)
    lead = _lead(core, context)
    trail = _trailing_whitespace(context.selected)
    # A replacement takes the shape of what it replaces: words selected
    # without a full stop get none back, whatever follows them. Several
    # sentences — or a full standalone sentence at the end of the field — are
    # prose of their own and keep theirs.
    at_end = not following or following[0] in _NEWLINES
    unended = _replaces_words_without_an_ending(context.selected) and not _is_standalone_prose(core, at_end=at_end)
    if at_end:
        if unended and not _ends_with_expressive_mark(core):
            core = _strip_terminal_punctuation(core)
        return lead + core + (trail or _trailing_whitespace(text))
    if following[0] in _PUNCTUATION_THAT_FOLLOWS:
        return lead + _strip_terminal_punctuation(core) + trail
    if (
        unended
        or _continues_the_sentence(following[0])
        or _inserted_mid_sentence(context, following[0])
    ):
        core = _strip_terminal_punctuation(core)
    elif not _starts_a_new_sentence(following[0]):
        return lead + core + trail
    if not _starts_with_whitespace(context.after) and not trail:
        core += " "
    return lead + core + trail


def _without_invisible_characters(context: CaretContext) -> CaretContext:
    """Drop the markers Lexical and ProseMirror leave around an empty line.

    A zero-width no-break space or an object replacement character is not
    text the speaker can see, so neither may decide a case or a full stop.
    """
    return CaretContext(
        before=context.before.translate(_WITHOUT_INVISIBLE_CHARACTERS),
        selected=context.selected.translate(_WITHOUT_INVISIBLE_CHARACTERS),
        after=context.after.translate(_WITHOUT_INVISIBLE_CHARACTERS),
    )


def _lead(core: str, context: CaretContext) -> str:
    if _starts_with_punctuation(core):
        return ""
    return _leading_whitespace(context.selected) or _glue_space(context.before)


def _starts_with_punctuation(core: str) -> bool:
    return bool(core) and core[0] in _TERMINAL_PUNCTUATION


def _match_preceding_case(
    core: str,
    before: str,
    selected: str = "",
    following: str = "",
    preserve_case: tuple[str, ...] = (),
) -> str:
    if not before and _WORD_PATTERN.search(selected):
        return _match_selection_case(core, selected, preserve_case)
    if at_sentence_start(before):
        return _capitalize_first_word(core)
    preceding = _unwrapped(before.rstrip(" \t"))
    if _after_colon_sentence(preceding, core, following):
        return _capitalize_first_word(core)
    if _ends_an_unfinished_sentence(preceding[-1]):
        return _lowercase_first_word(core, preserve_case)
    return core


def _match_selection_case(
    core: str, selected: str, preserve_case: tuple[str, ...] = (),
) -> str:
    """The case of the words a dictation replaces, with nothing read before them.

    An empty ``before`` is either the start of the field or a field (Zen,
    some web views) that reports the selection and nothing around it. The
    selection's own first letter answers for both: words selected from the
    end of a sentence start lowercase, a sentence start has its capital.
    "I" is capitalised anywhere, so it says nothing.
    """
    first = _WORD_PATTERN.search(selected).group(0)
    if first == "I":
        return core
    if first[0].islower():
        return _lowercase_first_word(core, preserve_case)
    if first[0].isupper():
        return _capitalize_first_word(core)
    return core


def at_sentence_start(before: str) -> bool:
    if _after_slash_command(before):
        return True
    preceding = _unwrapped(before.rstrip(" \t"))
    return not preceding or preceding[-1] in _SENTENCE_ENDINGS


def _after_slash_command(before: str) -> bool:
    lines = _lines(before)
    if len(lines) == 1 and len(before) >= CONTEXT_CHARS:
        return False
    return _SLASH_COMMAND_LINE.match(lines[-1]) is not None


def _after_colon_sentence(preceding: str, core: str, following: str) -> bool:
    if not preceding.endswith(":"):
        return False
    if len(preceding) >= 2 and preceding[-2].isdigit():
        return False
    if following and _continues_the_sentence(following[0]):
        return False
    if _holds_a_sentence_ending(core):
        return True
    ending = _unwrapped(core.rstrip())[-1:]
    if ending in ("?", "!", _ARABIC_QUESTION_MARK):
        return _word_count(core) >= _COLON_EXCLAMATION_WORDS
    return ending == "." and _word_count(core) >= _COLON_SENTENCE_WORDS


def _replaces_words_without_an_ending(selected: str) -> bool:
    words = _unwrapped(selected.strip())
    return bool(_WORD_PATTERN.search(selected)) and words[-1:] not in tuple(_SENTENCE_ENDINGS)


def _is_standalone_prose(core: str, *, at_end: bool) -> bool:
    if _holds_a_sentence_ending(core):
        return True
    return at_end and _ends_with_sentence_ending(core) and _word_count(core) >= _STANDALONE_SENTENCE_WORDS


def _holds_a_sentence_ending(core: str) -> bool:
    """Whether the dictation is prose of its own: a sentence ends before its last word."""
    return any(mark in core.rstrip(_TERMINAL_PUNCTUATION + " ") for mark in ".!?" + _ARABIC_QUESTION_MARK)


def _ends_with_sentence_ending(core: str) -> bool:
    return _unwrapped(core.rstrip())[-1:] in tuple(_SENTENCE_ENDINGS)


def _ends_with_expressive_mark(core: str) -> bool:
    return _unwrapped(core.rstrip())[-1:] in ("?", "!", _ARABIC_QUESTION_MARK)


def _word_count(text: str) -> int:
    return len(_PROSE_WORD_PATTERN.findall(text))


def _inserted_mid_sentence(context: CaretContext, following: str) -> bool:
    """Dictated between two words of one sentence, nothing selected.

    A capital right after the caret does not start a sentence on its own: a
    name or an acronym can follow. Only a sentence ending right before the
    caret makes the dictation a sentence of its own.
    """
    return (
        not context.selected.strip()
        and _starts_a_new_sentence(following)
        and not at_sentence_start(context.before)
    )


def _ends_an_unfinished_sentence(character: str) -> bool:
    return _is_word_character(character) or character in _MID_SENTENCE_PUNCTUATION


def _continues_the_sentence(character: str) -> bool:
    return character.islower() or character.isdigit()


def _starts_a_new_sentence(character: str) -> bool:
    return character.isupper() or character in _NEWLINES


def _capitalize_first_word(core: str) -> str:
    if _LOWERCASE_TOKEN_PREFIX.match(core):
        return core
    match = _WORD_PATTERN.search(core)
    if match is None or _is_deliberate_capital(match.group(0)):
        return core
    index = match.start()
    return core[:index] + core[index].upper() + core[index + 1:]


def _lowercase_first_word(core: str, preserve_case: tuple[str, ...] = ()) -> str:
    match = _WORD_PATTERN.search(core)
    if (
        match is None
        or _is_deliberate_capital(match.group(0))
        or _matches_preserved_phrase(core, preserve_case)
        or is_multi_word_proper_title(core)
    ):
        return core
    index = match.start()
    return core[:index] + core[index].lower() + core[index + 1:]


def _is_deliberate_capital(word: str) -> bool:
    return word == "I" or any(character.isupper() for character in word[1:])


def _matches_preserved_phrase(core: str, preserve_case: tuple[str, ...]) -> bool:
    if not preserve_case:
        return False
    trimmed = core.lstrip(" \t\"'([{“‘")
    for phrase in preserve_case:
        if not phrase or not trimmed.startswith(phrase):
            continue
        end = len(phrase)
        if end == len(trimmed) or not _is_word_character(trimmed[end]):
            return True
    return False


def is_multi_word_proper_title(core: str) -> bool:
    """Whether *core* is a standalone title-cased phrase like 'Account Manager' or 'Northwind Labs'."""
    phrase = _unwrapped(core.strip()).rstrip(_TERMINAL_PUNCTUATION).strip()
    if not phrase or _INTERNAL_CLAUSE_MARKS.search(phrase):
        return False
    tokens = phrase.split()
    if not (2 <= len(tokens) <= 5):
        return False
    if not _is_title_word(tokens[0]):
        return False
    first_word = _WORD_PATTERN.search(tokens[0])
    if first_word is None or first_word.group(0).casefold() in _TITLE_EXCLUDED_FIRST_WORDS:
        return False
    if not (_is_title_word(tokens[-1]) or _is_deliberate_capital_token(tokens[-1])):
        return False
    middle_ok = all(
        _is_title_word(token) or _is_deliberate_capital_token(token) or token.casefold() in _TITLE_CONNECTORS
        for token in tokens[1:-1]
    )
    return middle_ok and any(_is_title_word(token) for token in tokens[1:])


def _is_title_word(token: str) -> bool:
    clean = token.strip("\"'([{“‘)]}”’")
    base = re.split(r"['’]", clean, maxsplit=1)[0]
    return (
        len(base) >= 2
        and base[0].isupper()
        and all(not character.isupper() for character in base[1:])
        and any(character.islower() for character in base[1:])
    )


def _is_deliberate_capital_token(token: str) -> bool:
    clean = token.strip("\"'([{“‘)]}”’")
    match = _WORD_PATTERN.search(clean)
    return match is not None and _is_deliberate_capital(match.group(0))


def _strip_terminal_punctuation(core: str) -> str:
    return core.rstrip(_TERMINAL_PUNCTUATION).rstrip() or core


def _is_word_character(character: str) -> bool:
    return character.isalnum() or character == "_"


def _glue_space(before: str) -> str:
    preceding = _unwrapped(before)
    if preceding and (
        _is_word_character(preceding[-1]) or preceding[-1] in _SPACED_PUNCTUATION
    ):
        return " "
    return ""


def _unwrapped(text: str) -> str:
    return text.rstrip(_CLOSING_MARKS)


def _starts_with_whitespace(text: str) -> bool:
    return bool(text) and text[0].isspace()


def _leading_whitespace(text: str) -> str:
    return text[:len(text) - len(text.lstrip())]


def _trailing_whitespace(text: str) -> str:
    return text[len(text.rstrip()):]
