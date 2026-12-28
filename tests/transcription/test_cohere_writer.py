"""What Cohere Transcribe 2.0 writes for given scores: drafts, names to listen for, where it stops, and tokens as text.

The model is made up: every token's score depends on all tokens before it, as a real one's does.
"""

import zlib
from collections.abc import Callable, Generator

import numpy as np
import pytest

from skryb.transcription.cohere_writer import MOST_WRITTEN, CohereWriter
from skryb.transcription.qwen3_asr_adapter import new_token_budget

_CONTROL = ["<unk>", "<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>", "<|startofcontext|>", "<|unklang|>", "<|en|>", "<|de|>",
            "<|ar|>", "<|verbatim|>", "<|clean|>"]
_RAW = [f"<0x{byte:02X}>" for byte in range(256)]
_WORDS = ["▁", "▁N", "▁Ng", "gozi", "go", "zi", "z", "i", "o", "s", "es", "ed", "g", "▁the", "▁a", "nd", "▁Zo", "ë", "▁Ada", "▁Adaeze",
          "eze", "e", "▁Obi", ",", ".", "▁met", "▁is", "ing", "er", "日本", "▁O", "b", "a", "d", "▁A", "da", "▁Z", "ze",
          "N", "A", "Z", "O", "▁uh"]
_PIECES = _CONTROL + _RAW + _WORDS
_END = _PIECES.index("<|endoftext|>")
_FIRST_WORD = len(_CONTROL) + len(_RAW)
# How a tokenizer with these pieces cuts the names: it only comes to a piece by joining two others.
_CUTS = {"Ngozi": ["▁Ng", "o", "zi"], "Zoë": ["▁Zo", "ë"], "Adaeze Obi": ["▁Adaeze", "▁O", "b", "i"], "Ada": ["▁Ada"], "Obi": ["▁O", "b", "i"]}
_NAMES = tuple(_CUTS)


def _scores(tokens: list[int]) -> np.ndarray:
    """What the made-up model thinks of each token after *tokens*: any words, spread so that a listed name is often near the top."""
    scores = np.full(len(_PIECES), -50.0, np.float32)
    random = np.random.default_rng(zlib.crc32(np.array(tokens, np.int32).tobytes()))
    scores[_FIRST_WORD:] = random.normal(0, 1.6, len(_WORDS))
    scores[_END] = -3 + random.normal()
    return scores


def _chances(of: dict[str, float]) -> np.ndarray:
    scores = np.full(len(_PIECES), -50.0, np.float32)
    for piece, chance in of.items():
        scores[_PIECES.index(piece)] = np.log(chance)
    return scores


def _written_after(chances: dict[str, dict[str, float]]) -> Callable[[list[int]], np.ndarray]:
    """A model that thinks this of what comes after a text, and that anything else is the end."""
    return lambda tokens: _chances(chances.get("".join(_PIECES[token] for token in tokens[2:]), {_PIECES[_END]: 1}))


class _Engine:
    """Reads as a real one does: over what it read there before, one row of scores for each of the last tokens."""

    def __init__(self, scores=_scores) -> None:
        self._scores, self._cache, self.reads = scores, [], []

    def read(self, tokens: list[int], start: int, wanted: int) -> np.ndarray:
        assert 0 <= start <= len(self._cache) and 1 <= wanted <= len(tokens)
        self._cache[start:] = tokens
        self.reads.append((start, len(tokens), wanted))
        ends = range(len(self._cache) - wanted + 1, len(self._cache) + 1)
        return np.stack([self._scores(self._cache[:end]) for end in ends])


def _name_by_the_rule(names: tuple[str, ...], before: list[int]) -> list[int]:
    """The cheapest name to write after *before*, the way the rule says it, one piece after the other and nothing kept."""
    best, cheapest = [], 100.0
    for name in names:
        first, text = _scores(before), "".join("▁" + word for word in name.split())
        if max(first[_FIRST_WORD + at] for at, piece in enumerate(_WORDS) if text.startswith(piece)) < first.max() - 5:
            continue
        written, cost = [], 0.0
        for piece in _CUTS[name]:
            now = _scores(before + written)
            written.append(_PIECES.index(piece))
            cost += float(now.max() - now[written[-1]])
        after = _PIECES[int(_scores(before + written).argmax())]
        goes_on = after[0].isalpha() and after not in ("s", "es", "ed", "er", "ing")
        if cost < min(cheapest, max(8, min(20, len(text)))) and not goes_on:
            best, cheapest = written, cost
    just_written = any(before[at:at + len(best)] == best for at in range(len(before) - len(best) - 8, len(before)))
    return [] if just_written else best


def _one_by_one(prompt: list[int], budget: int, names: tuple[str, ...] = ()) -> list[int]:
    written: list[int] = []
    while len(written) < budget:
        token = int(_scores(prompt + written).argmax())
        if not written or _PIECES[token].startswith("▁"):
            nobody_speaks = not written and _PIECES[token] in ("▁", "<|endoftext|>")
            name = _name_by_the_rule(() if nobody_speaks else names, prompt + written)
            if name:
                written += name
                continue
        if token == _END:
            break
        written.append(token)
    return written[:budget]


@pytest.fixture
def writer() -> CohereWriter:
    return CohereWriter(_PIECES)


@pytest.mark.parametrize("names", [(), _NAMES])
@pytest.mark.parametrize("seed", range(25))
def test_a_draft_changes_no_token_however_wrong_it_is_with_names_to_listen_for_or_without(
    writer, seed: int, names: tuple[str, ...],
) -> None:
    random = np.random.default_rng(seed)
    prompt = random.integers(0, _FIRST_WORD, 6).tolist()
    writer.listen_for(names)
    expected = _one_by_one(prompt, 40, names)
    a_word_off = [*expected[:5], _FIRST_WORD, *expected[6:]]
    nonsense = random.integers(_FIRST_WORD, len(_PIECES), 90).tolist()
    drafts = [[], expected, expected[:3], a_word_off, expected[4:], [*expected, *expected], nonsense]

    assert [writer.write(_Engine().read, prompt, 40, draft).tokens for draft in drafts] == [expected] * len(drafts)


def test_names_the_model_nearly_writes_are_written() -> None:
    """In 25 made-up texts the list decides something in most, or the test above would show little."""
    writer, changed = CohereWriter(_PIECES), 0
    writer.listen_for(_NAMES)
    for seed in range(25):
        prompt = np.random.default_rng(seed).integers(0, _FIRST_WORD, 6).tolist()
        changed += writer.write(_Engine().read, prompt, 40).tokens != _one_by_one(prompt, 40)

    assert changed > 12


@pytest.mark.parametrize("names", [(), _NAMES])
def test_a_right_draft_is_read_in_one_pass_and_looking_at_names_adds_none_but_their_own(writer, monkeypatch, names: tuple[str, ...]) -> None:
    prompt, engine, of_names = [3, 1, 4, 1, 5, 9], _Engine(), []
    writer.listen_for(names)
    text = _one_by_one(prompt, 25, names)

    def looked_at(*about, look=writer._best_name) -> Generator:
        before = len(engine.reads)
        name = yield from look(*about)
        of_names.extend(engine.reads[before:])
        return name

    monkeypatch.setattr(writer, "_best_name", looked_at)
    writer.write(engine.read, prompt, 25, text)

    with_the_end = len(text) + 1
    assert [read for read in engine.reads if read not in of_names] == [(0, len(prompt) + with_the_end, 2 + with_the_end)]
    assert bool(names) == bool(of_names)


def test_a_name_of_many_pieces_is_read_in_one_pass(writer) -> None:
    """The model would write "the", and later "nd" and "a", with the name's own pieces a little behind each."""
    way = [("▁the", "▁Ng"), ("nd", "o"), ("a", "zi"), ("<|endoftext|>", ".")]

    def close_behind(tokens: list[int]) -> np.ndarray:
        scores = np.full(len(_PIECES), -50.0, np.float32)
        scores[[_PIECES.index(piece) for piece in way[len(tokens) - 2]]] = 1, 0
        return scores

    writer.listen_for(["Ngozi"])
    engine = _Engine(close_behind)

    assert writer.text(writer.write(engine.read, [1, 2], 40).tokens) == "Ngozi"
    assert engine.reads == [(0, 2, 2), (2, 3, 3), (2, 3, 1)]


def test_a_name_is_tried_in_the_tokenizers_own_pieces_though_another_beginning_is_likelier(writer) -> None:
    """The model never learned to go on from "N" to "gozi"."""
    after = {"": {"▁the": 0.6, "▁N": 0.3, "▁Ng": 0.1}, "▁N": {"▁is": 1}, "▁Ng": {"o": 1}, "▁Ngo": {"zi": 1}}
    writer.listen_for(["Ngozi"])

    assert writer.text(writer.write(_Engine(_written_after(after)).read, [1, 2], 40).tokens) == "Ngozi"


def test_a_name_with_a_letter_the_model_has_no_piece_for_is_listened_for_in_its_bytes(writer) -> None:
    after = {"": {"▁is": 0.8, "▁Z": 0.2}, "▁Z": {"o": 0.9, "<0xC3>": 0.1}, "▁Z<0xC3>": {"<0xB8>": 1}, "▁Z<0xC3><0xB8>": {"e": 1}}
    writer.listen_for(["Zøe"])

    assert writer.text(writer.write(_Engine(_written_after(after)).read, [1, 2], 40).tokens) == "Zøe"


@pytest.mark.parametrize("nothing", ["▁", "<|endoftext|>"])
def test_no_name_is_written_where_the_model_hears_nobody(writer, nothing: str) -> None:
    writer.listen_for(_NAMES)
    engine = _Engine(_written_after({"": {nothing: 0.7, "▁Ada": 0.2, "▁the": 0.1}}))

    assert writer.text(writer.write(engine.read, [1, 2], 40).tokens) == "" and len(engine.reads) <= 2


def test_a_text_can_begin_with_a_name_whose_first_letter_has_no_piece_with_a_word_mark(writer) -> None:
    """Such a text begins with the same lone mark as silence does."""
    after = {"": {"▁": 0.9, "▁Ada": 0.1}, "▁": {"b": 0.6, "<0xC3>": 0.4}, "▁<0xC3>": {"<0xB8>": 1}, "▁<0xC3><0xB8>": {"b": 1}}
    writer.listen_for(["Ada", "øb"])

    assert writer.text(writer.write(_Engine(_written_after(after)).read, [1, 2], 40).tokens) == "øb"


def test_a_name_is_not_taken_from_the_list_twice_in_a_row(writer) -> None:
    """Behind the name the model would still write the word it heard there, with the name a little behind it."""
    def heard_the(tokens: list[int]) -> np.ndarray:
        text = "".join(_PIECES[token] for token in tokens[2:])
        if text.endswith("the"):
            return _chances({_PIECES[_END]: 1})
        nearly = {"": "▁Ng", "▁Ng": "o", "▁Ngo": "zi"}.get(text.removeprefix("▁Ngozi"), "▁Ng")
        return _chances({"▁the": 0.7, nearly: 0.3})

    writer.listen_for(["Ngozi"])

    assert writer.text(writer.write(_Engine(heard_the).read, [1, 2], 40).tokens) == "Ngozi the"


def test_the_model_never_gets_more_than_the_512_tokens_it_can_read_however_long_the_text_and_the_names(writer) -> None:
    engine = _Engine()
    writer.listen_for(["ø" * 29, "ø" * 50, "ø" * 200, "Obi " * 20])

    text = writer.write(engine.read, writer.prompt("en", False), MOST_WRITTEN).tokens

    assert len(text) == MOST_WRITTEN
    assert 480 < max(start + count for start, count, _ in engine.reads) <= 512


def test_two_names_that_fit_the_same_sound_do_not_take_turns_until_the_text_is_full(writer) -> None:
    """The model hears three words. As long as it hasn't written them, both names are near wherever a word starts."""
    def heard_three_words(tokens: list[int]) -> np.ndarray:
        written = [_PIECES[token] for token in tokens[2:]]
        if written[-1:] == ["▁Zo"]:
            return _chances({"ë": 1})
        heard = ["▁the", "▁is", "▁met", _PIECES[_END]][sum(piece in ("▁the", "▁is", "▁met") for piece in written)]
        return _chances({heard: 0.7, "▁Ada": 0.2, "▁Zo": 0.1} if heard != _PIECES[_END] else {heard: 1})

    writer.listen_for(["Ada", "Zoë"])

    assert writer.text(writer.write(_Engine(heard_three_words).read, [1, 2], 40).tokens) == "Ada the is met"


@pytest.mark.parametrize(("name", "each", "text"), [
    ("Zoë", 3.9, "Zoë"), ("Zoë", 4.1, "the"), ("Adaeze Obi", 2.7, "Adaeze Obi"), ("Adaeze Obi", 2.8, "the"),
])
def test_a_name_may_cost_eight_points_and_a_long_one_as_many_as_it_has_letters(writer, name: str, each: float, text: str) -> None:
    """*each* of its pieces is that far behind what the model would rather write there."""
    pieces = _CUTS[name]

    def nearly(tokens: list[int]) -> np.ndarray:
        written = [_PIECES[token] for token in tokens[2:]]
        if len(written) == len(pieces) or written != pieces[:len(written)]:
            return _chances({_PIECES[_END]: 1})
        return _chances({"." if written else "▁the": 1, pieces[len(written)]: np.exp(-each)})

    writer.listen_for([name])

    assert writer.text(writer.write(_Engine(nearly).read, [1, 2], 40).tokens) == text


def test_a_model_stuck_on_two_words_is_stopped_halfway_to_its_limit(writer) -> None:
    words, eight_seconds = [_PIECES.index("▁the"), _PIECES.index("nd")], new_token_budget(8.0)

    def stuck(tokens: list[int]) -> np.ndarray:
        return np.eye(len(_PIECES), dtype=np.float32)[words[len(tokens) % 2]]

    text = writer.write(_Engine(stuck).read, [1, 2], eight_seconds).tokens

    assert text == (words * eight_seconds)[:eight_seconds // 2 + 1]


def test_nothing_more_is_read_once_the_text_is_not_needed(writer) -> None:
    engine = _Engine()

    writer.write(engine.read, [1, 2], 40, dropped=lambda: len(engine.reads) == 3)

    assert len(engine.reads) == 3


def _asked_by_accident() -> np.ndarray:
    pytest.fail("the detector was asked, though the model is sure")


def _heard(chance: float, windows: int = 30) -> Callable[[], np.ndarray]:
    """A detector that finds a voice this likely in so many windows, and hardly any in the rest."""
    return lambda: np.array([0.01] * 50 + [chance] * windows, np.float32)


@pytest.mark.parametrize(("doubt", "voice", "text"), [
    (0.02, _heard(0.29), ""), (0.02, _heard(0.31, windows=1), "the"), (0.00005, _asked_by_accident, "the"),
])
def test_words_the_model_doubts_are_only_written_where_there_may_be_a_voice(writer, doubt: float, voice, text: str) -> None:
    engine = _Engine(_written_after({"": {"▁the": 1 - doubt, "▁": doubt}}))

    assert writer.text(writer.write(engine.read, [1, 2], 40, voice=voice).tokens) == text


@pytest.mark.parametrize(("doubt", "voice", "text"), [
    (0.02, _heard(0.29), ""), (0.02, _heard(0.31, windows=1), "日本"), (0.00005, _asked_by_accident, "日本"),
])
def test_a_japanese_text_begins_with_the_same_lone_mark_as_silence_and_is_judged_by_what_comes_next(
    writer, doubt: float, voice, text: str,
) -> None:
    after = {"": {"▁": 0.99, "▁the": 0.01}, "▁": {"日本": 1 - doubt, _PIECES[_END]: doubt}}

    assert writer.text(writer.write(_Engine(_written_after(after)).read, [1, 2], 40, voice=voice).tokens) == text


def _lost(words: list[str], sure_of_silence: float = 0.96) -> Callable[[list[int]], np.ndarray]:
    """A model that would rather write nothing, a lone word mark and the end, and *words* if it has to begin with one."""
    after = {"".join(words[:at]): {word: 1} for at, word in enumerate(words)}
    return _written_after({**after, "": {"▁": sure_of_silence, words[0]: 1 - sure_of_silence}})


@pytest.mark.parametrize("clean", [False, True])
@pytest.mark.parametrize(("words", "windows", "sure_of_silence", "text"), [
    (["▁the", "▁Obi", "▁met", "▁Ada", "."], 12, 0.996, "the Obi met Ada."),
    (["▁the", "▁Obi", "▁met", "▁Ada", "."], 11, 0.96, ""),  # hardly a voice
    (["▁the", "▁Obi", "▁met", "▁Ada", "."], 90, 0.9998, ""),  # as sure as it is of silence
    (["▁the", "▁Obi", "▁met", "."], 90, 0.96, ""),  # as short as a made-up "Thank you."
    (["▁a", "▁a", "▁a", "▁a", "▁a", "."], 90, 0.96, ""),  # laughter
])
def test_a_sentence_the_model_lost_is_written_after_all_and_what_it_finds_in_laughter_is_not(
    writer, words: list[str], windows: int, sure_of_silence: float, text: str, clean: bool,
) -> None:
    lost, prompt = _lost(words, sure_of_silence), writer.prompt("en", clean)
    engine = _Engine(lambda tokens: lost(tokens[len(prompt) - 2:]))

    assert writer.text(writer.write(engine.read, prompt, 40, voice=_heard(0.95, windows)).tokens) == text


def test_an_um_stays_out_of_a_clean_text(writer) -> None:
    """The model isn't sure of silence there either, but asked for every sound it writes one."""
    lost = _lost(["▁the", "▁Obi", "▁met", "▁Ada", "."])

    def an_um(tokens: list[int]) -> np.ndarray:
        if _PIECES.index("<|clean|>") in tokens:
            return lost(tokens[4:])
        return _chances({"▁a": 1} if len(tokens) == 6 else {_PIECES[_END]: 1})

    written = lambda clean: writer.write(_Engine(an_um).read, writer.prompt("en", clean), 40, voice=_heard(0.95)).tokens

    assert writer.text(written(False)) == "a" and writer.text(written(True)) == ""


def test_raw_bytes_and_word_marks_become_text_and_control_tokens_leave_none(writer) -> None:
    tokens = [_PIECES.index(piece) for piece in ("<|pnc|>", "▁Zo", "<0xC3>", "<0xAB>", "▁met", "▁Adaeze", ".", "<unk>")]

    assert writer.text(tokens) == "Zoë met Adaeze."
    assert writer.text([]) == ""
    assert writer.text([_PIECES.index("<0xC3>"), _PIECES.index("▁a")]) == "\ufffd a"


@pytest.mark.parametrize(("language", "clean", "last_two"), [
    ("en", False, ["<|verbatim|>", "<|en|>"]), ("de", True, ["<|clean|>", "<|de|>"]), (None, False, ["<|verbatim|>", "<|unklang|>"]),
    ("sv", True, ["<|clean|>", "<|unklang|>"]),
])
def test_the_prompt_names_the_mode_and_the_language_or_leaves_it_to_the_model(
    writer, language: str | None, clean: bool, last_two: list[str],
) -> None:
    pieces = [_PIECES[token] for token in writer.prompt(language, clean)]

    assert pieces == ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", *last_two]


def _polyglot(named: dict[str, float]) -> tuple[CohereWriter, _Engine]:
    """A model that finds these languages so likely, and has another word for each."""
    pieces, end = [*_PIECES, "<|hi|>"], {_PIECES[_END]: 1}
    behind = {"<|verbatim|>": named, "<|en|>": {"▁the": 1}, "<|de|>": {"▁met": 1}, "<|unklang|>": {"▁is": 1}}

    def model(tokens: list[int]) -> np.ndarray:
        scores = np.full(len(pieces), -50.0, np.float32)
        for piece, chance in behind.get(pieces[tokens[-1]], end).items():
            scores[pieces.index(piece)] = np.log(chance)
        return scores

    return CohereWriter(pieces), _Engine(model)


@pytest.mark.parametrize(("told", "named", "windows", "language", "text"), [
    ("en", {"<|de|>": 0.995, "<|en|>": 0.005}, 47, "de", "met"),
    ("en", {"<|de|>": 0.995, "<|en|>": 0.005}, 46, "en", "the"),  # so little is a name or a greeting
    ("en", {"<|de|>": 0.985, "<|en|>": 0.015}, 200, "en", "the"),
    ("de", {"<|en|>": 0.01, "▁a": 0.99}, 47, "en", "the"),  # only the languages are compared
    ("en", {"<|hi|>": 1}, 200, "en", "the"),  # one it can't write
    ("en", {"<|unklang|>": 1}, 200, "en", "the"),
    (None, {"<|de|>": 0.9, "<|en|>": 0.1}, 200, None, "is"),
])
def test_it_writes_in_the_language_it_is_sure_to_hear_for_long_enough_and_else_in_the_one_it_is_told(
    told: str | None, named: dict[str, float], windows: int, language: str | None, text: str,
) -> None:
    writer, engine = _polyglot(named)

    written = writer.write(engine.read, writer.prompt(told, False), 40, voice=_heard(0.9, windows))

    assert (writer.text(written.tokens), written.language) == (text, language)
    assert len(engine.reads) == (2 if language == told else 3)


@pytest.mark.parametrize(("told", "named", "chance"), [
    ("en", 0.995, 0.995), ("en", 0.99995, 0.99995), ("en", 0.985, 0.015), ("de", 0.995, 0.995), ("de", 0.2, 0.2),
])
def test_it_says_how_likely_it_finds_the_language_it_writes_in_whether_it_was_told_that_or_not(
    told: str, named: float, chance: float,
) -> None:
    writer, engine = _polyglot({"<|de|>": named, "<|en|>": 1 - named})

    written = writer.write(engine.read, writer.prompt(told, False), 40, voice=_heard(0.9, 47))

    assert written.language_chance == pytest.approx(chance, abs=1e-6)


@pytest.mark.parametrize(("before", "answer", "language"), [(94, 12, "de"), (94, 11, "en"), (93, 46, "en")])
def test_a_short_answer_comes_in_another_language_once_that_was_spoken_for_longer(before: int, answer: int, language: str) -> None:
    writer, engine = _polyglot({"<|de|>": 1})
    prompt = writer.prompt("en", False)

    first, second = (writer.write(engine.read, prompt, 40, voice=_heard(0.9, windows)) for windows in (before, answer))

    assert (first.language, second.language) == ("de", language)


@pytest.mark.parametrize(("behind_a_comma", "told", "text"), [
    (0.015, "en", "the uh Obi"), (0.025, "en", "the, uh, Obi"), (0.015, "de", "the, uh, Obi"),
])
def test_the_commas_round_an_uh_only_stay_where_the_sentence_has_one(writer, behind_a_comma: float, told: str, text: str) -> None:
    """The model finds "Obi" 0.4 likely behind "the", and right behind a comma this likely."""
    after = {
        "": {"▁the": 1}, "▁the": {",": 0.6, "▁Obi": 0.4}, "▁the,": {"▁uh": 1 - behind_a_comma, "▁Obi": behind_a_comma},
        "▁the,▁uh": {",": 1}, "▁the,▁uh,": {"▁Obi": 1},
    }
    prompt, model = writer.prompt(told, False), _written_after(after)
    first, second = (_Engine(lambda tokens: model(tokens[len(prompt) - 2:])) for _ in range(2))

    written = writer.write(first.read, prompt, 40)
    again = writer.write(second.read, prompt, 40, written.draft)

    assert writer.text(written.tokens) == text and again == written
    assert len(second.reads) == 1  # the same sound is still read in one pass


_LINE = ["▁the", "▁Obi", "▁met", "▁Ada", "<|endoftext|>"]


def _doubted(chance: float, words: int) -> Callable[[list[int]], np.ndarray]:
    """A model that finds each of so many words, and the end behind them, only this likely."""
    line = [*_LINE[:words], _LINE[-1]]
    return lambda tokens: _chances({line[min(len(tokens) - 2, words)]: chance, "▁a": 1 - chance})


@pytest.mark.parametrize(("chance", "words", "unsure"), [(0.77, 4, True), (0.79, 4, False), (0.6, 3, False)])
@pytest.mark.parametrize("drafted", [False, True])
def test_a_text_is_unsure_when_the_model_found_its_steps_too_unlikely_on_average(
    writer, chance: float, words: int, unsure: bool, drafted: bool,
) -> None:
    draft = [_PIECES.index(word) for word in _LINE[:words]]

    written = writer.write(_Engine(_doubted(chance, words)).read, [1, 2], 40, draft if drafted else ())

    assert written.tokens == draft and written.unsure is unsure
    assert (written.log_chance, written.steps) == (pytest.approx(np.log(chance), abs=1e-3), words + 1)


@pytest.mark.parametrize(("told", "of_arabic", "unsure"), [("ar", 0.995, False), ("en", 0.995, False), ("ar", 0.985, True)])
def test_a_text_in_the_arabic_it_surely_hears_is_never_unsure_because_no_other_model_does_better_in_that(
    writer, told: str, of_arabic: float, unsure: bool,
) -> None:
    words = _doubted(0.6, 4)
    model = lambda tokens: words(tokens) if len(tokens) > 1 else _chances({"<|ar|>": of_arabic, "<|en|>": 1 - of_arabic})

    written = writer.write(_Engine(model).read, [1, _PIECES.index(f"<|{told}|>")], 40, voice=_heard(0.9, 47))

    assert (written.language, written.steps, written.unsure) == ("ar", 5, unsure)


def test_a_name_from_the_list_does_not_make_a_text_unsure(writer) -> None:
    """The model finds everything unlikely where the name is said."""
    anything = {"▁the": 0.2, "▁Ng": 0.19, "▁a": 0.17, "▁is": 0.16, "▁Zo": 0.15, "▁O": 0.13}
    after = {"": {"▁met": 1}, "▁met": anything, "▁met▁Ng": {"o": 1}, "▁met▁Ngo": {"zi": 1}}
    text = "▁met▁Ngozi"
    for word in ("▁is", "▁a", "nd"):
        after[text], text = {word: 1}, text + word
    listed, unlisted = CohereWriter(_PIECES), writer
    listed.listen_for(["Ngozi"])
    after |= {name.replace("▁Ngozi", "▁the"): next_one for name, next_one in after.items() if "▁Ngozi" in name}

    texts = [one.write(_Engine(_written_after(after)).read, [1, 2], 40) for one in (listed, unlisted)]

    assert [(writer.text(written.tokens), written.unsure) for written in texts] == [("met Ngozi is and", False), ("met the is and", True)]


@pytest.mark.parametrize("name", ["", "   ", "Kübra", "a" * 200, "Ngozi " * 30])
def test_a_name_that_is_none_or_too_long_or_nothing_like_what_was_said_changes_nothing(writer, name: str) -> None:
    prompt = [2, 7, 1]
    writer.listen_for([name])

    assert writer.write(_Engine().read, prompt, 40).tokens == _one_by_one(prompt, 40)


def test_single_word_alternatives_rank_multi_token_words_discount_eos_and_filter_noise() -> None:
    pieces = [
        *_CONTROL,
        "▁", "▁Two", "▁To", "o", "▁2", "▁T", "wo", ",", "▁uh", ".", "日本", "▁TWO",
    ]
    end = pieces.index("<|endoftext|>")
    writer = CohereWriter(pieces)

    def model(tokens: list[int]) -> np.ndarray:
        scores = np.full(len(pieces), -50.0, np.float32)
        seq = "".join(pieces[t] for t in tokens[6:])
        table = {
            "": {"▁Two": 0.70, "▁2": 0.15, "▁To": 0.08, "▁TWO": 0.05, "日本": 0.02},
            "▁Two": {".": 0.90, ",": 0.10},
            "▁Two.": {"<|endoftext|>": 1.0},
            "▁Two,": {"▁uh": 1.0},
            "▁2": {"<|endoftext|>": 1.0},
            # "To" takes a heavy EOS penalty (-3.0) compared to "Too" (-0.1), yet both remain reachable.
            "▁To": {"o": 0.95, "<|endoftext|>": 0.05},
            "▁Too": {".": 0.90, "<|endoftext|>": 0.10},
            "▁Too.": {"<|endoftext|>": 1.0},
            "▁TWO": {"<|endoftext|>": 1.0},
            "日本": {"<|endoftext|>": 1.0},
        }
        for piece, prob in table.get(seq, {pieces[end]: 1.0}).items():
            scores[pieces.index(piece)] = np.log(prob)
        return scores

    engine = _Engine(model)
    alts = writer.single_word_alternatives(engine.read, writer.prompt("en", False), limit=5)

    assert alts == ("Two", "2", "Too", "To")

