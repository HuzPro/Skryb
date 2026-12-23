"""What Cohere Transcribe 2.0 writes for given scores: drafts, names to listen for, where it stops, and tokens as text.

The model is made up: every token's score depends on all tokens before it, as a real one's does.
"""

import zlib
from collections.abc import Callable

import numpy as np
import pytest

from skryb.transcription.cohere_writer import MOST_WRITTEN, CohereWriter
from skryb.transcription.qwen3_asr_adapter import new_token_budget

_CONTROL = ["<unk>", "<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>", "<|startofcontext|>", "<|unklang|>", "<|en|>", "<|de|>",
            "<|ja|>", "<|verbatim|>", "<|clean|>"]
_RAW = [f"<0x{byte:02X}>" for byte in range(256)]
_WORDS = ["▁", "▁N", "▁Ng", "gozi", "go", "zi", "z", "i", "o", "s", "es", "ed", "g", "▁the", "▁a", "nd", "▁Zo", "ë", "▁Ada", "▁Adaeze",
          "eze", "e", "▁Obi", ",", ".", "▁met", "▁is", "ing", "er", "日本", "▁O", "b", "a", "d", "▁A", "da", "▁Z", "ze",
          "N", "A", "Z", "O"]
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

    assert [writer.write(_Engine().read, prompt, 40, draft) for draft in drafts] == [expected] * len(drafts)


def test_names_the_model_nearly_writes_are_written() -> None:
    """In 25 made-up texts the list decides something in most, or the test above would show little."""
    writer, changed = CohereWriter(_PIECES), 0
    writer.listen_for(_NAMES)
    for seed in range(25):
        prompt = np.random.default_rng(seed).integers(0, _FIRST_WORD, 6).tolist()
        changed += writer.write(_Engine().read, prompt, 40) != _one_by_one(prompt, 40)

    assert changed > 12


@pytest.mark.parametrize("names", [(), _NAMES])
def test_a_right_draft_is_read_in_one_pass_and_looking_at_names_adds_none_but_their_own(writer, monkeypatch, names: tuple[str, ...]) -> None:
    prompt, engine, of_names = [3, 1, 4, 1, 5, 9], _Engine(), []
    writer.listen_for(names)
    text = _one_by_one(prompt, 25, names)

    def looked_at(*about, look=writer._best_name) -> list[int]:
        before = len(engine.reads)
        name = look(*about)
        of_names.extend(engine.reads[before:])
        return name

    monkeypatch.setattr(writer, "_best_name", looked_at)
    writer.write(engine.read, prompt, 25, text)

    with_the_end = len(text) + 1
    assert [read for read in engine.reads if read not in of_names] == [(0, len(prompt) + with_the_end, 1 + with_the_end)]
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

    assert writer.text(writer.write(engine.read, [1, 2], 40)) == "Ngozi"
    assert engine.reads == [(0, 2, 1), (2, 3, 3), (2, 3, 1)]


def test_a_name_is_tried_in_the_tokenizers_own_pieces_though_another_beginning_is_likelier(writer) -> None:
    """The model never learned to go on from "N" to "gozi"."""
    after = {"": {"▁the": 0.6, "▁N": 0.3, "▁Ng": 0.1}, "▁N": {"▁is": 1}, "▁Ng": {"o": 1}, "▁Ngo": {"zi": 1}}
    writer.listen_for(["Ngozi"])

    assert writer.text(writer.write(_Engine(_written_after(after)).read, [1, 2], 40)) == "Ngozi"


def test_a_name_with_a_letter_the_model_has_no_piece_for_is_listened_for_in_its_bytes(writer) -> None:
    after = {"": {"▁is": 0.8, "▁Z": 0.2}, "▁Z": {"o": 0.9, "<0xC3>": 0.1}, "▁Z<0xC3>": {"<0xB8>": 1}, "▁Z<0xC3><0xB8>": {"e": 1}}
    writer.listen_for(["Zøe"])

    assert writer.text(writer.write(_Engine(_written_after(after)).read, [1, 2], 40)) == "Zøe"


@pytest.mark.parametrize("nothing", ["▁", "<|endoftext|>"])
def test_no_name_is_written_where_the_model_hears_nobody(writer, nothing: str) -> None:
    writer.listen_for(_NAMES)
    engine = _Engine(_written_after({"": {nothing: 0.7, "▁Ada": 0.2, "▁the": 0.1}}))

    assert writer.text(writer.write(engine.read, [1, 2], 40)) == "" and len(engine.reads) <= 2


def test_a_text_can_begin_with_a_name_whose_first_letter_has_no_piece_with_a_word_mark(writer) -> None:
    """Such a text begins with the same lone mark as silence does."""
    after = {"": {"▁": 0.9, "▁Ada": 0.1}, "▁": {"b": 0.6, "<0xC3>": 0.4}, "▁<0xC3>": {"<0xB8>": 1}, "▁<0xC3><0xB8>": {"b": 1}}
    writer.listen_for(["Ada", "øb"])

    assert writer.text(writer.write(_Engine(_written_after(after)).read, [1, 2], 40)) == "øb"


def test_a_name_is_not_taken_from_the_list_twice_in_a_row(writer) -> None:
    """Behind the name the model would still write the word it heard there, with the name a little behind it."""
    def heard_the(tokens: list[int]) -> np.ndarray:
        text = "".join(_PIECES[token] for token in tokens[2:])
        if text.endswith("the"):
            return _chances({_PIECES[_END]: 1})
        nearly = {"": "▁Ng", "▁Ng": "o", "▁Ngo": "zi"}.get(text.removeprefix("▁Ngozi"), "▁Ng")
        return _chances({"▁the": 0.7, nearly: 0.3})

    writer.listen_for(["Ngozi"])

    assert writer.text(writer.write(_Engine(heard_the).read, [1, 2], 40)) == "Ngozi the"


def test_the_model_never_gets_more_than_the_512_tokens_it_can_read_however_long_the_text_and_the_names(writer) -> None:
    engine = _Engine()
    writer.listen_for(["ø" * 29, "ø" * 50, "ø" * 200, "Obi " * 20])

    text = writer.write(engine.read, writer.prompt("en", False), MOST_WRITTEN)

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

    assert writer.text(writer.write(_Engine(heard_three_words).read, [1, 2], 40)) == "Ada the is met"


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

    assert writer.text(writer.write(_Engine(nearly).read, [1, 2], 40)) == text


def test_a_model_stuck_on_two_words_is_stopped_halfway_to_its_limit(writer) -> None:
    words, eight_seconds = [_PIECES.index("▁the"), _PIECES.index("nd")], new_token_budget(8.0)

    def stuck(tokens: list[int]) -> np.ndarray:
        return np.eye(len(_PIECES), dtype=np.float32)[words[len(tokens) % 2]]

    text = writer.write(_Engine(stuck).read, [1, 2], eight_seconds)

    assert text == (words * eight_seconds)[:eight_seconds // 2 + 1]


def test_nothing_more_is_read_once_the_text_is_not_needed(writer) -> None:
    engine = _Engine()

    writer.write(engine.read, [1, 2], 40, dropped=lambda: len(engine.reads) == 3, speech=lambda: pytest.fail("asked about speech"))

    assert len(engine.reads) == 3


@pytest.mark.parametrize("clean", [False, True])
@pytest.mark.parametrize(("sure_of_silence", "speech", "text"), [(0.96, True, "the"), (0.96, False, ""), (0.9998, True, "")])
def test_words_the_model_half_heard_are_written_and_silence_stays_empty(
    writer, sure_of_silence: float, speech: bool, text: str, clean: bool,
) -> None:
    """Each time it would rather write a lone word mark and end, which is how the real one says that there is nothing."""
    prompt = writer.prompt("en", clean)
    first = {"▁": sure_of_silence, "▁the": 1 - sure_of_silence}
    engine = _Engine(lambda tokens: _chances(first if len(tokens) == len(prompt) else {_PIECES[_END]: 1}))

    assert writer.text(writer.write(engine.read, prompt, 40, speech=lambda: speech)) == text


def test_an_um_stays_out_of_a_clean_text(writer) -> None:
    """The model isn't sure of silence there either, but asked for every sound it writes one."""
    def an_um(tokens: list[int]) -> np.ndarray:
        if len(tokens) > 6:
            return _chances({_PIECES[_END]: 1})
        return _chances({"▁": 0.7, "▁a": 0.3} if _PIECES.index("<|clean|>") in tokens else {"▁a": 1})

    texts = [writer.text(writer.write(_Engine(an_um).read, writer.prompt("en", clean), 40, speech=lambda: True)) for clean in (False, True)]

    assert texts == ["a", ""]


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


@pytest.mark.parametrize("name", ["", "   ", "Kübra", "a" * 200, "Ngozi " * 30])
def test_a_name_that_is_none_or_too_long_or_nothing_like_what_was_said_changes_nothing(writer, name: str) -> None:
    prompt = [2, 7, 1]
    writer.listen_for([name])

    assert writer.write(_Engine().read, prompt, 40) == _one_by_one(prompt, 40)
