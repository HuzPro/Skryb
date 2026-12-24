"""The small reader of Qwen3-ASR's and Jais-ASR's vocabulary against the tokenizers library, on vocabularies made here."""

import random
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import pytest
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from skryb.core.exceptions import TranscriptionError
from skryb.downloads.failure import in_words
from skryb.transcription import jais_asr_pack, qwen3_asr_pack, qwen3_asr_vocabulary
from skryb.transcription.qwen3_asr_vocabulary import Vocabulary, in_bytes

QWEN, JAIS = qwen3_asr_vocabulary._WORDS
_MARKS = ("<|im_start|>", "<|im_end|>", "<asr_text>", "<|", "<think>")
# Pieces that are called like parts of the file, too.
_WRITINGS = """merges merges vocab vocab normalizer normalizer
Marta Szymańska's friends don't know Łukasz, they've met Björk in Reykjavík at 10:45 or 22:15.
اللغة العربية جميلة، والقهوة مُرَّة. ‏سَلَام
नमस्ते, आप कैसे हैं? क्‍या हाल है
今天天气很好，我们去公园。 こんにちは、元気ですか。 안녕하세요 여러분
language English language Arabic language None \U0001f600\U0001f600 1234567890 … “quoted” — dashes
"""


def write_vocabulary(
    snapshot: Path, size: int, marks: Sequence[str], writings: str, pattern: str = QWEN, marks_first: bool = True,
) -> Tokenizer:
    """A ``tokenizer.json`` like the one in a download, of at most *size* pieces. Jais-ASR's has its marks first, Qwen3-ASR's last."""
    added = [AddedToken(mark, special=True, normalized=False) for mark in marks]
    trainer = trainers.BpeTrainer(
        vocab_size=size, special_tokens=added if marks_first else [], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pattern), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator([writings], trainer)
    tokenizer.add_special_tokens(added)
    tokenizer.save(str(snapshot / "tokenizer.json"))
    return tokenizer


@pytest.fixture(params=[QWEN, JAIS], ids=["qwen", "jais"])
def both(request, tmp_path, monkeypatch) -> tuple[Vocabulary, Tokenizer]:
    """The reader, which takes many turns here, and the library."""
    library = write_vocabulary(tmp_path, 700, _MARKS, _WRITINGS, request.param, marks_first=request.param == JAIS)
    monkeypatch.setattr(qwen3_asr_vocabulary, "_BYTES_AT_ONCE", 300)
    return Vocabulary(tmp_path), library


@pytest.mark.parametrize("text", [
    "",
    " ",
    "\n\n",
    "a \t b\r\n\r\n  c   ",
    "Names and terms that may come up: Marta Szymańska (my sister), Björk, O'Brien, D'Souza, 3M, 1234567.",
    "<|im_start|>system\nMarta<|im_end|>\n<|im_start|>user\n",
    "language English<asr_text>",
    "they'Ve 'S 'll'LL don't",
    "Cafe\u0301 e\u0301\u0327",
    "سَلَام  مُرَّة",
    "क्‍या",
    "今天天气很好",
    "\U0001f468\u200d\U0001f469\u200d\U0001f467 \U0001f600!",
    "merges vocab",
])
def test_a_text_becomes_the_numbers_the_library_gives_it_and_comes_back(both, text) -> None:
    own, library = both

    numbers = own.encode(text)

    assert numbers == library.encode(text, add_special_tokens=False).ids
    assert own.decode(numbers) == unicodedata.normalize("NFC", text)


def test_any_mix_of_characters_becomes_the_numbers_the_library_gives_it(both) -> None:
    own, library = both
    rng = random.Random(7)
    white, marks_on_letters = " \n\r\t\u00a0\u2003\u3000\u200c\u200d", "\u0301\u0327\u0651\u093f"
    characters = [*white * 2, *marks_on_letters, *"'.,!?-_<|>0123456789sStTrReEvVmMlLdD", *_MARKS, *_WRITINGS]
    texts = ["".join(rng.choices(characters, k=rng.randint(0, 40))) for _ in range(3000)]

    assert [text for text in texts if own.encode(text) != library.encode(text, add_special_tokens=False).ids] == []


def test_pieces_that_stop_in_the_middle_of_a_character_read_as_the_library_reads_them(both) -> None:
    own, library = both
    rng, numbers = random.Random(3), range(library.get_vocab_size())
    written = [rng.choices(numbers, k=rng.randint(1, 9)) for _ in range(3000)]

    assert [own.decode(pieces) for pieces in written] == [library.decode(pieces, skip_special_tokens=False) for pieces in written]


def test_an_endless_word_in_the_names_list_becomes_the_same_numbers_too(both) -> None:
    own, library = both
    endless = "Szymańska" * 1000

    assert own.encode(endless) == library.encode(endless, add_special_tokens=False).ids


def test_each_of_the_256_bytes_has_a_letter_of_its_own() -> None:
    letters = "".join(qwen3_asr_vocabulary._LETTERS[byte] for byte in range(256))

    assert len(set(letters)) == 256 and in_bytes(letters) == bytes(range(256))
    assert in_bytes("Ġworld") == b" world" and in_bytes("Ċ") == b"\n"


def test_a_file_that_lost_its_end_or_has_a_hole_is_a_damaged_model_and_never_one_with_fewer_words(tmp_path) -> None:
    write_vocabulary(tmp_path, 300, _MARKS, "merges merges", JAIS)
    file = tmp_path / "tokenizer.json"
    whole = file.read_bytes()
    assert re.search(rb'"merges": \d', whole)  # a piece is called that, as in Jais-ASR's

    for damaged in (*(whole[:line.start()] for line in re.finditer(rb"\n", whole)), whole.replace(b'"merges": [', bytes(11))):
        file.write_bytes(damaged)
        with pytest.raises(TranscriptionError) as error:
            Vocabulary(tmp_path)

    assert in_words(error.value) == "The model is damaged. Delete it on the Model page, then download it again or pick another one."


@pytest.mark.parametrize("pack", [qwen3_asr_pack.pack, jais_asr_pack.pack], ids=["qwen", "jais"])
def test_a_card_finds_a_damaged_model_out_before_it_packs_it(pack, tmp_path) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{\n", encoding="utf-8")

    with pytest.raises(TranscriptionError, match="^The model is damaged. "):
        pack(tmp_path, tmp_path / "packed.bin")
