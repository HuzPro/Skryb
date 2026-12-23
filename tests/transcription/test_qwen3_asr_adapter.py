from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from skryb.recording.audio_segment import AudioSegment
from skryb.transcription import qwen3_asr_adapter as adapter_module
from skryb.transcription.cpu_qwen3_asr_adapter import CpuQwen3AsrAdapter
from skryb.transcription.openvino_jais_asr_adapter import OpenVinoJaisAsrAdapter
from skryb.transcription.openvino_qwen3_asr_adapter import OpenVinoQwen3AsrAdapter
from skryb.transcription.qwen3_asr_adapter import Qwen3AsrAdapter, fold_loops, is_looping, new_token_budget


def test_the_token_budget_never_starves_a_short_clip() -> None:
    assert new_token_budget(0.2) >= 64


def test_the_token_budget_grows_with_the_clip_so_a_long_dictation_is_not_cut_short() -> None:
    assert new_token_budget(120) > 5 * 120  # about 3 words, 4 to 5 tokens, a second
    assert new_token_budget(30) < new_token_budget(31)


def test_fast_hindi_has_room_for_its_last_words() -> None:
    assert new_token_budget(45) >= 45 * 17  # Hindi script takes up to 17 tokens a second


@pytest.mark.parametrize(("written", "kept"), [
    ("Oh," + " oh," * 95, "Oh, oh,"),
    ("Tick." + " Tick." * 47 + " Ti", "Tick. Ti"),
    ("We met at nine. " + "ha " * 300 + "and then we left.", "We met at nine. ha and then we left."),
    ("नहीं, " * 120, "नहीं, "),
    ("لا " * 40 + "شكرا", "لا شكرا"),
    ("A" + "a" * 500 + "h!", "Aah!"),
])
def test_a_word_the_model_got_stuck_on_is_written_once_and_the_rest_of_the_text_stays(written: str, kept: str) -> None:
    assert fold_loops(written) == kept


@pytest.mark.parametrize("said", [
    "", " ", "No, no, no, no. I said no.", "one two three four five six seven eight nine ten " * 19,
    "My number is 0000 0000 0000, extension 000.", "ha ha ha ha ha ha ha ha", "नहीं नहीं नहीं, रुको", "Wait... what?!?!?!",
])
def test_words_people_repeat_themselves_are_all_kept(said: str) -> None:
    assert fold_loops(said) == said


def test_loops_are_written_once_exactly_where_transformers_does_it_in_texts_of_thousands_of_words() -> None:
    processing = pytest.importorskip("transformers.models.qwen3_asr.processing_qwen3_asr")
    rng = np.random.default_rng(3)
    words = np.array(["oh,", "tick.", "Zoë", "नहीं", "لا", "the", "42", "well", "I'd", "…"])

    for _ in range(20):
        pieces = [" ".join(rng.choice(words, 60)) if rng.random() < 0.7 else f"{rng.choice(words)} " * int(rng.integers(21, 200))
                  for _ in range(40)]
        text = " ".join(pieces) + " and that was all of it, thank you very much for listening."
        assert fold_loops(text) == processing._detect_and_fix_repetitions(text)


@pytest.mark.parametrize("engine_class", [OpenVinoQwen3AsrAdapter, CpuQwen3AsrAdapter, OpenVinoJaisAsrAdapter])
def test_music_that_gets_the_model_stuck_leaves_a_word_or_two_in_the_text_and_not_a_hundred(engine_class, tmp_path) -> None:
    engine = engine_class(tmp_path, "stuck")
    engine._decoder, engine._transcribe_piece = object(), lambda *_: "Oh," + " oh," * 95

    assert engine.transcribe(AudioSegment(np.zeros(8 * 16_000, np.float32), 16_000)).text == "Oh, oh,"


@pytest.mark.parametrize(("word", "seconds", "copies"), [
    ([11, 12], 8.0, 48), ([11], 8.0, 48), ([11, 12, 13, 14], 1.2, 24), ([11, 12], 18.0, 108), ([11], 44.9, 269), ([11, 12], 0.3, 24),
])
def test_the_text_ends_once_a_word_is_repeated_more_often_than_anyone_could_say_it(word: list[int], seconds: float, copies: int) -> None:
    budget, enough = new_token_budget(seconds), [5, 6, 7] + word * copies + word[:-1]

    assert is_looping(enough, budget)
    assert not is_looping(enough[:-1], budget)
    assert not is_looping([*enough, 9], budget)


@pytest.mark.parametrize("seconds", [1.0, 4.0, 8.0, 18.0, 45.0])
@pytest.mark.parametrize(("word", "a_second"), [([11, 12], 5.0), ([11], 5.0), ([11, 12, 13], 4.7), ([11, 12, 13, 14, 15, 16], 3.0)])
def test_a_whole_recording_of_no_no_no_or_laughter_never_ends_the_text_early(
    word: list[int], a_second: float, seconds: float,
) -> None:
    said = word * int(a_second * seconds)

    assert not any(is_looping(said[:n], new_token_budget(seconds)) for n in range(1, len(said) + 1))


@pytest.mark.parametrize("word", [["Oh", ","], ["Ha"], ["C", "ough", "."], ["St", "op", " it", "!"]])
def test_a_text_that_ends_early_ends_with_a_whole_word_and_its_comma_or_full_stop(word: list[str]) -> None:
    """The first copy has no space before it, so its first token is another one than in the copies that follow."""
    again = [" " + word[0].lower(), *word[1:]]
    pieces, budget = word + again * 200, new_token_budget(8.0)
    tokens = [[*word, *again].index(piece) for piece in pieces]

    ended = next(n for n in range(1, len(tokens) + 1) if is_looping(tokens[:n], budget))

    assert pieces[ended - 1] == word[-1] or len(word) == 1


def test_counting_to_a_hundred_and_thousands_of_ordinary_words_never_end_the_text_early() -> None:
    counted = [token for number in range(100) for token in (1000 + number, 11)]
    ordinary = np.random.default_rng(1).integers(0, 40, 3_000).tolist()

    for tokens in (counted, ordinary):
        assert not any(is_looping(tokens[:n], new_token_budget(4.0)) for n in range(1, len(tokens) + 1))


def test_pytorch_stops_writing_at_the_same_token_when_the_model_is_stuck() -> None:
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, eos_token_id=31, pad_token_id=31,
    ))
    for weights in model.parameters():
        weights.data.zero_()  # every word is as likely as the next, so it writes the first one for ever
    engine = Qwen3AsrAdapter(Path("not read"), "cpu", "en")
    engine._model, engine._dtype = model, torch.float32
    engine._processor = SimpleNamespace(
        apply_transcription_request=lambda **_: transformers.BatchFeature({"input_ids": torch.tensor([[5, 6, 7]])}),
        decode=lambda ids, **_: " ".join(map(str, ids.tolist())),
    )

    assert engine.transcribe(AudioSegment(np.zeros(8 * 16_000, np.float32), 16_000)).text == " ".join(["0"] * 48)


def test_the_graphics_card_engine_has_the_same_numbers_for_a_model_that_is_stuck() -> None:
    engine = (Path(__file__).parents[2] / "native" / "engine" / "engine.hip").read_text(encoding="utf-8")
    fewest, a_second, longest = adapter_module._FEWEST_REPEATS, adapter_module._REPEATS_PER_SECOND, adapter_module._LONGEST_REPEATED
    tokens_a_second, at_least = adapter_module._TOKENS_PER_SECOND, adapter_module._MIN_NEW_TOKENS

    assert f"const int want_new = (int)(n / 16000.0 * {tokens_a_second}) + {at_least};" in engine
    assert f"const int times = std::max({fewest}, (max_new - {at_least}) * {a_second} / {tokens_a_second});" in engine
    assert f"for (int size = 1; size <= {longest}; size++) {{\n        const int length = size * (times + 1) - 1;" in engine
