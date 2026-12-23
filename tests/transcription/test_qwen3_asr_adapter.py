import numpy as np
import pytest

from skryb.recording.audio_segment import AudioSegment
from skryb.transcription.cpu_qwen3_asr_adapter import CpuQwen3AsrAdapter
from skryb.transcription.openvino_jais_asr_adapter import OpenVinoJaisAsrAdapter
from skryb.transcription.openvino_qwen3_asr_adapter import OpenVinoQwen3AsrAdapter
from skryb.transcription.qwen3_asr_adapter import fold_loops, new_token_budget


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
