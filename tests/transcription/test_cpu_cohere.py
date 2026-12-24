"""Cohere Transcribe 2.0 on the processor.

The engine, where native/cpu is built, over tiny random models of the two shapes there are, which transformers runs too.
"""

import ctypes
import json
from functools import partial
from itertools import accumulate
from pathlib import Path

import numpy as np
import pytest

from skryb.recording.audio_segment import AudioSegment
from skryb.transcription import cohere_adapter, cpu_cohere_adapter, native_engine_dll
from skryb.transcription.cohere_adapter import CohereEngine
from skryb.transcription.cohere_pack import pack
from skryb.transcription.cpu_cohere_adapter import CpuCohereAdapter, open_engine
from skryb.transcription.cpu_pack_file import packed_once
from skryb.transcription.work_ahead import TextSoFar

_RATE = 16_000
_CONTROL = ["<unk>", "<|nospeech|>", "<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>", "<|startofcontext|>", "<|unklang|>",
            "<|en|>", "<|verbatim|>", "<|clean|>", "▁"]
_TOKENS = 576
_ROPE = {"rope_type": "default", "rope_theta": 10_000.0}


def _sound(samples: int) -> np.ndarray:
    """Noise that swells, with a hum in it and a silent stretch."""
    random = np.random.default_rng(samples)
    at = np.arange(samples) / _RATE
    sound = random.normal(0, 0.05, samples) * (1 + np.sin(5 * at)) + 0.1 * np.sin(2 * np.pi * 220 * at)
    sound[samples // 3:samples // 3 + samples // 10] = 0
    return sound.astype(np.float32)


@pytest.fixture(scope="module", params=[192, 320], ids=["heads of 96", "heads of 160"])
def tiny(request, tmp_path_factory):
    """A download of a small model with random weights, and transformers' own engine for it."""
    torch = pytest.importorskip("torch")
    official = pytest.importorskip("transformers.models.cohere_asr_v2", reason="this transformers doesn't know the model")
    from safetensors.torch import load_file, save_file

    torch.manual_seed(request.param)
    config = official.CohereAsrV2Config(
        encoder_config={"hidden_size": request.param, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 384,
                        "rope_parameters": _ROPE},
        decoder_config={"vocab_size": _TOKENS, "hidden_size": 256, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
                        "head_dim": 128, "intermediate_size": 512, "rope_parameters": _ROPE},
        alignment_head_config={"word_timestamp_layer": 0, "word_boundary_layer": 1, "vocab_size": 8, "hidden_size": 16},
        vocab_size=_TOKENS,
    )
    model = official.CohereAsrV2ForConditionalGeneration(config).eval()
    with torch.no_grad():  # new norms do nothing and new biases are zero, which would hide a mistake in either
        for name, weight in model.named_parameters():
            if weight.dim() == 1:
                weight.uniform_(0.5, 1.5) if name.endswith("weight") else weight.normal_(0, 0.05)
        for name, buffer in model.named_buffers():
            if name.endswith("running_mean"):
                buffer.normal_(0, 0.1)
            elif name.endswith("running_var"):
                buffer.uniform_(0.5, 2)
    snapshot = tmp_path_factory.mktemp("tiny")
    model.to(torch.bfloat16).save_pretrained(snapshot)
    config.to_json_file(snapshot / "config.json", use_diff=False)
    file = snapshot / "model.safetensors"  # a new model's weights are saved under "model.", which no download has
    save_file({name.removeprefix("model."): weight for name, weight in load_file(file).items()}, file, metadata={"format": "pt"})
    pieces = [*_CONTROL, *(f"<0x{byte:02X}>" for byte in range(256)), *(f"▁w{i}" for i in range(_TOKENS - 256 - len(_CONTROL)))]
    (snapshot / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {piece: i for i, piece in enumerate(pieces)}}}), encoding="utf-8")
    reference = official.CohereAsrV2ForConditionalGeneration.from_pretrained(snapshot, dtype=torch.float32).eval()
    return snapshot, reference


@pytest.fixture(params=["sse41", "avx2", "avxvnni", "avx512"])
def engine(request, tiny, monkeypatch):
    """The tiny model on one of the builds this processor runs; the best one runs every lesser one but AVX-VNNI's."""
    monkeypatch.delenv("TDT_CPU_DLL", raising=False)
    level = native_engine_dll._ask_cpu_level(dll) if (dll := native_engine_dll.native_tdt_dll()) else 0
    build = native_engine_dll._CPU_BUILD_FOLDER / f"ct_cpu_{request.param}.dll"
    if not build.is_file() or request.param not in ("sse41", *native_engine_dll._CPU_BUILDS[level]):
        pytest.skip(f"native/cpu isn't built, or this processor doesn't run {request.param}")
    snapshot, _ = tiny
    running = open_engine(build, packed_once(snapshot / "pack.bin", lambda out: pack(snapshot, out)))
    yield running
    running.close()


def test_every_build_gets_its_sums_right_when_skryb_asks(engine) -> None:
    assert engine._lib.works_here()


def _features(engine: CohereEngine, sound: np.ndarray) -> np.ndarray:
    engine.listen(sound)
    engine._lib.ct_features.restype = ctypes.POINTER(ctypes.c_float)
    engine._lib.ct_features.argtypes = [ctypes.c_void_p]
    return np.ctypeslib.as_array(engine._lib.ct_features(engine.handle), (sound.size // 160, 128))


def _hiss(samples: int) -> np.ndarray:
    """The noise the engine adds. The maker's code adds as much, but another one for every length."""
    random = accumulate(range(samples), lambda number, _: (number * 1664525 + 1013904223) % 2**32, initial=1)
    return (np.fromiter(random, np.uint32, samples + 1)[1:].astype(np.int32) * (3**0.5 * 1e-5 / 2**31)).astype(np.float32)


def _official_features(sound: np.ndarray):
    from transformers.models.cohere_asr.feature_extraction_cohere_asr import CohereAsrFeatureExtractor

    return CohereAsrFeatureExtractor(dither=0.0)(sound, sampling_rate=_RATE, return_tensors="pt")


def _official_rows(model, sound: np.ndarray):
    torch = pytest.importorskip("torch")
    features = _official_features(sound)
    with torch.no_grad():
        heard = model.model.encoder(features["input_features"], attention_mask=features["attention_mask"])
        rows = model.model.multi_modal_projector(heard.last_hidden_state)
    return rows[:, :int(heard.attention_mask.sum())]


_LENGTHS = [320, 5_000, 16_000 * 3 + 77, 16_000 * 35]


@pytest.mark.parametrize("samples", _LENGTHS)
def test_the_sound_features_are_transformers_own(engine, samples: int) -> None:
    sound = _sound(samples)
    official = _official_features(sound + _hiss(samples))

    ours = _features(engine, sound)

    assert int(official["attention_mask"].sum()) == len(ours)
    np.testing.assert_allclose(ours, official["input_features"][0, :len(ours)].numpy(), atol=2e-3)


@pytest.mark.parametrize("seconds", [1, 26, 35])
def test_digital_silence_sounds_like_faint_noise_however_long_it_is(engine, seconds: int) -> None:
    """As in the maker's code. The model never saw features without any noise, and invents a sentence for them."""
    upper_bands = _features(engine, np.zeros(seconds * _RATE, np.float32))[:, 64:]

    assert np.abs(upper_bands.mean(axis=0)).max() < 0.02
    assert np.abs(upper_bands.std(axis=0) - 1).max() < 0.02


@pytest.mark.parametrize("samples", _LENGTHS)
def test_the_engine_hears_what_transformers_hears(engine, tiny, samples: int) -> None:
    sound = _sound(samples)
    expected = _official_rows(tiny[1], sound)[0].numpy()
    heard = np.empty_like(expected)

    assert engine.listen(sound, out=heard) == len(expected)

    assert np.linalg.norm(heard - expected) < 0.05 * np.linalg.norm(expected)


def test_the_engine_scores_tokens_as_transformers_does_whole_or_one_by_one_or_over_older_ones(engine, tiny) -> None:
    torch = pytest.importorskip("torch")
    sound = _sound(16_000 * 7)
    tokens = np.random.default_rng(1).integers(0, _TOKENS, 200).tolist()
    with torch.no_grad():
        heard = _official_rows(tiny[1], sound)
        hidden = tiny[1].model.decoder(input_ids=torch.tensor([tokens]), encoder_hidden_states=heard).last_hidden_state
        expected = tiny[1].proj_out(hidden)[0].numpy()
    engine.listen(sound)

    whole = engine.read(tokens, 0, 200)
    engine.read([5] * 60, 150, 1)
    steps = [(0, 140, 40), (140, 150, 10), *((at, at + 1, 1) for at in range(150, 200))]
    in_steps = np.concatenate([engine.read(tokens[start:end], start, wanted) for start, end, wanted in steps])

    assert np.linalg.norm(whole - expected) < 0.05 * np.linalg.norm(expected)
    np.testing.assert_array_equal(in_steps, whole[100:])  # so a draft can never change a word


def test_the_last_sound_leaves_no_trace_in_the_next(engine) -> None:
    prompt, short, long = [11, 6, 4, 5, 9, 8], _sound(20_000), _sound(300_000)
    engine.listen(short)
    first = engine.read(prompt, 0, 1)
    engine.listen(long)
    engine.read(prompt, 0, 1)

    engine.listen(short)

    np.testing.assert_array_equal(engine.read(prompt, 0, 1), first)


@pytest.mark.parametrize("samples", [0, 1, 319, 35 * _RATE + 1])
def test_sound_too_short_or_too_long_for_one_go_is_refused_and_nothing_is_read_for_it(engine, samples: int) -> None:
    assert engine.listen(np.zeros(samples, np.float32)) == 0
    with pytest.raises(RuntimeError):
        engine.read([1], 0, 1)


def test_more_tokens_than_there_is_room_for_are_refused(engine) -> None:
    engine.listen(_sound(16_000))

    engine.read([1] * 512, 0, 1)
    with pytest.raises(RuntimeError):
        engine.read([1, 2], 511, 1)


def test_the_engine_stops_listening_once_nobody_needs_the_text(engine) -> None:
    assert engine.listen(_sound(16_000), ctypes.c_int(1)) == 0


@pytest.fixture
def cohere(engine, tiny, monkeypatch):
    """The whole of it, over the tiny model."""
    monkeypatch.setattr(cpu_cohere_adapter, "processor_engine", lambda _name: Path(engine._lib._name))
    adapter = CpuCohereAdapter(tiny[0], "en")
    adapter.load_model()
    yield adapter
    adapter.dispose()


def _greedy(model, sound: np.ndarray, prompt: list[int], most: int) -> list[int]:
    torch = pytest.importorskip("torch")
    rows, tokens = _official_rows(model, sound), list(prompt)
    while len(tokens) < len(prompt) + most:
        with torch.no_grad():
            hidden = model.model.decoder(input_ids=torch.tensor([tokens]), encoder_hidden_states=rows).last_hidden_state
        tokens.append(int(model.proj_out(hidden[:, -1])[0].argmax()))
    return tokens[len(prompt):]


def test_a_recording_reads_the_same_again_while_it_is_made_and_afterwards(cohere) -> None:
    sound = _sound(80 * _RATE)
    so_far = TextSoFar()

    texts = [cohere.transcribe(AudioSegment(sound[:seconds * _RATE], _RATE), so_far).text for seconds in (3, 34, 50, 80)]

    assert texts == [cohere.transcribe(AudioSegment(sound[:seconds * _RATE], _RATE)).text for seconds in (3, 34, 50, 80)]
    assert len(so_far.finished) >= 5


def test_its_first_words_are_transformers_own_in_either_mode(cohere, tiny) -> None:
    """The rest may differ: over random weights two tokens are often level, and 8 bits tip the scales."""
    sound = _sound(4 * _RATE)
    for clean, mode in ((False, "<|verbatim|>"), (True, "<|clean|>")):
        prompt = [_CONTROL.index(piece) for piece in ("▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", mode, "<|en|>")]
        official = cohere._writer.text(_greedy(tiny[1], sound, prompt, 3))

        assert cohere.transcribe(AudioSegment(sound, _RATE), clean=clean).text.startswith(official.split(" ")[0])


@pytest.mark.parametrize("loudest", [0.0, 0.0002, 0.02, 1.0])
def test_the_voice_detector_hears_every_recording_equally_loud(monkeypatch, loudest: float) -> None:
    heard = []
    monkeypatch.setattr(cohere_adapter, "Silero", lambda: lambda sound: heard.append(sound) or np.zeros(len(sound) // 512))
    sound = np.sin(np.arange(1700, dtype=np.float32) * np.float32(np.pi / 8))

    assert len(cohere_adapter._chances_of_a_voice(sound * np.float32(loudest))) == 3
    np.testing.assert_allclose(heard[0], sound[:1536] * (0.5 if loudest else 0), atol=1e-4)


def test_damaged_word_pieces_are_noticed_and_the_file_is_let_go_of(cohere, tiny) -> None:
    dll, packed = Path(cohere._engine._lib._name), tiny[0] / "words gone.bin"
    packed_once(packed, lambda out: pack(tiny[0], out))
    at = packed.read_bytes().index(b'["<unk>"')
    with packed.open("r+b") as file:
        file.seek(at)
        file.write(b"\0\0\0")

    with pytest.raises(ValueError):
        CpuCohereAdapter(tiny[0])._with_words(partial(open_engine, dll), packed)

    packed.unlink()  # which Windows refuses for a file something still has open
