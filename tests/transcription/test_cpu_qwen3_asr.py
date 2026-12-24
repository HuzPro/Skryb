"""Qwen3-ASR's packed file, decode loop and engine for the processor.

The loop runs over a made-up language model; the engine, where native/cpu is built, over a tiny random Qwen3-ASR that
transformers runs too.
"""

import ctypes
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from skryb.people.hints import transcribe_with_terms
from skryb.people.terms import Term
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription import cpu_qwen3_asr_adapter, native_engine_dll
from skryb.transcription.cpu_pack_file import packed_once, read_pack
from skryb.transcription.cpu_qwen3_asr_adapter import CpuQwen3AsrAdapter, _NativeQwen
from skryb.transcription.cpu_qwen3_asr_pack import linear, pack
from skryb.transcription.openvino_graph import Safetensors, widen_bf16
from skryb.transcription.qwen3_asr_adapter import is_looping, new_token_budget
from skryb.transcription.work_ahead import TextSoFar

_EOS = (48, 49)


@pytest.mark.parametrize(("outputs", "inputs"), [(64, 64), (5000, 100), (3, 1)])
def test_packed_weights_come_back_within_half_a_step_whatever_size_the_pieces_are(tmp_path, outputs: int, inputs: int) -> None:
    w = np.random.default_rng(outputs).normal(0, 0.1, (outputs, inputs)).astype(np.float32)
    w[0] = 0
    halves = [half.copy() for half in (w[:2048], w[2048:]) if len(half)]

    tensors = read_pack(packed_once(tmp_path / "p.bin", lambda out: linear("p", halves, np.ones(outputs, np.float32), out)))
    blocks, groups = -(-outputs // 64), -(-inputs // 64)
    q = tensors["p.q"].view(np.int8).reshape(blocks, groups * 16, 64, 4).transpose(0, 2, 1, 3).reshape(blocks * 64, -1)
    scale = tensors["p.s"].view(np.float32)[:outputs, None]
    minus_sums = tensors["p.z"].view(np.int16).reshape(blocks, groups, 64).transpose(0, 2, 1).reshape(blocks * 64, -1)

    assert (np.abs(q[:outputs, :inputs] * scale - w) <= scale / 2 + 1e-7).all()
    np.testing.assert_array_equal(minus_sums, -q.reshape(len(q), groups, 64).astype(int).sum(axis=2))


class _MadeUpModel(_NativeQwen):
    """The decode loop over a model whose next token depends on every token before it. A row is one number, its token."""

    def __init__(self) -> None:
        self._cached_prompt = None
        self._cache: list[int] = []
        self.rows_read = 0
        self.fails = False
        self.sureness = 1.0

    def _run(self, rows: np.ndarray, start: int, wanted: int) -> np.ndarray:
        if self.fails:
            raise OSError("not enough memory")
        assert start <= len(self._cache)
        self._cache[start:] = [int(row[0]) for row in rows]
        self.rows_read += len(rows)
        first = len(self._cache) - wanted + 1
        return np.array([self.next_token(self._cache[:first + i]) for i in range(wanted)], np.int32)

    def _likely(self, token: int) -> float:
        return self.sureness

    @staticmethod
    def next_token(tokens: list[int]) -> int:
        return (sum((i + 1) * token for i, token in enumerate(tokens)) * 7 + 3) % 50


def _rows(tokens: list[int]) -> np.ndarray:
    return np.array(tokens, np.float32).reshape(-1, 1)


def _one_by_one(prompt: list[int], budget: int) -> list[int]:
    written: list[int] = []
    while len(written) < budget and not is_looping(written, budget):
        token = _MadeUpModel.next_token(prompt + written)
        if token in _EOS:
            break
        written.append(token)
    return written


@pytest.mark.parametrize("seed", range(20))
def test_a_draft_changes_no_token_however_wrong_it_is(seed: int) -> None:
    rng = np.random.default_rng(seed)
    prompt = rng.integers(0, 48, 30).tolist()
    expected = _one_by_one(prompt, 40)
    a_word_off = [*expected[:5], 1, *expected[6:]]
    drafts = [[], expected, expected[:3], a_word_off, expected[4:], [*expected, *expected], rng.integers(0, 50, 60).tolist()]

    assert [_MadeUpModel().decode(_rows(prompt), draft, _rows, 40, _EOS) for draft in drafts] == [expected] * len(drafts)


@pytest.mark.parametrize("seed", range(5))
def test_nothing_is_written_only_where_the_model_is_sure_that_nobody_speaks(seed: int) -> None:
    prompt = np.random.default_rng(seed).integers(0, 48, 30).tolist()
    text, instead_of_the_language = _one_by_one(prompt, 40), _MadeUpModel.next_token(prompt[:-2])
    another_language = (instead_of_the_language + 1) % 50

    def written(sureness: float, nobody: int, draft: list[int]) -> list[int]:
        model = _MadeUpModel()
        model.sureness = sureness
        return model.decode(_rows(prompt), draft, _rows, 40, _EOS, told=2, nobody=nobody)

    for draft in ([], text, [*text[:5], 1, *text[6:]]):
        assert written(0.999, instead_of_the_language, draft) == []
        assert written(0.98, instead_of_the_language, draft) == text
        assert written(0.999, another_language, draft) == text


def test_the_same_clip_twice_is_heard_as_silence_twice_and_words_after_it_as_words() -> None:
    model, prompt = _MadeUpModel(), [3, 1, 4, 1, 5, 9, 2, 6]
    heard = lambda nobody: model.decode(_rows(prompt), [], _rows, 20, _EOS, told=2, nobody=nobody)

    assert [heard(model.next_token(prompt[:-2])) for _ in range(2)] == [[], []]
    assert [heard(-1) for _ in range(2)] == [_one_by_one(prompt, 20)] * 2


@pytest.mark.parametrize(("language", "told"), [("en", 2), ("hi", 2), ("ar", 2), (None, 0)])
def test_the_model_is_asked_whether_anybody_speaks_wherever_it_is_told_the_language(language: str | None, told: int) -> None:
    engine, asked = CpuQwen3AsrAdapter(Path("not read"), "qwen"), []
    pieces = {"<asr_text>": [9], " None": [7]}
    engine._ids = lambda text: pieces.get(text) or [1] * 5 + ([8, 9] if text.endswith("<asr_text>") else [])
    engine._embeds, engine._audio, engine._eos = _rows, lambda samples: _rows([0]), _EOS
    engine._decoder = SimpleNamespace(decode=lambda *given: asked.append(given[5:7]) or [])
    engine._tokenizer = SimpleNamespace(decode=lambda tokens, **_: "")

    text = engine.transcribe_prompted(AudioSegment(np.zeros(16_000, np.float32), 16_000), None, language).text

    assert text == "" and asked == [(told, 7)]


class _StuckModel(_MadeUpModel):
    @staticmethod
    def next_token(tokens: list[int]) -> int:
        return 7 + len(tokens) % 2


@pytest.mark.parametrize("draft", [[], [8, 7] * 200, [8, 7, 8, 9] * 20, [3] * 30])
def test_a_model_stuck_on_a_word_stops_halfway_to_its_limit_and_at_the_same_token_whatever_the_draft(draft: list[int]) -> None:
    eight_seconds = new_token_budget(8.0)

    written = _StuckModel().decode(_rows([1, 2, 3]), draft, _rows, eight_seconds, _EOS)

    assert written == [8, 7] * 48 + [8]
    assert len(written) == eight_seconds // 2 + 1


def test_rows_a_prompt_shares_with_the_last_one_are_not_read_again() -> None:
    model, names = _MadeUpModel(), list(range(1, 41))
    model.decode(_rows([*names, 7, 8, 9]), [], _rows, 1, _EOS)
    model.rows_read = 0

    text = model.decode(_rows([*names, 5, 6]), [], _rows, 1, _EOS)

    assert model.rows_read == 2
    assert text == _one_by_one([*names, 5, 6], 1)


def test_names_on_the_list_are_read_before_the_clip() -> None:
    engine, prompts = CpuQwen3AsrAdapter(Path("not read"), "qwen"), []
    engine._ids, engine._embeds = lambda text: list(map(ord, text)), _rows
    engine._audio, engine._eos = lambda samples: _rows([0]), _EOS
    engine._decoder = SimpleNamespace(decode=lambda prompt, *_: prompts.append(prompt) or [])
    engine._tokenizer = SimpleNamespace(decode=lambda tokens, **_: "")
    clip = AudioSegment(np.zeros(3 * 16_000, np.float32), 16_000)

    transcribe_with_terms(engine, clip, [Term("Ngozi", note="my sister"), Term("Zoë")], "en")

    before_the_clip = "".join(chr(int(row[0])) for row in prompts[0]).partition("\0")[0]
    assert "Ngozi (my sister), Zoë" in before_the_clip


def test_the_same_clip_twice_gives_the_same_text_twice() -> None:
    model, prompt = _MadeUpModel(), _rows([3, 1, 4, 1, 5])

    assert model.decode(prompt, [9, 9], _rows, 20, _EOS) == model.decode(prompt, [], _rows, 20, _EOS)


def test_once_nobody_waits_for_a_text_any_more_the_model_writes_no_other_word_of_it() -> None:
    model, prompt, drop, passes = _MadeUpModel(), [3, 1, 4, 1, 5, 9, 2, 6], ctypes.c_int(0), []

    def run(rows: np.ndarray, start: int, wanted: int) -> np.ndarray:
        passes.append(len(rows))
        drop.value = len(passes) == 3  # nobody waits any more while it is at its third
        return _MadeUpModel._run(model, rows, start, wanted)

    model._run = run

    assert model.decode(_rows(prompt), [], _rows, 20, _EOS, drop=drop) == _one_by_one(prompt, 20)[:2]
    assert len(passes) == 3


class _WatchedModel(_MadeUpModel):
    def __init__(self) -> None:
        super().__init__()
        self.longest = 0

    def _run(self, rows: np.ndarray, start: int, wanted: int) -> np.ndarray:
        self.longest = max(self.longest, len(rows) - wanted)
        return super()._run(rows, start, wanted)


@pytest.mark.parametrize("size", [3, 49, 50, 51, 52, 98, 99, 199, 431])
def test_a_text_that_may_be_given_up_comes_out_the_same_though_its_prompt_is_read_in_parts(size: int) -> None:
    prompt = np.random.default_rng(size).integers(0, 48, size).tolist()
    expected = _one_by_one(prompt, 40)

    for draft in ([], expected, [*expected[:5], 1, *expected[6:]]):
        model = _WatchedModel()

        assert model.decode(_rows(prompt), draft, _rows, 40, _EOS, told=2, drop=ctypes.c_int(0)) == expected
        assert model.longest <= 48


def test_what_was_read_of_a_prompt_before_it_was_given_up_is_not_read_again_for_the_next_one() -> None:
    model, names, drop = _MadeUpModel(), [at % 48 for at in range(60)], ctypes.c_int(0)

    def run(rows: np.ndarray, start: int, wanted: int) -> np.ndarray:
        drop.value = start > 0  # nobody waits any more while it is at the second part
        return _MadeUpModel._run(model, rows, start, wanted)

    model._run = run
    given_up = model.decode(_rows([*names, *[7] * 140]), [], _rows, 20, _EOS, told=2, drop=drop)
    assert given_up == [] and model.rows_read == 2 * 48

    model.rows_read, prompt = 0, [*names, *[9] * 30]
    del model._run

    assert model.decode(_rows(prompt), [], _rows, 1, _EOS) == _one_by_one(prompt, 1)
    assert model.rows_read == 30


def test_a_long_recording_nobody_waits_for_any_more_is_not_listened_to_the_end_and_the_next_one_is() -> None:
    engine, heard, so_far = CpuQwen3AsrAdapter(Path("not read"), "qwen"), [], TextSoFar()
    engine._ids, engine._embeds, engine._eos = lambda text: list(map(ord, text)), _rows, _EOS
    engine._audio = lambda samples: heard.append(samples.size) or _rows([0])
    engine._decoder = SimpleNamespace(decode=lambda *_: setattr(so_far.drop, "value", 1) or [])
    engine._tokenizer = SimpleNamespace(decode=lambda tokens, **_: "")
    three_minutes = AudioSegment(np.zeros(180 * 16_000, np.float32), 16_000)

    engine.transcribe_prompted(three_minutes, None, "en", so_far)
    before_it_was_given_up = len(heard)
    engine.transcribe_prompted(three_minutes, None, "en")

    assert before_it_was_given_up == 1 and sum(heard[1:]) == three_minutes.data.size


def test_after_running_out_of_memory_the_next_clip_starts_from_nothing() -> None:
    model, prompt = _MadeUpModel(), [2, 7, 1, 8]
    model.decode(_rows(prompt), [], _rows, 5, _EOS)
    model.fails = True
    with pytest.raises(OSError, match="memory"):
        model.decode(_rows([*prompt, 1]), [], _rows, 5, _EOS)
    model.fails, model._cache = False, []

    assert model.decode(_rows(prompt), [], _rows, 5, _EOS) == _one_by_one(prompt, 5)


class _Phonon:
    """The smaller engine that writes Qwen's drafts. It is up once it may go on."""

    def __init__(self) -> None:
        self.asked_to_load, self.may_go_on, self.is_up = threading.Event(), threading.Event(), False

    def load_model(self) -> None:
        self.asked_to_load.set()
        self.may_go_on.wait(10)
        self.is_up = True

    def dispose(self) -> None:
        self.is_up = False


@pytest.fixture
def qwen_with(monkeypatch):
    """Qwen without its files, for the order in which things load and are let go."""
    for name, stand_in in {
        "processor_engine": Path, "loadable_snapshot_dir": lambda *_: Path("not read"),
        "load_packed": lambda target, _write, load: load(target), "_load_embedding": lambda _snapshot: _rows([0]),
        "_tokenizer": lambda _snapshot: (None, _EOS),
        "_NativeQwen": lambda dll, _packed: SimpleNamespace(build=dll.stem, close=lambda: None),
    }.items():
        monkeypatch.setattr(cpu_qwen3_asr_adapter, name, stand_in)
    monkeypatch.setattr(CpuQwen3AsrAdapter, "_transcribe_piece", lambda *_: "text")
    return lambda phonon, language="en": CpuQwen3AsrAdapter(Path("not read"), "qwen", language=language, draft_engine=phonon)


def _eventually(condition) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting"
        time.sleep(0.01)


def test_phonon_loads_behind_qwen_and_is_let_go_with_it(qwen_with) -> None:
    phonon = _Phonon()
    qwen = qwen_with(phonon)

    qwen.load_model()
    assert phonon.asked_to_load.wait(10) and qwen.is_model_loaded() and not phonon.is_up
    phonon.may_go_on.set()
    _eventually(lambda: qwen.drafter is not None)
    qwen.dispose()

    assert not phonon.is_up


def test_phonon_is_not_loaded_for_a_meeting_that_drafts_with_dictations_engine(qwen_with) -> None:
    phonon = _Phonon()
    qwen = qwen_with(phonon)
    qwen.drafter = lambda clip: "dictated"

    qwen.load_model()
    qwen.transcribe(AudioSegment(np.zeros(16_000, np.float32), 16_000))

    assert not phonon.asked_to_load.wait(0.2)
    assert qwen.drafter(None) == "dictated"


@pytest.mark.parametrize("language", ["ar", "hi"])
def test_phonon_loads_only_once_english_is_dictated(qwen_with, language: str) -> None:
    phonon, clip = _Phonon(), AudioSegment(np.zeros(16_000, np.float32), 16_000)
    qwen = qwen_with(phonon, language)
    qwen.load_model()
    qwen.transcribe_prompted(clip, None, language)
    assert not phonon.asked_to_load.wait(0.2)

    qwen.transcribe_prompted(clip, None, "en")

    assert phonon.asked_to_load.wait(10)


def test_phonon_is_let_go_when_qwen_was_while_it_still_loaded(qwen_with) -> None:
    phonon = _Phonon()
    qwen = qwen_with(phonon)
    qwen.load_model()
    assert phonon.asked_to_load.wait(10)

    qwen.dispose()
    let_go, phonon.dispose = threading.Event(), lambda: let_go.set()
    phonon.may_go_on.set()

    assert let_go.wait(10) and qwen.drafter is None


def test_when_a_recording_begins_qwen_is_had_back_in_memory_and_phonon_with_it_once_it_is_up(qwen_with, monkeypatch) -> None:
    phonon, had_back = _Phonon(), []
    phonon.recording_begins = lambda: had_back.append("phonon")
    monkeypatch.setattr(cpu_qwen3_asr_adapter, "fetch", lambda path: had_back.append(path.name))
    qwen = qwen_with(phonon)
    qwen.load_model()

    qwen.recording_begins()
    assert had_back == ["qwen3-asr.bin"]
    phonon.may_go_on.set()
    _eventually(lambda: qwen.drafter is not None)
    qwen.recording_begins()

    assert had_back[1:] == ["phonon", "qwen3-asr.bin"]


def test_phonon_is_not_loaded_when_qwen_does_not_load(qwen_with, monkeypatch) -> None:
    def refuse(_dll: Path, _packed: Path) -> None:
        raise OSError("can't run")

    phonon = _Phonon()
    monkeypatch.setattr(cpu_qwen3_asr_adapter, "_NativeQwen", refuse)

    with pytest.raises(OSError, match="can't run"):
        qwen_with(phonon).load_model()

    assert not phonon.asked_to_load.wait(0.2)


@pytest.fixture(scope="module")
def tiny_snapshot(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen3ASRConfig(
        audio_config={"num_mel_bins": 128, "d_model": 128, "encoder_layers": 2, "encoder_attention_heads": 2,
                      "encoder_ffn_dim": 256, "downsample_hidden_size": 480, "output_dim": 256, "n_window": 50,
                      "n_window_infer": 800, "max_position_embeddings": 13},
        text_config={"hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 2, "num_attention_heads": 2,
                     "num_key_value_heads": 1, "head_dim": 128, "vocab_size": 512, "tie_word_embeddings": True,
                     "rope_parameters": {"rope_theta": 1e6, "rope_type": "default"}},
        audio_token_id=509,
    )
    snapshot = tmp_path_factory.mktemp("tiny")
    transformers.Qwen3ASRForConditionalGeneration(config).eval().to(torch.bfloat16).save_pretrained(snapshot)
    return snapshot


@pytest.fixture(params=["avx2", "avxvnni", "avx512"])
def engine(request, tiny_snapshot, monkeypatch):
    """The tiny model on one of the builds this processor runs; the best one runs every lesser one but AVX-VNNI's."""
    monkeypatch.delenv("TDT_CPU_DLL", raising=False)
    level = native_engine_dll._ask_cpu_level(dll) if (dll := native_engine_dll.native_tdt_dll()) else 0
    build = native_engine_dll._CPU_BUILD_FOLDER / f"qasr_cpu_{request.param}.dll"
    if not build.is_file() or request.param not in native_engine_dll._CPU_BUILDS.get(level, ()):
        pytest.skip(f"native/cpu isn't built, or this processor doesn't run {request.param}")
    packed = packed_once(tiny_snapshot / "pack.bin", lambda out: pack(tiny_snapshot, out))
    running = _NativeQwen(build, packed)
    yield running
    running.close()


def test_the_engine_hears_what_transformers_hears(engine, tiny_snapshot) -> None:
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    reference = transformers.Qwen3ASRForConditionalGeneration.from_pretrained(tiny_snapshot, dtype=torch.float32).eval()
    for frames in (57, 800, 1130):  # part of a chunk, a whole window, and past one
        mel = np.random.default_rng(frames).normal(0, 0.5, (128, frames)).astype(np.float32)
        padded = np.pad(mel, ((0, 0), (0, -frames % 100)))
        mask = torch.zeros(1, padded.shape[1], dtype=torch.long)
        mask[0, :frames] = 1
        with torch.no_grad():
            expected = reference.model.get_audio_features(torch.from_numpy(padded[None]), mask).pooler_output.numpy()

        heard = engine.audio(mel, 256)

        assert heard.shape == expected.shape
        assert np.linalg.norm(heard - expected) < 0.05 * np.linalg.norm(expected)


def test_a_recording_that_may_be_given_up_sounds_the_same_to_the_engine_window_by_window(engine) -> None:
    for frames in (57, 800, 801, 1130, 2400):
        mel = np.random.default_rng(frames).normal(size=(128, frames)).astype(np.float32)

        whole, in_windows = engine.audio(mel, 256), engine.audio(mel, 256, ctypes.c_int(0))

        assert whole.shape == in_windows.shape
        np.testing.assert_allclose(in_windows, whole, atol=1e-5)
    assert engine.audio(mel, 256, ctypes.c_int(1)).shape == (0, 256)


def test_the_engine_writes_what_transformers_writes_whole_or_token_by_token(engine, tiny_snapshot) -> None:
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    reference = transformers.Qwen3ASRForConditionalGeneration.from_pretrained(tiny_snapshot, dtype=torch.float32).eval()
    embedding = widen_bf16(Safetensors(tiny_snapshot / "model.safetensors").bf16_rows("model.language_model.embed_tokens.weight"))
    rows = embedding[np.random.default_rng(1).integers(0, 500, 300)]
    with torch.no_grad():
        hidden = reference.model.language_model(inputs_embeds=torch.from_numpy(rows[None])).last_hidden_state
        expected = reference.lm_head(hidden)[0].argmax(dim=-1).numpy()

    whole = engine._run(rows, 0, 300)
    in_steps = np.concatenate([engine._run(rows[:200], 0, 200), *(engine._run(rows[i:i + 1], i, 1) for i in range(200, 300))])

    # In 8 bits a near tie can fall the other way.
    assert (whole == expected).mean() > 0.9
    assert (in_steps == whole).mean() > 0.97


def test_the_engine_is_as_sure_of_a_token_as_transformers(engine, tiny_snapshot) -> None:
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    reference = transformers.Qwen3ASRForConditionalGeneration.from_pretrained(tiny_snapshot, dtype=torch.float32).eval()
    embedding = widen_bf16(Safetensors(tiny_snapshot / "model.safetensors").bf16_rows("model.language_model.embed_tokens.weight"))
    rows = embedding[np.random.default_rng(2).integers(0, 500, 40)]
    with torch.no_grad():
        hidden = reference.model.language_model(inputs_embeds=torch.from_numpy(rows[None])).last_hidden_state
        expected = reference.lm_head(hidden)[0].softmax(-1).numpy()

    for wanted in (1, 3, 20):
        first = 40 - wanted
        likeliest, *_ = engine._run(rows, 0, wanted)

        assert engine._likely(int(likeliest)) == pytest.approx(expected[first, likeliest], abs=0.03)
        assert engine._likely(int(expected[first].argmin())) < 0.01


def test_the_engine_refuses_a_file_without_a_model_in_it(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("TDT_CPU_DLL", raising=False)
    monkeypatch.setattr(native_engine_dll, "cpu_level", lambda: 1)
    dll = native_engine_dll.native_cpu_dll("qasr", environ={})
    if dll is None:
        pytest.skip("native/cpu isn't built")
    empty = packed_once(tmp_path / "empty.bin", lambda out: out.tensor("unrelated", np.zeros(4)))

    with pytest.raises(OSError):
        _NativeQwen(dll, empty)
