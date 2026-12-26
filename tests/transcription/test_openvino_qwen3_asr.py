"""Qwen3-ASR's OpenVINO graphs and NPU engine, on a tiny random Qwen3-ASR and OpenVINO's CPU device.

The graphs are checked against transformers' own Qwen3-ASR modules; the speculative decoding against plain
greedy decoding through the same graph, which it must match token for token whatever the draft says.
"""

import gc
import importlib
import json
import logging
import shutil
import stat
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace

import numpy as np
import pytest
import torch

openvino = pytest.importorskip("openvino")

from transformers import Qwen3ASRConfig, Qwen3ASRFeatureExtractor, Qwen3ASRForConditionalGeneration  # noqa: E402
from transformers.models.qwen3_asr.modeling_qwen3_asr import _get_feat_extract_output_lengths  # noqa: E402

from skryb.downloads.failure import IN_THE_LOGS  # noqa: E402
from skryb.people.hints import hint_text  # noqa: E402
from skryb.people.terms import Term  # noqa: E402
from skryb.recording.audio_segment import AudioSegment  # noqa: E402
from skryb.transcription import openvino_qwen3_asr_adapter as adapter_module  # noqa: E402
from skryb.transcription.engine import TranscriptionEngine  # noqa: E402
from skryb.transcription.openvino_qwen3_asr_adapter import (  # noqa: E402
    MAX_PROMPT_TOKENS, PASS_WIDTH, PREFILL_CHUNK, OpenVinoQwen3AsrAdapter, _Decoder,
)
from skryb.transcription.openvino_graph import Safetensors, opset, widen_bf16  # noqa: E402
from skryb.transcription.qwen3_asr_adapter import new_token_budget  # noqa: E402
from skryb.transcription.openvino_qwen3_asr_graph import (  # noqa: E402
    DECODER_FILENAME, EMBEDDING, ENCODER_FILENAME, REPLACED_DECODER_FILENAME, WINDOW_FRAMES, build, build_audio, build_decoder,
    window_tokens,
)
from skryb.transcription.result import TranscriptionResult  # noqa: E402
from skryb.transcription.speculative_draft import Draft  # noqa: E402
from skryb.transcription.whisper_features import log_mel_features  # noqa: E402
from tests.transcription.test_qwen3_asr_vocabulary import write_vocabulary  # noqa: E402

_REPO = "test/tiny-qwen3-asr"
_SHA = "0" * 40
_VOCAB = 512
_EOS = (_VOCAB - 2, _VOCAB - 1)
_SPECIALS = ["<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|audio_end|>", "<asr_text>"]


def _tiny_model(writes: list[int]) -> Qwen3ASRForConditionalGeneration:
    torch.manual_seed(0)
    config = Qwen3ASRConfig(
        audio_config={"num_mel_bins": 128, "d_model": 64, "encoder_layers": 2, "encoder_attention_heads": 4,
                      "encoder_ffn_dim": 128, "downsample_hidden_size": 32, "output_dim": 64, "n_window": 50,
                      "n_window_infer": 800, "max_position_embeddings": 13},
        text_config={"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
                     "num_key_value_heads": 2, "head_dim": 16, "vocab_size": _VOCAB, "tie_word_embeddings": True,
                     "rope_parameters": {"rope_theta": 1e6, "rope_type": "default"}},
        audio_token_id=_VOCAB - 3,
    )
    model = Qwen3ASRForConditionalGeneration(config).eval().to(torch.bfloat16)
    never = torch.ones(_VOCAB, dtype=torch.bool)
    never[writes] = False
    model.get_input_embeddings().weight.data[never] = 0
    return model


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory):
    """A models folder holding the tiny model the way the downloader lays out a snapshot."""
    root = tmp_path_factory.mktemp("models")
    repo = root / f"models--{_REPO.replace('/', '--')}"
    snapshot = repo / "snapshots" / _SHA
    snapshot.mkdir(parents=True)
    vocabulary = write_vocabulary(snapshot, _VOCAB, _SPECIALS, "language English\nlanguage Hindi\nlanguage Arabic\nlanguage None\n")
    # Half a character, a mark or white space would leave no text, or one that is read back as other pieces.
    letters = [number for piece, number in vocabulary.get_vocab().items() if piece.isascii() and piece.isalnum()]
    _tiny_model(letters).save_pretrained(snapshot)
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(_SHA)
    (snapshot / "generation_config.json").write_text(json.dumps({"eos_token_id": list(_EOS)}))
    return root


@pytest.fixture(scope="module")
def snapshot(models_dir):
    return next((models_dir / f"models--{_REPO.replace('/', '--')}" / "snapshots").iterdir())


@pytest.fixture(scope="module")
def reference(snapshot):
    return Qwen3ASRForConditionalGeneration.from_pretrained(snapshot, dtype=torch.float32).eval()


@pytest.fixture(scope="module")
def decoder_graph(snapshot):
    config = json.loads((snapshot / "config.json").read_text())
    model = build_decoder(openvino, Safetensors(snapshot / "model.safetensors"), config["text_config"])
    return openvino.Core().compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})


def _speechlike(seconds: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    count = int(seconds * 16000)
    envelope = 0.5 + 0.5 * np.sin(np.linspace(0, seconds * 6, count))
    return (rng.normal(0, 0.1, count) * envelope).astype(np.float32)


@pytest.mark.parametrize("seconds", [0.5, 3.0, 7.99, 8.0, 8.01, 37.7])
def test_the_mel_front_end_matches_qwen3_asrs_own_feature_extractor(seconds: float) -> None:
    samples = _speechlike(seconds, seed=int(seconds * 10))

    # padding=True, as Qwen3-ASR's processor asks for: one clip is not padded out to 30 s.
    expected = Qwen3ASRFeatureExtractor()(samples, sampling_rate=16000, padding=True, return_attention_mask=True)
    frames = int(expected["attention_mask"].sum())
    mine = log_mel_features(samples)

    assert mine.shape == (128, frames)
    np.testing.assert_allclose(mine, expected["input_features"][0, :, :frames].numpy(), atol=1e-4)


def test_window_by_window_token_counts_add_up_to_transformers_count_for_every_length_to_ten_minutes() -> None:
    lengths = np.arange(1, 60_001, 7)

    mine = [sum(window_tokens(min(WINDOW_FRAMES, n - start)) for start in range(0, n, WINDOW_FRAMES)) for n in lengths]

    assert mine == _get_feat_extract_output_lengths(torch.from_numpy(lengths)).tolist()


@pytest.mark.parametrize("seconds", [1.3, 8.0, 11.3, 20.7])
def test_the_audio_graph_gives_transformers_audio_embeddings_one_window_at_a_time(snapshot, reference, seconds) -> None:
    config = json.loads((snapshot / "config.json").read_text())
    encoder = openvino.Core().compile_model(build_audio(openvino, Safetensors(snapshot / "model.safetensors"), config), "CPU",
                                            {"INFERENCE_PRECISION_HINT": "f32"})
    mel = log_mel_features(_speechlike(seconds, seed=3))
    frames = mel.shape[1]

    pieces = []
    for start in range(0, frames, WINDOW_FRAMES):
        window = mel[:, start:start + WINDOW_FRAMES]
        valid = window_tokens(window.shape[1])
        window = np.pad(window, ((0, 0), (0, WINDOW_FRAMES - window.shape[1])))
        pieces.append(encoder.infer_new_request({"mel": window[None], "valid": np.array([valid])})["audio"][:valid])
    padded = np.pad(mel, ((0, 0), (0, (-frames) % 100)))
    mask = torch.zeros(1, padded.shape[1], dtype=torch.long)
    mask[0, :frames] = 1
    with torch.no_grad():
        expected = reference.model.get_audio_features(torch.from_numpy(padded[None]), mask).pooler_output.numpy()

    got = np.concatenate(pieces)
    scale = np.abs(expected).max()
    assert np.abs(got - expected).max() < 0.05 * scale
    assert np.linalg.norm(got - expected) < 0.05 * np.linalg.norm(expected)


def test_the_decoder_looks_its_position_angles_up_instead_of_rounding_them_on_the_way(snapshot) -> None:
    config = json.loads((snapshot / "config.json").read_text())
    model = build_decoder(openvino, Safetensors(snapshot / "model.safetensors"), config["text_config"])

    assert not {"Cos", "Sin"} & {op.get_type_name() for op in model.get_ops()}


# The engine's longest prompt and answer end at position 1,535.
@pytest.mark.parametrize("first", [0, 1236])
def test_the_int8_text_decoder_gives_transformers_logits_through_its_cache(snapshot, reference, decoder_graph, first) -> None:
    embedding = widen_bf16(Safetensors(snapshot / "model.safetensors").bf16_rows(EMBEDDING))
    request = decoder_graph.create_infer_request()
    request.reset_state()
    ids = np.random.default_rng(0).integers(0, _VOCAB, 300)

    def run(start: int, end: int) -> np.ndarray:
        return request.infer({"inputs_embeds": embedding[ids[start:end]][None], "attention_mask": np.ones((1, end), np.int64),
                              "position_ids": np.arange(first + start, first + end)[None], "beam_idx": np.zeros(1, np.int32)})["logits"][0]

    got = np.concatenate([run(0, 280), run(280, 281), run(281, 300)])
    with torch.no_grad():
        hidden = reference.model.language_model(
            inputs_embeds=torch.from_numpy(embedding[ids][None]), position_ids=torch.arange(first, first + 300)[None],
        ).last_hidden_state
        expected = reference.lm_head(hidden)[0].numpy()

    scale = np.abs(expected).max()
    assert np.abs(got - expected).max() < 0.03 * scale
    assert (got.argmax(-1) == expected.argmax(-1)).mean() > 0.97


def _greedy(decoder: _Decoder, prompt: np.ndarray, embed, budget: int) -> list[int]:
    return decoder.decode(prompt, list, embed, budget, _EOS)


def _edited(tokens: list[int], rng: np.random.Generator) -> list[int]:
    """*tokens* with roughly one in eight swapped, dropped, or doubled with a stray token after it."""
    out = []
    for token in tokens:
        roll = rng.random()
        if roll < 0.04:
            out.append(int(rng.integers(0, _VOCAB - 3)))
        elif roll < 0.08:
            continue
        elif roll < 0.12:
            out += [token, int(rng.integers(0, _VOCAB - 3))]
        else:
            out.append(token)
    return out


@pytest.mark.parametrize("seed", range(4))
def test_drafted_decoding_writes_exactly_what_plain_greedy_decoding_writes_whatever_the_draft(snapshot, decoder_graph, seed) -> None:
    embedding = widen_bf16(Safetensors(snapshot / "model.safetensors").bf16_rows(EMBEDDING))
    embed = lambda ids: embedding[np.asarray(ids, np.int64)].reshape(len(ids), -1)
    rng = np.random.default_rng(seed)
    prompt = embed(rng.integers(0, _VOCAB - 3, 150 + 40 * seed).tolist())
    decoder = _Decoder(decoder_graph, on_npu=False)
    plain = _greedy(decoder, prompt, embed, 80)

    drafts = [plain, _edited(plain, rng), rng.integers(0, _VOCAB - 3, 60).tolist(), plain[:5], plain * 2, []]

    assert len(plain) > 20
    assert all(decoder.decode(prompt, lambda: draft, embed, 80, _EOS) == plain for draft in drafts)


def test_told_the_language_it_writes_the_same_unless_it_is_sure_that_nobody_speaks(snapshot, decoder_graph, monkeypatch) -> None:
    embedding = widen_bf16(Safetensors(snapshot / "model.safetensors").bf16_rows(EMBEDDING))
    embed = lambda ids: embedding[np.asarray(ids, np.int64)].reshape(len(ids), -1)
    before, told = np.random.default_rng(6).integers(0, _VOCAB - 3, 150).tolist(), [31, 32]
    prompt, decoder = embed(before), _Decoder(decoder_graph, on_npu=False)
    plain = _greedy(decoder, embed([*before, *told]), embed, 80)
    decoder.start_over()
    scores = decoder.scores(prompt, 0)[-1]
    nobody = int(scores.argmax())
    sureness = float(np.exp(scores - scores.max()).sum() ** -1)
    written = lambda draft, token: decoder.decode(prompt, lambda: draft, embed, 80, _EOS, told, token)

    assert len(plain) > 20
    for draft in (plain, plain[:5], [3, 4, 5], []):
        monkeypatch.setattr(adapter_module, "SURE_OF_NOBODY", sureness * 1.01)
        assert written(draft, nobody) == plain
        monkeypatch.setattr(adapter_module, "SURE_OF_NOBODY", sureness * 0.99)
        assert written(draft, nobody) == []
        assert written(draft, int(scores.argmin())) == plain


@pytest.mark.parametrize(("language", "is_asked"), [("en", True), ("hi", True), ("ar", True), (None, False)])
def test_a_clip_nobody_speaks_in_gives_no_text_wherever_the_language_is_set(engine, monkeypatch, language, is_asked) -> None:
    clip = AudioSegment(_speechlike(3.0, seed=2), 16000)
    text = engine.transcribe_prompted(clip, None, language).text
    # Random weights name the word they were last given.
    monkeypatch.setattr(adapter_module, "NOBODY", "language")
    monkeypatch.setattr(adapter_module, "SURE_OF_NOBODY", 0.0)

    assert text != "" and engine.transcribe_prompted(clip, None, language).text == ("" if is_asked else text)


def test_a_model_stuck_on_a_word_stops_long_before_its_limit_and_at_the_same_token_whatever_the_draft(snapshot, decoder_graph) -> None:
    """Random weights repeat the token they were last given, so this one is stuck from its first word."""
    embedding = widen_bf16(Safetensors(snapshot / "model.safetensors").bf16_rows(EMBEDDING))
    embed = lambda ids: embedding[np.asarray(ids, np.int64)].reshape(len(ids), -1)
    prompt, decoder = embed(np.random.default_rng(1).integers(0, _VOCAB - 3, 170).tolist()), _Decoder(decoder_graph, on_npu=False)
    eight_seconds = new_token_budget(8.0)

    written = _greedy(decoder, prompt, embed, eight_seconds)

    assert written == written[:1] * 48 and eight_seconds == 192
    for draft in (written * 6, written[:20] + [3, 4, 5], [3, 4, 5]):
        assert decoder.decode(prompt, lambda: draft, embed, eight_seconds, _EOS) == written


def test_the_processor_scores_only_the_last_words_of_a_prompt_and_scores_them_the_same(snapshot, decoder_graph) -> None:
    config = json.loads((snapshot / "config.json").read_text())
    trimmed = build_decoder(openvino, Safetensors(snapshot / "model.safetensors"), config["text_config"])
    adapter_module.score_last_rows_only(opset(openvino), trimmed)
    trimmed = _Decoder(openvino.Core().compile_model(trimmed, "CPU", {"INFERENCE_PRECISION_HINT": "f32"}), on_npu=False)
    whole = _Decoder(decoder_graph, on_npu=False)
    prompt = np.random.default_rng(2).normal(0, 1, (150, 64)).astype(np.float32)

    every, last = whole.scores(prompt, 0), trimmed.scores(prompt, 0)

    assert every.shape == (150, _VOCAB) and last.shape == (PASS_WIDTH, _VOCAB)
    np.testing.assert_allclose(last, every[-PASS_WIDTH:], atol=1e-4)
    assert trimmed.scores(prompt[:1], 150).shape == (1, _VOCAB)


def test_rejected_words_leave_no_trace_in_the_scores_of_what_follows(snapshot, decoder_graph) -> None:
    embedding = widen_bf16(Safetensors(snapshot / "model.safetensors").bf16_rows(EMBEDDING))
    ids = np.random.default_rng(5).integers(0, _VOCAB - 3, (12, 16))
    prompt, wrong, right = embedding[ids[:8].ravel()], [embedding[row] for row in ids[8:]], embedding[ids[0]]
    plain, drafted = _Decoder(decoder_graph, on_npu=False), _Decoder(decoder_graph, on_npu=False)
    plain.scores(prompt, 0)
    drafted.scores(prompt, 0)

    for draft in wrong:
        drafted.scores(draft, len(prompt))

    np.testing.assert_allclose(drafted.scores(right, len(prompt)), plain.scores(right, len(prompt)), atol=1e-3)


def test_a_draft_follows_the_output_through_a_swapped_a_dropped_and_an_added_word() -> None:
    draft = Draft([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

    draft.advance([1, 2, 99])
    assert draft.propose(2) == [4, 5]
    draft.advance([4, 6])
    assert draft.propose(2) == [7, 8]
    draft.advance([7, 98, 8])
    assert draft.propose(3) == [9, 10]
    draft.advance([9, 10])
    assert draft.propose(3) == []


def test_a_draft_of_thousands_of_tokens_with_scattered_edits_lets_most_of_them_through() -> None:
    rng = np.random.default_rng(7)
    output = rng.integers(0, 50_000, 3_000).tolist()
    draft = Draft(_edited(output, rng))
    proposed_right = 0

    for token in output:
        proposed_right += draft.propose(1) == [token]
        draft.advance([token])

    assert proposed_right > 0.8 * len(output)


def _on_cpu(monkeypatch) -> None:
    monkeypatch.setattr(adapter_module, "devices", lambda core: ["CPU"])


class _WithAnNpu:
    """OpenVINO on a computer whose NPU, or other *device*, is really its CPU.

    *refuses*, *breaks_on* and *flips* name the graphs that device won't take, fails to run or gets wrong; *npuw* runs
    the decoder on an NPU.
    """

    def __init__(
        self, refuses: tuple[str, ...] = (), flips: tuple[str, ...] = (), breaks_on: tuple[str, ...] = (),
        device: str = "NPU", npuw: type | None = None,
    ) -> None:
        self._core, self._refuses, self._flips, self._breaks_on = openvino.Core(), refuses, flips, breaks_on
        self._npuw = npuw or _LikeNpuw
        self.available_devices = ["CPU", device]
        self.compiled: list[tuple[str, str]] = []
        self.options: dict[tuple[str, str], dict] = {}

    def __getattr__(self, name: str) -> object:
        return getattr(openvino, name)

    def Core(self) -> "_WithAnNpu":  # noqa: N802 (OpenVINO's name)
        return self

    def read_model(self, path: str) -> object:
        return self._core.read_model(path)

    def get_property(self, device: str, name: str) -> object:
        """Graphics here are an Arc card."""
        return {"DEVICE_ARCHITECTURE": "GPU: vendor=0x8086 arch=v20.1.0", "DEVICE_TYPE": "Type.DISCRETE"}[name]

    def compile_model(self, graph: object, device: str, options: dict | None = None) -> object:
        model = self.read_model(graph) if isinstance(graph, str) else graph
        name = ENCODER_FILENAME if model.get_friendly_name() == "qwen3-asr-audio" else DECODER_FILENAME
        self.compiled.append((name, device))
        self.options[name, device] = options or {}
        if device != "CPU" and name in self._refuses:
            raise RuntimeError("ZE_RESULT_ERROR_UNSUPPORTED")
        if device != "CPU" and name in self._breaks_on:
            return _Lost()
        if device != "CPU" and name in self._flips:
            _flip_the_sign_of_the_output(model)
        own_names = {name: value for name, value in (options or {}).items() if name.startswith("CACHE_")}
        compiled = self._core.compile_model(model, "CPU", own_names)
        return self._npuw(compiled) if (name, device) == (DECODER_FILENAME, "NPU") else compiled


class _LikeNpuw:
    """The decoder the way the NPU's text pipeline runs it: the first position fed says where its memory now ends."""

    def __init__(self, compiled: object) -> None:
        self._compiled = compiled
        self.passes = 0

    def output(self, name: str) -> object:
        return self._compiled.output(name)

    def create_infer_request(self) -> "_LikeNpuw":
        self._request = self._compiled.create_infer_request()
        return self

    def reset_state(self) -> None:
        self._request.reset_state()
        self._end, self._kept = 0, np.zeros(0, np.int64)

    def infer(self, inputs: dict) -> object:
        start, fed = int(inputs["position_ids"][0, 0]), inputs["position_ids"].shape[1]
        assert inputs["attention_mask"].tolist() == [[1] * (start + fed)]
        if start == 0 and fed > MAX_PROMPT_TOKENS:
            raise RuntimeError('Input prompt is longer than configured "NPUW_LLM_MAX_PROMPT_LEN"')
        if start < self._end:
            self._kept[start - self._end:] = 0
        self._kept, self._end = np.append(self._kept, np.ones(fed, np.int64)), start + fed
        self.passes += 1
        return self._request.infer({**inputs, "attention_mask": self._kept[None]})


class _BlankAfterALongPrompt(_LikeNpuw):
    """NPUW with a fault it once had: past three chunks of prompt its scores for the first word are no use."""

    def infer(self, inputs: dict) -> object:
        result = super().infer(inputs)
        if inputs["position_ids"].shape[1] <= 3 * PREFILL_CHUNK:
            return result
        return {self.output("logits"): np.zeros_like(result[self.output("logits")])}


def _flip_the_sign_of_the_output(model: object) -> None:
    result = model.get_results()[0]
    right = result.input_value(0)
    wrong = importlib.import_module("openvino.opset13").negative(right).output(0)
    names = right.get_names()
    right.get_tensor().set_names(set())
    wrong.get_tensor().set_names(names)
    result.input(0).replace_source_output(wrong)
    model.validate_nodes_and_infer_types()


@pytest.fixture
def engine_with_npu(models_dir, tmp_path, monkeypatch):
    """The engine on such a computer, compiling everything afresh."""
    def build(
        draft_engine: TranscriptionEngine | None = None, language: str = "en", **npu: object,
    ) -> tuple[OpenVinoQwen3AsrAdapter, _WithAnNpu]:
        computer = _WithAnNpu(**npu)
        monkeypatch.setattr(adapter_module, "import_openvino", lambda: computer)
        return OpenVinoQwen3AsrAdapter(models_dir, _REPO, language=language, draft_engine=draft_engine), computer

    monkeypatch.setattr(adapter_module, "CACHE_DIRECTORY_NAME", tmp_path.name)
    return build


@pytest.fixture
def engine(models_dir, monkeypatch):
    with monkeypatch.context() as while_loading:
        _on_cpu(while_loading)
        engine = OpenVinoQwen3AsrAdapter(models_dir, _REPO)
        engine.load_model()
    return engine


def test_loading_builds_the_graphs_once_beside_the_download_and_reuses_them(models_dir, snapshot, monkeypatch) -> None:
    _on_cpu(monkeypatch)
    OpenVinoQwen3AsrAdapter(models_dir, _REPO).load_model()
    built = {path.name: path.stat().st_mtime_ns for path in (snapshot / ".openvino").glob("*.xml")}

    OpenVinoQwen3AsrAdapter(models_dir, _REPO).load_model()

    assert set(built) == {ENCODER_FILENAME, DECODER_FILENAME}
    assert {path.name: path.stat().st_mtime_ns for path in (snapshot / ".openvino").glob("*.xml")} == built


def test_an_update_replaces_only_the_decoder_and_deletes_the_old_one(models_dir, tmp_path, monkeypatch) -> None:
    _on_cpu(monkeypatch)
    root = tmp_path / "models"
    shutil.copytree(models_dir, root)
    files = next(root.glob("*/snapshots/*")) / ".openvino"
    shutil.rmtree(files, ignore_errors=True)
    OpenVinoQwen3AsrAdapter(root, _REPO).load_model()
    encoder = (files / ENCODER_FILENAME).stat().st_mtime_ns
    old = [files / name for name in ("text-decoder.xml", "text-decoder.bin")]
    for path in old:
        path.write_bytes(b"from 0.32")
    gc.collect()
    (files / DECODER_FILENAME).unlink()

    engine = OpenVinoQwen3AsrAdapter(root, _REPO)
    engine.load_model()

    assert engine.is_model_loaded() and not any(path.exists() for path in old)
    assert (files / ENCODER_FILENAME).stat().st_mtime_ns == encoder


@pytest.fixture
def after_an_update(models_dir, tmp_path, monkeypatch) -> Iterator[SimpleNamespace]:
    """A computer with an NPU and the files Skryb 0.32 left on it; the new decoder isn't made before *may_build* is set."""
    computer, building, may_build = _WithAnNpu(), threading.Event(), threading.Event()
    root = tmp_path / "models"
    shutil.copytree(models_dir, root, ignore=shutil.ignore_patterns(".openvino"))
    files = next(root.glob("*/snapshots/*")) / ".openvino"
    build(openvino, files.parent, files)
    old, new = files / REPLACED_DECODER_FILENAME, files / DECODER_FILENAME
    for suffix in (".xml", ".bin"):
        new.with_suffix(suffix).rename(old.with_suffix(suffix))

    def build_when_allowed(*where: object) -> None:
        building.set()
        assert may_build.wait(60)
        build(*where)

    def wait_for_the_new_decoder() -> None:
        may_build.set()
        _eventually(lambda: len([*files.glob("compiled/*.compared")]) == 2, 60)

    monkeypatch.setattr(adapter_module, "import_openvino", lambda: computer)
    monkeypatch.setattr(adapter_module, "build", build_when_allowed)
    yield SimpleNamespace(
        engine=lambda: OpenVinoQwen3AsrAdapter(root, _REPO), computer=computer, files=files, old=old, new=new,
        building=building, may_build=may_build, wait_for_the_new_decoder=wait_for_the_new_decoder,
    )
    may_build.set()


def test_after_an_update_the_old_decoder_takes_dictation_while_the_new_one_gets_ready_for_the_next_start(after_an_update) -> None:
    clip = AudioSegment(_speechlike(5.0, seed=4), 16000)
    updated = after_an_update.engine()

    updated.load_model()
    text = updated.transcribe(clip).text

    assert text != "" and updated.encoder_device == "NPU" and not after_an_update.new.is_file()
    after_an_update.wait_for_the_new_decoder()
    assert updated.transcribe(clip).text == text
    updated.dispose()
    gc.collect()
    after_an_update.computer.compiled.clear()
    next_start = after_an_update.engine()
    next_start.load_model()
    assert next_start.transcribe(clip).text == text
    assert sorted(after_an_update.computer.compiled) == [(ENCODER_FILENAME, "NPU"), (DECODER_FILENAME, "NPU")], "nothing left to compare"
    assert not after_an_update.old.is_file()


def test_an_npu_that_stops_working_while_the_new_decoder_is_made_costs_no_dictation(after_an_update) -> None:
    clip = AudioSegment(_speechlike(5.0, seed=4), 16000)
    updated = after_an_update.engine()
    updated.load_model()
    text = updated.transcribe(clip).text
    updated._decoder._request = _Lost()

    assert updated.transcribe(clip).text == text != ""
    assert updated.encoder_device == "CPU" and "your NPU stopped working" in updated.device_note
    assert not after_an_update.new.is_file()
    assert len([*after_an_update.files.glob("compiled/*.blob")]) == 1, "only the encoder is kept, which stays the same"

    after_an_update.wait_for_the_new_decoder()
    updated.dispose()
    gc.collect()
    next_start = after_an_update.engine()
    next_start.load_model()
    assert next_start.encoder_device == "NPU" and next_start.transcribe(clip).text == text


def test_picking_another_model_while_the_new_decoder_is_made_lets_it_finish_for_the_next_time(after_an_update, caplog) -> None:
    updated = after_an_update.engine()
    updated.load_model()
    assert after_an_update.building.wait(10)

    updated.dispose()
    after_an_update.wait_for_the_new_decoder()

    assert "dispatched action failed" not in caplog.text


def test_the_same_model_loaded_twice_at_once_is_built_once_and_comes_up_twice(models_dir, tmp_path, monkeypatch) -> None:
    root = tmp_path / "models"
    shutil.copytree(models_dir, root, ignore=shutil.ignore_patterns(".openvino"))
    building, built = threading.Event(), []

    def slow_build(*where: object) -> None:
        building.set()
        time.sleep(0.3)
        build(*where)
        built.append(where)

    monkeypatch.setattr(adapter_module, "import_openvino", _WithAnNpu)
    monkeypatch.setattr(adapter_module, "build", slow_build)
    at_the_start, after_a_settings_change = (OpenVinoQwen3AsrAdapter(root, _REPO) for _ in range(2))
    first = threading.Thread(target=at_the_start.load_model)
    first.start()
    assert building.wait(10)

    after_a_settings_change.load_model()
    first.join(60)

    assert at_the_start.encoder_device == after_a_settings_change.encoder_device == "NPU" and len(built) == 1


def test_compiled_files_an_older_version_left_are_deleted_even_when_read_only(models_dir, snapshot, monkeypatch) -> None:
    _on_cpu(monkeypatch)
    old = [snapshot / ".openvino" / name / "1676111272740885876.blob" for name in ("compiled-npu", "compiled-cpu")]
    for blob in old:
        blob.parent.mkdir(parents=True)
        blob.write_bytes(b"gigabytes")
        blob.chmod(stat.S_IREAD)

    OpenVinoQwen3AsrAdapter(models_dir, _REPO).load_model()

    assert not any(blob.parent.exists() for blob in old)


def test_a_drafter_changes_no_word_of_the_transcript_even_when_it_is_wrong_or_fails(engine, app_caplog) -> None:
    clip = AudioSegment(_speechlike(6.0, seed=11), 16000)
    plain = engine.transcribe(clip).text

    def failing(audio: AudioSegment) -> str:
        raise RuntimeError("phonon fell over")

    texts = []
    for drafter in (lambda audio: plain, lambda audio: "w1 w2 w3 w4 w5", lambda audio: "", failing):
        engine.drafter = drafter
        with app_caplog.at_level(logging.WARNING):
            texts.append(engine.transcribe(clip).text)

    assert texts == [plain] * 4
    assert "draft transcript failed" in app_caplog.text


class _SmallEngine(TranscriptionEngine):
    """An engine to draft with: up once *ready* is set, unless it was disposed of before, and it writes *text* for every clip."""

    def __init__(self, text: str = "w1 w2 w3 w4 w5") -> None:
        self.ready = threading.Event()
        self.asked_to_load = threading.Event()
        self.heard: list[float] = []
        self.disposed = False
        self._text = text

    def load_model(self) -> None:
        self.asked_to_load.set()
        self.ready.wait(20)
        if self.disposed:
            raise RuntimeError("disposed of while loading")

    def is_model_loaded(self) -> bool:
        return self.ready.is_set()

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        self.heard.append(audio.duration_seconds)
        return TranscriptionResult(text=self._text, language="en", language_probability=0.0, transcription_seconds=0.0)

    def dispose(self) -> None:
        self.disposed = True


def _eventually(condition, seconds: float = 10.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting"
        time.sleep(0.01)


@pytest.mark.parametrize(("guess", "passes_left"), [("all of it right", 0.25), ("all of it wrong", 1.0)])
def test_a_smaller_engine_loads_behind_qwen_on_the_npu_and_its_guess_saves_passes_without_changing_a_word(
    engine, engine_with_npu, guess, passes_left,
) -> None:
    clip = AudioSegment(_speechlike(6.0, seed=11), 16000)
    plain = engine.transcribe(clip).text
    written = plain * 36  # random weights get stuck on their first letter, which the text then has only once
    small = _SmallEngine(written) if guess == "all of it right" else _SmallEngine()
    qwen, _ = engine_with_npu(draft_engine=small)
    qwen.load_model()
    decoder = qwen._decoder._compiled

    def passes() -> int:
        before = decoder.passes
        assert qwen.transcribe(clip).text == plain != ""
        return decoder.passes - before

    without = passes()
    assert small.asked_to_load.wait(10) and small.heard == [], "dictation doesn't wait for the smaller engine"
    small.ready.set()
    _eventually(lambda: qwen.drafter is not None)

    assert passes() <= passes_left * without
    assert small.heard == [6.0] and qwen.encoder_device == "NPU"
    qwen.dispose()
    assert small.disposed


@pytest.mark.parametrize("why", ["a meeting set its own drafter", "Hindi", "the processor runs Qwen"])
def test_the_smaller_engine_is_not_loaded_where_its_guess_would_not_be_used_or_not_save_time(engine_with_npu, why) -> None:
    small = _SmallEngine()
    qwen, _ = engine_with_npu(
        draft_engine=small, language="hi" if why == "Hindi" else "en",
        refuses=(DECODER_FILENAME,) if why == "the processor runs Qwen" else (),
    )
    if why == "a meeting set its own drafter":
        qwen.drafter = lambda clip: "w1"

    qwen.load_model()

    assert not small.asked_to_load.wait(0.2)


@pytest.mark.parametrize("smaller_engine", ["is drafting", "is still loading", "belongs to a meeting"])
def test_when_qwen_has_to_leave_the_npu_the_smaller_engine_goes_unless_a_meeting_lent_it(engine_with_npu, smaller_engine) -> None:
    small = _SmallEngine()
    lent = smaller_engine == "belongs to a meeting"
    qwen, _ = engine_with_npu(draft_engine=None if lent else small)
    if lent:
        qwen.drafter = lambda clip: small.transcribe(clip).text
    qwen.load_model()
    if smaller_engine == "is drafting":
        small.ready.set()
        _eventually(lambda: qwen.drafter is not None)
    qwen._decoder._request = _Lost()

    assert qwen.transcribe(AudioSegment(_speechlike(3.0, seed=2), 16000)).text != "" and qwen.encoder_device == "CPU"
    small.ready.set()
    for thread in threading.enumerate():
        if thread.name == "drafter":
            thread.join(10)

    assert (qwen.drafter is not None, small.disposed) == (lent, not lent)


def test_the_smaller_engine_loads_with_the_first_english_clip_after_starting_in_hindi(engine_with_npu) -> None:
    small = _SmallEngine()
    qwen, _ = engine_with_npu(draft_engine=small, language="hi")
    qwen.load_model()
    clip = AudioSegment(_speechlike(2.0, seed=1), 16000)
    qwen.transcribe_prompted(clip, None, "hi")
    assert not small.asked_to_load.wait(0.2)

    qwen.transcribe_prompted(clip, None, "en")

    assert small.asked_to_load.wait(10)
    small.ready.set()
    _eventually(lambda: qwen.drafter is not None)


def test_a_smaller_engine_that_cannot_load_leaves_dictation_as_it_was(engine_with_npu, app_caplog) -> None:
    small = _SmallEngine()

    def broken() -> None:
        small.asked_to_load.set()
        raise RuntimeError("no room on the NPU")

    small.load_model = broken
    qwen, _ = engine_with_npu(draft_engine=small)
    with app_caplog.at_level(logging.WARNING):
        qwen.load_model()
        _eventually(lambda: "writes token by token" in app_caplog.text)

    assert qwen.transcribe(AudioSegment(_speechlike(3.0, seed=2), 16000)).text and qwen.drafter is None


def test_only_english_is_drafted_since_the_drafting_engine_writes_english(engine) -> None:
    asked = []
    engine.drafter = lambda audio: asked.append(audio.duration_seconds) or "w1"

    engine.transcribe_prompted(AudioSegment(_speechlike(2.0, seed=1), 16000), None, "hi")
    engine.transcribe_prompted(AudioSegment(_speechlike(2.0, seed=1), 16000), None, None)
    engine.transcribe_prompted(AudioSegment(_speechlike(2.0, seed=1), 16000), None, "en")

    assert asked == [2.0]


def test_long_audio_is_cut_at_pauses_and_each_piece_drafted_on_its_own(engine, monkeypatch) -> None:
    monkeypatch.setattr(adapter_module, "PIECE_SECONDS", 6)
    asked = []
    engine.drafter = lambda audio: asked.append(round(audio.duration_seconds)) or ""
    samples = np.concatenate([_speechlike(5.0, 1), np.zeros(8000, np.float32), _speechlike(5.0, 2), np.zeros(8000, np.float32),
                              _speechlike(4.0, 3)])

    engine.transcribe(AudioSegment(samples, 16000))

    pieces = asked[:3]  # then what is heard across the cuts
    assert len(pieces) == 3 and sum(pieces) == 15


def test_hindi_is_cut_into_pieces_short_enough_for_its_longer_answers(engine, monkeypatch) -> None:
    pieces = []
    monkeypatch.setattr(engine, "_transcribe_piece", lambda samples, *_: pieces.append(samples.size / 16000) or "w1")
    clip = AudioSegment(_speechlike(44.0, seed=5), 16000)

    engine.transcribe_prompted(clip, None, "en")
    assert len(pieces) == 1

    engine.transcribe_prompted(clip, None, "hi")
    hindi = pieces[1:]
    assert sum(hindi) == pytest.approx(44.0)
    assert max(hindi) * 17 <= adapter_module.MAX_RESPONSE_TOKENS - adapter_module.PASS_WIDTH


def test_transcribing_before_loading_or_at_the_wrong_rate_is_refused(models_dir, engine) -> None:
    from skryb.core.exceptions import TranscriptionError

    with pytest.raises(TranscriptionError, match="isn't loaded"):
        OpenVinoQwen3AsrAdapter(models_dir, _REPO).transcribe(AudioSegment(np.zeros(16000, np.float32), 16000))
    with pytest.raises(TranscriptionError, match="16000 Hz"):
        engine.transcribe(AudioSegment(np.zeros(8000, np.float32), 8000))


def test_without_an_npu_settings_learn_that_the_cpu_runs_it(engine) -> None:
    assert engine.encoder_device == "CPU"
    assert engine.device_note == "Skryb couldn't use an NPU, so your processor is doing the work."


def test_an_npu_is_compared_with_the_cpu_on_the_start_that_compiles_for_it_and_not_on_the_next(engine_with_npu) -> None:
    for expected in (2, 0):
        engine, computer = engine_with_npu()
        engine.load_model()

        assert engine.encoder_device == "NPU" and engine.device_note is None
        assert sum(device == "CPU" for _, device in computer.compiled) == expected


def test_both_graphs_run_at_full_clock_and_ahead_of_other_npu_work(engine_with_npu) -> None:
    engine, computer = engine_with_npu()
    engine.load_model()

    for graph in (ENCODER_FILENAME, DECODER_FILENAME):
        assert computer.options[graph, "NPU"].items() >= {"NPU_TURBO": "YES", "MODEL_PRIORITY": "HIGH"}.items()
    assert computer.options[DECODER_FILENAME, "NPU"].items() >= {
        "NPUW_LLM_GENERATE_HINT": "BEST_PERF",
        "NPUW_LLM_OPTIMIZE_V_TENSORS": "YES",
        "NPUW_ATTN_NO_COPY": "YES",
    }.items()


def test_intel_graphics_run_both_graphs_and_draft_and_write_what_the_cpu_writes(engine, engine_with_npu) -> None:
    clip = AudioSegment(_speechlike(5.0, seed=4), 16000)
    expected = engine.transcribe(clip).text
    small = _SmallEngine()
    small.ready.set()
    other, computer = engine_with_npu(draft_engine=small, device="GPU.1")

    other.load_model()
    _eventually(lambda: other.drafter is not None)

    assert other.encoder_device == "GPU" and other.device_note is None
    assert other.transcribe(clip).text == expected != ""
    assert {graph for graph, device in computer.compiled if device == "GPU.1"} == {ENCODER_FILENAME, DECODER_FILENAME}
    assert "NPU_TURBO" not in computer.options[DECODER_FILENAME, "GPU.1"]


_CALLED = {"NPU": "NPU", "GPU.1": "Intel graphics"}


@pytest.mark.parametrize("device", _CALLED)
@pytest.mark.parametrize(("trouble", "reason"), [
    ("refuses", IN_THE_LOGS), ("breaks_on", IN_THE_LOGS), ("flips", "Its results were wrong."),
])
def test_a_device_that_refuses_the_decoder_or_fails_or_errs_on_it_leaves_it_to_the_cpu_which_says_why(
    engine, engine_with_npu, trouble, reason, device,
) -> None:
    clip = AudioSegment(_speechlike(5.0, seed=4), 16000)
    expected = engine.transcribe(clip).text
    other, _ = engine_with_npu(**{trouble: (DECODER_FILENAME,)}, device=device)

    other.load_model()

    assert other.encoder_device == "CPU"
    assert other.device_note == f"Qwen3-ASR runs on your processor, because your {_CALLED[device]} couldn't run it. {reason}"
    assert other.transcribe(clip).text == expected != ""


def test_an_npu_that_only_goes_wrong_after_a_long_prompt_is_found_out_before_the_first_dictation(engine_with_npu) -> None:
    engine, _ = engine_with_npu(npuw=_BlankAfterALongPrompt)

    engine.load_model()

    assert engine.encoder_device == "CPU" and "Its results were wrong." in engine.device_note


def test_an_npu_that_gets_only_the_audio_encoder_wrong_keeps_the_decoder(engine_with_npu) -> None:
    engine, _ = engine_with_npu(flips=(ENCODER_FILENAME,))

    engine.load_model()

    assert engine.encoder_device == "NPU"
    assert engine.device_note == "Part of Qwen3-ASR runs on your processor."


class _Lost:
    """A compiled graph whose device has gone."""

    def create_infer_request(self) -> "_Lost":
        return self

    def reset_state(self) -> None:
        pass

    def infer(self, inputs: dict) -> None:
        raise RuntimeError("ZE_RESULT_ERROR_DEVICE_LOST")

    infer_new_request = infer


@pytest.mark.parametrize("device", _CALLED)
@pytest.mark.parametrize("lost", [ENCODER_FILENAME, DECODER_FILENAME])
def test_when_the_device_stops_working_mid_session_the_dictation_is_redone_on_the_cpu(
    engine, engine_with_npu, lost, device,
) -> None:
    clip = AudioSegment(_speechlike(5.0, seed=4), 16000)
    expected = engine.transcribe(clip).text
    other, _ = engine_with_npu(device=device)
    other.load_model()
    if lost == ENCODER_FILENAME:
        other._encoder = _Lost()
    else:
        other._decoder._request = _Lost()

    assert other.transcribe(clip).text == expected != ""
    assert other.encoder_device == "CPU"
    assert other.device_note == f"Qwen3-ASR runs on your processor, because your {_CALLED[device]} stopped working. {IN_THE_LOGS}"


def _fed_before_the_audio(engine: OpenVinoQwen3AsrAdapter, monkeypatch) -> list[list[int]]:
    """The words of every prompt from here on, as it goes to the decoder."""
    fed, words_around = [], engine._words_around

    def remembered(*about: object) -> list[list[int]]:
        fed.append(words_around(*about))
        return fed[-1]

    monkeypatch.setattr(engine, "_words_around", remembered)
    return fed


@pytest.mark.parametrize("seconds", [3.0, 44.0])
def test_a_list_of_thousands_of_names_goes_in_without_the_oldest_and_qwen_stays_on_the_npu(
    engine_with_npu, monkeypatch, seconds,
) -> None:
    engine, _ = engine_with_npu()
    engine.load_model()
    clip = AudioSegment(_speechlike(seconds, seed=4), 16000)
    # Two words each, some with a note that has a comma of its own, and some in the list twice.
    names = [f"w{i % 490} w{i // 490}" for i in range(2990)] + ["w7 w7"] * 10
    hint = hint_text([Term(name, "w1, w2" if i % 7 == 0 else "") for i, name in enumerate(names)])
    fed = _fed_before_the_audio(engine, monkeypatch)

    engine.transcribe_prompted(clip, hint, "en")

    assert engine.encoder_device == "NPU" and engine.device_note is None
    (before, after), audio = fed[-1], round(seconds * 13)
    assert MAX_PROMPT_TOKENS - 20 < len(before) + audio + len(after) <= MAX_PROMPT_TOKENS, "there is no room for one more"
    everything = engine._ids(engine._prompt(hint, "en")[0])
    first_name = everything.index(engine._ids("w0")[0])
    assert before == everything[:first_name] + everything[first_name - len(before):], "only the oldest names are missing"


def test_a_list_that_fits_goes_in_whole_and_one_endless_name_is_left_out(engine_with_npu, monkeypatch) -> None:
    engine, _ = engine_with_npu()
    engine.load_model()
    clip = AudioSegment(_speechlike(3.0, seed=4), 16000)
    fed = _fed_before_the_audio(engine, monkeypatch)
    few = hint_text([Term(f"w{i}", "w1") for i in range(50)])

    engine.transcribe_prompted(clip, few, "en")
    engine.transcribe_prompted(clip, None, "en")
    engine.transcribe_prompted(clip, hint_text([Term("w5 " * 2000)]), "en")

    whole, none, endless = fed
    assert whole[0] == engine._ids(engine._prompt(few, "en")[0])
    assert endless == none and engine.encoder_device == "NPU"


@pytest.mark.parametrize("audio_device", ["CPU", None])  # None: an engine built on this one that doesn't split the work
def test_a_failure_on_the_cpu_itself_is_passed_on(engine, audio_device) -> None:
    engine._encoder, engine._audio_device = _Lost(), audio_device

    with pytest.raises(RuntimeError, match="DEVICE_LOST"):
        engine.transcribe(AudioSegment(_speechlike(2.0, seed=4), 16000))
