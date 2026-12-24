"""Telling speakers apart on the processor: the engine against transformers' own Nemotron 3 Diarization, NVIDIA's small
file against the full-size one, and how much sound a live meeting's step gets. The model is a random one of two layers.
"""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from skryb.core.exceptions import GpuEngineError
from skryb.meetings import cpu_diarizer, diarization
from skryb.meetings.cpu_diarizer import CpuDiarizer, _Engine, _live_sizes
from skryb.meetings.cpu_diarizer_pack import FullSize, Gguf, pack
from skryb.meetings.diarization import NativeDiarizer
from skryb.meetings.models import SMALL_DIARIZER
from skryb.transcription import native_engine_dll
from skryb.transcription.cpu_pack_file import packed_once

_LAYERS = 2
_NORMS = [*(f"encoder.layers.{i}.norm{n}" for i in range(_LAYERS) for n in (1, 2)), "encoder.embed_norm", "encoder.final_norm"]
_LAYER_PARTS = [f"encoder.layers.{i}.{part}" for i in range(_LAYERS) for part in ("attn.out_proj", "ffn.net.0", "ffn.net.3")]
_IN_8_BITS = [*(f"{part}.weight" for part in _LAYER_PARTS), *(f"encoder.layers.{i}.attn.w_qkv.weight" for i in range(_LAYERS)),
              "encoder.pre_encode.proj.weight", "encoder_proj.weight"]
_HEADS = [f"{head}.{part}" for head in ("subpixel_upsample", "head.first_hidden_to_hidden", "head.single_hidden_to_spks") for part in ("weight", "bias")]
_IN_FULL = [*(f"{norm}.{part}" for norm in _NORMS for part in ("weight", "bias")), *(f"{part}.bias" for part in _LAYER_PARTS), *_HEADS,
            "encoder_proj.bias", "learnable_sil_emb"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The random model and the folder it was saved to, as a download would leave it."""
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers", minversion="5.18")
    torch.manual_seed(0)
    config = transformers.Nemotron3DiarizationConfig(
        audio_config={"hidden_size": 512, "intermediate_size": 2048, "num_hidden_layers": _LAYERS, "num_attention_heads": 8,
                      "num_key_value_heads": 8, "num_mel_bins": 128, "subsampling_factor": 8,
                      "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default", "partial_rotary_factor": 1.0}},
        head_config={"audio_hidden_size": 512, "hidden_size": 192, "num_speakers": 8, "subsampling_factor": 8},
    )
    model = transformers.Nemotron3DiarizationForAudioFrameClassification(config).eval()
    folder = tmp_path_factory.mktemp("diarizer")
    model.save_pretrained(folder)
    (folder / "processor_config.json").write_text(json.dumps({
        "feature_extractor": {"feature_size": 128, "hop_length": 160, "n_fft": 512, "preemphasis": 0.97, "sampling_rate": 16000, "win_length": 400},
        "streaming_mode": "low_latency", "streaming_modes": {"low_latency": [9, 4]},
    }), encoding="utf-8")
    return model, folder


def _write_small_file(path: Path, weights: FullSize) -> None:
    """The model as NVIDIA's converter leaves it: settings, then every tensor's place, then the tensors."""
    text = lambda words: struct.pack("<Q", len(words.encode())) + words.encode()
    settings = [
        text("general.name") + struct.pack("<I", 8) + text("Zoë's diarizer"),
        text("general.alignment") + struct.pack("<II", 4, 64),
        text("labels") + struct.pack("<IIQ", 9, 8, 2) + text("one") + text("zwei"),
        text("streaming") + struct.pack("<I?", 7, True),
        text("threshold") + struct.pack("<If", 6, 0.25),
    ]
    places, body = [], b""
    for name in [*_IN_8_BITS, *_IN_FULL]:
        array = weights[name]
        if name in _IN_8_BITS:
            blocks = array.reshape(-1, 32)
            scale = (np.abs(blocks).max(axis=1) / 127).astype("<f2")
            stored, kind = np.zeros(len(blocks), [("scale", "<f2"), ("q", "i1", 32)]), 8
            stored["scale"], stored["q"] = scale, np.rint(blocks / scale[:, None])
        else:
            stored, kind = (array.astype("<f2"), 1) if name.endswith("up.weight") else (array.astype("<f4"), 0)
        shape = array.shape[::-1]
        places.append(text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, len(body)))
        body += stored.tobytes() + bytes(-stored.nbytes % 64)
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(places), len(settings)) + b"".join(settings) + b"".join(places)
    path.write_bytes(header + bytes(-len(header) % 64) + body)


@pytest.fixture(scope="module")
def small_file(tiny, tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("small") / SMALL_DIARIZER.weights
    _write_small_file(path, FullSize(tiny[1] / "model.safetensors"))
    return path


def test_the_small_file_reads_as_the_full_size_one_within_its_rounding(tiny, small_file: Path) -> None:
    full, small = FullSize(tiny[1] / "model.safetensors"), Gguf(small_file)

    for name in [*_IN_8_BITS, *_IN_FULL]:
        expected, got = full[name], small[name]
        assert got.dtype == np.float32 and got.shape == expected.shape, name
        rounding = np.abs(expected).max() / 127 if name in _IN_8_BITS else 1e-3 * np.abs(expected).max()
        np.testing.assert_allclose(got, expected, atol=rounding, err_msg=name)


def test_a_file_that_is_no_model_is_called_damaged(tmp_path: Path) -> None:
    broken = tmp_path / "broken.gguf"
    broken.write_bytes(b"<!DOCTYPE html>" + bytes(100))

    with pytest.raises(ValueError, match="broken.gguf is damaged"):
        Gguf(broken)


@pytest.fixture(params=["avx2", "avxvnni", "avx512"])
def build(request, monkeypatch) -> Path:
    """A build this processor runs; the best one runs every lesser one but AVX-VNNI's."""
    monkeypatch.delenv("TDT_CPU_DLL", raising=False)
    level = native_engine_dll._ask_cpu_level(dll) if (dll := native_engine_dll.native_tdt_dll()) else 0
    built = native_engine_dll._CPU_BUILD_FOLDER / f"nd_cpu_{request.param}.dll"
    if not built.is_file() or request.param not in native_engine_dll._CPU_BUILDS.get(level, ()):
        pytest.skip(f"native/cpu isn't built, or this processor doesn't run {request.param}")
    return built


@pytest.mark.parametrize("rows", [1, 13, 541])
def test_the_engine_hears_the_speakers_that_transformers_hears(build: Path, tiny, tmp_path: Path, rows: int) -> None:
    torch = pytest.importorskip("torch")
    model, folder = tiny
    step = (np.random.default_rng(rows).standard_normal((rows, 512)) * 0.5).astype(np.float32)
    with torch.no_grad():
        expected = model.classifier(model.model(inputs_embeds=torch.from_numpy(step)[None]).last_hidden_state)[0].numpy()
    engine = _Engine(build, packed_once(tmp_path / "pack.bin", lambda out: pack(folder, out)), 3)

    first, again = engine.forward(step), engine.forward(step)
    engine.free()

    assert np.array_equal(first, again)
    assert first.shape == expected.shape == (rows * 8, 8)
    assert np.linalg.norm(first - expected) < 0.05 * np.linalg.norm(expected)


@pytest.mark.parametrize("finished", [False, True])
def test_a_meeting_gets_a_label_for_every_10_ms_and_its_files_can_go_afterwards(
    build: Path, tiny, small_file: Path, tmp_path: Path, monkeypatch, finished: bool,
) -> None:
    for name in ("config.json", "processor_config.json"):
        (tmp_path / name).write_bytes((tiny[1] / name).read_bytes())
    (tmp_path / small_file.name).write_bytes(small_file.read_bytes())
    monkeypatch.setattr(cpu_diarizer, "processor_engine", lambda _name: build)
    sound = np.random.default_rng(0).normal(0, 0.1, 16_000 * 50).astype(np.float32)
    diarizer = CpuDiarizer(tmp_path, finished)

    labels = [label for at in range(0, len(sound), 1_600) for label in diarizer.push(sound[at:at + 1_600], last=at + 1_600 >= len(sound))]
    diarizer.dispose()

    assert len(labels) == pytest.approx(5_000, abs=8)
    assert set(labels) <= set(range(-1, 8))
    (tmp_path / cpu_diarizer.PACK_DIRECTORY_NAME / "diarizer.bin").unlink()


def test_it_goes_on_where_a_graphics_card_failed_and_finds_the_same_speakers(build: Path, tiny, tmp_path: Path, monkeypatch) -> None:
    folder = tmp_path / "with its weights"
    folder.mkdir()
    for name in ("config.json", "processor_config.json", "model.safetensors"):
        (folder / name).write_bytes((tiny[1] / name).read_bytes())
    monkeypatch.setattr(cpu_diarizer, "processor_engine", lambda _name: build)
    sound = np.random.default_rng(0).normal(0, 0.1, 16_000 * 20).astype(np.float32)

    class Card(_Engine):
        """Hears what this processor hears, but not after *left* more steps."""

        def __init__(self, left: int) -> None:
            super().__init__(build, packed_once(tmp_path / "card.bin", lambda out: pack(folder, out)), 2)
            self.left = left

        def forward(self, step_input: np.ndarray) -> np.ndarray:
            self.left -= 1
            if self.left < 0:
                raise GpuEngineError("The native diarizer failed: hipStreamSynchronize(s): unspecified launch failure")
            return super().forward(step_input)

    def labels(steps: int) -> list[int]:
        monkeypatch.setattr(diarization, "_Engine", lambda *_given: Card(steps))
        diarizer = NativeDiarizer(folder, build)
        found = diarizer.push(sound, last=True)
        diarizer.dispose()
        return found

    assert labels(steps=12) == labels(steps=1_000)


def test_an_engine_that_was_let_go_says_so(build: Path, tiny, tmp_path: Path) -> None:
    engine = _Engine(build, packed_once(tmp_path / "pack.bin", lambda out: pack(tiny[1], out)), 1)
    engine.free()
    engine.free()

    with pytest.raises(cpu_diarizer.TranscriptionError, match="let go"):
        engine.forward(np.zeros((5, 512), np.float32))


def test_the_engine_refuses_a_file_without_a_model_in_it(build: Path, tmp_path: Path) -> None:
    empty = packed_once(tmp_path / "empty.bin", lambda out: out.tensor("unrelated", np.zeros(4)))

    with pytest.raises(OSError):
        _Engine(build, empty, 2)


@pytest.mark.parametrize(("tries", "chunk_seconds"), [
    ((0.09, 0.09, 0.09), 1.44), ((2.0, 0.14, 0.9), 1.44), ((2.0, 0.5, 0.15), 2.88), ((3.0, 3.0, 3.0), 2.88),
], ids=["fast", "fast but disturbed", "slow", "slower than the meeting"])
def test_a_slow_processor_gets_more_sound_with_every_live_step(monkeypatch, tries: tuple[float, ...], chunk_seconds: float) -> None:
    class Clock:
        def __init__(self) -> None:
            self.now, self.tries = 0.0, list(tries)

        def forward(self, step: np.ndarray) -> None:
            assert step.shape == (568, 512)
            self.now += self.tries.pop(0)

    clock = Clock()
    monkeypatch.setattr(cpu_diarizer.time, "perf_counter", lambda: clock.now)

    assert _live_sizes(clock) == {"chunk_length": round(chunk_seconds / 0.08), "chunk_right_context": 4}
