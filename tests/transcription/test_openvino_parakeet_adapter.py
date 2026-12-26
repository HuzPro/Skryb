"""Tests for the OpenVINO (NPU) Parakeet engine.

Everything here runs on the CPU with small randomly initialised modules
and fakes for OpenVINO, so it passes the same on any machine. Real
weights on a real NPU stay a manual check (scripts/check_npu.py).
"""

import importlib.util
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from skryb.core.exceptions import TranscriptionError
from skryb.downloads.failure import IN_THE_LOGS
from skryb.recording.audio_segment import AudioSegment
from skryb.transcription import openvino_parakeet_adapter
from skryb.transcription.engine import TranscriptionEngine
from skryb.transcription.openvino_parakeet_adapter import (
    BUCKET_FRAMES,
    FIRST_BUCKET_FRAMES,
    CompiledEncoder,
    compile_length,
    split_at_pauses,
)
from skryb.transcription.result import TranscriptionResult


_RATE = 16_000
_LONGEST = 30 * _RATE


@pytest.fixture(autouse=True)
def no_load_outlives_its_test(monkeypatch) -> Iterator[None]:
    """One that did would go on with the real functions once *monkeypatch* has put them back."""
    yield
    for thread in threading.enumerate():
        if thread.name in ("npu-bring-up", "cpu-stand-in"):
            thread.join(10)


class TestSplittingLongAudio:
    def test_audio_up_to_the_limit_stays_whole(self) -> None:
        samples = np.random.default_rng(1).normal(0, 0.1, _LONGEST).astype(np.float32)

        assert [len(p) for p in split_at_pauses(samples, _LONGEST)] == [_LONGEST]

    def test_one_sample_over_the_limit_makes_two_pieces(self) -> None:
        samples = np.random.default_rng(2).normal(0, 0.1, _LONGEST + 1).astype(np.float32)

        pieces = split_at_pauses(samples, _LONGEST)

        assert len(pieces) == 2
        assert np.array_equal(np.concatenate(pieces), samples)

    def test_long_dictation_is_cut_in_its_pauses(self) -> None:
        samples = np.random.default_rng(3).normal(0, 0.1, 70 * _RATE).astype(np.float32)
        samples[27 * _RATE:int(27.3 * _RATE)] = 0.0
        samples[54 * _RATE:int(54.3 * _RATE)] = 0.0

        pieces = split_at_pauses(samples, _LONGEST)
        cuts = np.cumsum([len(p) for p in pieces])[:-1] / _RATE

        assert len(pieces) == 3
        assert 27.0 <= cuts[0] <= 27.3
        assert 54.0 <= cuts[1] <= 54.3
        assert np.array_equal(np.concatenate(pieces), samples)

    def test_seven_minutes_without_a_pause_is_cut_at_the_limit_and_loses_nothing(self) -> None:
        samples = np.random.default_rng(4).normal(0, 0.1, 408 * _RATE).astype(np.float32)

        pieces = split_at_pauses(samples, _LONGEST)

        assert all(0 < len(p) <= _LONGEST for p in pieces)
        assert len(pieces) >= 14
        assert np.array_equal(np.concatenate(pieces), samples)

    def test_empty_audio_has_no_pieces(self) -> None:
        assert split_at_pauses(np.zeros(0, np.float32), _LONGEST) == []


class _FakeCompiled:
    def __init__(self, device: str = "NPU", frames_out_per_in: int = 8, value: float = 1.0) -> None:
        self.calls: list[tuple[tuple[int, ...], int]] = []
        self.device = device
        self.broken: str | None = None
        self._ratio = frames_out_per_in
        self._value = value

    def __call__(self, inputs: list[np.ndarray]) -> list[np.ndarray]:
        if self.broken:
            raise RuntimeError(self.broken)
        features, length = inputs
        self.calls.append((features.shape, int(length[0])))
        assert not features[..., int(length[0]):].any(), "padding must be zeros"
        frames = features.shape[-1] // self._ratio + 1
        real = (int(length[0]) - 1) // self._ratio + 1
        return [np.full((1, frames, 4), self._value, np.float32), np.array([real], np.int64)]

    def get_property(self, name: str) -> str | list[str]:
        assert name == "EXECUTION_DEVICES"
        # As the real plugins answer: the NPU's a bare string, the others a list, and graphics are always numbered.
        return self.device if self.device == "NPU" else ["GPU.0" if self.device == "GPU" else self.device]


class TestFixedLengths:
    def test_features_are_padded_to_the_shortest_length_that_fits(self) -> None:
        short, long = _FakeCompiled(), _FakeCompiled()
        encoder = CompiledEncoder({FIRST_BUCKET_FRAMES: short, max(BUCKET_FRAMES): long})

        encoded = encoder(np.ones((1, 128, 541), np.float32))

        assert short.calls == [((1, 128, 1024), 541)]
        assert long.calls == []
        assert encoded.shape == (68, 4)

    def test_a_clip_exactly_at_a_length_is_not_padded_further(self) -> None:
        short, long = _FakeCompiled(), _FakeCompiled()
        encoder = CompiledEncoder({FIRST_BUCKET_FRAMES: short, max(BUCKET_FRAMES): long})

        encoder(np.ones((1, 128, 1024), np.float32))

        assert short.calls == [((1, 128, 1024), 1024)]

    def test_a_clip_longer_than_every_length_is_refused(self) -> None:
        encoder = CompiledEncoder({FIRST_BUCKET_FRAMES: _FakeCompiled()})

        with pytest.raises(TranscriptionError):
            encoder(np.ones((1, 128, 1025), np.float32))

    def test_a_device_that_takes_any_length_gets_the_clip_unpadded(self) -> None:
        any_length = _FakeCompiled("CPU")

        CompiledEncoder({0: any_length})(np.ones((1, 128, 77), np.float32))

        assert any_length.calls == [((1, 128, 77), 77)]

    def test_the_device_shown_is_the_one_openvino_says_the_graph_runs_on(self) -> None:
        assert CompiledEncoder({FIRST_BUCKET_FRAMES: _FakeCompiled("NPU")}).device == "NPU"
        assert CompiledEncoder({0: _FakeCompiled("CPU")}).device == "CPU"
        assert CompiledEncoder({FIRST_BUCKET_FRAMES: _FakeCompiled("GPU.1")}).device == "GPU"

    def test_a_length_added_later_takes_the_audio_that_no_longer_has_to_be_cut(self) -> None:
        encoder = CompiledEncoder({FIRST_BUCKET_FRAMES: _FakeCompiled()})
        assert encoder.longest_samples == 1023 * 160, "10.23 s: the most audio whose features fit 1024 frames"

        encoder.add(max(BUCKET_FRAMES), _FakeCompiled())

        assert encoder.longest_samples == 2047 * 160, "20.47 s"
        assert encoder.length_count == 2


class _HonestCompiled(_FakeCompiled):
    """Encodes what it hears: every eighth feature frame, a little rounded on anything but the CPU."""

    def __call__(self, inputs: list[np.ndarray]) -> list[np.ndarray]:
        real = super().__call__(inputs)[1]
        heard = inputs[0][:, :4, ::8].transpose(0, 2, 1)
        return [heard if self.device == "CPU" else np.round(heard, 1), real]


class _WrongCompiled(_FakeCompiled):
    """A miscompiled encoder: finite numbers that have nothing to do with the audio."""

    def __call__(self, inputs: list[np.ndarray]) -> list[np.ndarray]:
        encoded, real = super().__call__(inputs)
        return [np.random.default_rng(1).standard_normal(encoded.shape).astype(np.float32), real]


class _FailsOnPadding(_HonestCompiled):
    """A device that runs a full length and breaks down on a shorter clip padded up to it."""

    def __call__(self, inputs: list[np.ndarray]) -> list[np.ndarray]:
        if inputs[1][0] < inputs[0].shape[-1]:
            raise RuntimeError("ZE_RESULT_ERROR_DEVICE_LOST")
        return super().__call__(inputs)


class _FakeModel:
    def __init__(self, frames: int = 0) -> None:
        self.frames = frames

    def clone(self) -> "_FakeModel":
        return _FakeModel(self.frames)


@pytest.fixture(autouse=True)
def fake_models_take_a_length(monkeypatch) -> None:
    """The real step is tested on a real graph, in test_openvino_parakeet_graph."""
    monkeypatch.setattr(openvino_parakeet_adapter, "at_length", lambda model, frames: _FakeModel(frames))


class _FakeCore:
    """OpenVINO's Core, compiling instantly unless told how long each length takes."""

    def __init__(
        self, behaviour: dict[str, str], *, seconds: float = 0.0, first_seconds: float | None = None,
        rest_gate: threading.Event | None = None, new_driver: bool = False,
    ) -> None:
        self._behaviour = behaviour
        self._new_driver = new_driver
        self.available_devices = list(behaviour)
        self.compiled: list[tuple[str, int]] = []
        self.configs: list[dict] = []
        self.compared_on_cpu = 0
        self._seconds = seconds
        self._first_seconds = seconds if first_seconds is None else first_seconds
        self._rest_gate = rest_gate
        self._lock = threading.Lock()

    def read_model(self, path: str) -> _FakeModel:
        return _FakeModel()

    def get_property(self, device: str, name: str) -> object:
        """Any graphics here are an Iris Xe."""
        return {"DEVICE_ARCHITECTURE": "GPU: vendor=0x8086 arch=v12.0.0", "DEVICE_TYPE": "Type.INTEGRATED",
                "GPU_EXECUTION_UNITS_COUNT": 96}[name]

    def compile_model(self, model: _FakeModel, device: str, config: dict) -> _FakeCompiled:
        if device == "CPU" and "CACHE_DIR" not in config:
            self.compared_on_cpu += 1
            return _HonestCompiled(device)
        assert config["CACHE_DIR"].endswith("compiled-lengths")
        frames = model.frames
        first = frames == FIRST_BUCKET_FRAMES
        if not first and self._rest_gate is not None:
            self._rest_gate.wait(10)
        time.sleep(self._first_seconds if first else self._seconds)
        with self._lock:
            self.compiled.append((device, frames))
            self.configs.append(config)
        behaviour = self._behaviour[device]
        if behaviour.endswith(" folded"):
            behaviour = behaviour.removesuffix(" folded") if "NPUW_FOLD" in config else "ok"
        elif behaviour.endswith(" whole"):
            behaviour = behaviour.removesuffix(" whole") if "NPUW_FOLD" not in config else "ok"
        if behaviour == "refuse" or behaviour == f"refuse {frames}":
            raise RuntimeError(f"{device} cannot compile this graph")
        # The real one saves what it compiled, and over a file it can't open, such as after a driver update. The
        # engine's note about the comparison goes by the file's time.
        saved = Path(config["CACHE_DIR"]) / f"{config['CACHE_BLOB_ID']}.blob"
        saved.parent.mkdir(parents=True, exist_ok=True)
        if self._new_driver or not saved.exists():
            when = saved.stat().st_mtime_ns + 1_000_000 if saved.exists() else time.time_ns()
            saved.write_bytes(b"compiled")
            os.utime(saved, ns=(when, when))
        if behaviour == "nan":
            return _FakeCompiled(device, value=np.nan)
        return {"wrong": _WrongCompiled, "fails on padding": _FailsOnPadding}.get(behaviour, _HonestCompiled)(device)


class _FakeOpenVino:
    def __init__(self, core: _FakeCore) -> None:
        self.core = core

    def Core(self) -> _FakeCore:  # noqa: N802 (OpenVINO's name)
        return self.core


def _graph_file(folder: Path) -> Path:
    """The encoder's two files, as far as an engine on a fake OpenVINO looks at them."""
    path = folder / "parakeet-encoder.xml"
    if not path.exists():
        path.write_text("ir")
        path.with_suffix(".bin").write_bytes(b"weights")
    return path


class TestCompilingOneLength:
    def test_the_npu_gets_the_whole_encoder_by_default_and_folded_with_dq_as_fallback(self, engine_on) -> None:
        core = _FakeCore({"NPU": "ok", "CPU": "ok"})
        engine, _, _ = engine_on(core)

        engine.load_model()
        _eventually(lambda: engine.lengths_up == len(BUCKET_FRAMES))

        assert all("NPUW_FOLD" not in config for config in core.configs)

    def test_persistent_infer_request_is_reused_and_clears_stale_tail_frames(self) -> None:
        class _FakeTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self.data = arr

        class _FakeRequest:
            def __init__(self, size: int) -> None:
                self.in0 = _FakeTensor(np.zeros((1, 128, size), np.float32))
                self.in1 = _FakeTensor(np.zeros((1,), np.int64))
                self.out0 = _FakeTensor(np.zeros((1, size // 8 + 1, 4), np.float32))
                self.out1 = _FakeTensor(np.zeros((1,), np.int64))
                self.infer_calls = 0

            def get_input_tensor(self, idx: int) -> _FakeTensor:
                return self.in0 if idx == 0 else self.in1

            def get_output_tensor(self, idx: int) -> _FakeTensor:
                return self.out0 if idx == 0 else self.out1

            def infer(self) -> None:
                self.infer_calls += 1
                n = int(self.in1.data[0])
                assert not self.in0.data[..., n:].any(), "stale tail frames must be zeroed"
                self.out1.data[0] = (n - 1) // 8 + 1
                self.out0.data[0, :int(self.out1.data[0])] = 1.0

        class _RequestCompiled(_FakeCompiled):
            def __init__(self) -> None:
                super().__init__("NPU")
                self.requests_created = 0
                self.req: _FakeRequest | None = None

            def create_infer_request(self) -> _FakeRequest:
                self.requests_created += 1
                self.req = _FakeRequest(512)
                return self.req

        comp = _RequestCompiled()
        encoder = CompiledEncoder({512: comp})
        out1 = encoder(np.ones((1, 128, 400), np.float32))
        out2 = encoder(np.ones((1, 128, 120), np.float32))

        assert comp.requests_created == 1
        assert comp.req is not None and comp.req.infer_calls == 2
        assert out1.shape == (50, 4) and out2.shape == (15, 4)

    def test_the_npu_gets_the_length_baked_in_at_full_clock_and_high_priority(self, tmp_path) -> None:
        core = _FakeCore({"NPU": "ok"})

        compile_length(core, _FakeModel(), _graph_file(tmp_path), "NPU", FIRST_BUCKET_FRAMES)

        assert core.compiled == [("NPU", 1024)]
        assert core.configs[0]["NPU_TURBO"] == "YES" and core.configs[0]["MODEL_PRIORITY"] == "HIGH"

    def test_the_cpu_takes_any_length_and_is_left_at_its_own_settings(self, tmp_path) -> None:
        core = _FakeCore({"CPU": "ok"})

        compile_length(core, _FakeModel(), _graph_file(tmp_path), "CPU", 0)

        assert core.compiled == [("CPU", 0)]
        assert "NPU_TURBO" not in core.configs[0] and "MODEL_PRIORITY" not in core.configs[0]

    def test_a_device_that_overflows_to_nan_is_refused(self, tmp_path) -> None:
        core = _FakeCore({"NPU": "nan"})

        with pytest.raises(RuntimeError, match="non-finite"):
            compile_length(core, _FakeModel(), _graph_file(tmp_path), "NPU", FIRST_BUCKET_FRAMES)

    @pytest.mark.parametrize(("trouble", "why"), [
        ("wrong", "Its results were wrong"), ("fails on padding", "DEVICE_LOST"),
    ])
    def test_a_device_that_fails_on_a_padded_clip_or_computes_something_else_than_the_cpu_is_refused(
        self, tmp_path, trouble: str, why: str,
    ) -> None:
        with pytest.raises(RuntimeError, match=why):
            compile_length(_FakeCore({"NPU": trouble}), _FakeModel(), _graph_file(tmp_path), "NPU", FIRST_BUCKET_FRAMES)

    def test_a_length_is_compared_with_the_cpu_on_the_start_that_compiles_it_and_not_on_later_ones(self, tmp_path) -> None:
        core, ir_path = _FakeCore({"NPU": "ok"}), _graph_file(tmp_path)

        for _ in range(3):
            compile_length(core, _FakeModel(), ir_path, "NPU", FIRST_BUCKET_FRAMES)

        assert core.compared_on_cpu == 1


@pytest.mark.skipif(importlib.util.find_spec("openvino") is None, reason="openvino is not installed")
def test_openvinos_model_converter_which_reports_usage_to_google_never_loads() -> None:
    code = (
        "import sys\n"
        "from skryb.transcription.openvino_parakeet_adapter import import_openvino\n"
        "import_openvino().Core()\n"
        "print([name for name, module in sys.modules.items() if module and ('.ovc' in name or 'telemetry' in name)])\n"
    )

    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True,
    )

    assert completed.stdout.strip() == "[]"


class TestDeletingACacheFolder:
    def test_a_read_only_cache_folder_is_deleted_whole(self, tmp_path) -> None:
        import stat

        from skryb.transcription.openvino_parakeet_adapter import delete_cache_directory

        cache = tmp_path / "compiled"
        (cache / "nested").mkdir(parents=True)
        for blob in (cache / "123.blob", cache / "nested" / "456.blob"):
            blob.write_bytes(b"blob")
            os.chmod(blob, stat.S_IREAD)

        delete_cache_directory(cache)

        assert not cache.exists()

    def test_a_missing_cache_folder_is_fine(self, tmp_path) -> None:
        from skryb.transcription.openvino_parakeet_adapter import delete_cache_directory

        delete_cache_directory(tmp_path / "compiled")


def test_numpys_blas_threads_can_be_lowered_and_put_back() -> None:
    from skryb.transcription.openvino_parakeet_adapter import set_numpy_blas_threads

    before = set_numpy_blas_threads(1)
    if before is None:
        pytest.skip("this NumPy build has no reachable OpenBLAS")
    try:
        assert set_numpy_blas_threads(before) == 1
    finally:
        set_numpy_blas_threads(before)



class _FakeStandIn(TranscriptionEngine):
    """Phonon's CPU engine: loads in a moment, and refuses any use after it is disposed."""

    def __init__(self, events: list[str], load_seconds: float = 0.0) -> None:
        self._events = events
        self._load_seconds = load_seconds
        self.loaded = False
        self.disposed = False

    def load_model(self) -> None:
        self._events.append("stand-in loaded")
        time.sleep(self._load_seconds)
        self.loaded = True

    def is_model_loaded(self) -> bool:
        return self.loaded and not self.disposed

    def transcribe(self, audio: AudioSegment) -> TranscriptionResult:
        assert not self.disposed, "a disposed stand-in was asked to transcribe"
        return TranscriptionResult(text="from the cpu engine", language="en", language_probability=0.0, transcription_seconds=0.0)

    def dispose(self) -> None:
        self.disposed = True


class _BrokenStandIn(_FakeStandIn):
    def load_model(self) -> None:
        raise TranscriptionError("The model is damaged.")


class _Tokenizer:
    def DecodeIds(self, ids: list[int]) -> str:  # noqa: N802 (SentencePiece's name)
        return "from openvino"


    def GetPieceSize(self) -> int:  # noqa: N802
        return 3

    def IdToPiece(self, index: int) -> str:  # noqa: N802
        return "abc"[index]


class _Decoder:
    def decode(self, encoded: np.ndarray) -> list[int]:
        return [1, 2, 3]


class _ListeningDecoder(_Decoder):
    names: tuple[str, ...] = ()

    def set_names(self, names: list[str], pieces: list[str]) -> None:
        assert pieces == ["a", "b", "c"]
        self.names = tuple(names)


def _eventually(condition, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting"
        time.sleep(0.01)


def _speech(seconds: float) -> AudioSegment:
    samples = np.random.default_rng(int(seconds * 10)).normal(0, 0.1, int(seconds * _RATE)).astype(np.float32)
    return AudioSegment(data=samples, sample_rate=_RATE)


@pytest.fixture
def engine_on(tmp_path, monkeypatch):
    """An adapter wired to a fake OpenVINO core and a fake Phonon CPU engine."""
    from skryb.transcription import openvino_parakeet_adapter as adapter

    events: list[str] = []
    made: list[_FakeStandIn] = []
    export_dir = tmp_path / ".openvino"
    export_dir.mkdir()
    # A busy test machine must not make the NPU look slow, or the stand-in takes the first dictations.
    monkeypatch.setattr(adapter, "NPU_STARTUP_SECONDS", 60.0)

    def build(
        core: _FakeCore, *, converted: bool = True, cpu_engine: bool = True, stand_in_seconds: float = 0.0,
        lengths: tuple[int, ...] = BUCKET_FRAMES,
    ):
        if converted:
            _graph_file(export_dir)

        def converted_once(self, openvino):
            events.append("conversion started")
            return _graph_file(export_dir), export_dir / "decoder.npz"

        def cpu(self):
            if not cpu_engine:
                return None
            made.append(_FakeStandIn(events, stand_in_seconds))
            return made[-1]

        monkeypatch.setattr(adapter, "import_openvino", lambda: _FakeOpenVino(core))
        monkeypatch.setattr(adapter, "_wake_npu", lambda openvino, core, cache_dir: None if "NPU" in core.available_devices else "no NPU device")
        monkeypatch.setattr(adapter.OpenVinoParakeetAdapter, "_export_dir", lambda self: export_dir)
        monkeypatch.setattr(adapter.OpenVinoParakeetAdapter, "_converted_once", converted_once)
        monkeypatch.setattr(adapter.OpenVinoParakeetAdapter, "_cpu_engine", cpu)
        monkeypatch.setattr(adapter, "_load_decoder", lambda openvino, path: _Decoder())
        monkeypatch.setattr(adapter, "bundled_tokenizer", _Tokenizer)
        monkeypatch.setattr(adapter, "set_numpy_blas_threads", lambda count: None)
        engine = adapter.OpenVinoParakeetAdapter(tmp_path, "FermionResearch/Phonon-2.5-English", lengths)
        return engine, events, made

    return build


@pytest.fixture
def quick_startup(monkeypatch):
    from skryb.transcription import openvino_parakeet_adapter as adapter

    monkeypatch.setattr(adapter, "NPU_STARTUP_SECONDS", 0.1)


class TestStartingUp:
    def test_a_prepared_model_takes_dictation_on_the_npu_in_under_a_second_without_the_cpu_engine(self, engine_on) -> None:
        engine, events, made = engine_on(_FakeCore({"NPU": "ok", "CPU": "ok"}, seconds=0.05))

        started = time.monotonic()
        engine.load_model()

        assert time.monotonic() - started < 1.0
        assert engine.encoder_device == "NPU" and engine.device_note is None
        assert made == []
        assert engine.transcribe(_speech(3)).text == "from openvino"

    def test_the_10_second_length_comes_up_first_and_the_remaining_lengths_behind_it(self, engine_on) -> None:
        core = _FakeCore({"NPU": "ok", "CPU": "ok"})
        engine, _, _ = engine_on(core)

        engine.load_model()
        _eventually(lambda: engine.lengths_up == len(BUCKET_FRAMES))

        assert core.compiled[0] == ("NPU", FIRST_BUCKET_FRAMES)
        assert sorted(frames for _, frames in core.compiled) == list(BUCKET_FRAMES)

    def test_an_engine_asked_for_one_length_brings_up_only_that_one_and_cuts_longer_audio_to_fit(self, engine_on) -> None:
        core = _FakeCore({"NPU": "ok", "CPU": "ok"})
        engine, _, _ = engine_on(core, lengths=(FIRST_BUCKET_FRAMES,))

        engine.load_model()
        _eventually(lambda: engine._npu_settled)

        assert core.compiled == [("NPU", FIRST_BUCKET_FRAMES)] and engine.lengths_up == 1
        assert engine.transcribe(_speech(25)).text.count("from openvino") >= 3

    def test_while_the_npu_compiles_from_scratch_the_cpu_engine_takes_dictation_then_hands_over(
        self, engine_on, quick_startup,
    ) -> None:
        core = _FakeCore({"NPU": "ok", "CPU": "ok"}, seconds=0.05, first_seconds=0.4)
        engine, _, made = engine_on(core)

        engine.load_model()

        assert engine.encoder_device == "CPU" and "Getting your NPU ready" in engine.device_note
        assert engine.transcribe(_speech(3)).text == "from the cpu engine"
        _eventually(lambda: engine.encoder_device == "NPU")
        assert len(core.compiled) == len(BUCKET_FRAMES), "the NPU takes over only once every length is up"
        assert made[0].disposed and engine.device_note is None
        assert engine.transcribe(_speech(3)).text == "from openvino"

    def test_a_cpu_engine_still_loading_never_holds_up_an_npu_that_is_up_first(self, engine_on, quick_startup) -> None:
        engine, _, made = engine_on(_FakeCore({"NPU": "ok", "CPU": "ok"}, first_seconds=0.3), stand_in_seconds=1.5)

        started = time.monotonic()
        engine.load_model()

        assert time.monotonic() - started < 1.0
        assert engine.encoder_device == "NPU"
        _eventually(lambda: made and made[0].disposed)

    def test_a_model_not_converted_yet_loads_the_cpu_engine_before_the_conversion_starts(self, engine_on) -> None:
        engine, events, _ = engine_on(_FakeCore({"NPU": "ok", "CPU": "ok"}), converted=False)

        engine.load_model()
        _eventually(lambda: "conversion started" in events)

        assert events.index("stand-in loaded") < events.index("conversion started")

    def test_parakeet_ultra_has_no_cpu_engine_here_so_it_waits_for_the_npu(self, engine_on, quick_startup) -> None:
        engine, _, made = engine_on(_FakeCore({"NPU": "ok", "CPU": "ok"}, first_seconds=0.4), cpu_engine=False)

        engine.load_model()

        assert engine.encoder_device == "NPU" and made == []

    @pytest.mark.parametrize(("files", "has_a_dll", "stands_in"), [
        ({"config.json": b"{}", "phonon-2.5-en.bps.tar.zst": b"packed"}, True, True),
        ({"config.json": b"{}", "phonon-2.5-en.bps.tar.zst": b"packed"}, False, False),
        ({"config.json": b"{}", "model.safetensors": b"weights"}, True, False),
    ])
    def test_the_processors_engine_stands_in_for_phonon_where_it_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, bytes], has_a_dll: bool, stands_in: bool,
    ) -> None:
        from skryb.transcription import openvino_parakeet_adapter as adapter
        from skryb.transcription.cpu_parakeet_adapter import CpuParakeetAdapter

        repo = tmp_path / "models--example--parakeet"
        (repo / "snapshots" / "abc").mkdir(parents=True)
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text("abc")
        for name, content in files.items():
            (repo / "snapshots" / "abc" / name).write_bytes(content)
        monkeypatch.setattr(adapter, "native_cpu_dll", lambda engine: Path(f"{engine}_cpu.dll") if has_a_dll else None)

        engine = adapter.OpenVinoParakeetAdapter(tmp_path, "example/parakeet")._cpu_engine()

        assert isinstance(engine, CpuParakeetAdapter) if stands_in else engine is None

    def test_a_cpu_engine_that_fails_to_load_still_leaves_the_npu_to_come_up(self, engine_on, quick_startup) -> None:
        engine, _, made = engine_on(_FakeCore({"NPU": "ok", "CPU": "ok"}, first_seconds=0.4))
        engine._cpu_engine = lambda: _BrokenStandIn([])

        engine.load_model()

        assert engine.encoder_device == "NPU"

    def test_disposing_during_the_bring_up_keeps_the_npu_from_going_live_afterwards_and_ends_it_early(
        self, engine_on, quick_startup,
    ) -> None:
        core = _FakeCore({"NPU": "ok", "CPU": "ok"}, seconds=0.05, first_seconds=0.3)
        engine, _, made = engine_on(core)
        engine.load_model()

        engine.dispose()
        _eventually(lambda: engine._npu_settled)

        assert not engine.is_model_loaded() and made[0].disposed
        assert core.compiled == [("NPU", FIRST_BUCKET_FRAMES)]
        assert engine._failure is None


class TestTidyingUp:
    @pytest.mark.parametrize("devices", [{"NPU": "ok", "CPU": "ok"}, {"CPU": "ok"}])
    def test_what_older_versions_and_a_cut_short_conversion_left_is_deleted_once_the_model_is_up(
        self, engine_on, tmp_path, devices,
    ) -> None:
        import stat

        engine, _, _ = engine_on(_FakeCore(devices))
        export_dir = tmp_path / ".openvino"
        old = [export_dir / name for name in ("compiled", "compiled-int8", "compiled-npu")]
        for folder in old:
            folder.mkdir()
            blob = folder / "1676111272740885876.blob"
            blob.write_bytes(b"0.10 blob")
            os.chmod(blob, stat.S_IREAD)
        for name in ("encoder.xml", "encoder.bin", "encoder-int8.xml", "encoder-int8.bin",
                     "parakeet-encoder.partial.bin", "parakeet-encoder.partial.xml", "decoder.npz.partial.npz"):
            (export_dir / name).write_bytes(b"old or staged")
        (export_dir / "decoder.npz").write_bytes(b"still read")

        engine.load_model()

        _eventually(lambda: sorted(path.name for path in export_dir.iterdir() if path.name != "compiled-lengths")
                    == ["decoder.npz", "parakeet-encoder.bin", "parakeet-encoder.xml"])


class TestWhenTheNpuWillNotRunIt:
    def test_an_npu_that_refuses_the_model_hands_it_to_the_cpu_and_says_why(self, engine_on) -> None:
        engine, _, _ = engine_on(_FakeCore({"NPU": "refuse", "CPU": "ok"}))

        engine.load_model()

        assert engine.encoder_device == "CPU"
        assert engine.device_note == f"Your NPU couldn't run the model, so your processor took over. {IN_THE_LOGS}"
        assert engine.transcribe(_speech(3)).text == "from openvino"

    @pytest.mark.parametrize("trouble", ["refuse whole", "wrong whole", "nan whole"])
    def test_an_npu_that_wont_run_the_whole_encoder_runs_it_folded_with_dq_and_later_starts_go_straight_to_that(
        self, engine_on, trouble: str,
    ) -> None:
        folded = []
        dq_flags = []
        for _ in range(2):
            core = _FakeCore({"NPU": trouble, "CPU": "ok"})
            engine, _, _ = engine_on(core)
            engine.load_model()
            _eventually(lambda: engine.lengths_up == len(BUCKET_FRAMES))
            assert engine.encoder_device == "NPU" and engine.device_note is None
            folded.append(["NPUW_FOLD" in config for config in core.configs])
            dq_flags.append([config.get("NPUW_DQ") for config in core.configs if "NPUW_FOLD" in config])

        all_folded = [True] * len(BUCKET_FRAMES)
        assert folded == [[False, *all_folded], all_folded]
        assert dq_flags == [["YES"] * len(BUCKET_FRAMES)] * 2

    @pytest.mark.parametrize(("devices", "ends_up_on"), [
        ({"NPU": "wrong whole", "GPU": "ok", "CPU": "ok"}, "NPU"),
        ({"NPU": "wrong", "GPU": "ok", "CPU": "ok"}, "GPU"),
        ({"NPU": "wrong", "CPU": "ok"}, "CPU"),
    ])
    def test_a_driver_update_that_breaks_the_npu_never_gets_to_write_a_word_and_the_next_best_way_takes_over(
        self, engine_on, monkeypatch, devices: dict[str, str], ends_up_on: str,
    ) -> None:
        before, _, _ = engine_on(_FakeCore({"NPU": "ok", "CPU": "ok"}))
        before.load_model()
        _eventually(lambda: before._npu_settled)
        after, _, _ = engine_on(_FakeCore(devices, new_driver=True))
        live, go_live = [], after._go_live
        monkeypatch.setattr(after, "_go_live", lambda npu, **how: live.append(npu) or go_live(npu, **how))

        after.load_model()
        _eventually(lambda: after._npu_settled)

        assert after.encoder_device == ends_up_on
        taken = [compiled for npu in live for compiled in npu._encoder._compiled_by_frames.values()]
        assert taken and not any(isinstance(compiled, _WrongCompiled) for compiled in taken)

    def test_an_npu_that_overflows_to_nan_hands_the_model_to_the_cpu(self, engine_on) -> None:
        engine, _, _ = engine_on(_FakeCore({"NPU": "nan", "CPU": "ok"}))

        engine.load_model()
        _eventually(lambda: engine.encoder_device == "CPU")

        assert engine.device_note == f"Your NPU couldn't run the model, so your processor took over. {IN_THE_LOGS}"
        assert engine.transcribe(_speech(3)).text == "from openvino"

    def test_an_npu_that_gives_wrong_numbers_hands_the_model_to_the_cpu_and_says_why(self, engine_on) -> None:
        engine, _, _ = engine_on(_FakeCore({"NPU": "wrong", "CPU": "ok"}))

        engine.load_model()

        assert engine.encoder_device == "CPU"
        assert "Its results were wrong." in engine.device_note
        assert engine.transcribe(_speech(3)).text == "from openvino"

    def test_a_computer_without_an_npu_runs_on_the_cpu_and_says_so(self, engine_on) -> None:
        engine, _, _ = engine_on(_FakeCore({"CPU": "ok"}))

        engine.load_model()

        assert engine.encoder_device == "CPU" and engine.device_note == "Skryb couldn't use an NPU, so your processor is doing the work."

    def test_a_length_the_npu_refuses_is_left_out_and_longer_audio_is_cut_to_fit_the_rest(self, engine_on) -> None:
        core = _FakeCore({"NPU": f"refuse {max(BUCKET_FRAMES)}", "CPU": "ok"})
        engine, _, _ = engine_on(core)

        engine.load_model()
        _eventually(lambda: len(core.compiled) == len(BUCKET_FRAMES))

        assert engine.encoder_device == "NPU"
        assert engine.transcribe(_speech(18)).text.count("from openvino") == 2

    def test_when_no_device_can_run_it_the_load_fails_with_the_reason(self, engine_on) -> None:
        engine, _, _ = engine_on(_FakeCore({"NPU": "refuse", "CPU": "refuse"}), cpu_engine=False)

        with pytest.raises(RuntimeError, match="CPU cannot compile"):
            engine.load_model()

    def test_when_the_npu_stops_working_mid_session_the_dictation_is_redone_on_the_cpu(self, engine_on) -> None:
        core = _FakeCore({"NPU": "ok", "CPU": "ok"})
        engine, _, _ = engine_on(core)
        engine.load_model()
        _eventually(lambda: len(engine._model._encoder._compiled_by_frames) == len(BUCKET_FRAMES))
        for compiled in engine._model._encoder._compiled_by_frames.values():
            compiled.broken = "ZE_RESULT_ERROR_DEVICE_LOST"

        result = engine.transcribe(_speech(3))

        assert result.text == "from openvino"
        assert engine.encoder_device == "CPU"
        assert engine.device_note == f"Your NPU stopped working, so your processor took over. {IN_THE_LOGS}"

    def test_a_name_taken_off_the_list_is_forgotten_after_the_move_to_the_cpu_too(self, engine_on, monkeypatch) -> None:
        engine, _, _ = engine_on(_FakeCore({"NPU": "ok", "CPU": "ok"}))
        decoder = _ListeningDecoder()
        monkeypatch.setattr("skryb.transcription.openvino_parakeet_adapter._load_decoder", lambda openvino, path: decoder)
        engine.load_model()
        engine.set_hotwords(["Ngozi", "Zoe"])
        heard = decoder.names
        for compiled in engine._model._encoder._compiled_by_frames.values():
            compiled.broken = "ZE_RESULT_ERROR_DEVICE_LOST"
        engine.transcribe(_speech(3))

        engine.set_hotwords([])

        assert (heard, decoder.names) == (("Ngozi", "Zoe"), ())

    def test_a_background_npu_finish_never_reverts_a_mid_session_cpu_fallback(self, engine_on) -> None:
        gate = threading.Event()
        core = _FakeCore({"NPU": "ok", "CPU": "ok"}, rest_gate=gate)
        engine, _, _ = engine_on(core)
        engine.load_model()
        for compiled in engine._model._encoder._compiled_by_frames.values():
            compiled.broken = "ZE_RESULT_ERROR_DEVICE_LOST"

        result = engine.transcribe(_speech(3))
        gate.set()
        _eventually(lambda: engine._npu_settled)

        assert result.text == "from openvino"
        assert engine.encoder_device == "CPU"


class TestIntelGraphics:
    @pytest.mark.parametrize("name", ["GPU", "GPU.1"])
    def test_without_an_npu_they_run_the_encoder_at_the_same_lengths_compared_once_with_the_cpu(
        self, engine_on, name: str,
    ) -> None:
        for compared in (len(BUCKET_FRAMES), 0):
            core = _FakeCore({name: "ok", "CPU": "ok"})
            engine, _, _ = engine_on(core)

            engine.load_model()
            _eventually(lambda: engine.lengths_up == len(BUCKET_FRAMES))

            assert core.compiled[0] == (name, FIRST_BUCKET_FRAMES)
            assert sorted(frames for _, frames in core.compiled) == list(BUCKET_FRAMES)
            assert core.compared_on_cpu == compared
            assert engine.encoder_device == "GPU" and engine.device_note is None
            assert engine.transcribe(_speech(3)).text == "from openvino"

    def test_a_working_npu_keeps_the_encoder_and_its_start_does_not_wait_for_a_look_at_the_graphics(
        self, engine_on, monkeypatch,
    ) -> None:
        monkeypatch.setattr(openvino_parakeet_adapter, "intel_graphics", lambda core: pytest.fail("looked for graphics"))
        engine, _, _ = engine_on(_FakeCore({"NPU": "ok", "GPU": "ok", "CPU": "ok"}))

        engine.load_model()

        assert engine.encoder_device == "NPU"

    def test_they_take_over_from_an_npu_that_refuses_the_model(self, engine_on) -> None:
        engine, _, _ = engine_on(_FakeCore({"NPU": "refuse", "GPU": "ok", "CPU": "ok"}))

        engine.load_model()

        assert engine.encoder_device == "GPU"

    @pytest.mark.parametrize(("trouble", "why"), [
        ("refuse", IN_THE_LOGS), ("nan", IN_THE_LOGS), ("wrong", "Its results were wrong."),
    ])
    def test_when_they_will_not_run_it_or_get_it_wrong_the_cpu_does_and_says_why(self, engine_on, trouble, why) -> None:
        engine, _, _ = engine_on(_FakeCore({"GPU": trouble, "CPU": "ok"}))

        engine.load_model()

        assert engine.encoder_device == "CPU"
        assert engine.device_note == f"Your Intel graphics couldn't run the model, so your processor took over. {why}"
        assert engine.transcribe(_speech(3)).text == "from openvino"

    def test_when_they_stop_working_mid_session_the_dictation_is_redone_on_the_cpu(self, engine_on) -> None:
        engine, _, _ = engine_on(_FakeCore({"GPU": "ok", "CPU": "ok"}))
        engine.load_model()
        _eventually(lambda: engine.lengths_up == len(BUCKET_FRAMES))
        for compiled in engine._model._encoder._compiled_by_frames.values():
            compiled.broken = "CL_OUT_OF_RESOURCES"

        assert engine.transcribe(_speech(3)).text == "from openvino"
        assert engine.encoder_device == "CPU"
        assert engine.device_note == f"Your Intel graphics stopped working, so your processor took over. {IN_THE_LOGS}"


class TestDictatingWhileItComesUp:
    def test_a_long_dictation_while_only_the_first_length_is_up_is_cut_to_fit_it(self, engine_on) -> None:
        gate = threading.Event()
        core = _FakeCore({"NPU": "ok", "CPU": "ok"}, rest_gate=gate)
        engine, _, _ = engine_on(core)
        engine.load_model()
        first = engine._model._encoder._compiled_by_frames[FIRST_BUCKET_FRAMES]

        engine.transcribe(_speech(18))

        assert first.calls and all(shape[-1] == FIRST_BUCKET_FRAMES for shape, _ in first.calls)
        gate.set()
        _eventually(lambda: engine._model._encoder.length_count == len(BUCKET_FRAMES))
        longest = engine._model._encoder._compiled_by_frames[max(BUCKET_FRAMES)]
        warmed = len(longest.calls)
        engine.transcribe(_speech(18))
        assert len(longest.calls) == warmed + 1, "once every length is up, 18 s goes in one pass"

    def test_a_thousand_dictations_during_the_handover_from_the_cpu_engine_all_come_back(
        self, engine_on, quick_startup,
    ) -> None:
        core = _FakeCore({"NPU": "ok", "CPU": "ok"}, seconds=0.02, first_seconds=0.3)
        engine, _, made = engine_on(core)
        engine.load_model()
        texts: list[str] = []
        failures: list[BaseException] = []

        def dictate(count: int) -> None:
            for index in range(count):
                try:
                    texts.append(engine.transcribe(_speech(0.5 + (index % 7) * 0.25)).text)
                except BaseException as failure:  # noqa: BLE001 - the test reports every one
                    failures.append(failure)

        workers = [threading.Thread(target=dictate, args=(250,)) for _ in range(4)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(30)

        _eventually(lambda: engine.encoder_device == "NPU")
        assert failures == []
        assert len(texts) == 1000
        assert set(texts) <= {"from the cpu engine", "from openvino"}
        assert engine.encoder_device == "NPU" and made[0].disposed


@pytest.fixture
def engine_converting(tmp_path, monkeypatch):
    """Adapters on one snapshot folder whose conversion is faked: what it wrote, and an event set when it starts."""
    from skryb.transcription import openvino_parakeet_adapter as adapter

    written: list[str] = []
    started = threading.Event()

    def write_decoder(weights: object, path: Path) -> None:
        started.set()
        time.sleep(0.3)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"tensors")
        written.append(path.name)

    def write_encoder(openvino: object, weights: object, path: Path) -> None:
        written.append(_graph_file(path.parent).name)

    monkeypatch.setattr(adapter, "import_openvino", lambda: _FakeOpenVino(_FakeCore({"NPU": "ok", "CPU": "ok"})))
    monkeypatch.setattr(adapter, "_wake_npu", lambda openvino, core, cache_dir: None)
    monkeypatch.setattr(adapter, "loadable_snapshot_dir", lambda model_dir, repo_id: tmp_path)
    monkeypatch.setattr(adapter.OpenVinoParakeetAdapter, "_weights", lambda self: {})
    monkeypatch.setattr(adapter.OpenVinoParakeetAdapter, "_cpu_engine", lambda self: None)
    monkeypatch.setattr(adapter, "write_decoder", write_decoder)
    monkeypatch.setattr(adapter, "write_encoder", write_encoder)
    monkeypatch.setattr(adapter, "_load_decoder", lambda openvino, path: _Decoder())
    monkeypatch.setattr(adapter, "bundled_tokenizer", _Tokenizer)
    monkeypatch.setattr(adapter, "set_numpy_blas_threads", lambda count: None)
    return lambda: adapter.OpenVinoParakeetAdapter(tmp_path, "FermionResearch/Phonon-2.5-English"), written, started


def test_a_second_load_during_the_first_conversion_waits_for_it_and_reuses_its_files(engine_converting) -> None:
    engine, written, started = engine_converting
    startup, swap = engine(), engine()

    first = threading.Thread(target=startup.load_model)
    first.start()
    started.wait(timeout=5)
    swap.load_model()
    first.join(timeout=5)

    assert startup.is_model_loaded() and swap.is_model_loaded()
    assert written == ["decoder.npz", "parakeet-encoder.xml"]


def test_a_download_that_lacks_a_tensor_is_called_damaged(engine_converting, monkeypatch) -> None:
    engine, *_ = engine_converting
    monkeypatch.setattr(openvino_parakeet_adapter, "write_decoder", lambda weights, _path: weights["decoder.embedding.weight"])

    with pytest.raises(TranscriptionError, match="The model is damaged. Download it again on the Model page."):
        engine()._converted_once(object())


def test_an_update_from_the_old_encoder_writes_the_new_one_and_keeps_the_decoder(engine_converting, tmp_path) -> None:
    engine, written, _ = engine_converting
    export_dir = tmp_path / ".openvino"
    export_dir.mkdir()
    for name in ("decoder.npz", "encoder-int8.xml", "encoder-int8.bin"):
        (export_dir / name).write_bytes(b"from 0.32")

    engine().load_model()

    assert written == ["parakeet-encoder.xml"]
    assert (export_dir / "decoder.npz").read_bytes() == b"from 0.32"
