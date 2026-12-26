"""Cohere Transcribe with the layers of its encoder on an NPU instead of the processor.

The layers run on OpenVINO's processor here, over tiny random models, and what Skryb does around them with a made-up NPU and a made-up
processor engine, that double what they hear. A real NPU is checked by hand (``scripts/check_npu.py``).
"""

import ctypes
import json
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from skryb.downloads.failure import IN_THE_LOGS
from skryb.transcription import cpu_cohere_adapter, openvino_cohere_adapter
from skryb.transcription.cohere_pack import pack
from skryb.transcription.cpu_cohere_adapter import open_engine
from skryb.transcription.cpu_pack_file import PackWriter, packed_once
from skryb.transcription.engine_factory import _build_openvino_cohere_engine
from skryb.transcription.openvino_cohere_adapter import LENGTHS, LayersOnNpu, NpuCohereEngine, OpenVinoCohereAdapter
from tests.transcription.test_cpu_cohere import _sound, engine, tiny  # noqa: F401
from tests.transcription.test_second_reader import _QWEN, _download, _spec

_PER_ROW, _WIDTH = 1280, 4
# Without OpenVINO's own rounding of what flows through, so only the graph itself is compared.
_EXACT = {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0, "PERFORMANCE_HINT": "LATENCY"}


@pytest.fixture(scope="module", params=[False, True], ids=["one layer again and again", "all layers in one"])
def layers(request, tiny, tmp_path_factory) -> LayersOnNpu:  # noqa: F811
    openvino = pytest.importorskip("openvino")
    packed = packed_once(tiny[0] / "pack.bin", lambda out: pack(tiny[0], out))
    layers = LayersOnNpu(openvino, packed, tmp_path_factory.mktemp("compiled"), "CPU", _EXACT, whole=request.param)
    for rows in (32, 64):
        layers.add(rows)
    return layers


def _around_the_layers(model, sound: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What transformers puts into the first layer for *sound*, and what it gets out of the last."""
    from transformers.models.cohere_asr.feature_extraction_cohere_asr import CohereAsrFeatureExtractor

    torch, seen = pytest.importorskip("torch"), []
    encoder = model.model.encoder
    hooks = [encoder.layers[0].register_forward_pre_hook(lambda _layer, given: seen.append(given[0])),
             encoder.layers[-1].register_forward_hook(lambda _layer, _given, made: seen.append(made))]
    features = CohereAsrFeatureExtractor(dither=0.0)(sound, sampling_rate=16_000, return_tensors="pt")
    with torch.no_grad():
        encoder(features["input_features"], attention_mask=features["attention_mask"])
    for hook in hooks:
        hook.remove()
    before, after = (rows[0, :sound.size // _PER_ROW].numpy() for rows in seen)
    return before, after


@pytest.mark.parametrize("rows", [1, 31, 32, 33, 64])
def test_the_layers_compute_what_transformers_does_however_much_the_sound_is_filled_up(layers, tiny, rows: int) -> None:  # noqa: F811
    before, after = _around_the_layers(tiny[1], _sound(rows * _PER_ROW))

    made = layers(before * 64) / 64  # the packed file is for numbers 64 times as large as the maker's

    assert np.linalg.norm(made - after) < 0.05 * np.linalg.norm(after)


def test_a_sound_leaves_no_trace_in_the_next(layers) -> None:
    one, other = (np.random.default_rng(seed).normal(0, 50, (40, layers.width)).astype(np.float32) for seed in (1, 2))
    first = layers(one[:35])
    layers(other)

    np.testing.assert_array_equal(layers(one[:35]), first)


def test_openvino_itself_says_where_the_layers_run(layers) -> None:
    assert layers.device == "CPU"


@pytest.mark.parametrize("samples", [320, 5_000, 40 * _PER_ROW])
def test_the_engine_hears_the_same_when_its_layers_run_elsewhere(engine, layers, samples: int) -> None:  # noqa: F811
    npu = open_engine(Path(engine._lib._name), engine._packed, NpuCohereEngine)
    sound, on_the_processor, elsewhere = _sound(samples), np.zeros((40, 256), np.float32), np.zeros((40, 256), np.float32)

    rows = npu.listen(sound, out=on_the_processor)

    assert npu.listen_with(layers, sound, out=elsewhere) == rows > 0
    assert np.linalg.norm(elsewhere - on_the_processor) < 0.05 * np.linalg.norm(on_the_processor)
    npu.close()


class _Npu:
    """Stands in for LayersOnNpu: layers that double what they get, but for the lengths it gets *wrong*."""

    device, width = "NPU", _WIDTH

    def __init__(self, folder: Path, wrong: int = 0) -> None:
        self._folder, self._wrong = folder, wrong
        self.lengths: list[int] = []
        self.before_each: Callable[[], None] = lambda: None
        self.used = 0
        self.broken = False

    def saved(self, rows: int) -> Path:
        return self._folder / f"{rows}.blob"

    def add(self, rows: int) -> None:
        self.before_each()
        self._folder.mkdir(exist_ok=True)
        if not self.saved(rows).exists():
            self.saved(rows).write_bytes(b"compiled")
        self.lengths.append(rows)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.broken:
            raise RuntimeError("ZE_RESULT_ERROR_DEVICE_LOST")
        self.used += 1
        return x * (4 if min(rows for rows in self.lengths if rows >= len(x)) == self._wrong else 2)


class _Processor:
    """ct_cpu.dll as ctypes hands it over. It makes a row of how loud each 80 ms are, and its layers double that."""

    def __init__(self) -> None:
        self.listened, self.closed = 0, 0
        calls = (self._listen, self._begin, self._finish, self._read, self._vocabulary, self._close)
        self.lib = SimpleNamespace(**{f"ct{call.__name__}": _as_function(call) for call in calls})

    def _listen(self, handle: int, samples: np.ndarray, count: int, out: int | None, _drop: object) -> int:
        self.listened += 1
        x = np.zeros((LENGTHS[-1], _WIDTH), np.float32)
        rows = self._begin(handle, samples, count, x)
        return self._finish(handle, 2 * x, rows, out)

    def _begin(self, _handle: int, samples: np.ndarray, count: int, x: np.ndarray) -> int:
        rows = count // _PER_ROW
        x[:rows] = np.abs(samples[:rows * _PER_ROW]).reshape(rows, _PER_ROW).mean(axis=1)[:, None]
        return rows

    def _finish(self, _handle: int, x: np.ndarray, rows: int, out: int | None) -> int:
        if out is not None:
            ctypes.memmove(out, np.ascontiguousarray(x[:rows]).ctypes.data, rows * _WIDTH * 4)
        return rows

    def _read(self, *_: object) -> int:
        raise AssertionError("no words are written here")

    def _vocabulary(self, _handle: int) -> int:
        return 4

    def _close(self, _handle: int) -> None:
        self.closed += 1


def _as_function(call: Callable) -> Callable:
    """With attributes of its own, as ctypes' functions have and methods don't."""
    return lambda *given: call(*given)


@pytest.fixture
def processor(monkeypatch) -> _Processor:
    processor = _Processor()
    for module in (cpu_cohere_adapter, openvino_cohere_adapter):
        monkeypatch.setattr(module, "processor_engine", lambda _name: Path("ct_cpu.dll"))
        monkeypatch.setattr(module, "open_engine", lambda _dll, packed, engine_class: engine_class(processor.lib, 1, packed))
    monkeypatch.setattr(openvino_cohere_adapter, "import_openvino", lambda: None)
    return processor


@pytest.fixture
def download(tmp_path) -> Path:
    """A packed model, as far as these tests look into it."""
    packed_once(tmp_path / ".native-cpu" / "cohere.bin", _write_pack)
    return tmp_path


def _write_pack(out: PackWriter) -> None:
    out.tensor("config", np.array([1, _WIDTH], np.int32))
    out.tensor("vocab", np.frombuffer(json.dumps(["<|endoftext|>", "<|verbatim|>", "<|clean|>", "\u2581"]).encode(), np.uint8))


@pytest.fixture
def cohere(processor, download, monkeypatch) -> Iterator[Callable[[object], OpenVinoCohereAdapter]]:
    """Loads the model on a PC with this NPU, or on one where using it ends in this error."""
    loaded = []

    def load(npu: object) -> OpenVinoCohereAdapter:
        monkeypatch.setattr(openvino_cohere_adapter, "LayersOnNpu", lambda *_: _or_raise(npu))
        loaded.append(OpenVinoCohereAdapter(download, "en"))
        loaded[-1].load_model()
        return loaded[-1]

    yield load
    for adapter in loaded:
        adapter.dispose()
    _wait_for_the_npu()


def _or_raise(npu: object) -> object:
    if isinstance(npu, Exception):
        raise npu
    return npu


def _wait_for_the_npu() -> None:
    for thread in threading.enumerate():
        if thread.name == "npu-bring-up":
            thread.join(10)


def _hear(adapter: OpenVinoCohereAdapter, rows: int = 5) -> np.ndarray:
    heard = np.zeros((rows, _WIDTH), np.float32)
    assert adapter._engine.listen(np.full(rows * _PER_ROW, 0.25, np.float32), out=heard) == rows
    return heard


def test_the_processor_does_the_work_until_the_npu_is_ready_for_every_length_and_the_npu_from_then_on(cohere, processor, tmp_path) -> None:
    npu, begun, go_on = _Npu(tmp_path / "npu"), threading.Event(), threading.Event()
    npu.before_each = lambda: (begun.set(), go_on.wait(10))

    adapter = cohere(npu)
    begun.wait(10)
    before = adapter.encoder_device, adapter.device_note, _hear(adapter)
    go_on.set()
    _wait_for_the_npu()
    listened, used = processor.listened, npu.used
    after = adapter.encoder_device, adapter.device_note, _hear(adapter)

    assert before[:2] == ("CPU", "Getting your NPU ready for the first time. Your processor is doing the work until then.")
    assert after[:2] == ("NPU", None)
    assert tuple(npu.lengths) == LENGTHS
    assert (processor.listened, npu.used) == (listened, used + 1)
    np.testing.assert_array_equal(before[2], after[2])


def test_the_next_start_compares_nothing_again_and_speaks_of_no_first_time(cohere, processor, tmp_path) -> None:
    cohere(_Npu(tmp_path / "npu"))
    _wait_for_the_npu()
    listened, notes = processor.listened, []
    again = _Npu(tmp_path / "npu")
    again.before_each = lambda: notes.append(adapter.device_note) if adapter else None
    adapter = None

    adapter = cohere(again)
    _wait_for_the_npu()

    assert adapter.encoder_device == "NPU"
    assert (processor.listened, again.used) == (listened, 0)
    assert not any(notes)


@pytest.mark.parametrize("wrong", LENGTHS)
def test_an_npu_that_gets_a_single_length_wrong_is_left_alone_and_skryb_says_so(cohere, tmp_path, wrong: int) -> None:
    adapter = cohere(_Npu(tmp_path / "npu", wrong))
    _wait_for_the_npu()

    assert adapter.encoder_device == "CPU"
    assert adapter.device_note == "Your NPU couldn't run the model, so your processor took over. Its results were wrong."
    np.testing.assert_allclose(_hear(adapter), 0.5)


def test_where_no_npu_answers_the_processor_goes_on_and_skryb_says_so(cohere) -> None:
    adapter = cohere(RuntimeError("Cannot get default context for device NPU"))
    _wait_for_the_npu()

    assert adapter.encoder_device == "CPU"
    assert adapter.device_note == f"Your NPU couldn't run the model, so your processor took over. {IN_THE_LOGS}"
    np.testing.assert_allclose(_hear(adapter), 0.5)


def test_when_the_npu_stops_the_processor_reads_that_recording_and_the_next_ones(cohere, processor, tmp_path) -> None:
    npu = _Npu(tmp_path / "npu")
    adapter = cohere(npu)
    _wait_for_the_npu()
    npu.broken, listened = True, processor.listened

    np.testing.assert_allclose(_hear(adapter), 0.5)
    assert adapter.encoder_device == "CPU"
    assert adapter.device_note == f"Your NPU stopped working, so your processor took over. {IN_THE_LOGS}"
    npu.broken = False
    np.testing.assert_allclose(_hear(adapter), 0.5)
    assert processor.listened == listened + 2


def test_a_model_put_away_while_the_npu_gets_ready_is_not_brought_up_any_further(cohere, tmp_path) -> None:
    npu, begun, go_on = _Npu(tmp_path / "npu"), threading.Event(), threading.Event()
    npu.before_each = lambda: (begun.set(), go_on.wait(10))
    adapter = cohere(npu)
    begun.wait(10)

    adapter.dispose()
    go_on.set()
    _wait_for_the_npu()

    assert npu.lengths == [LENGTHS[0]]
    assert not adapter.is_model_loaded()
    assert (adapter.encoder_device, adapter.device_note) == ("CPU", None)


def test_a_recording_nobody_needs_any_more_never_reaches_the_npu(cohere, tmp_path) -> None:
    npu = _Npu(tmp_path / "npu")
    adapter = cohere(npu)
    _wait_for_the_npu()
    used = npu.used

    assert adapter._engine.listen(np.zeros(16_000, np.float32), ctypes.c_int(1)) == 0
    assert npu.used == used


def test_when_a_recording_begins_only_what_the_processor_still_reads_is_had_back_in_memory(cohere, tmp_path, monkeypatch) -> None:
    had_back = []
    monkeypatch.setattr(openvino_cohere_adapter, "fetch", lambda _packed, since: had_back.append(since))
    npu = _Npu(tmp_path / "npu")
    adapter = cohere(npu)
    _wait_for_the_npu()

    adapter.recording_begins()
    npu.broken = True
    _hear(adapter)
    adapter.recording_begins()

    assert had_back == ["heard.n", None]


def test_nano_skips_the_slower_32_row_length_while_2b_keeps_it() -> None:
    assert openvino_cohere_adapter.lengths_for(768) == (64, 128, 192, 256, 320, 448)
    assert openvino_cohere_adapter.lengths_for(1280) == LENGTHS


def test_parallel_warm_load_keeps_every_length_in_layers(cohere, tmp_path) -> None:
    first = _Npu(tmp_path / "npu")
    cohere(first)
    _wait_for_the_npu()

    second = _Npu(tmp_path / "npu")
    adapter = cohere(second)
    _wait_for_the_npu()

    assert adapter.encoder_device == "NPU"
    assert sorted(second.lengths) == list(LENGTHS)


def test_qwen_reads_what_cohere_is_unsure_of_here_too_once_it_is_downloaded(tmp_path) -> None:
    _download(tmp_path, "example/cohere", "1")
    second = _build_openvino_cohere_engine(_spec(tmp_path, "example/cohere", "1")).second_reader

    assert not second.is_there()
    _download(tmp_path, _QWEN.repo_id, _QWEN.revision)
    assert second.is_there()
