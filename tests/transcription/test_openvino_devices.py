"""Which Intel devices are used, what compiled models are called on disk, and when one is believed."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from skryb.transcription import openvino_devices
from skryb.transcription.openvino_devices import compared_before, same_output, saved_as, surviving, trusted
from skryb.transcription.openvino_qwen3_asr_adapter import devices


class _Computer:
    """OpenVINO's Core on a computer with these devices: per graphics its vendor, kind, units and matrix units.

    None instead: the driver is broken and answers nothing.
    """

    def __init__(self, npu: bool = False, **graphics: tuple[str, str, int, bool] | None) -> None:
        self._graphics = {name.replace("_", "."): about for name, about in graphics.items()}
        self.available_devices = ["CPU", *self._graphics, *(["NPU"] if npu else [])]

    def get_property(self, device: str, name: str) -> object:
        if self._graphics[device] is None:
            raise RuntimeError("[GPU] clGetDeviceInfo, error code: -33 CL_INVALID_DEVICE")
        vendor, kind, units, matrix_units = self._graphics[device]
        return {
            "DEVICE_ARCHITECTURE": f"GPU: vendor={vendor} arch=v12.71.4",
            "DEVICE_TYPE": f"Type.{kind}",
            "GPU_EXECUTION_UNITS_COUNT": units,
            "OPTIMIZATION_CAPABILITIES": ["FP32", "FP16", "INT8", *(["GPU_HW_MATMUL"] if matrix_units else [])],
        }[name]


_INTEL, _AMD, _NVIDIA = "0x8086", "0x1002", "0x10de"


@pytest.mark.parametrize(("computer", "order"), [
    pytest.param(_Computer(), ["CPU"], id="no graphics and no NPU"),
    pytest.param(_Computer(npu=True), ["NPU", "CPU"], id="only an NPU"),
    pytest.param(_Computer(GPU=(_INTEL, "INTEGRATED", 96, False)), ["GPU", "CPU"], id="Iris Xe"),
    pytest.param(_Computer(GPU=(_INTEL, "INTEGRATED", 32, False)), ["CPU"], id="UHD is slower than the CPU"),
    pytest.param(_Computer(npu=True, GPU=(_INTEL, "INTEGRATED", 16, True)), ["NPU", "GPU", "CPU"],
                 id="few units, but with matrix units"),
    pytest.param(_Computer(npu=True, GPU_0=(_INTEL, "INTEGRATED", 64, True), GPU_1=(_INTEL, "DISCRETE", 160, True)),
                 ["GPU.1", "NPU", "GPU.0", "CPU"], id="a card of its own goes first"),
    pytest.param(_Computer(GPU_0=(_AMD, "DISCRETE", 32, False), GPU_1=(_NVIDIA, "DISCRETE", 36, False)), ["CPU"],
                 id="other makers' graphics run Intel's kernels wrong or not at all"),
    pytest.param(_Computer(npu=True, GPU_0=None, GPU_1=(_INTEL, "DISCRETE", 160, True)), ["GPU.1", "NPU", "CPU"],
                 id="graphics with a broken driver are left out"),
])
def test_qwen_tries_the_fastest_intel_device_first_and_the_cpu_last(computer: _Computer, order: list[str]) -> None:
    assert devices(computer) == order


class TestGraphicsThatTakeSkrybDown:
    @pytest.fixture
    def saved(self, tmp_path: Path) -> Path:
        return tmp_path / "compiled" / "123.blob"

    @staticmethod
    def _start_and_crash(device: str, saved: Path) -> None:
        code = (
            "import os, sys\nfrom pathlib import Path\n"
            "from skryb.transcription.openvino_devices import surviving\n"
            "with surviving(sys.argv[1], Path(sys.argv[2])):\n    os._exit(3)\n"
        )
        assert subprocess.run([sys.executable, "-c", code, device, str(saved)], timeout=120).returncode == 3

    def test_after_the_second_start_in_a_row_that_never_finished_they_are_refused(self, saved: Path) -> None:
        self._start_and_crash("GPU", saved)
        self._start_and_crash("GPU", saved)

        with pytest.raises(RuntimeError, match="closed twice"), surviving("GPU", saved):
            pytest.fail("the graphics were tried a third time")

    @pytest.mark.parametrize("error", [None, RuntimeError("CL_OUT_OF_RESOURCES")])
    def test_a_start_that_comes_to_an_end_even_in_an_error_starts_the_count_anew(self, saved: Path, error) -> None:
        self._start_and_crash("GPU.1", saved)
        try:
            with surviving("GPU.1", saved):
                if error:
                    raise error
        except RuntimeError as seen:
            assert seen is error

        self._start_and_crash("GPU.1", saved)
        with surviving("GPU.1", saved):
            pass

        assert not list(saved.parent.iterdir())

    @pytest.mark.parametrize("changed", ["display_adapter_fingerprint", "app_version"])
    def test_another_driver_or_another_skryb_gives_them_two_more_starts(self, saved: Path, monkeypatch, changed) -> None:
        self._start_and_crash("GPU", saved)
        self._start_and_crash("GPU", saved)
        monkeypatch.setattr(openvino_devices, changed, lambda: "another")

        with surviving("GPU", saved):
            assert saved.with_suffix(".starting").is_file()

        assert not list(saved.parent.iterdir())

    @pytest.mark.skipif(sys.platform != "win32", reason="how Skryb quits on Windows")
    def test_quitting_skryb_while_they_start_does_not_count_against_them(self, saved: Path, tmp_path: Path) -> None:
        code = (
            "import sys\nfrom pathlib import Path\n"
            "from skryb.tray.app import _exit_now\nfrom skryb.transcription.openvino_devices import surviving\n"
            "with surviving('GPU', Path(sys.argv[1])):\n    _exit_now()\n"
        )
        subprocess.run(
            [sys.executable, "-c", code, str(saved)], timeout=120, check=True, env={**os.environ, "APPDATA": str(tmp_path)},
        )

        assert saved.parent.is_dir() and not list(saved.parent.iterdir())

    def test_a_models_folder_emptied_while_they_start_is_no_error(self, saved: Path) -> None:
        with surviving("GPU", saved):
            saved.with_suffix(".starting").unlink()

    def test_an_npu_whose_first_compile_was_cut_short_again_and_again_is_still_tried(self, saved: Path) -> None:
        for _ in range(3):
            self._start_and_crash("NPU", saved)

        with surviving("NPU", saved):
            pass


@pytest.fixture
def graph(tmp_path: Path) -> Path:
    path = tmp_path / "models" / "encoder-int8.xml"
    path.parent.mkdir()
    path.write_text("<net/>")
    path.with_suffix(".bin").write_bytes(b"weights" * 1000)
    return path


def test_a_compiled_model_keeps_its_name_when_the_models_folder_moves(graph: Path, tmp_path: Path) -> None:
    before, _ = saved_as(graph.parent / "compiled", graph, "NPU", {"NPU_TURBO": "YES"}, 1024)
    moved = graph.parent.rename(tmp_path / "Модели é 模型") / graph.name

    after, _ = saved_as(moved.parent / "compiled", moved, "NPU", {"NPU_TURBO": "YES"}, 1024)

    assert after["CACHE_BLOB_ID"] == before["CACHE_BLOB_ID"]


def test_another_length_device_setting_or_download_gets_a_name_of_its_own(graph: Path) -> None:
    def name(device: str = "NPU", config: dict | None = None, frames: int = 1024) -> int:
        return saved_as(graph.parent, graph, device, config or {"NPU_TURBO": "YES"}, frames)[0]["CACHE_BLOB_ID"]

    names = [name(), name(frames=2048), name("CPU"), name(config={"NPU_TURBO": "NO"})]
    graph.with_suffix(".bin").write_bytes(b"other weights")
    names.append(name())
    os.utime(graph.with_suffix(".bin"), ns=(1, 1))
    names.append(name())

    assert len(set(names)) == len(names)


def test_thousands_of_names_all_fit_what_openvinos_python_layer_takes(graph: Path) -> None:
    names = {saved_as(graph.parent, graph, "NPU", {}, frames)[0]["CACHE_BLOB_ID"] for frames in range(5000)}

    assert len(names) == 5000
    assert 0 <= min(names) and max(names) < 2**63


def test_openvino_keeps_the_model_in_the_file_we_say_and_opens_it_again_after_a_move(tmp_path: Path) -> None:
    openvino = pytest.importorskip("openvino")
    from openvino import opset13 as ops

    x = ops.parameter([1, 64], np.float32, name="x")
    weight = ops.constant(np.random.default_rng(0).standard_normal((64, 64)).astype(np.float32))
    folder = tmp_path / "before"
    folder.mkdir()
    openvino.save_model(openvino.Model([ops.matmul(x, weight, False, True)], [x], "tiny"), str(folder / "tiny.xml"))

    def compiled(path: Path) -> tuple[object, Path]:
        core = openvino.Core()
        options, saved = saved_as(path.parent / "compiled", path, "CPU", {})
        return core.compile_model(core.read_model(str(path)), "CPU", options), saved

    first, saved = compiled(folder / "tiny.xml")
    assert saved.is_file() and not first.get_property("LOADED_FROM_CACHE")
    expected = first([np.ones((1, 64), np.float32)])[0]
    del first
    moved = folder.rename(tmp_path / "after")

    again, _ = compiled(moved / "tiny.xml")

    assert again.get_property("LOADED_FROM_CACHE")
    np.testing.assert_array_equal(again([np.ones((1, 64), np.float32)])[0], expected)


def test_a_saved_model_openvino_can_no_longer_open_is_compiled_again_and_that_shows(tmp_path: Path) -> None:
    openvino = pytest.importorskip("openvino")
    from openvino import opset13 as ops

    x = ops.parameter([1, 8], np.float32, name="x")
    path = tmp_path / "tiny.xml"
    openvino.save_model(openvino.Model([ops.relu(x)], [x], "tiny"), str(path))
    options, saved = saved_as(tmp_path / "compiled", path, "CPU", {})

    def compile_and_compare() -> None:
        compiled = openvino.Core().compile_model(str(path), "CPU", options)
        trusted(saved, lambda: compiled([np.arange(8, dtype=np.float32)[None]])[0], lambda: np.arange(8, dtype=np.float32)[None])

    compile_and_compare()
    assert compared_before(saved)
    when = saved.stat().st_mtime_ns
    saved.chmod(0o666)
    saved.write_bytes(b"made by another driver")
    os.utime(saved, ns=(when, when))
    assert compared_before(saved), "nothing shows yet"

    openvino.Core().compile_model(str(path), "CPU", options)

    assert saved.stat().st_size > 100 and not compared_before(saved)


_RIGHT = np.random.default_rng(3).normal(0, 3, (4, 256)).astype(np.float32)
_WRONG = -_RIGHT


class TestComparingWithTheCpu:
    @pytest.fixture
    def saved(self, tmp_path: Path) -> Path:
        path = tmp_path / "123.blob"
        path.write_bytes(b"compiled")
        return path

    def test_a_compiled_model_that_agreed_is_not_compared_again(self, saved: Path) -> None:
        asked = []

        answers = [trusted(saved, lambda: _RIGHT, lambda: asked.append(1) or _RIGHT) for _ in range(3)]

        assert answers == [True] * 3 and len(asked) == 1
        assert compared_before(saved)

    def test_one_that_disagreed_is_compared_again_on_the_next_start_rather_than_believed(self, saved: Path) -> None:
        assert [trusted(saved, lambda: _WRONG, lambda: _RIGHT) for _ in range(2)] == [False, False]
        assert not compared_before(saved)

    def test_a_model_openvino_compiled_anew_is_compared_again(self, saved: Path) -> None:
        trusted(saved, lambda: _RIGHT, lambda: _RIGHT)
        saved.write_bytes(b"compiled by another version")
        os.utime(saved, ns=(1, 1))

        assert not compared_before(saved)
        assert trusted(saved, lambda: _WRONG, lambda: _RIGHT) is False

    def test_a_model_openvino_could_not_save_is_compared_on_every_start(self, tmp_path: Path) -> None:
        asked = []

        for _ in range(2):
            trusted(tmp_path / "never-saved.blob", lambda: _RIGHT, lambda: asked.append(1) or _RIGHT)

        assert len(asked) == 2

    @pytest.mark.parametrize("error", [RuntimeError("bad allocation"), MemoryError()])
    def test_a_computer_without_the_memory_to_compare_uses_the_model_and_asks_again_next_time(self, saved, error) -> None:
        def out_of_memory() -> np.ndarray:
            raise error

        assert trusted(saved, lambda: _RIGHT, out_of_memory) is True
        assert not compared_before(saved)
        assert trusted(saved, lambda: np.full_like(_RIGHT, np.nan), out_of_memory) is False, "nobody can dictate on NaN"

    def test_a_device_that_breaks_down_while_it_is_compared_is_not_taken_for_a_good_one(self, saved: Path) -> None:
        def broken() -> np.ndarray:
            raise RuntimeError("ZE_RESULT_ERROR_DEVICE_LOST")

        with pytest.raises(RuntimeError, match="DEVICE_LOST"):
            trusted(saved, broken, lambda: _RIGHT)
        assert not compared_before(saved)

    def test_rounding_to_16_bits_is_the_same_output_but_noise_a_constant_nan_or_another_size_is_not(self) -> None:
        cpu = np.random.default_rng(0).normal(0, 3, (128, 1024)).astype(np.float32)
        noise = np.random.default_rng(1).normal(0, 3, cpu.shape).astype(np.float32)
        half_broken = np.where(np.arange(1024) < 512, cpu, noise)
        with_nan = cpu.copy()
        with_nan[5, 7] = np.nan

        assert same_output(cpu.astype(np.float16).astype(np.float32), cpu)
        assert same_output(cpu + 0.05 * noise, cpu)
        for wrong in (noise, half_broken, with_nan, np.ones_like(cpu), cpu[:100], -cpu, 2 * cpu, cpu / 2, cpu + 3):
            assert not same_output(wrong, cpu)
