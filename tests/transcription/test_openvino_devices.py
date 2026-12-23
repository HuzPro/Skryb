"""Names for compiled models: the same for the same model and settings, another for anything that changes the contents."""

import os
from pathlib import Path

import numpy as np
import pytest

from skryb.transcription.openvino_devices import saved_as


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
