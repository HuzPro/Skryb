"""OpenVINO, which comes along with a model that nothing else on this PC can run."""

import importlib.util
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from skryb.meetings.models import DIARIZER, ROMAN_URDU
from skryb.transcription import engine_factory, openvino_files
from skryb.transcription.engine_factory import build_composite_model_manager, build_hf_model_manager
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.model_info import ALL_MODELS
from skryb.transcription.native_jais_asr_adapter import NativeJaisAsrAdapter
from skryb.transcription.openvino_files import (
    FILES,
    delete_unneeded_openvino,
    openvino_is_needed,
    openvino_job,
    runs_only_on_openvino,
    use_downloaded_openvino,
)
from tests.fakes.config import FakeConfig
from tests.fakes.licensing import AllowAllLicensePolicy

_NO_CARD = HardwareProfile("cpu", "CPU", None)
_CORE_ULTRA = HardwareProfile("cpu", "CPU", None, has_npu=True)
_RX_9070 = HardwareProfile("amd_rocm", "AMD Radeon RX 9070", "gfx1201")
_RX_6600 = HardwareProfile("amd_rocm", "AMD Radeon RX 6600", "gfx1032")
_WITHOUT_AVX2 = {"npk": Path("npk_cpu_sse41.dll"), "ct": Path("ct_cpu_sse41.dll")}.get


@pytest.fixture(autouse=True)
def _an_install_without_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """As Setup leaves it: Skryb's own engines, no PyTorch and no OpenVINO."""
    for module in (openvino_files, engine_factory):
        monkeypatch.setattr(module, "FOR_THIS_PYTHON", True)
    monkeypatch.setattr(engine_factory, "native_cpu_dll", lambda engine: Path(f"{engine}_cpu_avx2.dll"))
    for find in ("native_engine_dll", "native_parakeet_dll"):
        monkeypatch.setattr(engine_factory, find, lambda cuda=False: Path("engine.dll"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "openvino", raising=False)
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *rest: None if name in ("openvino", "torch") else find_spec(name, *rest))


def _downloaded(models_dir: Path) -> Path:
    package = models_dir / "openvino" / "packages" / "openvino"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    return package.parent


def _here(models_dir: Path, name: str) -> None:
    info = {**ALL_MODELS, ROMAN_URDU.name: ROMAN_URDU}[name]
    (models_dir / f"models--{info.repo_id.replace('/', '--')}").mkdir(parents=True)


@pytest.mark.parametrize(("model", "hardware", "only_there"), [
    ("jais-asr", _NO_CARD, True),
    ("jais-asr", _CORE_ULTRA, True),
    ("jais-asr", _RX_9070, False),
    ("qwen3-asr-1.7b", _NO_CARD, False),
    ("parakeet-ultra", _CORE_ULTRA, False),
    ("phonon-2.5-english", _NO_CARD, False),
    ("nemotron-speech-streaming-en-0.6b", _NO_CARD, False),
    ("nemotron-speech-streaming-en-0.6b", _RX_6600, False),
])
def test_only_a_model_that_nothing_else_runs_here_brings_it_along(model: str, hardware: HardwareProfile, only_there: bool) -> None:
    assert runs_only_on_openvino(ALL_MODELS[model], hardware) is only_there


@pytest.mark.parametrize(("left_from_an_older_skryb", "runs_qwen"), [
    ((), True), (("openvino",), True), (("torch", "openvino"), True), (("torch",), False),
])
def test_on_a_processor_without_avx2_it_stays_for_whoever_has_qwen_there_and_comes_along_with_no_model_that_is_offered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, left_from_an_older_skryb: tuple[str, ...], runs_qwen: bool,
) -> None:
    monkeypatch.setattr(engine_factory, "native_cpu_dll", _WITHOUT_AVX2)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *_rest: MagicMock() if name in left_from_an_older_skryb else None)

    assert not openvino_is_needed(FakeConfig({}), tmp_path, _NO_CARD)
    _here(tmp_path, "qwen3-asr-1.7b")
    assert openvino_is_needed(FakeConfig({}), tmp_path, _NO_CARD) is runs_qwen
    for name in ("phonon-2.5-english", "parakeet-ultra", "cohere-transcribe-2.0-nano", "cohere-transcribe-2.0"):
        assert not runs_only_on_openvino(ALL_MODELS[name], _NO_CARD)


@pytest.mark.parametrize("hardware", [_NO_CARD, HardwareProfile("nvidia_cuda", "NVIDIA GeForce GTX 970", "sm_52")])
def test_phonon_brings_it_along_where_skrybs_own_engine_fails_and_pytorch_is_here_for_another_model(
    monkeypatch: pytest.MonkeyPatch, hardware: HardwareProfile,
) -> None:
    monkeypatch.setattr(engine_factory, "native_cpu_dll", lambda _engine: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *_rest: MagicMock() if name == "torch" else None)

    assert runs_only_on_openvino(ALL_MODELS["phonon-2.5-english"], hardware)
    assert not runs_only_on_openvino(ALL_MODELS["parakeet-ultra"], hardware)


def test_whoever_lost_it_with_an_older_skryb_gets_it_back_with_the_download_of_qwen_that_they_have(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dictation: Callable,
) -> None:
    monkeypatch.setattr(engine_factory, "native_cpu_dll", _WITHOUT_AVX2)
    qwen = ALL_MODELS["qwen3-asr-1.7b"]
    _here(tmp_path, qwen.name)
    snapshot = next(tmp_path.iterdir()) / "snapshots" / qwen.revision
    files = {snapshot / "config.json": "{}", snapshot / "model.safetensors": "", snapshot.parents[1] / "refs" / "main": qwen.revision}
    for file, text in files.items():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")

    assert not dictation(_NO_CARD).is_installed(qwen.name) and _size_of(dictation(_NO_CARD), qwen.name) == qwen.size_mb + 87
    _downloaded(tmp_path)
    assert dictation(_NO_CARD).is_installed(qwen.name)


@pytest.mark.parametrize(("hardware", "made"), [
    (_RX_9070, ["packed for the card"]), (_NO_CARD, ["graphs"]), (_CORE_ULTRA, ["graphs"]), (None, []),
])
def test_jais_is_made_ready_only_for_what_will_run_it_on_this_pc(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hardware: HardwareProfile | None, made: list[str],
) -> None:
    """Every install has the engine for a card, and packing for it takes minutes and some 4 GB."""
    ready: list[str] = []
    monkeypatch.setattr(NativeJaisAsrAdapter, "_pack_snapshot", lambda _self, _packed: ready.append("packed for the card"))
    monkeypatch.setattr("skryb.transcription.openvino_qwen3_asr_graph.build", lambda *_: ready.append("graphs"))
    monkeypatch.setattr("skryb.transcription.openvino_parakeet_adapter.import_openvino", MagicMock())
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *_rest: MagicMock() if name == "openvino" else None)

    engine_factory.prepare_jais_asr(lambda: hardware, tmp_path)

    assert ready == made


def _size_of(manager: object, name: str) -> int:
    return next(info.size_mb for info in manager.list_models() if info.name == name)  # type: ignore[attr-defined]


@pytest.fixture
def dictation(tmp_path: Path) -> Callable[[HardwareProfile | None], object]:
    return lambda hardware: build_composite_model_manager(tmp_path, MagicMock(), lambda: "cpu_parakeet", AllowAllLicensePolicy(), lambda: hardware)


@pytest.fixture
def for_meetings(tmp_path: Path) -> Callable[[HardwareProfile | None], object]:
    models = {info.name: info for info in (DIARIZER, ROMAN_URDU)}
    return lambda hardware: build_hf_model_manager(tmp_path, MagicMock(), AllowAllLicensePolicy(), models, lambda: hardware)


def test_the_size_shown_counts_it_only_for_a_model_that_brings_it_along(dictation: Callable, for_meetings: Callable) -> None:
    assert _size_of(dictation(_NO_CARD), "jais-asr") == ALL_MODELS["jais-asr"].size_mb + 87
    assert _size_of(dictation(_NO_CARD), "qwen3-asr-1.7b") == ALL_MODELS["qwen3-asr-1.7b"].size_mb
    assert _size_of(dictation(_RX_9070), "jais-asr") == ALL_MODELS["jais-asr"].size_mb
    assert _size_of(for_meetings(_NO_CARD), ROMAN_URDU.name) == ROMAN_URDU.size_mb + 87
    assert _size_of(for_meetings(_CORE_ULTRA), DIARIZER.name) == DIARIZER.size_mb


@pytest.mark.parametrize(("hardware", "along"), [(_RX_9070, 1985), (_RX_6600, 87), (_NO_CARD, 87), (None, 0)])
def test_the_urdu_model_brings_pytorch_only_to_a_card_that_pytorch_runs_on(
    monkeypatch: pytest.MonkeyPatch, for_meetings: Callable, hardware: HardwareProfile | None, along: int,
) -> None:
    monkeypatch.setattr("skryb.transcription.pytorch_files.FOR_THIS_PYTHON", True)
    monkeypatch.setattr("skryb.transcription.pytorch_files.pytorch_runs_on", lambda _hardware: False)

    assert _size_of(for_meetings(hardware), ROMAN_URDU.name) == ROMAN_URDU.size_mb + along


def test_where_an_older_skryb_was_installed_with_it_nothing_is_downloaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name, *_rest: MagicMock())

    assert openvino_job(tmp_path, MagicMock()) is None


def test_the_finished_download_is_used_without_a_restart_and_stays_part_of_the_model(tmp_path: Path) -> None:
    packages = _downloaded(tmp_path)
    job = openvino_job(tmp_path, MagicMock())
    assert job is not None and job.done

    job.run(lambda _done, _total: None, MagicMock(), MagicMock())

    assert sys.path[-1] == str(packages)


def test_one_that_is_half_here_or_for_another_python_is_never_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "half" / "openvino" / "packages").mkdir(parents=True)
    _downloaded(tmp_path / "whole")
    before = list(sys.path)

    use_downloaded_openvino(tmp_path / "half")
    monkeypatch.setattr(openvino_files, "FOR_THIS_PYTHON", False)
    use_downloaded_openvino(tmp_path / "whole")

    assert sys.path == before


@pytest.mark.parametrize(("settings", "model", "hardware", "needed"), [
    ({}, "phonon-2.5-english", _NO_CARD, False),
    ({}, "phonon-2.5-english", _CORE_ULTRA, True),
    ({}, "jais-asr", _NO_CARD, True),
    ({}, "jais-asr", _RX_9070, False),
    ({}, ROMAN_URDU.name, _NO_CARD, True),
    ({"transcription.engine": "openvino_parakeet"}, "parakeet-ultra", _NO_CARD, True),
    ({"transcription.engine": "auto"}, "parakeet-ultra", _NO_CARD, False),
    ({}, "phonon-2.5-english", None, True),  # until it is known which card this PC has
])
def test_it_stays_while_something_here_runs_on_it(
    tmp_path: Path, settings: dict, model: str, hardware: HardwareProfile | None, needed: bool,
) -> None:
    _here(tmp_path, model)

    assert openvino_is_needed(FakeConfig(settings), tmp_path, hardware) is needed


def test_once_nothing_needs_it_the_download_is_deleted_unless_this_run_has_loaded_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _downloaded(tmp_path)

    delete_unneeded_openvino(tmp_path, needed=True)
    with monkeypatch.context() as loaded:
        loaded.setitem(sys.modules, "openvino", MagicMock())
        delete_unneeded_openvino(tmp_path, needed=False)
    assert (tmp_path / "openvino").exists()

    delete_unneeded_openvino(tmp_path, needed=False)
    delete_unneeded_openvino(tmp_path, needed=False)
    assert list(tmp_path.iterdir()) == []


def test_what_it_made_of_the_models_goes_with_it_and_their_downloads_stay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "openvino", raising=False)
    ultra, phonon = (tmp_path / f"models--{name}" / "snapshots" / "abc" for name in ("ultra", "phonon"))
    for snapshot in (ultra, phonon):
        (snapshot / ".openvino" / "compiled-lengths").mkdir(parents=True)
        (snapshot / ".openvino" / "compiled-lengths" / "1.blob").write_bytes(b"compiled")
        (snapshot / "config.json").write_text("{}", encoding="utf-8")

    delete_unneeded_openvino(tmp_path, needed=True)
    assert (ultra / ".openvino").exists() and (phonon / ".openvino").exists()

    delete_unneeded_openvino(tmp_path, needed=False)
    assert [path.name for snapshot in (ultra, phonon) for path in snapshot.iterdir()] == ["config.json", "config.json"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["models--phonon", "models--ultra"]


def test_every_file_of_it_is_for_setups_python_and_can_be_checked() -> None:
    files = json.loads(FILES.read_text(encoding="utf-8"))

    assert [re.match(r"[a-z_]+", file["url"].rsplit("/", 1)[1])[0] for file in files] == ["openvino", "openvino_telemetry"]
    for file in files:
        assert file["url"].startswith("https://files.pythonhosted.org/") and file["size"] > 1_000
        assert re.fullmatch(r"[0-9a-f]{64}", file["sha256"])
        assert re.search(r"-(cp312-cp312-win_amd64|py3-none-any)\.whl$", file["url"])
