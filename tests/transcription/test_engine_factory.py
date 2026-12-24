import importlib.util
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests.fakes.config import FakeConfig
from tests.fakes.hardware import FakeHardwareDetector
from tests.fakes.installs import without
from tests.fakes.licensing import AllowAllLicensePolicy
from skryb.core.exceptions import ConfigurationError
from skryb.transcription import engine_factory
from skryb.transcription.cpu_pack_file import PackWriter
from skryb.transcription.engine_factory import (
    build_composite_model_manager,
    build_engine_registry,
    create_engine_for_active_model,
    create_model_manager,
    descriptors_here,
    engines_with_model_on_disk,
    resolve_device,
    resolve_engine_id,
    selectable_engine_ids,
    startup_requires_torch,
)
from skryb.transcription.engine_registry import EngineRegistry
from skryb.transcription.engine_selector import model_supports_streaming, rank_engines
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.model_info import (
    ALL_MODELS,
    DEFAULT_MODEL,
    PARAKEET_MODELS,
    ModelInfo,
    get_model_info,
)
from skryb.transcription.nano_parakeet_adapter import NanoParakeetAdapter


def _config(
    *,
    model_size: str = DEFAULT_MODEL,
    device: str = "auto",
    engine: str = "auto",
) -> MagicMock:
    config = MagicMock()
    values = {
        "transcription.model_size": model_size,
        "transcription.device": device,
        "transcription.language": "en",
        "transcription.engine": engine,
    }
    config.get.side_effect = lambda key, default=None: values.get(key, default)
    return config


def _paths(models_dir: Path) -> MagicMock:
    paths = MagicMock()
    paths.models_dir = models_dir
    return paths


_GPU = FakeHardwareDetector(
    HardwareProfile(
        kind="amd_rocm", device_name="AMD Radeon", gfx_arch="gfx1200",
    )
)
_CPU = FakeHardwareDetector(
    HardwareProfile(kind="cpu", device_name="CPU", gfx_arch=None)
)

_DUAL_ENGINE_MODEL = ModelInfo(
    name="dual", size_mb=1, description="test", repo_id="example/dual",
    compatible_engines=("nano_parakeet", "nemotron_streaming"),
    engine_priorities={"nano_parakeet": 100, "nemotron_streaming": 50},
)

# Saved only in NeMo's layout, the way NVIDIA ships Parakeet: nano_parakeet
# is its one engine, and it tracks main.
_NEMO_ONLY_MODEL = ModelInfo(
    name="nemo-only", size_mb=1, description="test", repo_id="example/nemo-only",
    compatible_engines=("nano_parakeet",),
)

_PINNED_SHA = "1e28271b79edc97635783bea65abc89195a09ed3"
_PINNED_MODEL = ModelInfo(
    name="pinned", size_mb=1, description="test", repo_id="example/pinned",
    revision=_PINNED_SHA, compatible_engines=("nano_parakeet",),
)


class TestWhatRunsHere:
    """Setup brings Skryb's own engines. PyTorch and OpenVINO come later, with a model or not at all."""

    @staticmethod
    def _engines(
        monkeypatch, *missing: str, on_the_processor: tuple[str, ...] = ("npk", "ct", "qasr", "nd"),
    ) -> dict[str, list[str]]:
        """What can run each model on a PC without a graphics card, the best first."""
        monkeypatch.setattr(engine_factory, "FOR_THIS_PYTHON", True)
        monkeypatch.setattr(engine_factory, "native_cpu_dll", lambda name: Path(f"{name}_cpu.dll") if name in on_the_processor else None)
        monkeypatch.setattr(importlib.util, "find_spec", lambda name, *_rest: None if name in missing else MagicMock())
        ranked = {name: rank_engines(info, _CPU.detect(), descriptors_here()) for name, info in ALL_MODELS.items()}
        return {name: [candidate.engine_id for candidate in candidates] for name, candidates in ranked.items()}

    def test_after_setup_a_model_that_needs_openvino_can_be_picked_and_nothing_that_needs_pytorch(self, monkeypatch):
        assert self._engines(monkeypatch, "torch", "openvino") == {
            "phonon-2.5-english": ["cpu_parakeet"], "parakeet-ultra": ["cpu_parakeet"], "qwen3-asr-1.7b": ["cpu_qwen3_asr"],
            "cohere-transcribe-2.0-nano": ["cpu_cohere"], "cohere-transcribe-2.0": ["cpu_cohere"],
            "jais-asr": ["openvino_jais_asr"],  # which its download brings along
            "nemotron-speech-streaming-en-0.6b": [],
        }
        streaming = next(descriptor for descriptor in descriptors_here() if descriptor.engine_id == "nemotron_streaming")
        assert streaming.available  # on a card, where its download brings PyTorch along

    def test_each_of_them_makes_its_engines_available_once_it_is_here(self, monkeypatch):
        with_pytorch, with_openvino = self._engines(monkeypatch, "openvino"), self._engines(monkeypatch, "torch")

        assert with_pytorch["parakeet-ultra"] == ["cpu_parakeet", "nano_parakeet"]
        assert with_pytorch["qwen3-asr-1.7b"] == ["cpu_qwen3_asr", "qwen3_asr"]
        assert with_openvino["parakeet-ultra"] == with_openvino["phonon-2.5-english"] == ["cpu_parakeet", "openvino_parakeet"]
        assert with_openvino["qwen3-asr-1.7b"] == ["cpu_qwen3_asr", "openvino_qwen3_asr"]

    def test_a_processor_without_avx2_runs_parakeet_and_cohere_on_skrybs_own_engines_and_qwen_on_openvino(self, monkeypatch):
        engines = self._engines(monkeypatch, "torch", "openvino", on_the_processor=("npk", "ct"))

        assert engines["phonon-2.5-english"] == engines["parakeet-ultra"] == ["cpu_parakeet"]
        assert engines["cohere-transcribe-2.0-nano"] == engines["cohere-transcribe-2.0"] == ["cpu_cohere"]
        assert engines["qwen3-asr-1.7b"] == ["openvino_qwen3_asr"]

    @pytest.mark.parametrize(("on_the_processor", "too_much"), [
        (("npk", "ct"), ["openvino_qwen3_asr"]),
        (("npk", "ct", "qasr", "nd"), []),
        ((), []),  # a checkout without Skryb's own engines, where nothing else can take Qwen's place
    ])
    def test_only_without_avx2_openvino_takes_too_much_memory_for_qwen_to_be_offered(self, monkeypatch, on_the_processor, too_much):
        self._engines(monkeypatch, "torch", on_the_processor=on_the_processor)

        assert [descriptor.engine_id for descriptor in descriptors_here() if descriptor.last_resort] == too_much

    def test_where_none_of_skrybs_own_engines_runs_openvino_comes_along_with_a_model_that_a_pytorch_here_cannot_run(self, monkeypatch):
        bare = self._engines(monkeypatch, "torch", "openvino", on_the_processor=())
        with_pytorch = self._engines(monkeypatch, "openvino", on_the_processor=())

        assert bare["phonon-2.5-english"] == bare["parakeet-ultra"] == with_pytorch["phonon-2.5-english"] == ["openvino_parakeet"]
        assert bare["qwen3-asr-1.7b"] == ["openvino_qwen3_asr"]
        assert (with_pytorch["parakeet-ultra"], with_pytorch["qwen3-asr-1.7b"]) == (["nano_parakeet"], ["qwen3_asr"])


class TestTheNpuEngine:
    """parakeet-ultra puts the encoder on the NPU on a GPU-less laptop."""

    @staticmethod
    def _ranked(kind: str, openvino_installed: bool, model: str | ModelInfo = "parakeet-ultra") -> list[str]:
        from skryb.transcription.engine_selector import rank_engines

        info = model if isinstance(model, ModelInfo) else get_model_info(model)
        descriptors = [
            replace(d, available=openvino_installed) if d.engine_id == "openvino_parakeet" else d
            for d in build_engine_registry().all_descriptors()
        ]
        hardware = HardwareProfile(kind=kind, device_name="test", gfx_arch=None)
        return [c.engine_id for c in rank_engines(info, hardware, descriptors)]

    def test_a_computer_without_a_gpu_runs_it_on_the_npu_engine_first(self) -> None:
        assert self._ranked("cpu", openvino_installed=True) == [
            "openvino_parakeet", "nano_parakeet",
        ]

    def test_without_openvino_installed_it_stays_on_pytorch(self) -> None:
        assert self._ranked("cpu", openvino_installed=False) == ["nano_parakeet"]

    @pytest.mark.parametrize("kind", ["amd_rocm", "nvidia_cuda"])
    def test_a_computer_with_a_gpu_keeps_it_on_pytorch(self, kind: str) -> None:
        assert self._ranked(kind, openvino_installed=True) == ["nano_parakeet"]

    def test_a_model_without_transformers_weights_never_goes_to_the_npu(self) -> None:
        assert self._ranked("cpu", True, model=_NEMO_ONLY_MODEL) == ["nano_parakeet"]

    def test_the_npu_engine_shares_the_parakeet_downloads(self, tmp_path: Path) -> None:
        from skryb.transcription.engine_registry import EngineSpec
        from skryb.transcription.openvino_parakeet_adapter import OpenVinoParakeetAdapter

        engine = build_engine_registry().build("openvino_parakeet", EngineSpec(
            model_name="parakeet-ultra", repo_id="moondream/parakeet-ultra",
            device="cpu", language="en", beam_size=1, model_dir=tmp_path,
        ))

        assert isinstance(engine, OpenVinoParakeetAdapter)
        assert engine.is_model_loaded() is False


class TestPhononDraftsForQwenOnAnNpu:
    """On an Intel NPU a pass of Qwen costs the same for one word piece or sixteen, so a guess of its text saves most passes."""

    @staticmethod
    def _qwen(models_dir: Path) -> object:
        from skryb.transcription.engine_registry import EngineSpec

        info = get_model_info("qwen3-asr-1.7b")
        return build_engine_registry().build("openvino_qwen3_asr", EngineSpec(
            model_name=info.name, repo_id=info.repo_id, device="cpu", language="en", beam_size=1,
            model_dir=models_dir, revision=info.revision,
        ))

    @staticmethod
    def _download_phonon(models_dir: Path, revision: str) -> None:
        repo = models_dir / "models--FermionResearch--Phonon-2.5-English"
        (repo / "snapshots" / revision).mkdir(parents=True)
        (repo / "snapshots" / revision / "phonon-2.5-en.bps.tar.zst").write_bytes(b"packed")
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text(revision)

    def test_a_downloaded_phonon_guesses_the_text_of_every_qwen_dictation_at_one_length_of_ten_seconds(
        self, tmp_path: Path,
    ) -> None:
        from skryb.transcription.openvino_parakeet_adapter import OpenVinoParakeetAdapter

        self._download_phonon(tmp_path, get_model_info("phonon-2.5-english").revision)

        drafter = self._qwen(tmp_path)._draft_engine

        assert isinstance(drafter, OpenVinoParakeetAdapter) and not drafter.is_model_loaded()
        assert drafter._lengths == (1024,)

    def test_without_phonon_or_with_another_version_of_it_qwen_runs_alone(self, tmp_path: Path) -> None:
        assert self._qwen(tmp_path)._draft_engine is None

        self._download_phonon(tmp_path, "0" * 40)

        assert self._qwen(tmp_path)._draft_engine is None


_TRANSFORMERS_LAYOUT_PARAKEETS = ["parakeet-ultra"]


class TestTheNativeParakeetEngine:
    """Parakeet Ultra and Bark run on the hand-written gfx1200 engine when its DLL is there."""

    @staticmethod
    def _ranked(gfx_arch: str | None, dll_installed: bool, model: str) -> list[str]:
        from skryb.transcription.engine_selector import rank_engines

        here = {"native_parakeet": dll_installed, "cpu_parakeet": True}
        descriptors = [replace(d, available=here.get(d.engine_id, d.available)) for d in build_engine_registry().all_descriptors()]
        hardware = HardwareProfile(kind="amd_rocm", device_name="AMD Radeon", gfx_arch=gfx_arch)
        return [c.engine_id for c in rank_engines(get_model_info(model), hardware, descriptors)]

    @pytest.mark.parametrize("gfx_arch", ["gfx1200", "gfx1201", "gfx1103", "gfx1032", "gfx1010"])
    @pytest.mark.parametrize("model", _TRANSFORMERS_LAYOUT_PARAKEETS)
    def test_an_rx_5000_to_9000_card_runs_it_on_the_native_engine_first(self, model: str, gfx_arch: str) -> None:
        assert self._ranked(gfx_arch, dll_installed=True, model=model) == ["native_parakeet", "nano_parakeet"]

    @pytest.mark.parametrize("gfx_arch", ["gfx906", "gfx1036", None])  # a Radeon VII, a desktop Ryzen's own graphics
    def test_another_amd_gpu_stays_on_pytorch(self, gfx_arch: str | None) -> None:
        assert self._ranked(gfx_arch, dll_installed=True, model="parakeet-ultra") == ["nano_parakeet"]

    def test_without_the_dll_it_stays_on_pytorch(self) -> None:
        assert self._ranked("gfx1200", dll_installed=False, model="parakeet-ultra") == ["nano_parakeet"]

    def test_an_rx_9060_xt_runs_phonon_on_it(self) -> None:
        assert self._ranked("gfx1200", dll_installed=True, model="phonon-2.5-english")[0] == "native_parakeet"

    @pytest.mark.parametrize(("gfx_arch", "dll_installed"), [("gfx1036", True), ("gfx1200", False)])
    def test_phonon_runs_on_the_processor_beside_any_other_card(self, gfx_arch: str, dll_installed: bool) -> None:
        assert self._ranked(gfx_arch, dll_installed=dll_installed, model="phonon-2.5-english")[0] == "cpu_parakeet"

    def test_it_shares_the_parakeet_downloads(self, tmp_path: Path) -> None:
        from skryb.transcription.engine_registry import EngineSpec
        from skryb.transcription.native_parakeet_adapter import NativeParakeetAdapter

        engine = build_engine_registry().build("native_parakeet", EngineSpec(
            model_name="parakeet-ultra", repo_id="moondream/parakeet-ultra",
            device="cuda", language="en", beam_size=1, model_dir=tmp_path,
        ))
        manager = build_composite_model_manager(
            tmp_path, MagicMock(), lambda: "native_parakeet", AllowAllLicensePolicy(), lambda: None,
        )

        assert isinstance(engine, NativeParakeetAdapter)
        assert engine.is_model_loaded() is False
        assert "parakeet-ultra" in {m.name for m in manager.list_models()}

    def test_the_cpu_fallback_after_it_fails_runs_parakeet_on_pytorch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("skryb.transcription.engine_factory.native_parakeet_dll", lambda: tmp_path / "npk.dll")
        find_spec = importlib.util.find_spec
        monkeypatch.setattr(  # without the optional NPU engine, PyTorch is the CPU's only Parakeet engine
            "importlib.util.find_spec", lambda name, *rest: None if name == "openvino" else find_spec(name, *rest),
        )

        engine = create_engine_for_active_model(
            _config(model_size="parakeet-ultra", device="cuda"), _paths(tmp_path), build_engine_registry(),
            _GPU, license_policy=AllowAllLicensePolicy(), device_override="cpu",
        )

        assert isinstance(engine, NanoParakeetAdapter)
        assert engine._device == "cpu"

    def test_pytorch_runs_parakeet_on_the_card_after_the_native_engine_would_not_start_there(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("skryb.transcription.engine_factory.native_parakeet_dll", lambda: tmp_path / "npk.dll")
        monkeypatch.setattr(
            "skryb.transcription.engine_factory.engines_with_model_on_disk",
            lambda *_args: frozenset({"native_parakeet", "nano_parakeet"}),
        )

        engine = create_engine_for_active_model(
            _config(model_size="parakeet-ultra", device="auto"), _paths(tmp_path), build_engine_registry(),
            _GPU, license_policy=AllowAllLicensePolicy(), device_override="cuda",
        )

        assert isinstance(engine, NanoParakeetAdapter)
        assert engine._device == "cuda"

    def test_startup_skips_torch_when_an_earlier_launch_found_an_rx_9060_xt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("skryb.transcription.engine_factory.native_parakeet_dll", lambda: tmp_path / "npk.dll")
        config = FakeConfig({"transcription.model_size": "parakeet-ultra", "transcription.engine": "auto"})
        remembered = HardwareProfile(kind="amd_rocm", device_name="AMD Radeon RX 9060 XT", gfx_arch="gfx1200")

        assert selectable_engine_ids(config, build_engine_registry(), tmp_path, remembered) == ("native_parakeet",)
        assert startup_requires_torch(config, build_engine_registry(), tmp_path, remembered) is False

    def test_startup_still_warms_torch_when_no_gpu_probe_is_remembered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("skryb.transcription.engine_factory.native_parakeet_dll", lambda: tmp_path / "npk.dll")
        config = FakeConfig({"transcription.model_size": "parakeet-ultra", "transcription.engine": "auto"})

        assert startup_requires_torch(config, build_engine_registry(), tmp_path) is True


class TestTheNativeEnginesOnNvidia:
    """The native engines run their NVIDIA build on a GTX 10 to RTX 50 series card."""

    _RTX_5060 = HardwareProfile(kind="nvidia_cuda", device_name="NVIDIA GeForce RTX 5060", gfx_arch="sm_120")

    @staticmethod
    def _ranked(gfx_arch: str | None, model: str) -> list[str]:
        from skryb.transcription.engine_selector import rank_engines

        descriptors = [replace(d, available=True) for d in build_engine_registry().all_descriptors()]
        hardware = HardwareProfile(kind="nvidia_cuda", device_name="NVIDIA GeForce RTX", gfx_arch=gfx_arch)
        return [c.engine_id for c in rank_engines(get_model_info(model), hardware, descriptors)]

    @pytest.mark.parametrize("gfx_arch", ["sm_120", "sm_89", "sm_86", "sm_75", "sm_61"])
    @pytest.mark.parametrize(("model", "native"), [
        ("parakeet-ultra", "native_parakeet"),
        ("qwen3-asr-1.7b", "native_qwen3_asr"),
    ])
    def test_a_gtx_10_to_rtx_50_card_runs_each_model_on_the_native_engine_first(
        self, gfx_arch: str, model: str, native: str,
    ) -> None:
        assert self._ranked(gfx_arch, model)[0] == native

    @pytest.mark.parametrize("gfx_arch", ["sm_52", "sm_80", None])
    def test_an_older_or_unprobed_nvidia_card_stays_on_pytorch(self, gfx_arch: str | None) -> None:
        assert self._ranked(gfx_arch, "parakeet-ultra") == ["nano_parakeet"]

    def test_the_nvidia_build_alone_makes_the_engine_available(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        (tmp_path / "npk_cuda.dll").write_bytes(b"MZ")
        monkeypatch.setenv("NPK_CUDA_DLL", str(tmp_path / "npk_cuda.dll"))

        assert build_engine_registry().descriptor("native_parakeet").available

    @pytest.mark.parametrize(("hardware", "dll"), [
        (_RTX_5060, "npk_cuda.dll"),
        (HardwareProfile(kind="amd_rocm", device_name="AMD Radeon RX 9060 XT", gfx_arch="gfx1200"), "npk.dll"),
    ])
    def test_the_adapter_loads_the_build_for_the_gpu_it_was_picked_for(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hardware: HardwareProfile, dll: str,
    ) -> None:
        from skryb.transcription.native_parakeet_adapter import NativeParakeetAdapter

        for name, variable in (("npk.dll", "NPK_DLL"), ("npk_cuda.dll", "NPK_CUDA_DLL")):
            (tmp_path / name).write_bytes(b"MZ")
            monkeypatch.setenv(variable, str(tmp_path / name))

        engine = create_engine_for_active_model(
            _config(model_size="parakeet-ultra"), _paths(tmp_path), build_engine_registry(),
            FakeHardwareDetector(hardware), license_policy=AllowAllLicensePolicy(),
        )

        assert isinstance(engine, NativeParakeetAdapter)
        assert engine._dll_path == tmp_path / dll


class TestCohereTranscribe:
    """Both sizes run on Skryb's own engines and on nothing else, and are packed once for all of them."""

    _CARD = HardwareProfile(kind="amd_rocm", device_name="AMD Radeon RX 9060 XT", gfx_arch="gfx1200")
    _OLD_CARD = HardwareProfile(kind="amd_rocm", device_name="AMD Radeon VII", gfx_arch="gfx906")
    _NO_CARD = HardwareProfile(kind="cpu", device_name="", gfx_arch=None)
    _CORE_5_320 = replace(_NO_CARD, npu="FD3E", has_npu=True)
    _ANOTHER_NPU = replace(_NO_CARD, has_npu=True)

    @pytest.mark.parametrize("model", ["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"])
    @pytest.mark.parametrize(("hardware", "runs_on"), [
        (_CARD, ["Graphics card"]),
        (_OLD_CARD, ["Processor"]),
        (_NO_CARD, ["Processor"]),
        (_ANOTHER_NPU, ["Processor"]),
        # Nobody has tried it on a real one, so it is there to be picked and never picks itself.
        (_CORE_5_320, ["Processor", "NPU (not tried yet)"]),
    ])
    def test_it_runs_on_a_card_or_the_processor_and_on_the_one_npu_only_when_that_is_picked(
        self, hardware: HardwareProfile, runs_on: list[str], model: str,
    ) -> None:
        from skryb.transcription.engine_selector import rank_engines

        descriptors = [replace(d, available=True) for d in build_engine_registry().all_descriptors()]

        assert [engine.display_name for engine in rank_engines(get_model_info(model), hardware, descriptors)] == runs_on

    @pytest.mark.parametrize(("missing", "there"), [
        ((), {"native_cohere", "cpu_cohere", "openvino_cohere"}),
        (("openvino",), {"native_cohere", "cpu_cohere"}),
        (("ct",), {"native_cohere"}),
        (("qasr",), {"cpu_cohere", "openvino_cohere"}),
    ])
    def test_each_engine_is_there_once_all_it_is_made_of_is(self, monkeypatch, missing: tuple[str, ...], there: set[str]) -> None:
        monkeypatch.setattr(engine_factory, "native_engine_dll", lambda **_build: None if "qasr" in missing else Path("qasr.dll"))
        monkeypatch.setattr(engine_factory, "native_cpu_dll", lambda name: None if name in missing else Path(f"{name}_cpu.dll"))
        monkeypatch.setattr(importlib.util, "find_spec", lambda name, *_rest: None if name in missing else MagicMock())

        assert {d.engine_id for d in descriptors_here() if d.available and d.engine_id.endswith("cohere")} == there

    def test_a_download_is_packed_as_it_finishes_and_only_once(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        packed: list[Path] = []

        def pack(snapshot: Path, writer: PackWriter) -> None:
            packed.append(snapshot)
            writer.tensor("weights", np.ones(8, np.float32))

        monkeypatch.setattr("skryb.transcription.cohere_pack.pack", pack)

        for _ in range(2):
            engine_factory.prepare_cohere(tmp_path)

        assert packed == [tmp_path]
        assert (tmp_path / ".native-cpu" / "cohere.bin").stat().st_size > 0


class TestBuildEngineRegistry:
    def test_should_register_only_surviving_engines(self) -> None:
        registry = build_engine_registry()

        assert {d.engine_id for d in registry.all_descriptors()} == {
            "nano_parakeet", "nemotron_streaming", "native_qwen3_asr", "openvino_parakeet",
            "native_parakeet", "qwen3_asr", "openvino_qwen3_asr", "native_jais_asr", "openvino_jais_asr",
            "cpu_parakeet", "cpu_qwen3_asr", "native_cohere", "cpu_cohere", "openvino_cohere",
        }


class TestResolveEngineId:
    def test_should_return_explicit_engine(self) -> None:
        engine_id = resolve_engine_id(
            _config(engine="nano_parakeet"),
            PARAKEET_MODELS[DEFAULT_MODEL],
            _GPU,
            build_engine_registry(),
        )

        assert engine_id == "nano_parakeet"

    def test_should_pick_recommended_engine_in_auto_mode(self) -> None:
        engine_id = resolve_engine_id(
            _config(), PARAKEET_MODELS[DEFAULT_MODEL], _GPU,
            build_engine_registry(),
        )

        assert engine_id == "nano_parakeet"

    def test_should_prefer_installed_compatible_engine(self) -> None:
        engine_id = resolve_engine_id(
            _config(), _DUAL_ENGINE_MODEL, _GPU, build_engine_registry(),
            installed_engines=frozenset(["nemotron_streaming"]),
        )

        assert engine_id == "nemotron_streaming"

    def test_should_raise_when_no_engine_is_compatible(self) -> None:
        incompatible = ModelInfo(
            name="x", size_mb=1, description="x", compatible_engines=(),
        )

        with pytest.raises(ConfigurationError):
            resolve_engine_id(
                _config(), incompatible, _GPU, build_engine_registry(),
            )


def _fake_snapshot(models_dir: Path, repo_id: str, sha: str = "abc123") -> None:
    repo_dir = models_dir / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / sha
    snapshot.mkdir(parents=True)
    (snapshot / "model.nemo").write_text("")
    refs_main = repo_dir / "refs" / "main"
    refs_main.parent.mkdir(parents=True, exist_ok=True)
    refs_main.write_text(sha)


class TestEnginesWithModelOnDisk:
    def test_should_return_empty_when_model_is_not_cached(
        self, tmp_path: Path,
    ) -> None:
        result = engines_with_model_on_disk(
            PARAKEET_MODELS[DEFAULT_MODEL], tmp_path,
        )

        assert result == frozenset()

    def test_should_detect_loadable_parakeet_snapshot(
        self, tmp_path: Path,
    ) -> None:
        _fake_snapshot(tmp_path, _NEMO_ONLY_MODEL.repo_id)

        result = engines_with_model_on_disk(_NEMO_ONLY_MODEL, tmp_path)

        assert result == frozenset(["nano_parakeet"])

    def test_should_ignore_a_cache_at_a_different_commit_than_the_pin(
        self, tmp_path: Path,
    ) -> None:
        _fake_snapshot(tmp_path, _PINNED_MODEL.repo_id, sha="stale")

        result = engines_with_model_on_disk(_PINNED_MODEL, tmp_path)

        assert result == frozenset()

    def test_should_detect_a_cache_at_the_pinned_commit(
        self, tmp_path: Path,
    ) -> None:
        _fake_snapshot(tmp_path, _PINNED_MODEL.repo_id, sha=_PINNED_SHA)

        result = engines_with_model_on_disk(_PINNED_MODEL, tmp_path)

        assert result == frozenset(["nano_parakeet"])


class TestCreateEngineForActiveModel:
    def test_should_build_nano_parakeet_adapter(self, tmp_path: Path) -> None:
        engine = create_engine_for_active_model(
            _config(engine="nano_parakeet", device="cpu"),
            _paths(tmp_path),
            build_engine_registry(),
            _CPU,
            license_policy=AllowAllLicensePolicy(),
        )

        assert isinstance(engine, NanoParakeetAdapter)
        assert engine._repo_id == "moondream/parakeet-ultra"

    def test_device_override_should_force_cpu(self, tmp_path: Path) -> None:
        engine = create_engine_for_active_model(
            _config(device="cuda"), _paths(tmp_path), build_engine_registry(),
            _GPU, license_policy=AllowAllLicensePolicy(), device_override="cpu",
        )

        assert isinstance(engine, NanoParakeetAdapter)
        assert engine._device == "cpu"

class TestAnInstallWithoutPytorch:
    @pytest.fixture
    def registry(self) -> EngineRegistry:
        with without("torch"):
            return build_engine_registry()

    def test_the_engines_that_run_on_it_are_left_out(self, registry: EngineRegistry) -> None:
        for engine_id in ("nano_parakeet", "qwen3_asr"):
            assert registry.descriptor(engine_id).available is False

    def test_only_the_model_that_brings_it_along_can_write_while_you_talk(self, registry: EngineRegistry) -> None:
        can = [name for name, info in ALL_MODELS.items() if model_supports_streaming(info, registry.all_descriptors())]

        assert can == ["nemotron-speech-streaming-en-0.6b"]


class TestModelManagers:
    def test_default_manager_should_list_all_models(self, tmp_path: Path) -> None:
        manager = create_model_manager(
            tmp_path, MagicMock(), AllowAllLicensePolicy(), lambda: None,
        )

        assert {m.name for m in manager.list_models()} == set(ALL_MODELS)

    def test_composite_manager_should_list_all_models(
        self, tmp_path: Path,
    ) -> None:
        manager = build_composite_model_manager(
            tmp_path, MagicMock(),
            active_engine_provider=lambda: "nano_parakeet",
            license_policy=AllowAllLicensePolicy(),
            hardware=lambda: None,
        )

        assert {m.name for m in manager.list_models()} == set(ALL_MODELS)


def _torch_free(registry: EngineRegistry) -> EngineRegistry:
    return EngineRegistry(
        descriptors=[
            replace(descriptor, requires_torch=False)
            for descriptor in registry.all_descriptors()
        ],
        builders={},
    )


class TestSelectableEngineIds:
    """Startup reads this before importing anything, so it has to answer
    from the config and the catalogue alone.
    """

    def test_should_name_only_the_explicitly_configured_engine(self) -> None:
        ids = selectable_engine_ids(
            _config(engine="qwen3_asr"), build_engine_registry(),
        )

        assert ids == ("qwen3_asr",)

    def test_should_offer_the_models_compatible_engines_in_auto_mode(
        self,
    ) -> None:
        ids = selectable_engine_ids(_config(), build_engine_registry())

        assert ids == PARAKEET_MODELS[DEFAULT_MODEL].compatible_engines

    def test_should_widen_to_every_engine_for_an_unknown_model(self) -> None:
        registry = build_engine_registry()

        ids = selectable_engine_ids(
            _config(model_size="retired-model"), registry,
        )

        assert set(ids) == {d.engine_id for d in registry.all_descriptors()}


class TestStartupRequiresTorch:
    def test_should_require_torch_for_the_shipped_engines(self) -> None:
        assert startup_requires_torch(_config(), build_engine_registry()) is True

    def test_should_not_require_torch_when_every_candidate_declares_none(
        self,
    ) -> None:
        registry = _torch_free(build_engine_registry())

        assert startup_requires_torch(_config(), registry) is False


class TestResolveDevice:
    def test_should_return_the_explicitly_configured_device(self) -> None:
        device = resolve_device(
            _config(device="cpu"), build_engine_registry(), _GPU,
            ("nano_parakeet",),
        )

        assert device == "cpu"

    def test_should_resolve_auto_from_the_probe_for_a_torch_engine(
        self,
    ) -> None:
        device = resolve_device(
            _config(), build_engine_registry(), _GPU, ("nano_parakeet",),
        )

        assert device == "cuda"

    def test_should_leave_auto_to_a_torch_free_engine_without_probing(
        self,
    ) -> None:
        detector = FakeHardwareDetector()

        device = resolve_device(
            _config(), _torch_free(build_engine_registry()), detector,
            ("nano_parakeet",),
        )

        assert device == "auto"
        assert detector.detect_calls == 0


class TestEngineResolutionSkipsTheProbe:
    """The probe imports torch. When every engine that could drive the
    model runs on every hardware kind, ranking cannot change with the
    answer - so it must not be asked for one.
    """

    def test_should_resolve_a_hardware_agnostic_model_without_probing(
        self,
    ) -> None:
        detector = FakeHardwareDetector()

        engine_id = resolve_engine_id(
            _config(), _NEMO_ONLY_MODEL, detector, build_engine_registry(),
        )

        assert engine_id == "nano_parakeet"
        assert detector.detect_calls == 0

    def test_should_probe_when_a_candidate_is_gpu_only(self) -> None:
        detector = FakeHardwareDetector()

        resolve_engine_id(
            _config(), _DUAL_ENGINE_MODEL, detector, build_engine_registry(),
        )

        assert detector.detect_calls == 1


class TestTheProcessorEngine:
    """Parakeet and Qwen3-ASR run on hand-written processor engines on a PC without a GPU, when their DLLs are there."""

    _CPU_ONLY = HardwareProfile(kind="cpu", device_name="CPU", gfx_arch=None)
    _TUNED_NPU = HardwareProfile(kind="cpu", device_name="CPU", gfx_arch=None, npu="FD3E", has_npu=True)
    _OTHER_NPU = HardwareProfile(kind="cpu", device_name="CPU", gfx_arch=None, has_npu=True)

    @pytest.fixture(autouse=True)
    def _processor_dll_present(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(
            "skryb.transcription.engine_factory.native_cpu_dll", lambda engine: tmp_path / f"{engine}_cpu_avx2.dll",
        )

    @staticmethod
    def _picked(model: str, hardware: HardwareProfile, override: str | None = None, engine: str = "auto") -> str:
        built: list[str] = []
        registry = build_engine_registry()
        recording = EngineRegistry(
            descriptors=[
                replace(d, available=True) if d.engine_id.startswith("openvino") else d for d in registry.all_descriptors()
            ],
            builders={d.engine_id: lambda spec, name=d.engine_id: built.append(name) or MagicMock() for d in registry.all_descriptors()},
        )
        create_engine_for_active_model(
            _config(model_size=model, engine=engine), _paths(Path("no models")), recording, FakeHardwareDetector(hardware),
            license_policy=AllowAllLicensePolicy(), device_override=override,
        )
        return built[0]

    @pytest.mark.parametrize(("model", "engine"), [
        ("phonon-2.5-english", "cpu_parakeet"), ("parakeet-ultra", "cpu_parakeet"), ("qwen3-asr-1.7b", "cpu_qwen3_asr"),
    ])
    def test_a_computer_without_a_gpu_runs_the_model_on_it(self, model: str, engine: str) -> None:
        assert self._picked(model, self._CPU_ONLY) == engine

    @pytest.mark.parametrize(("model", "engine"), [
        ("phonon-2.5-english", "openvino_parakeet"), ("parakeet-ultra", "openvino_parakeet"),
        ("qwen3-asr-1.7b", "openvino_qwen3_asr"),
    ])
    def test_a_tuned_npu_still_comes_first(self, model: str, engine: str) -> None:
        assert self._picked(model, self._TUNED_NPU) == engine

    @pytest.mark.parametrize(("model", "todays"), [
        ("parakeet-ultra", "openvino_parakeet"), ("qwen3-asr-1.7b", "openvino_qwen3_asr"),
    ])
    def test_with_an_npu_skryb_was_not_tuned_on_the_engine_that_ran_before_stays_first(self, model: str, todays: str) -> None:
        assert self._picked(model, self._OTHER_NPU) == todays

    def test_the_model_page_names_an_npu_skryb_was_not_tuned_on_too(self) -> None:
        from skryb.transcription.engine_selector import rank_engines

        descriptors = [replace(d, available=True) for d in build_engine_registry().all_descriptors()]
        best = rank_engines(get_model_info("qwen3-asr-1.7b"), self._OTHER_NPU, descriptors)[0]

        assert (best.engine_id, best.reason) == ("openvino_qwen3_asr", "Best for your Intel NPU.")

    @pytest.mark.parametrize(("model", "engine"), [
        ("parakeet-ultra", "cpu_parakeet"), ("qwen3-asr-1.7b", "cpu_qwen3_asr"),
    ])
    def test_it_takes_over_where_openvino_does_not_load(self, model: str, engine: str) -> None:
        assert self._picked(model, self._OTHER_NPU, override="cpu") == engine

    def test_phonon_ran_on_the_processor_before_with_such_an_npu_so_it_comes_first_and_the_npu_next(self) -> None:
        assert self._picked("phonon-2.5-english", self._OTHER_NPU) == "cpu_parakeet"
        assert self._picked("phonon-2.5-english", self._OTHER_NPU, override="cpu") == "openvino_parakeet"

    @pytest.mark.parametrize("kind", ["amd_rocm", "nvidia_cuda"])
    def test_a_computer_with_a_gpu_never_starts_on_it(self, kind: str) -> None:
        assert self._picked("parakeet-ultra", HardwareProfile(kind=kind, device_name="GPU", gfx_arch=None)) == "nano_parakeet"

    @pytest.mark.parametrize(("model", "next_best"), [
        ("phonon-2.5-english", "openvino_parakeet"), ("parakeet-ultra", "openvino_parakeet"),
        ("qwen3-asr-1.7b", "openvino_qwen3_asr"),
    ])
    def test_when_it_does_not_load_the_next_best_engine_is_tried_instead_of_the_same_one(
        self, model: str, next_best: str,
    ) -> None:
        assert self._picked(model, self._CPU_ONLY, override="cpu") == next_best

    @pytest.mark.parametrize(("model", "chosen", "next_best"), [
        ("phonon-2.5-english", "cpu_parakeet", "openvino_parakeet"), ("parakeet-ultra", "cpu_parakeet", "openvino_parakeet"),
        ("qwen3-asr-1.7b", "cpu_qwen3_asr", "openvino_qwen3_asr"),
    ])
    def test_so_it_is_when_it_was_chosen_on_a_computer_with_a_gpu(
        self, monkeypatch: pytest.MonkeyPatch, model: str, chosen: str, next_best: str,
    ) -> None:
        for dll in ("native_parakeet_dll", "native_engine_dll"):
            monkeypatch.setattr(f"skryb.transcription.engine_factory.{dll}", lambda cuda=False: Path("there.dll"))
        rx_9060_xt = HardwareProfile(kind="amd_rocm", device_name="AMD Radeon RX 9060 XT", gfx_arch="gfx1200")

        assert self._picked(model, rx_9060_xt, override="cpu", engine=chosen) == next_best

    def test_a_gpu_only_engine_that_does_not_load_hands_over_to_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("skryb.transcription.engine_factory.native_parakeet_dll", lambda cuda=False: Path("npk.dll"))
        rx_9060_xt = HardwareProfile(kind="amd_rocm", device_name="AMD Radeon RX 9060 XT", gfx_arch="gfx1200")

        assert self._picked("parakeet-ultra", rx_9060_xt, override="cpu") == "cpu_parakeet"

    @pytest.mark.parametrize("phonon_downloaded", [True, False])
    def test_qwen_gets_phonon_to_write_its_drafts_when_it_is_downloaded(
        self, tmp_path: Path, phonon_downloaded: bool,
    ) -> None:
        for name in ("qwen3-asr-1.7b", *["phonon-2.5-english"] * phonon_downloaded):
            info = get_model_info(name)
            repo = tmp_path / f"models--{info.repo_id.replace('/', '--')}"
            (repo / "snapshots" / info.revision).mkdir(parents=True)
            for file in ("config.json", "model.safetensors", "phonon-2.5-en.bps.tar.zst"):
                (repo / "snapshots" / info.revision / file).write_bytes(b"{}")
            (repo / "refs").mkdir()
            (repo / "refs" / "main").write_text(info.revision)

        engine = create_engine_for_active_model(
            _config(model_size="qwen3-asr-1.7b"), _paths(tmp_path), build_engine_registry(),
            FakeHardwareDetector(self._CPU_ONLY), license_policy=AllowAllLicensePolicy(),
        )

        assert (engine._draft_engine is not None) is phonon_downloaded

    def test_startup_loads_it_without_torch(self, tmp_path: Path) -> None:
        config = FakeConfig({"transcription.model_size": "phonon-2.5-english", "transcription.engine": "auto"})

        assert startup_requires_torch(config, build_engine_registry(), tmp_path, self._CPU_ONLY) is False


class TestPhononOnTheProcessor:
    """Phonon-2.5 English runs on the processor of any PC, whatever card it has."""

    @pytest.fixture(autouse=True)
    def _processor_dll_present(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr("skryb.transcription.engine_factory.native_cpu_dll", lambda engine: tmp_path / f"{engine}_cpu_avx2.dll")

    def _installed(self, models_dir: Path) -> Path:
        model_info = get_model_info("phonon-2.5-english")
        repo = models_dir / "models--FermionResearch--Phonon-2.5-English"
        snapshot = repo / "snapshots" / model_info.revision
        snapshot.mkdir(parents=True)
        (snapshot / "phonon-2.5-en.bps.tar.zst").write_bytes(b"zstd tar")
        (snapshot / "config.json").write_text("{}")
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text(model_info.revision)
        return snapshot

    @pytest.mark.parametrize("hardware", [_CPU, _GPU])
    def test_auto_runs_it_there_without_a_tuned_npu(self, hardware: FakeHardwareDetector) -> None:
        engine_id = resolve_engine_id(
            _config(model_size="phonon-2.5-english"), get_model_info("phonon-2.5-english"),
            hardware, build_engine_registry(),
        )

        assert engine_id == "cpu_parakeet"

    def _ranked_with_openvino(self, hardware: HardwareProfile) -> tuple:
        from skryb.transcription.engine_selector import rank_engines

        descriptors = [
            replace(d, available=True) if d.engine_id == "openvino_parakeet" else d
            for d in build_engine_registry().all_descriptors()
        ]
        return rank_engines(get_model_info("phonon-2.5-english"), hardware, descriptors)

    def test_a_computer_without_a_gpu_or_a_tuned_npu_can_still_choose_the_npu_engine(self) -> None:
        hardware = HardwareProfile(kind="cpu", device_name="Intel Core Ultra 7 268V", gfx_arch=None)

        assert [c.engine_id for c in self._ranked_with_openvino(hardware)] == ["cpu_parakeet", "openvino_parakeet"]

    def test_a_core_series_3_npu_puts_the_npu_engine_first(self) -> None:
        hardware = HardwareProfile(kind="cpu", device_name="CPU", gfx_arch=None, npu="FD3E")

        ranked = self._ranked_with_openvino(hardware)

        assert [c.engine_id for c in ranked] == ["openvino_parakeet", "cpu_parakeet"]
        assert ranked[0].reason == "Best for your Intel NPU."

    def test_a_tuned_npu_without_openvino_installed_stays_on_the_processor(self) -> None:
        from skryb.transcription.engine_selector import rank_engines

        descriptors = [
            replace(d, available=False) if d.engine_id == "openvino_parakeet" else d
            for d in build_engine_registry().all_descriptors()
        ]
        hardware = HardwareProfile(kind="cpu", device_name="CPU", gfx_arch=None, npu="FD3E")

        ranked = rank_engines(get_model_info("phonon-2.5-english"), hardware, descriptors)

        assert [c.engine_id for c in ranked] == ["cpu_parakeet"]
        assert ranked[0].reason == "Best for your processor."

    @pytest.mark.parametrize("hardware", [_CPU, _GPU])
    def test_the_engine_opens_the_pinned_snapshot_on_any_hardware(
        self, tmp_path: Path, hardware: FakeHardwareDetector,
    ) -> None:
        from skryb.transcription.cpu_parakeet_adapter import CpuParakeetAdapter

        snapshot = self._installed(tmp_path)

        engine = create_engine_for_active_model(
            _config(model_size="phonon-2.5-english"), _paths(tmp_path),
            build_engine_registry(), hardware,
            license_policy=AllowAllLicensePolicy(),
        )

        assert isinstance(engine, CpuParakeetAdapter)
        assert engine._snapshot == snapshot

    def test_a_snapshot_at_another_commit_is_not_opened(self, tmp_path: Path) -> None:
        snapshot = self._installed(tmp_path)
        (snapshot.parent.parent / "refs" / "main").write_text("0" * 40)

        assert engines_with_model_on_disk(get_model_info("phonon-2.5-english"), tmp_path) == frozenset()

    def test_the_composite_manager_finds_it_among_the_parakeet_downloads(
        self, tmp_path: Path,
    ) -> None:
        manager = build_composite_model_manager(
            tmp_path, MagicMock(), lambda: "nano_parakeet", AllowAllLicensePolicy(), lambda: None,
        )
        self._installed(tmp_path)

        assert manager.has_model("phonon-2.5-english") is True
        assert manager.is_installed("phonon-2.5-english") is True


class TestQwen3StartupStaysTorchFreeOnTheRx9060Xt:
    """Qwen3-ASR has a torch engine for everyone and a torch-free one for gfx1200.
    A launch decides about torch before probing, so it reads the probe a past launch saved."""

    _RX_9060_XT = HardwareProfile(kind="amd_rocm", device_name="AMD Radeon RX 9060 XT", gfx_arch="gfx1200")

    @pytest.fixture(autouse=True)
    def _native_dll_present(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(
            "skryb.transcription.engine_factory.native_engine_dll", lambda: tmp_path / "qasr.dll",
        )

    def _config(self) -> FakeConfig:
        return FakeConfig({"transcription.model_size": "qwen3-asr-1.7b", "transcription.engine": "auto"})

    def test_with_the_remembered_rx_9060_xt_it_picks_the_native_engine_and_skips_torch(self, tmp_path: Path) -> None:
        registry = build_engine_registry()

        assert selectable_engine_ids(self._config(), registry, tmp_path, self._RX_9060_XT) == ("native_qwen3_asr",)
        assert startup_requires_torch(self._config(), registry, tmp_path, self._RX_9060_XT) is False

    @pytest.mark.parametrize("hardware", [
        HardwareProfile(kind="nvidia_cuda", device_name="NVIDIA GeForce RTX 4070", gfx_arch=None),
        HardwareProfile(kind="amd_rocm", device_name="AMD Radeon VII", gfx_arch="gfx906"),
    ])
    def test_on_any_other_gpu_it_runs_on_transformers_and_warms_torch(self, tmp_path: Path, hardware: HardwareProfile) -> None:
        registry = build_engine_registry()

        assert selectable_engine_ids(self._config(), registry, tmp_path, hardware) == ("qwen3_asr",)
        assert startup_requires_torch(self._config(), registry, tmp_path, hardware) is True

    @pytest.mark.parametrize("npu", [None, "FD3E"])
    def test_on_a_computer_without_a_gpu_it_runs_on_openvino_and_skips_torch(self, tmp_path: Path, npu: str | None) -> None:
        registry = build_engine_registry()
        hardware = HardwareProfile(kind="cpu", device_name="CPU", gfx_arch=None, npu=npu)

        assert selectable_engine_ids(self._config(), registry, tmp_path, hardware) == ("openvino_qwen3_asr",)
        assert startup_requires_torch(self._config(), registry, tmp_path, hardware) is False

    def test_before_any_probe_has_been_saved_it_plans_for_torch(self, tmp_path: Path) -> None:
        assert startup_requires_torch(self._config(), build_engine_registry(), tmp_path) is True


def test_a_named_model_is_built_instead_of_the_configured_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_factory, "native_cpu_dll", lambda engine: tmp_path / f"{engine}_cpu_avx2.dll")
    no_gpu = FakeHardwareDetector(HardwareProfile(kind="cpu", device_name="", gfx_arch=None))

    with pytest.raises(ConfigurationError, match="Phonon-2.5-English isn't downloaded"):
        create_engine_for_active_model(
            _config(model_size="parakeet-ultra"), _paths(tmp_path), build_engine_registry(), no_gpu,
            license_policy=AllowAllLicensePolicy(), model_name="phonon-2.5-english",
        )
