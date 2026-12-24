"""The builds, the app and its launcher must agree on the native engines' chips and on who has tried the card."""

import re
from pathlib import Path

from skryb.transcription.cached_hardware_detector import (
    _CHECKED_BY_KEY,
    _HIP_DEVICE_KEY,
    _HIP_RUNTIME_KEY,
)
from skryb.transcription.cpu_pack_file import PACK_DIRECTORY_NAME
from skryb.transcription.driver_hardware_detector import _OURS
from skryb.transcription.model_info import ALL_MODELS
from skryb.transcription.native_cohere_adapter import _FILES
from skryb.transcription.native_engine_dll import NATIVE_GPU_ARCHS
from skryb.transcription.native_qwen3_asr_adapter import packed_model_path

_NATIVE = Path(__file__).resolve().parents[2] / "native"
_RUNS_THE_CODE_OF = {"sm_87": "sm_86", "sm_121": "sm_120"}  # NVIDIA: code for 8.6 runs on every later 8.x


def _read(name: str) -> str:
    return (_NATIVE / name).read_text(encoding="utf-8")


def test_the_app_uses_the_amd_engines_on_exactly_the_chips_they_are_built_for() -> None:
    families = "".join(re.findall(r"^RX_\d+=(.+)$", _read("engine/amd_archs.sh"), re.MULTILINE))

    assert re.findall(r"gfx\d+", families) == [chip for chip in NATIVE_GPU_ARCHS if chip.startswith("gfx")]


def test_the_app_uses_the_nvidia_engines_on_exactly_the_chips_they_are_built_for() -> None:
    used = {_RUNS_THE_CODE_OF.get(chip, chip) for chip in NATIVE_GPU_ARCHS if chip.startswith("sm_")}

    assert set(re.findall(r"code=(sm_\d+)", _read("cuda/build.py"))) == used


def test_the_launcher_starts_loading_the_model_on_the_same_chips_as_the_app() -> None:
    chips = _read("host/skryb_host.c").split("NATIVE_CHIPS[] = {")[1].split("};")[0]

    assert tuple(re.findall(r'"(\w+)"', chips)) == NATIVE_GPU_ARCHS


def test_the_launcher_loads_the_very_file_early_that_the_app_loads() -> None:
    """At the commit the app downloads. A model that runs on one of these engines and isn't in the list would come up later."""
    table = _read("host/skryb_host.c").split("EARLY_MODELS[] = {")[1].split("\n};")[0]
    early = {
        model: (engine, repo.replace("--", "/"), revision, packed.replace("\\\\", "/"))
        for model, engine, repo, revision, packed in re.findall(
            r'{"([^"]+)", "([^"]+)",\s+L"models--([^"\\]+)\\\\snapshots\\\\(\w+)\\\\([^"]+)"', table,
        )
    }
    files = {"native_qwen3_asr": packed_model_path(Path()).as_posix(), "native_cohere": f"{PACK_DIRECTORY_NAME}/{_FILES[8]}"}

    assert len(early) == table.count("{")
    assert all(packed == files[engine] for engine, _, _, packed in early.values())
    for name, info in ALL_MODELS.items():
        for engine in files.keys() & set(info.compatible_engines):
            assert early[name] == (engine, info.repo_id, info.revision, files[engine])


def test_the_launcher_loads_the_model_early_only_on_a_card_that_its_own_version_of_the_app_has_tried() -> None:
    launcher = _read("host/skryb_host.c")

    assert f'"{_CHECKED_BY_KEY.rsplit(".", 1)[1]}", checked_by, sizeof(checked_by))' in launcher
    assert "if (strcmp(checked_by, SKRYB_VERSION) != 0)\n        return;" in launcher
    assert '/DSKRYB_VERSION="{version}"' in _read("../release/app_exe.py")


def test_the_launcher_uses_the_card_and_the_copy_of_amds_runtime_that_passed_the_trial() -> None:
    launcher = _read("host/skryb_host.c")

    for key, variable in ((_HIP_RUNTIME_KEY, "hip_runtime"), (_HIP_DEVICE_KEY, "hip_device")):
        assert f'"{key.rsplit(".", 1)[1]}", {variable}, sizeof({variable}))' in launcher
    assert 'strcmp(hip_runtime, "driver") != 0 && !(beside_copy(NULL, ROCM_CORE_BIN' in launcher
    assert r'AMD_RUNTIME L"amd-runtime\\bin"' in launcher
    assert 'AppPaths().models_dir / "amd-runtime" / "bin"' in _read("../skryb/transcription/native_engine_dll.py")
    assert f'"%s{_OURS}", device)' in launcher
    assert launcher.index("show_only_card(hip_device);") < launcher.index("CreateThread(NULL, 0, qasr_preload_thread_proc")


def test_every_engine_checks_itself_on_the_card_before_it_misses_its_model() -> None:
    """A card is first tried by loading each engine without a model: driver_hardware_detector.try_card."""
    assert "if (GetFileAttributesA(path) == INVALID_FILE_ATTRIBUTES) e->s = open_card();" in _read("engine/engine.hip")
    for engine in (_read("parakeet/engine.hip"), _read("diar/engine.hip")):
        assert engine.index("gpu_self_check(s)") < engine.rindex('"cannot open "')


def test_the_launcher_has_amds_runtime_give_memory_back_before_it_loads_the_engine_that_starts_it() -> None:
    """The runtime reads that once, when it starts, so setting it in Python alone would come too late."""
    launcher = _read("host/skryb_host.c")

    setting = launcher.index('SetEnvironmentVariableW(L"GPU_RESOURCE_CACHE_SIZE", L"0");')
    assert launcher.index("static void maybe_start_qasr_preload(") < setting
    assert setting < launcher.index("CreateThread(NULL, 0, qasr_preload_thread_proc")
    assert 'os.environ.setdefault("GPU_RESOURCE_CACHE_SIZE", "0")' in _read("../skryb/__main__.py")


def test_the_launcher_and_the_app_leave_the_same_mark_while_a_model_loads() -> None:
    assert r'L"%s\\Skryb\\model-loading", appdata' in _read("host/skryb_host.c")
    assert '(os.environ["APPDATA"], "Skryb", "model-loading")' in _read("../skryb/transcription/load_mark.py")
