"""Three files name the chips of the native engines: the builds, the app and its launcher. They must agree."""

import re
from pathlib import Path

from skryb.transcription.native_engine_dll import NATIVE_GPU_ARCHS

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
