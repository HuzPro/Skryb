"""Where the native engines are on this machine: ``qasr.dll`` (Qwen3-ASR), ``npk.dll`` (Parakeet TDT)
and ``nd.dll`` (the meeting diarizer), each with an NVIDIA build beside it
(``qasr_cuda.dll`` and so on, from ``native/cuda/build.py``).

The processor engines (``native/cpu``) come in one build per instruction set: ``npk_cpu_avx2.dll`` and so on.

Kept free of heavy imports: the engine registry asks at startup.
"""

import ctypes
import importlib.util
import logging
import os
import struct
import sys
from collections.abc import Mapping
from functools import cache
from pathlib import Path

from skryb.core.installed_versions import packages_of_035
from skryb.core.paths import AppPaths
from skryb.transcription.engine_types import HipRuntime

_logger = logging.getLogger(__name__)

SYSTEM32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
HIP_DLL = "amdhip64_7.dll"

DLL_ENV = "QASR_DLL"
# The release ships it in the wheel next to this module; a source checkout
# builds it with native/engine/build.sh.
SHIPPED_DLL = Path(__file__).with_name("qasr.dll")
DEV_BUILD_DLL = Path(__file__).resolve().parents[2] / "native" / "engine" / "build" / "qasr.dll"


PARAKEET_DLL_ENV = "NPK_DLL"
SHIPPED_PARAKEET_DLL = Path(__file__).with_name("npk.dll")
DEV_BUILD_PARAKEET_DLL = Path(__file__).resolve().parents[2] / "native" / "parakeet" / "build" / "npk.dll"

DIARIZER_DLL_ENV = "ND_DLL"
SHIPPED_DIARIZER_DLL = Path(__file__).with_name("nd.dll")
DEV_BUILD_DIARIZER_DLL = Path(__file__).resolve().parents[2] / "native" / "diar" / "build" / "nd.dll"

# The CPU decoder behind the NPU engine (native/tdt): plain C, so it needs no GPU and has no NVIDIA twin.
TDT_DLL_ENV = "TDT_CPU_DLL"
_TDT_LIBRARY = "tdt_cpu.dll" if sys.platform == "win32" else "libtdt_cpu.so"
SHIPPED_TDT_DLL = Path(__file__).with_name(_TDT_LIBRARY)
DEV_BUILD_TDT_DLL = Path(__file__).resolve().parents[2] / "native" / "tdt" / "build" / _TDT_LIBRARY

# GPU architectures the kernels are compiled for: AMD's RX 5000 to 9000 series and Radeon 680M to 890M (not the
# two-core graphics in desktop Ryzens, gfx1036: the processor is faster), and NVIDIA's GTX 10 to RTX 50 series.
NATIVE_GPU_ARCHS = (
    "gfx1010", "gfx1012", "gfx1030", "gfx1031", "gfx1032", "gfx1034", "gfx1035",
    "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1200", "gfx1201",
    "sm_61", "sm_75", "sm_86", "sm_87", "sm_89", "sm_120", "sm_121",
)


def native_engine_dll(environ: Mapping[str, str] = os.environ, cuda: bool = False) -> Path | None:
    """The DLL to load, or None when there is none. ``QASR_DLL`` (``QASR_CUDA_DLL``) wins and never falls back."""
    return _find_dll(environ, DLL_ENV, SHIPPED_DLL, DEV_BUILD_DLL, cuda)


def native_parakeet_dll(environ: Mapping[str, str] = os.environ, cuda: bool = False) -> Path | None:
    """The same for ``npk.dll``. ``NPK_DLL`` (``NPK_CUDA_DLL``) wins and never falls back."""
    return _find_dll(environ, PARAKEET_DLL_ENV, SHIPPED_PARAKEET_DLL, DEV_BUILD_PARAKEET_DLL, cuda)


def native_diarizer_dll(environ: Mapping[str, str] = os.environ, cuda: bool = False) -> Path | None:
    """The same for ``nd.dll``. ``ND_DLL`` (``ND_CUDA_DLL``) wins and never falls back."""
    return _find_dll(environ, DIARIZER_DLL_ENV, SHIPPED_DIARIZER_DLL, DEV_BUILD_DIARIZER_DLL, cuda)


def native_tdt_dll(environ: Mapping[str, str] = os.environ) -> Path | None:
    """The same for the CPU TDT decoder. ``TDT_CPU_DLL`` wins and never falls back."""
    return _find_dll(environ, TDT_DLL_ENV, SHIPPED_TDT_DLL, DEV_BUILD_TDT_DLL, cuda=False)


_CPU_BUILD_FOLDER = Path(__file__).resolve().parents[2] / "native" / "cpu" / "build"
# Best first. A processor with AVX-512 can lack AVX-VNNI: Ice Lake and Zen 4 do.
_CPU_BUILDS = {0: ("sse41",), 1: ("avx2",), 2: ("avxvnni", "avx2"), 3: ("avx512", "avx2")}
# None of the processors that get this one has run it yet, so it is asked for a few sums first.
_NOT_TRIED_YET = "sse41"


def native_cpu_dll(engine: str, environ: Mapping[str, str] = os.environ) -> Path | None:
    """The same for a processor engine, "npk" (Parakeet), "qasr" (Qwen3-ASR), "ct" (Cohere) or "nd" (who is talking), in the best build
    there is for this processor. "npk" and "ct" have one for those without AVX2: Intel Core before 2013, Celeron and Pentium before late
    2020, AMD before 2015. ``NPK_CPU_DLL`` wins and never falls back."""
    for build in _CPU_BUILDS.get(cpu_level(), ()):
        name = f"{engine}_cpu_{build}.dll"
        found = _find_dll(
            environ, f"{engine.upper()}_CPU_DLL", Path(__file__).with_name(name), _CPU_BUILD_FOLDER / name, cuda=False)
        if found is not None and (build != _NOT_TRIED_YET or _works_here(found)):
            return found
    return None


@cache
def _works_here(dll: Path) -> bool:
    """Whether *dll* gets sums right on this processor. One that doesn't is as good as none: OpenVINO comes along with the model."""
    try:
        works = _gets_sums_right(dll)
    except (OSError, AttributeError):  # an instruction this processor lacks is an OSError, too
        _logger.warning("%s doesn't run on this processor", dll.name, exc_info=True)
        return False
    if not works:
        _logger.warning("%s gets its sums wrong on this processor", dll.name)
    return works


def _gets_sums_right(dll: Path) -> bool:
    return bool(ctypes.CDLL(str(dll)).works_here())


@cache
def cpu_level() -> int:
    """What this processor can multiply with, as ``tdt_cpu.dll`` reads it: 0 SSE4.1, 1 AVX2, 2 AVX-VNNI, 3 AVX-512 VNNI. NumPy
    needs more than SSE4.1, so no PC that runs Skryb has less."""
    dll = native_tdt_dll()
    try:
        return _ask_cpu_level(dll) if dll is not None else 0
    except (OSError, AttributeError):  # one that doesn't load, or from before it could tell
        return 0


def _ask_cpu_level(dll: Path) -> int:
    return ctypes.CDLL(str(dll)).cpu_level()


def cuda_dll_name(dll: Path) -> Path:
    """``npk.dll`` -> ``npk_cuda.dll``: where the NVIDIA build of a native engine sits."""
    return dll.with_name(f"{dll.stem}_cuda{dll.suffix}")


def open_native_engine(dll: Path) -> ctypes.CDLL:
    """The engine in *dll*. One for AMD cards links against AMD's runtime, and Windows gives it the copy this process
    already has (``use_card``) or, in a script that never chose one, the copy installed with Skryb."""
    folder = _installed_hip_folder()
    if folder is not None:
        os.add_dll_directory(str(folder))
    return ctypes.CDLL(str(dll))


def card_has_room(dll: Path, size: int) -> bool:
    """Whether Windows lets Skryb use so many bytes more of the card's memory now. A *dll* from before it could tell says yes."""
    engine = open_native_engine(dll)
    return not hasattr(engine, "qasr_has_room_for") or bool(engine.qasr_has_room_for(ctypes.c_longlong(size)))


def hip_runtimes() -> dict[HipRuntime, Path]:
    """The copies of AMD's runtime on this PC, the newest first: nobody moves to one older than Skryb was tested with."""
    copies: dict[HipRuntime, Path] = {"driver": SYSTEM32 / HIP_DLL}
    folder = _installed_hip_folder()
    if folder is not None:
        copies["installed"] = folder / HIP_DLL
    found = [copy for copy in copies.items() if copy[1].is_file()]
    return dict(sorted(found, key=lambda copy: _file_version(copy[1]), reverse=True))


def downloaded_hip_folder() -> Path:
    """Where amd_runtime.py puts it. Skryb.exe looks there too."""
    return AppPaths().models_dir / "amd-runtime" / "bin"


def _installed_hip_folder() -> Path | None:
    """Where the ROCm SDK wheel has it, found without importing the wheel. The one a Skryb up to 0.35 was installed with
    is looked for by its path: a card is tried in a Python that knows nothing of that Skryb."""
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec is not None and spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations))) / "bin"
    others = [packages_of_035() / "_rocm_sdk_core" / "bin", *([downloaded_hip_folder()] if sys.platform == "win32" else [])]
    return next((folder for folder in others if (folder / HIP_DLL).is_file()), None)


def _file_version(path: Path) -> tuple[int, ...]:
    windows = ctypes.WinDLL("version")
    length = windows.GetFileVersionInfoSizeW(str(path), None)
    data, found, size = ctypes.create_string_buffer(length), ctypes.c_void_p(), ctypes.c_uint()
    if not (
        length and windows.GetFileVersionInfoW(str(path), 0, length, data)
        and windows.VerQueryValueW(data, "\\", ctypes.byref(found), ctypes.byref(size))
    ):
        return ()
    minor, major, revision, build = struct.unpack_from("<4H", ctypes.string_at(found, size.value), 8)  # VS_FIXEDFILEINFO
    return major, minor, build, revision


def _find_dll(
    environ: Mapping[str, str], variable: str, shipped: Path, dev_build: Path, cuda: bool,
) -> Path | None:
    if cuda:
        variable = variable.replace("_DLL", "_CUDA_DLL")
        shipped, dev_build = cuda_dll_name(shipped), cuda_dll_name(dev_build)
    configured = environ.get(variable, "").strip()
    candidates = [Path(configured)] if configured else [shipped, dev_build]
    return next((path for path in candidates if path.is_file()), None)
