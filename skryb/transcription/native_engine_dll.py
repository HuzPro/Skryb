"""Where the native engines are on this machine: ``qasr.dll`` (Qwen3-ASR), ``npk.dll`` (Parakeet TDT)
and ``nd.dll`` (the meeting diarizer), each with an NVIDIA build beside it
(``qasr_cuda.dll`` and so on, from ``native/cuda/build.py``).

The processor engines (``native/cpu``) come in one build per instruction set: ``npk_cpu_avx2.dll`` and so on.

Kept free of heavy imports: the engine registry asks at startup.
"""

import contextlib
import ctypes
import importlib.util
import os
import sys
from collections.abc import Mapping
from functools import cache
from pathlib import Path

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
_CPU_BUILDS = {1: ("avx2",), 2: ("avxvnni", "avx2"), 3: ("avx512", "avx2")}


def native_cpu_dll(engine: str, environ: Mapping[str, str] = os.environ) -> Path | None:
    """The same for a processor engine, "npk" (Parakeet) or "qasr" (Qwen3-ASR), in the best build there is for this
    processor. None on one without AVX2: Intel Core before 2013, Celeron and Pentium before late 2020, AMD before 2015.
    ``NPK_CPU_DLL`` wins and never falls back."""
    for build in _CPU_BUILDS.get(cpu_level(), ()):
        name = f"{engine}_cpu_{build}.dll"
        found = _find_dll(
            environ, f"{engine.upper()}_CPU_DLL", Path(__file__).with_name(name), _CPU_BUILD_FOLDER / name, cuda=False)
        if found is not None:
            return found
    return None


@cache
def cpu_level() -> int:
    """What this processor can multiply with, as ``tdt_cpu.dll`` reads it: 0 no AVX2, 1 AVX2, 2 AVX-VNNI, 3 AVX-512 VNNI."""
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


def rocm_runtime_dir() -> Path | None:
    """The HIP runtime the DLLs link against, from the ROCm SDK wheel, found without importing it."""
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations))) / "bin"


def add_rocm_runtime() -> Path | None:
    """Let Windows find that runtime, in the folder this returns.

    It finds no card without its compiler, which it asks for by a path in Windows' old 8-bit letters. Those can't spell
    every user's folder, but one that is loaded already is found by its name.
    """
    folder = rocm_runtime_dir()
    if folder is not None:
        os.add_dll_directory(str(folder))
        for compiler in folder.glob("amd_comgr*.dll"):
            with contextlib.suppress(OSError):
                ctypes.WinDLL(str(compiler))
    return folder


def _find_dll(
    environ: Mapping[str, str], variable: str, shipped: Path, dev_build: Path, cuda: bool,
) -> Path | None:
    if cuda:
        variable = variable.replace("_DLL", "_CUDA_DLL")
        shipped, dev_build = cuda_dll_name(shipped), cuda_dll_name(dev_build)
    configured = environ.get(variable, "").strip()
    candidates = [Path(configured)] if configured else [shipped, dev_build]
    return next((path for path in candidates if path.is_file()), None)
