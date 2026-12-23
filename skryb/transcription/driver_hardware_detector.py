"""Asks the graphics driver itself which card is here: about 20 ms, no PyTorch, so nothing to remember or get wrong."""

import ctypes
import functools
import os
import sys
from pathlib import Path
from typing import Any

from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.native_engine_dll import NATIVE_GPU_ARCHS, rocm_runtime_dir

_COMPUTE_CAPABILITY_MAJOR, _COMPUTE_CAPABILITY_MINOR = 75, 76  # cuda.h, CUdevice_attribute
_SYSTEM32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"


@functools.cache
def native_card() -> HardwareProfile | None:
    """The card in this PC when the native engines have code for it."""
    return next((c for c in (nvidia_card(), amd_card()) if c and c.gfx_arch in NATIVE_GPU_ARCHS), None)


def nvidia_card() -> HardwareProfile | None:
    cuda = _library(_SYSTEM32 / "nvcuda.dll")
    device, name = ctypes.c_int(), ctypes.create_string_buffer(256)
    if cuda is None or cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), 0) or cuda.cuDeviceGetName(name, 256, device):
        return None
    major, minor = ctypes.c_int(), ctypes.c_int()
    cuda.cuDeviceGetAttribute(ctypes.byref(major), _COMPUTE_CAPABILITY_MAJOR, device)
    cuda.cuDeviceGetAttribute(ctypes.byref(minor), _COMPUTE_CAPABILITY_MINOR, device)
    return HardwareProfile("nvidia_cuda", name.value.decode(errors="replace"), f"sm_{major.value}{minor.value}")


def amd_card() -> HardwareProfile | None:
    """Through the HIP runtime the engines load: the one installed with Skryb if there is one, else the AMD driver's."""
    hip = _library((rocm_runtime_dir() or _SYSTEM32) / "amdhip64_7.dll")
    properties = ctypes.create_string_buffer(4096)  # hipDeviceProp_tR0600: name[256] first, gcnArchName inside
    if hip is None or hip.hipGetDevicePropertiesR0600(properties, 0):
        return None
    at = properties.raw.find(b"gfx")
    arch = properties.raw[at:at + 16].split(b"\0")[0].decode() if at >= 0 else None
    return HardwareProfile("amd_rocm", properties.value.decode(errors="replace"), arch)


def _library(path: Path) -> Any | None:
    if sys.platform != "win32":
        return None
    try:
        return ctypes.WinDLL(str(path))
    except OSError:
        return None
