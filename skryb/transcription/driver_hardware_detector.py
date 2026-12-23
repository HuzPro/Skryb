"""Asks the graphics driver itself which card is here, and tries the native engines on it: no PyTorch.

Both happen in a process of their own, so a driver that crashes or hangs on a card Skryb hasn't met before takes
only that process along.
"""

import contextlib
import ctypes
import functools
import json
import logging
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.native_engine_dll import (
    NATIVE_GPU_ARCHS,
    add_rocm_runtime,
    native_diarizer_dll,
    native_engine_dll,
    native_parakeet_dll,
)
from skryb.transcription.torch_hardware_detector import gpu_pytorch_installed

_logger = logging.getLogger(__name__)

_COMPUTE_CAPABILITY_MAJOR, _COMPUTE_CAPABILITY_MINOR = 75, 76  # cuda.h, CUdevice_attribute
_SYSTEM32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
_CHILD = f"import sys; sys.path.insert(0, sys.argv[1]); from {__name__} import try_card; try_card()"
_CHILD_SECONDS = 60.0  # a card that works needs one or two; the rest is for a slow disk
_STARTED, _PASSED = "started", "passed"
# -1 ends the list of cards a program may see, so none is left; the rest tells it from a user's own setting.
_NO_CARDS = "-1,skryb"


@functools.cache
def checked_card() -> HardwareProfile | None:
    """The card in this PC when the native engines have code for it; None leaves the question to PyTorch.

    One that crashes or hangs on that code counts as no card, with the reason in ``problem``. Wrong answers are
    not looked for here: each engine finds those as it loads, and they take nothing down.
    """
    if sys.platform != "win32":
        return None
    hide_cards(False)
    python = Path(sys.executable).with_name("python.exe")  # the app itself runs as pythonw.exe
    said, ended = _run([str(python), "-P", "-c", _CHILD, str(Path(__file__).resolve().parents[2])])
    if _STARTED not in said:
        _logger.warning("Could not try the graphics card in a process of its own: %s", " ".join(said))
        return native_card()
    named = next((HardwareProfile(**json.loads(line)) for line in said if line.startswith("{")), None)
    if _PASSED in said:
        # The PyTorch a PC without a card gets can only say that there is none, and takes up to 20 s for it.
        return named or (None if gpu_pytorch_installed() else HardwareProfile("cpu", "CPU", None))
    failed = failed_card(named.device_name if named else "graphics card", "stopped responding" if ended is None else "crashed")
    _logger.warning(
        "%s Exit code %s. %s", failed.problem, None if ended is None else hex(ended & 0xFFFFFFFF), " ".join(said),
    )
    return failed


def failed_card(name: str, what_its_driver_did: str) -> HardwareProfile:
    """What this PC counts as while its card is left alone."""
    return HardwareProfile("cpu", "CPU", None, problem=(
        f"Skryb isn't using your {name}, because its driver {what_its_driver_did} when Skryb tried it. "
        "Update the driver, and Skryb will try again."
    ))


def hide_cards(hidden: bool) -> None:
    """Keep PyTorch, wherever this process uses it, off a card that failed: it would take Skryb down too."""
    for variable in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        if hidden:
            os.environ[variable] = _NO_CARDS
        elif os.environ.get(variable) == _NO_CARDS:  # inherited from the copy of Skryb that started this one
            del os.environ[variable]


def _run(command: list[str]) -> tuple[list[str], int | None]:
    """The lines *command* printed and its exit code, None when it had to be stopped."""
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as said:
        try:
            child = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=said, stderr=said,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as missing:
            return [str(missing)], None
        try:
            ended = child.wait(_CHILD_SECONDS)
        except subprocess.TimeoutExpired:
            child.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(1.0)  # a hung driver can hold on to it for longer
            ended = None
        said.seek(0)
        return said.read().splitlines(), ended


def try_card() -> None:
    """The child's part. It says how far it got before each step, so a crash still says which card it was."""
    print(_STARTED, flush=True)
    if card := native_card():
        print(json.dumps(asdict(card)), flush=True)
        _run_self_checks(cuda=card.kind == "nvidia_cuda")
    print(_PASSED, flush=True)


def _run_self_checks(cuda: bool) -> None:
    """Every engine compares its kernels with the processor before it says that this model isn't there."""
    add_rocm_runtime()
    one_tensor = (ctypes.c_char_p * 1)(b"none"), (ctypes.c_uint64 * 1)(0), 1, 1
    for dll, load, model in (
        (native_parakeet_dll(cuda=cuda), "npk_load", ()),
        (native_engine_dll(cuda=cuda), "qasr_load", ()),
        (native_diarizer_dll(cuda=cuda), "nd_load", one_tensor),
    ):
        engine = None if dll is None else _opened(dll)
        if engine is not None:
            why = ctypes.create_string_buffer(1024)
            engine[load](b"no model", *model, why, len(why))


def _opened(dll: Path) -> ctypes.CDLL | None:
    try:
        return ctypes.CDLL(str(dll))
    except OSError:
        return None  # says nothing about the card; the engine's own load will say what is wrong


def native_card() -> HardwareProfile | None:
    cards = (ask() for ask in (nvidia_card, amd_card))  # AMD's driver only when it is needed
    return next((card for card in cards if card and card.gfx_arch in NATIVE_GPU_ARCHS), None)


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
    hip = _library((add_rocm_runtime() or _SYSTEM32) / "amdhip64_7.dll")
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
