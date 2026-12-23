"""Asks the graphics driver itself which card is here, and tries the native engines on it: no PyTorch.

Both happen in a process of their own, so a driver that crashes or hangs on a card Skryb hasn't met before takes
only that process along. An AMD card is tried with AMD's runtime from its driver, then with the one installed with Skryb.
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
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from skryb.transcription.amd_runtime import radeon_here, still_to_come
from skryb.transcription.engine_types import HardwareProfile, HipRuntime
from skryb.transcription.native_engine_dll import (
    NATIVE_GPU_ARCHS,
    SYSTEM32,
    hip_runtimes,
    native_diarizer_dll,
    native_engine_dll,
    native_parakeet_dll,
    open_native_engine,
)
from skryb.transcription.torch_hardware_detector import gpu_pytorch_installed

_logger = logging.getLogger(__name__)

_COMPUTE_CAPABILITY_MAJOR, _COMPUTE_CAPABILITY_MINOR = 75, 76  # cuda.h, CUdevice_attribute
_BUILT_IN = 16  # hip_runtime_api.h, hipDeviceAttributeIntegrated
_CHILD = f"import sys; sys.path.insert(0, sys.argv[1]); from {__name__} import try_card; try_card(sys.argv[2] or None)"
_CHILD_SECONDS = 60.0  # a card that works needs one or two; the rest is for a slow disk
_STARTED, _PASSED, _WRONG = "started", "passed", "gave wrong answers"
_NO_MODEL = "cannot open"  # what an engine says once it is content with the card and looks for its model
# A list of the cards a program may see ends at the first entry that names none: this one tells our lists from a user's own.
_OURS = ",skryb"
_NO_CARDS = "-1" + _OURS


@functools.cache
def checked_card(after: HipRuntime | None = None) -> HardwareProfile | None:
    """The card in this PC when the native engines have code for it; None leaves the question to PyTorch.

    One that crashes or hangs on that code counts as no card, with the reason in ``problem``. Wrong answers only
    move an AMD card on to the next copy of AMD's runtime: each engine finds them again as it loads, and they take
    nothing down. *after* is the copy that passed before and failed since.
    """
    if sys.platform != "win32":
        return None
    runtimes: list[HipRuntime | None] = [*hip_runtimes()]
    return _first_that_passes(runtimes[runtimes.index(after) + 1:] if after in runtimes else runtimes or [None])


def card_with_amds_runtime() -> HardwareProfile | None:
    """The same with AMD's own copy only, once that has come. Whatever was here before it has failed or knows no card."""
    checked_card.cache_clear()  # its answer is from before
    return _first_that_passes(["installed"])


def _first_that_passes(runtimes: Sequence[HipRuntime | None]) -> HardwareProfile | None:
    card, trouble = None, None
    for runtime in runtimes:
        card, trouble = _trial(runtime)
        if card is not None and (trouble is None or card.kind == "nvidia_cuda"):
            break
    another_copy_comes = "installed" not in hip_runtimes()  # hardware_files.py
    if card is not None and (trouble is None or (trouble == _WRONG and (card.kind == "nvidia_cuda" or not another_copy_comes))):
        return card
    if trouble is not None:
        return failed_card(card.device_name if card else "graphics card", trouble)
    if gpu_pytorch_installed():
        return None
    # The PyTorch a PC without a card gets can only say that there is none, and takes up to 20 s for it.
    radeon = radeon_here()
    if radeon is None:
        return HardwareProfile("cpu", "CPU", None)
    if another_copy_comes:
        return HardwareProfile("cpu", "CPU", None, problem=still_to_come(radeon))
    return failed_card(radeon, "was too old")


def _trial(runtime: HipRuntime | None) -> tuple[HardwareProfile | None, str | None]:
    """The card that shows up with *runtime*, and what went wrong on it."""
    # A list that Skryb made isn't for the trial, but this process keeps it: Skryb.exe may be loading a model with it.
    environment = {name: value for name, value in os.environ.items() if not value.endswith(_OURS)}
    said, ended = _run(_child_command(runtime), environment)
    if _STARTED not in said:
        _logger.warning("Could not try the graphics card in a process of its own: %s", " ".join(said))
        hide_cards(False)
        return native_card(runtime), None
    card = next((HardwareProfile(**json.loads(line)) for line in said if line.startswith("{")), None)
    if card is not None and _needs_a_new_process(card):
        said, ended = _run(_child_command(runtime), {**environment, "HIP_VISIBLE_DEVICES": card.hip_device})
    if _PASSED in said:
        return card, None
    trouble = _WRONG if _WRONG in said else "stopped responding" if ended is None else "crashed"
    _logger.warning(
        "The graphics card %s in its trial. AMD's runtime: %s. Exit code: %s. It said: %s",
        trouble, runtime, None if ended is None else hex(ended & 0xFFFFFFFF), " ".join(said),
    )
    return card, trouble


def _child_command(runtime: HipRuntime | None) -> list[str]:
    python = Path(sys.executable).with_name("python.exe")  # the app itself runs as pythonw.exe
    return [str(python), "-P", "-c", _CHILD, str(Path(__file__).resolve().parents[2]), runtime or ""]


def failed_card(name: str, what_its_driver_did: str) -> HardwareProfile:
    """What this PC counts as while its card is left alone."""
    return HardwareProfile("cpu", "CPU", None, problem=(
        f"Skryb isn't using your {name}, because its driver {what_its_driver_did} when Skryb tried it. "
        "Update the driver, and Skryb will try again."
    ))


def use_card(hardware: HardwareProfile | None) -> None:
    """Settle which card this whole process sees, PyTorch included, and whose copy of AMD's runtime it uses.

    Windows gives every later caller the copy that is loaded first, and that one reads its list of cards only once.
    Skryb.exe may be loading a model right now, so a list that names this card already isn't taken away even for a moment.
    """
    this_card = None if hardware is None or hardware.hip_device is None else hardware.hip_device + _OURS
    if this_card is None or os.environ.get("HIP_VISIBLE_DEVICES") != this_card:
        hide_cards(hardware is not None and hardware.problem is not None)
    if hardware is None or hardware.hip_runtime is None:
        return
    if this_card is not None and "HIP_VISIBLE_DEVICES" not in os.environ:
        _tell_libraries("HIP_VISIBLE_DEVICES", this_card)
    _amds_runtime(hardware.hip_runtime)
    _logger.info("AMD's runtime: the %s one, card %s", hardware.hip_runtime, hardware.hip_device)


def hide_cards(hidden: bool) -> None:
    """Keep PyTorch, wherever this process uses it, off a card that failed: it would take Skryb down too."""
    for variable in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        if hidden:
            os.environ[variable] = _NO_CARDS
        elif os.environ.get(variable, "").endswith(_OURS):  # inherited from the copy of Skryb that started this one
            del os.environ[variable]


def _tell_libraries(variable: str, value: str) -> None:
    """Set it for the libraries in this process and not in ``os.environ``, which programs that Skryb starts inherit:
    one with its own copy of AMD's runtime can number the cards differently."""
    ctypes.WinDLL("kernel32").SetEnvironmentVariableW(variable, value)


def _run(command: list[str], environment: Mapping[str, str]) -> tuple[list[str], int | None]:
    """The lines *command* printed and its exit code, None when it had to be stopped."""
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as said:
        try:
            child = subprocess.Popen(
                command, env=environment, stdin=subprocess.DEVNULL, stdout=said, stderr=said,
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


def try_card(runtime: HipRuntime | None) -> None:
    """The child's part. It says how far it got before each step, so a crash still says which card it was."""
    print(_STARTED, flush=True)
    card = native_card(runtime)
    if card is not None:
        print(json.dumps(asdict(card)), flush=True)
    wrong = [] if card is None or _needs_a_new_process(card) else _run_self_checks(cuda=card.kind == "nvidia_cuda")
    print(*map(ascii, wrong), _WRONG if wrong else _PASSED, sep="\n", flush=True)


def _needs_a_new_process(card: HardwareProfile) -> bool:
    """AMD's runtime reads its list of cards once, and the engines take the first card on it."""
    return card.hip_device not in (None, "0")


def _run_self_checks(cuda: bool) -> list[str]:
    """What the engines have against the card. Each compares its kernels with the processor, then misses its model."""
    said = []
    one_tensor = (ctypes.c_char_p * 1)(b"none"), (ctypes.c_uint64 * 1)(0), 1, 1
    for dll, load, model in (
        (native_parakeet_dll(cuda=cuda), "npk_load", ()),
        (native_engine_dll(cuda=cuda), "qasr_load", ()),
        (native_diarizer_dll(cuda=cuda), "nd_load", one_tensor),
    ):
        if dll is not None:
            said.append(_what_an_engine_says(dll, load, model))
    return [why for why in said if _NO_MODEL not in why]


def _what_an_engine_says(dll: Path, load: str, model: tuple[Any, ...]) -> str:
    why = ctypes.create_string_buffer(1024)
    try:
        engine = open_native_engine(dll)
    except OSError as missing:  # such as a function that AMD's runtime doesn't have
        return str(missing)
    engine[load](b"no model", *model, why, len(why))
    return why.value.decode(errors="replace")


def native_card(runtime: HipRuntime | None) -> HardwareProfile | None:
    cards = (ask() for ask in (nvidia_card, functools.partial(amd_card, runtime)))  # AMD's driver only when it is needed
    return next((card for card in cards if card and card.gfx_arch in NATIVE_GPU_ARCHS), None)


def nvidia_card() -> HardwareProfile | None:
    cuda = _library(SYSTEM32 / "nvcuda.dll")
    device, name = ctypes.c_int(), ctypes.create_string_buffer(256)
    if cuda is None or cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), 0) or cuda.cuDeviceGetName(name, 256, device):
        return None
    major, minor = ctypes.c_int(), ctypes.c_int()
    cuda.cuDeviceGetAttribute(ctypes.byref(major), _COMPUTE_CAPABILITY_MAJOR, device)
    cuda.cuDeviceGetAttribute(ctypes.byref(minor), _COMPUTE_CAPABILITY_MINOR, device)
    return HardwareProfile("nvidia_cuda", name.value.decode(errors="replace"), f"sm_{major.value}{minor.value}")


def amd_card(runtime: HipRuntime | None) -> HardwareProfile | None:
    """The first card the engines have code for, one that is built into the processor only when there is no other."""
    hip = None if runtime is None else _amds_runtime(runtime)
    count = ctypes.c_int()
    if hip is None or hip.hipGetDeviceCount(ctypes.byref(count)):
        return None
    users_list = "HIP_VISIBLE_DEVICES" in os.environ  # its first card is the one, and nothing is left for us to choose
    devices = range(1 if users_list else count.value)
    for device in sorted(devices, key=functools.partial(_is_built_in, hip)):
        name, chip = _name_and_chip(hip, device)
        if chip in NATIVE_GPU_ARCHS:
            return HardwareProfile("amd_rocm", name, chip, hip_runtime=runtime, hip_device=None if users_list else str(device))
    return None


def _amds_runtime(runtime: HipRuntime) -> Any | None:
    path = hip_runtimes().get(runtime)
    if path is None:  # it was here when the card was checked
        return None
    if runtime == "installed":
        # It finds no card without its compiler, which it asks for by a path in Windows' old 8-bit letters. Those can't
        # spell every user's folder, but one that is loaded already is found by its name.
        for compiler in path.parent.glob("amd_comgr*.dll"):
            _library(compiler)
    return _library(path)


def _is_built_in(hip: Any, device: int) -> bool:
    built_in = ctypes.c_int()
    hip.hipDeviceGetAttribute(ctypes.byref(built_in), _BUILT_IN, device)
    return built_in.value != 0


def _name_and_chip(hip: Any, device: int) -> tuple[str, str]:
    properties = ctypes.create_string_buffer(4096)  # hipDeviceProp_tR0600: name[256] first, gcnArchName inside
    hip.hipGetDevicePropertiesR0600(properties, device)
    chip = properties.raw[properties.raw.find(b"gfx"):].split(b"\0")[0].split(b":")[0]  # an RX 5700 is "gfx1010:xnack-"
    return properties.value.decode(errors="replace"), chip.decode(errors="replace")


def _library(path: Path) -> Any | None:
    if sys.platform != "win32":
        return None
    try:
        return ctypes.WinDLL(str(path))
    except OSError:
        return None
