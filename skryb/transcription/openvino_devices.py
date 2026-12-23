"""Which Intel devices the OpenVINO engines use, how they keep what they compiled for one, and when they believe it.

Compiling for an NPU takes a minute or more, so OpenVINO saves what it compiled. The name it gives the file covers
the NPU driver's version and the folder, so each driver update and a moved models folder compiled everything again,
and it reads all the weights on every start to make that name. Ours says only what decides the contents.

A wrong kernel doesn't raise, it types wrong words, and Skryb was tried on one NPU and on no Intel graphics. So what
a device computes is compared with the CPU once per compiled file.
"""

import hashlib
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from skryb.core.build_info import app_version
from skryb.transcription.load_mark import other_marks
from skryb.transcription.win32_display_adapters import display_adapter_fingerprint

_logger = logging.getLogger(__name__)

NPU, CPU = "NPU", "CPU"
# Without turbo the NPU clocks down between dictations, and a 10 s pass of Parakeet's encoder that takes 60 ms back to
# back takes 107-132 ms after a pause; with it, 62 ms either way. High priority keeps other NPU work, such as camera
# effects, from queueing ahead of dictation.
NPU_CONFIG = {"NPU_TURBO": "YES", "MODEL_PRIORITY": "HIGH"}
_INTEL_VENDOR = "0x8086"
# Built-in graphics with fewer and without matrix units, such as UHD's 16 to 32, take over a second for Qwen's prompt
# alone, going by Intel's measurements of a model of that size: not worth leaving the CPU for.
_FEWEST_EXECUTION_UNITS = 48
# How far apart two devices' outputs may be, in parts of the CPU's own spread. Rounding to bf16, rougher than an NPU or
# graphics round, puts Skryb's models 0.03 to 0.07 apart. Noise, one number repeated and doubled or halved numbers are
# 0.5 or more apart.
_FURTHEST_APART = 0.4


def intel_graphics(core: object) -> tuple[list[str], list[str]]:
    """The Intel graphics worth using, as OpenVINO names them: cards of their own, and built-in ones.

    OpenVINO lists AMD and NVIDIA graphics as "GPU" too, which its kernels aren't written for.
    """
    cards, built_in = [], []
    for device in core.available_devices:
        if not device.startswith("GPU"):
            continue
        try:
            _add_if_worth_using(core, device, cards, built_in)
        except RuntimeError:
            _logger.warning("Leaving %s alone, its driver doesn't say what it is", device, exc_info=True)
    return cards, built_in


def _add_if_worth_using(core: object, device: str, cards: list[str], built_in: list[str]) -> None:
    if _INTEL_VENDOR not in core.get_property(device, "DEVICE_ARCHITECTURE"):
        return
    if "DISCRETE" in str(core.get_property(device, "DEVICE_TYPE")):
        cards.append(device)
    elif (core.get_property(device, "GPU_EXECUTION_UNITS_COUNT") >= _FEWEST_EXECUTION_UNITS
          or "GPU_HW_MATMUL" in core.get_property(device, "OPTIMIZATION_CAPABILITIES")):
        built_in.append(device)


def shown(device: str) -> str:
    """The device without the number OpenVINO gives graphics when there are several: "GPU" for "GPU.1"."""
    return device.partition(".")[0]


@contextmanager
def surviving(device: str, saved: Path) -> Iterator[None]:
    """Refuse graphics that took all of Skryb down the last two times it brought *saved* up on them.

    A fault in a graphics driver ends the process, so no error handling sees it, and Skryb would close on every start.
    Another driver and another Skryb get two starts of their own.
    """
    if not device.startswith("GPU"):
        yield
        return
    unfinished = saved.with_suffix(".starting")
    this_start = f"Skryb {app_version()}, {display_adapter_fingerprint()}\n"
    if unfinished.is_file() and unfinished.read_text("utf-8", "replace").count(this_start) >= 2:
        raise RuntimeError("Skryb closed twice while starting on it.")
    unfinished.parent.mkdir(parents=True, exist_ok=True)
    with unfinished.open("a", encoding="utf-8") as starts:
        starts.write(this_start)
    other_marks.add(unfinished)
    try:
        yield
    finally:
        other_marks.discard(unfinished)
        unfinished.unlink(missing_ok=True)


def saved_as(folder: Path, graph: Path, device: str, config: dict, changed: object = None) -> tuple[dict, Path]:
    """The options that make OpenVINO keep *graph*, compiled like this, under a name of ours in *folder*; and that file.

    *changed* says what the engine changed in the graph after reading it, such as its fixed length. OpenVINO still
    checks its own version when it opens the file, and compiles again when it refuses it.
    """
    weights = graph.with_suffix(".bin").stat()
    made_from = repr((graph.name, weights.st_size, weights.st_mtime_ns, device, changed, sorted(config.items())))
    # Seven bytes: OpenVINO's Python layer refuses a number of 2**63 or more.
    name = int.from_bytes(hashlib.blake2b(made_from.encode(), digest_size=7).digest(), "little")
    return {**config, "CACHE_DIR": str(folder), "CACHE_BLOB_ID": name}, folder / f"{name}.blob"


def compared_before(saved: Path) -> bool:
    """Whether the compiled model in *saved* agreed with the CPU on an earlier start, and hasn't been compiled since."""
    note = _note_beside(saved)
    return saved.is_file() and note.is_file() and note.read_text() == str(saved.stat().st_mtime_ns)


def trusted(saved: Path, answer: Callable[[], np.ndarray], on_cpu: Callable[[], np.ndarray]) -> bool:
    """Whether the compiled model in *saved* gives the *answer* that the same model gives *on_cpu*.

    The comparison takes seconds and the memory of a second copy, so a yes is noted beside the file and it isn't made
    again. Without the memory for that copy any finite answer will do. The device's own errors are passed on.
    """
    if compared_before(saved):
        return True
    answered = answer()
    try:
        expected = on_cpu()
    except (RuntimeError, MemoryError):
        _logger.warning("Could not compare %s with the CPU, using it as it is", saved.name, exc_info=True)
        return bool(np.isfinite(answered).all())
    agrees = same_output(answered, expected)
    if agrees and saved.is_file():
        _note_beside(saved).write_text(str(saved.stat().st_mtime_ns))
    return agrees


def _note_beside(saved: Path) -> Path:
    return saved.with_suffix(".compared")


def called(device: str) -> str:
    """What Skryb calls *device* when it talks to the user."""
    return {CPU: "processor", NPU: NPU}.get(device, "Intel graphics")


def same_output(device: np.ndarray, cpu: np.ndarray) -> bool:
    """Whether two devices' outputs agree up to rounding. Garbage, NaN and the right pattern at a wrong size don't."""
    if device.shape != cpu.shape:
        return False
    with np.errstate(all="ignore"):
        return bool(np.linalg.norm(device - cpu) < _FURTHEST_APART * np.linalg.norm(cpu - cpu.mean()))
