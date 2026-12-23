"""How the OpenVINO engines keep the models they compiled for a device, and when they believe one.

Compiling for an NPU takes a minute or more, so OpenVINO saves what it compiled. The name it gives the file covers
the NPU driver's version and the folder, so each driver update and a moved models folder compiled everything again,
and it reads all the weights on every start to make that name. Ours says only what decides the contents.

A wrong kernel doesn't raise, it types wrong words, and Skryb was tried on one NPU only. So what a device computes is
compared with the CPU once per compiled file.
"""

import hashlib
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

_logger = logging.getLogger(__name__)

NPU, CPU = "NPU", "CPU"
# Without turbo the NPU clocks down between dictations, and a 10 s pass of Parakeet's encoder that takes 60 ms back to
# back takes 107-132 ms after a pause; with it, 62 ms either way. High priority keeps other NPU work, such as camera
# effects, from queueing ahead of dictation.
NPU_CONFIG = {"NPU_TURBO": "YES", "MODEL_PRIORITY": "HIGH"}
# Rounding to 16 or 8 bits leaves two outputs over 0.99 alike; a broken kernel's is noise or one number repeated.
_ALIKE = 0.9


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


def trusted(saved: Path, agrees_with_cpu: Callable[[], bool]) -> bool:
    """Whether to use the compiled model in *saved*, asking *agrees_with_cpu* once per compiled file.

    The comparison takes seconds and the memory of a second copy, so a yes is noted beside the file.
    """
    if compared_before(saved):
        return True
    try:
        agrees = agrees_with_cpu()
    except RuntimeError:
        _logger.warning("Could not compare %s with the CPU, using it as it is", saved.name, exc_info=True)
        return True
    if agrees and saved.is_file():
        _note_beside(saved).write_text(str(saved.stat().st_mtime_ns))
    return agrees


def _note_beside(saved: Path) -> Path:
    return saved.with_suffix(".compared")


def called(device: str) -> str:
    """What Skryb calls *device* when it talks to the user."""
    return "processor" if device == CPU else device


def same_output(device: np.ndarray, cpu: np.ndarray) -> bool:
    """Whether two devices' outputs agree up to rounding. Garbage, NaN and one number repeated don't."""
    if device.shape != cpu.shape:
        return False
    with np.errstate(all="ignore"):
        return bool(np.corrcoef(device.ravel(), cpu.ravel())[0, 1] > _ALIKE)
