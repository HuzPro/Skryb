"""What first-run setup says about this PC before anything is downloaded.

The rows read the same probes as ``skryb --doctor``; each states its real
value and, when something is in the way, what and how much in plain words.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from skryb.diagnostics.doctor import GB, native_engine_supports
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.model_info import ModelInfo, default_model_for

Status = Literal["ok", "warning", "blocker", "absent", "pending"]

# Kept free on the models drive after a download, so Windows and the logs still have room.
RESERVE_BYTES = 2 * GB
# Under this, only the Small model is comfortable.
LOW_MEMORY_BYTES = 8 * GB


@dataclass(frozen=True)
class Check:
    id: str
    title: str
    value: str
    status: Status
    detail: str = ""


@dataclass(frozen=True)
class ModelFit:
    recommended: bool = False
    # Why this model cannot be used on this PC, and what to do about it; both empty when it can.
    reason: str = ""
    fix: str = ""


def graphics_check(hardware: HardwareProfile | None) -> Check:
    title = "Graphics card"
    if hardware is None:
        return Check("graphics", title, "Checking...", "pending")
    if hardware.kind == "cpu":
        return Check(
            "graphics", title, "None that Skryb can use", "absent",
            "Dictation runs on the processor. The Small model is built for that.",
        )
    if native_engine_supports(hardware):
        return Check("graphics", title, hardware.device_name, "ok", "The fast native engine supports this card.")
    family = f" ({hardware.gfx_arch})" if hardware.gfx_arch else ""
    return Check(
        "graphics", title, hardware.device_name, "warning",
        f"The fast native engine is not built for this card's family{family}. "
        "Skryb uses its standard graphics engine instead.",
    )


def npu_check(hardware: HardwareProfile | None) -> Check:
    title = "Intel NPU"
    if hardware is None:
        return Check("npu", title, "Checking...", "pending")
    if hardware.npu:
        return Check("npu", title, f"Found (device {hardware.npu})", "ok", "Skryb can run a model on it.")
    return Check("npu", title, "Not found", "absent", "Not needed: it is one more place a model can run.")


def memory_check(total_bytes: int | None) -> Check:
    title = "Memory"
    if total_bytes is None:
        return Check("memory", title, "Could not be read", "absent")
    value = f"{total_bytes / GB:.1f} GB"
    if total_bytes < LOW_MEMORY_BYTES:
        return Check(
            "memory", title, value, "warning",
            f"Under {LOW_MEMORY_BYTES // GB} GB. Use the Small model, which needs under 1 GB.",
        )
    return Check("memory", title, value, "ok")


def disk_check(models_dir: Path | None, free_bytes: int | None, smallest_download_bytes: int) -> Check:
    title = "Free disk space"
    if models_dir is None or free_bytes is None:
        return Check("disk", title, "Could not be read", "absent")
    value = f"{free_bytes / GB:.1f} GB free at {models_dir}"
    if free_bytes < smallest_download_bytes + RESERVE_BYTES:
        return Check(
            "disk", title, value, "blocker",
            f"The smallest model downloads {smallest_download_bytes / GB:.1f} GB and Skryb keeps "
            f"{RESERVE_BYTES // GB} GB free afterwards, but only {free_bytes / GB:.1f} GB is free. "
            "Free up space on that drive first.",
        )
    return Check("disk", title, value, "ok", "Models are stored here.")


def microphone_check(names: list[str], chosen_label: str) -> Check:
    title = "Microphone"
    if not names:
        return Check(
            "microphone", title, "None found", "blocker",
            "Plug in a microphone or headset, then press Re-check.",
        )
    return Check("microphone", title, f"{len(names)} found", "ok", f"Using {chosen_label}.")


def shortcut_check(shown: str, problem: str) -> Check:
    title = "Dictation shortcut"
    if problem:
        return Check("shortcut", title, shown or "Not set", "blocker", problem)
    return Check("shortcut", title, shown, "ok", "Free: none of Skryb's other shortcuts uses these keys.")


def model_fit(
    model: ModelInfo,
    hardware: HardwareProfile | None,
    *,
    runs_here: bool,
    models_dir: Path | None,
    free_bytes: int | None,
) -> ModelFit:
    """Whether *model* is this PC's pick, or why it cannot be used here and what to do instead."""
    if hardware is None:
        return ModelFit()
    pick = default_model_for(hardware.kind)
    if not runs_here:
        where = hardware.device_name or "the processor alone"
        needs = f" It needs: {model.needs[:1].lower()}{model.needs[1:]}." if model.needs else ""
        return ModelFit(
            reason=f"No engine for this model runs on {where}.{needs}",
            fix=f"Use {pick}, which runs on this PC.",
        )
    download = model.size_mb * 1_000_000
    if models_dir is not None and free_bytes is not None and free_bytes < download + RESERVE_BYTES:
        return ModelFit(
            reason=(
                f"Downloads {download / GB:.1f} GB and Skryb keeps {RESERVE_BYTES // GB} GB free afterwards, "
                f"but only {free_bytes / GB:.1f} GB is free at {models_dir}."
            ),
            fix="Free up space on that drive, or pick a smaller model.",
        )
    return ModelFit(recommended=model.name == pick)
