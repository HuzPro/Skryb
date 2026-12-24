"""What first-run setup says about this PC before anything is downloaded.

The rows read the same probes as ``skryb --doctor``; each states its real
value and, when something is in the way, what and how much in plain words.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from skryb.diagnostics.doctor import GB, native_engine_supports
from skryb.recording.microphone_trouble import BLOCKED_BY_WINDOWS, PRIVACY_PAGE
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.model_info import ModelInfo, default_model_for, model_label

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
    # The page of Windows' settings that fixes it, if one does.
    settings: str = ""


@dataclass(frozen=True)
class ModelFit:
    recommended: bool = False
    # Why this model cannot be used on this PC, and what to do about it; both empty when it can.
    reason: str = ""
    fix: str = ""


def graphics_check(hardware: HardwareProfile | None) -> Check:
    title = "Graphics card"
    if hardware is None:
        return Check("graphics", title, "Checking…", "pending")
    if hardware.problem:
        return Check(
            "graphics", title, "Not in use", "warning",
            f"{hardware.problem} Until then your processor does the work.",
        )
    if hardware.kind == "cpu":
        return Check(
            "graphics", title, "None Skryb can use", "absent",
            "Skryb will use your processor instead. The Small model is made for that.",
        )
    if native_engine_supports(hardware):
        return Check("graphics", title, hardware.device_name, "ok", "Skryb is at its fastest on this card.")
    return Check(
        "graphics", title, hardware.device_name, "warning",
        "Skryb works on this card, but it isn't tuned for it yet, so it'll be slower.",
    )


def npu_check(hardware: HardwareProfile | None) -> Check:
    title = "Intel NPU"
    if hardware is None:
        return Check("npu", title, "Checking…", "pending")
    if hardware.npu or hardware.has_npu:
        return Check("npu", title, "Found", "ok", "Skryb can run on it.")
    return Check("npu", title, "Not found", "absent", "That's fine. Skryb doesn't need one.")


def memory_check(total_bytes: int | None) -> Check:
    title = "Memory"
    if total_bytes is None:
        return Check("memory", title, "Couldn't check", "absent")
    value = f"{total_bytes / GB:.1f} GB"
    if total_bytes < LOW_MEMORY_BYTES:
        return Check(
            "memory", title, value, "warning",
            "That's not much. Pick the Small model, which needs under 1 GB.",
        )
    return Check("memory", title, value, "ok")


def disk_check(models_dir: Path | None, free_bytes: int | None, smallest_download_bytes: int) -> Check:
    title = "Free disk space"
    if models_dir is None or free_bytes is None:
        return Check("disk", title, "Couldn't check", "absent")
    value = f"{free_bytes / GB:.1f} GB free at {models_dir}"
    if free_bytes < smallest_download_bytes + RESERVE_BYTES:
        return Check(
            "disk", title, value, "blocker",
            f"You need {(smallest_download_bytes + RESERVE_BYTES) / GB:.1f} GB free for the smallest model. "
            "Free up some space on that drive first.",
        )
    return Check("disk", title, value, "ok", "Skryb keeps its models here.")


def microphone_check(names: list[str], chosen_label: str, blocked: bool) -> Check:
    title = "Microphone"
    if blocked:
        return Check(
            "microphone", title, f"{len(names)} found", "blocker",
            f"{BLOCKED_BY_WINDOWS} Allow it in Windows' settings, then press Check again.", PRIVACY_PAGE,
        )
    if not names:
        return Check(
            "microphone", title, "None found", "blocker",
            "Plug in a microphone or headset, then press Check again.",
        )
    return Check("microphone", title, f"{len(names)} found", "ok", f"Using {chosen_label}.")


def shortcut_check(shown: str, problem: str) -> Check:
    title = "Dictation shortcut"
    if problem:
        return Check("shortcut", title, shown or "Not set", "blocker", problem)
    return Check("shortcut", title, shown, "ok")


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
        return ModelFit(reason="This model won't run on your PC.", fix=f"Use {model_label(pick)} instead.")
    download = (model.size_mb + model.packed_mb) * 1_000_000
    if models_dir is not None and free_bytes is not None and free_bytes < download + RESERVE_BYTES:
        return ModelFit(
            reason=(
                f"You need {(download + RESERVE_BYTES) / GB:.1f} GB free for this, "
                f"and there's {free_bytes / GB:.1f} GB at {models_dir}."
            ),
            fix="Free up some space, or pick a smaller model.",
        )
    return ModelFit(recommended=model.name == pick)
