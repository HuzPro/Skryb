"""OpenVINO, which runs Skryb's models on Intel's NPUs, and on a processor the ones that nothing else of Skryb runs there.

It is 88 MB to download and 260 MB on the disk, so only a PC that needs it gets it. It comes along with the first model
that can't do without it, and sits beside the models. A Skryb up to 0.35 was installed with it on every PC without a
graphics card, and there that one is used.

``scripts/list_packages.py`` writes the list of files.
"""

import functools
import importlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

from skryb.core.config import ConfigurationStore
from skryb.downloads.archives import Archive, ArchivesJob, FileDownloader
from skryb.transcription.engine_selector import rank_engines
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.hf_model_manager import delete_inside_downloads, delete_unless_in_use
from skryb.transcription.model_info import ALL_MODELS, DEFAULT_MODEL, ModelInfo, get_model_info
from skryb.transcription.pytorch_files import FOR_THIS_PYTHON, is_downloaded

FILES = Path(__file__).with_name("openvino_files.json")
_LANDMARK = "openvino/__init__.py"


def openvino_job(models_dir: Path, downloader: FileDownloader) -> ArchivesJob | None:
    """The download of OpenVINO, or None where Skryb was installed with it."""
    folder = _folder(models_dir)
    if not FOR_THIS_PYTHON or (not folder.exists() and importlib.util.find_spec("openvino") is not None):
        return None
    return ArchivesJob(
        "openvino", tuple(Archive(**file) for file in json.loads(FILES.read_text(encoding="utf-8"))), folder, _LANDMARK, downloader,
        then=functools.partial(use_downloaded_openvino, models_dir),
    )


def runs_only_on_openvino(info: ModelInfo, hardware: HardwareProfile) -> bool:
    """Whether nothing else here can run *info*, a model that PyTorch has no code for on this PC."""
    if not info.compatible_engines:  # one for meetings: the Urdu model runs on any PyTorch as well
        return info.needs_pytorch and importlib.util.find_spec("torch") is None
    engines = _engines(info, hardware)
    return bool(engines) and all(engine.startswith("openvino") for engine in engines)


def _runs_on_openvino(info: ModelInfo, hardware: HardwareProfile) -> bool:
    """Whether *info* would miss it. An older Skryb's PyTorch may be able to run it, too, but that one goes once nothing needs it."""
    return runs_only_on_openvino(info, hardware) or any(engine.startswith("openvino") for engine in _engines(info, hardware)[:1])


def _engines(info: ModelInfo, hardware: HardwareProfile) -> list[str]:
    """What can run *info* here, the best first."""
    from skryb.transcription.engine_factory import descriptors_here

    return [candidate.engine_id for candidate in rank_engines(info, hardware, descriptors_here())]


def runs_best_on_openvino(config: ConfigurationStore, hardware: HardwareProfile) -> bool:
    """Whether the chosen model would run on OpenVINO if that were here. On most NPUs the smallest model is faster without."""
    from skryb.transcription.engine_factory import descriptors_here

    if (chosen := config.get("transcription.engine") or "auto") != "auto":
        return str(chosen).startswith("openvino")
    with_it = [replace(engine, available=True) if engine.engine_id.startswith("openvino") else engine for engine in descriptors_here()]
    ranked = rank_engines(get_model_info(config.get("transcription.model_size", DEFAULT_MODEL)), hardware, with_it)
    return bool(ranked) and ranked[0].engine_id.startswith("openvino")


def openvino_is_needed(config: ConfigurationStore, models_dir: Path, hardware: HardwareProfile | None) -> bool:
    """Whether this PC has an NPU to run, or something here runs on it."""
    from skryb.meetings.models import ROMAN_URDU

    if hardware is None or (hardware.kind == "cpu" and hardware.has_npu):
        return True
    return str(config.get("transcription.engine")).startswith("openvino") or any(
        is_downloaded(info, models_dir) and _runs_on_openvino(info, hardware) for info in (*ALL_MODELS.values(), ROMAN_URDU)
    )


def use_downloaded_openvino(models_dir: Path) -> None:
    """Have this process import the downloaded OpenVINO, unless Skryb was installed with one."""
    folder = _folder(models_dir)
    if FOR_THIS_PYTHON and (folder / _LANDMARK).is_file() and importlib.util.find_spec("openvino") is None:
        sys.path.append(str(folder))
        importlib.invalidate_caches()


def delete_unneeded_openvino(models_dir: Path, needed: bool) -> None:
    """Delete the downloaded OpenVINO once nothing here runs on it, and what it made of the models, up to 5 GB for each.

    One that this process has loaded stays until the next start.
    """
    if not needed and "openvino" not in sys.modules:
        delete_unless_in_use(models_dir / "openvino", models_dir)
        delete_inside_downloads(".openvino", models_dir)


def _folder(models_dir: Path) -> Path:
    return models_dir / "openvino" / "packages"
