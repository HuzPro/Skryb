"""PyTorch for this PC's graphics card, which comes along with the first model that runs on it.

Text while you talk and the Urdu model are all that still needs it. It is 2 GB to download and over 3 GB on the disk, so
a PC that uses neither never gets it. It sits beside the models, in a folder for the maker of the card, because AMD's and
NVIDIA's builds differ. Where Skryb was installed with a PyTorch that runs on the card, that one is used.

``scripts/list_pytorch_files.py`` writes the list of files.
"""

import functools
import importlib
import json
import sys
from collections.abc import Callable
from importlib.machinery import PathFinder
from pathlib import Path

from skryb.core.config import ConfigurationStore
from skryb.downloads.archives import Archive, ArchivesJob, FileDownloader
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.hf_model_manager import delete_whole
from skryb.transcription.model_info import ALL_MODELS
from skryb.transcription.torch_hardware_detector import pytorch_runs_on, skrybs_pytorch_runs_on

FILES = Path(__file__).with_name("pytorch_files.json")
_LANDMARK = "torch/__init__.py"
# AMD's compiler, 1.7 GB. PyTorch builds the kernels it still needs with amd_comgr.dll.
_NOT_NEEDED = ("_rocm_sdk_core/lib/llvm/",)
# The files are for the Python that Setup installs.
_FOR_THIS_PYTHON = sys.platform == "win32" and sys.version_info[:2] == (3, 12)


def pytorch_job(models_dir: Path, hardware: HardwareProfile | None, downloader: FileDownloader) -> ArchivesJob | None:
    """The download of PyTorch for this card, or None where it isn't needed or can't run.

    Once it is done it stays part of a model's download, or the bar of one that goes on after a pause would jump.
    """
    if hardware is None or not _FOR_THIS_PYTHON or not skrybs_pytorch_runs_on(hardware):
        return None
    folder = _folder(models_dir, hardware)
    if not folder.exists() and pytorch_runs_on(hardware):
        return None
    files = json.loads(FILES.read_text(encoding="utf-8"))[hardware.kind]
    return ArchivesJob(
        "pytorch", tuple(Archive(**file) for file in files), folder, _LANDMARK, downloader, _NOT_NEEDED,
        then=functools.partial(use_downloaded_pytorch, models_dir, hardware),
    )


def can_run_pytorch(hardware: HardwareProfile | None) -> bool:
    """Whether what needs PyTorch can run on this PC's card, with the PyTorch that is here or the one a model brings."""
    return hardware is not None and (pytorch_runs_on(hardware) or (_FOR_THIS_PYTHON and skrybs_pytorch_runs_on(hardware)))


def pytorch_is_needed(config: ConfigurationStore, models_dir: Path) -> bool:
    """Whether something on this PC runs on PyTorch: a model that is here, or Parakeet Ultra while it writes along."""
    from skryb.meetings.models import ROMAN_URDU

    return config.get("transcription.mode") == "streaming" or any(
        info.needs_pytorch and (models_dir / f"models--{info.repo_id.replace('/', '--')}").exists()
        for info in (*ALL_MODELS.values(), ROMAN_URDU)
    )


def use_downloaded_pytorch(
    models_dir: Path, hardware: HardwareProfile | None, needed: Callable[[], bool] = lambda: True,
) -> None:
    """Have this process import the downloaded PyTorch, when there is one for this card and the installed one can't use it.

    What Skryb was installed with goes before it, as a later version can bring a newer copy of a library in there. Only a
    PyTorch that was installed for another card has to give way.
    """
    if hardware is None:
        return
    folder = _folder(models_dir, hardware)
    if (folder / _LANDMARK).is_file() and str(folder) not in sys.path and not pytorch_runs_on(hardware) and needed():
        installed_for_another_card = PathFinder.find_spec("torch") is not None
        sys.path.insert(0 if installed_for_another_card else len(sys.path), str(folder))
        importlib.invalidate_caches()
        if installed_for_another_card:
            # An installed torchvision loads with that PyTorch only, and transformers would try to use it.
            sys.modules.setdefault("torchvision", None)  # type: ignore[arg-type]


def delete_unneeded_pytorch(models_dir: Path, hardware: HardwareProfile | None, needed: bool) -> None:
    """Delete the downloaded PyTorch once nothing here runs on it, and the other maker's after a change of card.

    One that this process imports from stays until the next start.
    """
    everything = models_dir / "pytorch"
    in_use = hardware is not None and str(_folder(models_dir, hardware)) in sys.path
    installed_one_will_do = hardware is not None and pytorch_runs_on(hardware)
    if not in_use and (not needed or installed_one_will_do):
        delete_whole(everything, models_dir)
    elif hardware is not None and hardware.kind != "cpu":  # a card that is out for now gets its own one back
        for kind in ("amd_rocm", "nvidia_cuda"):
            if kind != hardware.kind:
                delete_whole(everything / kind, models_dir)


def _folder(models_dir: Path, hardware: HardwareProfile) -> Path:
    return models_dir / "pytorch" / hardware.kind
