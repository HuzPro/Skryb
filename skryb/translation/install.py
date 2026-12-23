"""Downloading a translation path: its llama.cpp build, then its model, as one job with one progress bar.

The model goes through the app's Hugging Face downloader into the models folder's usual ``models--org--repo``
layout, pinned to its commit. Only what is missing is downloaded.
"""

import functools
import shutil
from collections.abc import Callable
from pathlib import Path

from skryb.core.text_file import delete_folder_patiently, delete_patiently
from skryb.downloads.archives import ArchivesJob, FileDownloader, JobsInOrder, has_size
from skryb.downloads.download_manager import DownloadJob
from skryb.downloads.hf_repo_resolver import ResolvedFile
from skryb.downloads.model_download_job import ModelDownloadJob, no_other_downloads
from skryb.translation.models import TranslationModel, TranslationPath

INSTALL_JOB_ID = "translation"
_RUNTIMES = "llama.cpp"
_SERVER = "llama-server.exe"


def runtime_exe(models_dir: Path, path: TranslationPath) -> Path:
    return models_dir / _RUNTIMES / path.runtime_name / _SERVER


def model_file(models_dir: Path, model: TranslationModel) -> Path:
    return models_dir / f"models--{model.repo_id.replace('/', '--')}" / "snapshots" / model.revision / model.file_name


def model_installed(models_dir: Path, model: TranslationModel) -> bool:
    refs_main = models_dir / f"models--{model.repo_id.replace('/', '--')}" / "refs" / "main"
    return has_size(model_file(models_dir, model), model.size) and _read(refs_main) == model.revision


def installed(models_dir: Path, path: TranslationPath) -> bool:
    return missing_bytes(models_dir, path) == 0


def missing_bytes(models_dir: Path, path: TranslationPath) -> int:
    runtime = 0 if runtime_exe(models_dir, path).is_file() else sum(archive.size for archive in path.runtime)
    return runtime + (0 if model_installed(models_dir, path.model) else path.model.size)


class InstallJob(JobsInOrder):
    """What *path* still needs on this computer."""

    def __init__(
        self, models_dir: Path, path: TranslationPath, downloader: FileDownloader,
        others_to_come: Callable[[], int] = no_other_downloads,
    ) -> None:
        runtime, model = runtime_exe(models_dir, path), path.model
        missing: list[DownloadJob] = []
        if not runtime.is_file():
            missing.append(ArchivesJob(
                INSTALL_JOB_ID, path.runtime, runtime.parent, _SERVER, downloader,
                then=functools.partial(delete_other_builds, models_dir, path),
            ))
        if not model_installed(models_dir, model):
            missing.append(ModelDownloadJob(
                job_id=INSTALL_JOB_ID, repo_id=model.repo_id, commit_sha=model.revision,
                files=[ResolvedFile(model.file_name, model.size, model.url)],
                models_dir=models_dir, file_downloader=downloader, others_to_come=others_to_come,
            ))
        super().__init__(INSTALL_JOB_ID, missing)
        self._models_dir = models_dir
        self._path = path

    def discard(self) -> None:
        super().discard()
        if not model_installed(self._models_dir, self._path.model):  # the program is no use without it
            program = runtime_exe(self._models_dir, self._path)
            delete_patiently(program)  # first, so that half of it never passes for a whole one
            delete_folder_patiently(program.parent)


def delete_other_builds(models_dir: Path, path: TranslationPath) -> None:
    """Free the space of builds that an earlier version of Skryb used, once this version's own is here."""
    current = runtime_exe(models_dir, path)
    if current.is_file():
        for build in (models_dir / _RUNTIMES).glob("llama-*"):
            if build != current.parent:
                shutil.rmtree(build, ignore_errors=True)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
