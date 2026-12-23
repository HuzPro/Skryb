"""What this PC's graphics card or NPU needs besides Skryb: AMD's runtime for some Radeons, OpenVINO for Intel's NPUs.

It comes by itself, as soon as the PC is online. Until then the processor does the work, and Skryb says so.
"""

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

from skryb.downloads.archives import ArchivesJob, InstallError
from skryb.downloads.chunked_file_downloader import STILL_IN_USE, ChunkedFileDownloader, HttpClient
from skryb.downloads.failure import could_not_connect
from skryb.downloads.requests_http_client import RequestsHttpClient
from skryb.transcription.amd_runtime import amd_runtime_job, radeon_here
from skryb.transcription.driver_hardware_detector import card_with_amds_runtime, use_card
from skryb.transcription.engine_factory import descriptors_here
from skryb.transcription.engine_registry import EngineRegistry
from skryb.transcription.engine_types import HardwareProfile
from skryb.transcription.hardware_detector import HardwareDetector
from skryb.transcription.hf_model_manager import delete_whole
from skryb.transcription.openvino_files import openvino_job

_logger = logging.getLogger(__name__)
_WAIT_SECONDS, _LONGEST_WAIT_SECONDS = 60.0, 3600.0


def bring_what_the_hardware_needs(
    models_dir: Path, detector: HardwareDetector, registry: EngineRegistry, then: Callable[[], None],
) -> None:
    """Fetch it in the background and call *then* there, once Skryb can use it. Most PCs need nothing."""
    threading.Thread(target=_bring, args=(models_dir, detector, registry, then), daemon=True, name="hardware-files").start()


def delete_unneeded_amds_runtime(models_dir: Path, hardware: HardwareProfile | None) -> None:
    """Delete it once this PC's card runs without: another card, or a driver that has brought a newer one."""
    if hardware is not None and hardware.kind != "cpu" and hardware.hip_runtime != "installed":
        delete_whole(models_dir / "amd-runtime", models_dir)


def _bring(models_dir: Path, detector: HardwareDetector, registry: EngineRegistry, then: Callable[[], None]) -> None:
    hardware = detector.peek()
    if hardware is None or hardware.kind != "cpu":
        return
    if not detector.tried_amds_runtime() and radeon_here() is not None:
        http = _http_client()
        if not _fetched(amd_runtime_job(http), http):
            return
        detector.remember(card_with_amds_runtime())
        use_card(detector.peek())
    elif hardware.has_npu:
        http = _http_client()
        job = openvino_job(models_dir, ChunkedFileDownloader(http))
        if job is None or job.done or not _fetched(job, http):
            return
        registry.update(descriptors_here())
    else:
        return
    then()


def _fetched(job: ArchivesJob, http: HttpClient) -> bool:
    """Try until it is here, however long that takes. Each try goes on from where the one before it stopped."""
    wait = _WAIT_SECONDS
    while True:
        while not (job.done or _online(http, job.archives[0].url)):
            time.sleep(_WAIT_SECONDS)
        try:
            job.run(_nobody_watches, threading.Event(), threading.Event())
            return True
        except Exception as exc:
            _logger.warning("What this PC's hardware needs didn't come (%s): %s", job.job_id, exc)
            if isinstance(exc, InstallError) and str(exc) != STILL_IN_USE:
                return False  # all of it came, and isn't what it should be: enough until the next start
        time.sleep(wait)
        wait = min(2 * wait, _LONGEST_WAIT_SECONDS)


def _online(http: HttpClient, url: str) -> bool:
    try:
        http.head(url)
    except Exception as exc:
        return not could_not_connect(exc)
    return True


def _nobody_watches(_done: int, _total: int) -> None:
    return None


def _http_client() -> HttpClient:
    import requests

    return RequestsHttpClient(session=requests.Session())
