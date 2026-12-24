"""PyTorch on the Model page: a slower way to use the graphics card, for a PC where Skryb's own engine can't."""

import functools
from collections.abc import Callable
from pathlib import Path

from skryb.diagnostics.doctor import free_bytes_at
from skryb.downloads.archives import ArchivesJob
from skryb.downloads.download_manager import DownloadManager
from skryb.transcription.model_info import format_size_mb
from skryb.transcription.pytorch_files import PYTORCH
from skryb.ui.api_server import ApiError, ApiRequest, ApiResponse, Route
from skryb.ui.event_hub import EventHub, Json

_GB = 1e9


class PytorchApi:
    """*job* is its download while that could put dictation back on the graphics card, else None. *wanted* is called as it
    starts, so that a Skryb that is closed halfway doesn't take it for something that nothing here needs."""

    def __init__(
        self, job: Callable[[], ArchivesJob | None], downloads: DownloadManager, hub: EventHub, *, wanted: Callable[[], None],
        free_bytes: Callable[[Path], int] = free_bytes_at,
    ) -> None:
        self._job = job
        self._downloads = downloads
        self._hub = hub
        self._wanted = wanted
        self._free_bytes = free_bytes

    def routes(self) -> list[Route]:
        """The addresses a model has, so that the page shows it and works it like one."""
        steps = {"pause": self._downloads.pause, "resume": self._downloads.resume, "cancel": self._downloads.cancel}
        return [("POST", f"/api/models/{PYTORCH}/download", self._download), *(
            ("POST", f"/api/models/{PYTORCH}/{verb}", functools.partial(self._tell, step)) for verb, step in steps.items()
        )]

    def offer(self) -> Json | None:
        job = self._job()
        if job is None:
            return None
        return {
            "name": PYTORCH, "label": "PyTorch (slower)", "display_size": format_size_mb(job.total_bytes // 1_000_000),
            "description": "This is a slower way to use your graphics card. Skryb's own way didn't work on it.",
            "installed": False, "supports_batch": False, "supports_streaming": False, "license_id": None, "tier": None, "needs": None,
            "languages": [],
            "download": self._hub.download_of(PYTORCH),
        }

    def _download(self, _request: ApiRequest) -> ApiResponse:
        job = self._job()
        if job is None:
            raise ApiError(409, "Your graphics card works without it now, so nothing was downloaded.")
        needed, free = job.room_needed(), self._free_bytes(job.target)
        if free < needed:
            raise ApiError(409, f"You need {needed / _GB:.1f} GB free for this, and there's {free / _GB:.1f} GB. Free up some space, then try again.")
        self._wanted()
        self._downloads.enqueue(job)
        return ApiResponse(202)

    def _tell(self, step: Callable[[str], None], _request: ApiRequest) -> ApiResponse:
        step(PYTORCH)
        return ApiResponse(202)
