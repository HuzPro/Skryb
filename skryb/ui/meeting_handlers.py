"""The Meetings window's endpoints: start and stop, a file to transcribe, the live meeting, and the saved ones.

The live meeting's lines, names and status reach the window as ``meeting``
server events; a saved meeting is read from its folder on request.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from skryb.core.action_dispatcher import ThreadedActionDispatcher
from skryb.core.recycle_bin import move_to_recycle_bin
from skryb.meetings.model_files import MeetingModelFiles
from skryb.meetings.recorder import MeetingError, MeetingRecorder
from skryb.meetings.storage import MeetingSummaryCache, meeting_folder, rename_meeting
from skryb.meetings.transcript import English, Transcript, is_speaker_key
from skryb.ui.api_server import ApiError, ApiRequest, ApiResponse, Route
from skryb.ui.event_hub import EventHub
from skryb.ui.shapes import Fields

if TYPE_CHECKING:
    import numpy as np

THUMBNAIL_JPG = "thumbnail.jpg"

_logger = logging.getLogger(__name__)

_NAME_CHARS = 60
# A line's times come from the speech detector, which can clip the first and last sound; play a little either side.
_PLAY_MARGIN_SECONDS = 0.2
_NO_CONTENT = ApiResponse(204)
_ACCEPTED = ApiResponse(202)
_IN_BACKGROUND = ThreadedActionDispatcher()


def _no_english() -> English | None:
    return None


class MeetingApi:
    def __init__(
        self,
        recorder: MeetingRecorder,
        hub: EventHub,
        *,
        folder: Callable[[], Path],
        model_files: MeetingModelFiles,
        open_path: Callable[[Path], None],
        run_in_background: Callable[[Callable[[], None]], None] = _IN_BACKGROUND.dispatch,
        recycle: Callable[[Path], None] = move_to_recycle_bin,
        english: Callable[[], English | None] = _no_english,
        cache_path: Path | None = None,
    ) -> None:
        self._english = english
        self._recorder = recorder
        self._hub = hub
        self._folder = folder
        self._model_files = model_files
        self._open_path = open_path
        self._run_in_background = run_in_background
        self._recycle = recycle
        self._meetings_cache = MeetingSummaryCache(cache_path=cache_path)

    def routes(self) -> list[Route]:
        return [
            ("GET", "/api/meetings", self._overview),
            ("GET", "/api/meetings/live", self._live),
            ("POST", "/api/meetings/start", self._start),
            ("POST", "/api/meetings/stop", self._stop),
            ("POST", "/api/meetings/files", self._transcribe_file),
            ("POST", "/api/meetings/models/download", self._download_models),
            ("POST", "/api/meetings/folder/open", self._open_meetings_folder),
            ("GET", "/api/meetings/{id}", self._read),
            ("GET", "/api/meetings/{id}/thumbnail", self._thumbnail),
            ("GET", "/api/meetings/{id}/audio", self._audio),
            ("POST", "/api/meetings/{id}/english", self._request_english),
            ("POST", "/api/meetings/{id}/rename", self._rename),
            ("POST", "/api/meetings/{id}/name", self._rename_meeting),
            ("DELETE", "/api/meetings/{id}", self._delete_meeting),
            ("POST", "/api/meetings/{id}/open", self._open_meeting),
        ]

    def publish(self, event: dict[str, object]) -> None:
        self._hub.publish("meeting", event)

    def recording(self) -> bool:
        return self._recorder.is_recording()

    def _overview(self, _request: ApiRequest) -> ApiResponse:
        missing = self._model_files.missing()
        return ApiResponse(200, {
            "recording": self._recorder.is_recording(),
            "folder": str(self._folder()),
            "models_ready": not missing,
            "models": [
                {**view, "download": self._hub.download_of(str(view["name"]))}
                for view in self._model_files.views()
            ],
            "meetings": [summary.json() for summary in self._meetings_cache.list_meetings(self._folder())],
        })

    def _live(self, _request: ApiRequest) -> ApiResponse:
        return ApiResponse(200, {"meeting": self._recorder.live()})

    def _start(self, _request: ApiRequest) -> ApiResponse:
        try:
            self._recorder.start()
        except MeetingError as exc:
            raise ApiError(400, str(exc)) from exc
        return _ACCEPTED

    def _transcribe_file(self, request: ApiRequest) -> ApiResponse:
        path, language = _file_request(request.body)
        try:
            self._recorder.transcribe_file(path, language)
        except MeetingError as exc:
            raise ApiError(400, str(exc)) from exc
        return _ACCEPTED

    def _stop(self, _request: ApiRequest) -> ApiResponse:
        self._run_in_background(self._recorder.stop)
        return _ACCEPTED

    def _download_models(self, _request: ApiRequest) -> ApiResponse:
        try:
            self._model_files.download_missing()
        except Exception as exc:
            _logger.exception("The meeting models' download did not start")
            raise ApiError(400, f"Could not start the download: {exc}") from exc
        return _ACCEPTED

    def _open_meetings_folder(self, _request: ApiRequest) -> ApiResponse:
        folder = self._folder()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ApiError(400, f"Could not create {folder}: {exc}") from exc
        self._open_path(folder)
        return _NO_CONTENT

    def _read(self, request: ApiRequest) -> ApiResponse:
        live = self._recorder.live_session(request.params["id"])
        if live is not None:
            return ApiResponse(200, live.transcript.view())
        return ApiResponse(200, self._saved(request).view())

    def _thumbnail(self, request: ApiRequest) -> ApiResponse:
        """The JPEG kept from the video the meeting was made from."""
        picture = self._meeting_folder(request) / THUMBNAIL_JPG
        try:
            jpeg = picture.read_bytes()
        except OSError as exc:
            raise ApiError(404, "This meeting has no thumbnail.") from exc
        return ApiResponse(200, jpeg, "image/jpeg")

    def _audio(self, request: ApiRequest) -> ApiResponse:
        """``?start=&end=`` seconds of the meeting, every track mixed, as WAV; works while it still records."""
        start, end = _stretch_request(request.query)
        try:
            audio = self._audio_between(request, start - _PLAY_MARGIN_SECONDS, end + _PLAY_MARGIN_SECONDS)
        except (OSError, RuntimeError) as exc:  # soundfile's errors are RuntimeErrors
            raise ApiError(404, "This meeting's recording can't be played.", str(exc)) from exc
        from skryb.meetings.playback import wav

        return ApiResponse(200, wav(audio), "audio/wav")

    def _audio_between(self, request: ApiRequest, start: float, end: float) -> np.ndarray:
        start = max(0.0, start)
        live = self._recorder.live_session(request.params["id"])
        if live is not None:
            return live.audio_between(start, end)
        from skryb.meetings.playback import read_mixed

        return read_mixed(self._meeting_folder(request), start, end)

    def _rename(self, request: ApiRequest) -> ApiResponse:
        key, name = _rename_request(request.body)
        if not is_speaker_key(key):
            raise ApiError(400, "That is not a speaker in this meeting.")
        live = self._recorder.live_session(request.params["id"])
        transcript = live.transcript if live is not None else self._saved(request, publish=self.publish)
        try:
            transcript.rename(key, name)
        except OSError as exc:
            raise ApiError(400, f"Could not save the new name: {exc}") from exc
        return _NO_CONTENT

    def _request_english(self, request: ApiRequest) -> ApiResponse:
        """English for the meeting's Arabic lines that have none yet; each line comes back as an ``entry`` event."""
        english = self._english()
        if english is None:
            raise ApiError(409, "Show English is off, or its model hasn't finished downloading.")
        live = self._recorder.live_session(request.params["id"])
        # ponytail: a saved meeting gets its own Transcript here, so a rename saved while its lines are
        # translated can be written over by the next line; share one instance per meeting if that bites.
        transcript = live.transcript if live is not None else self._saved(request, publish=self.publish)
        return ApiResponse(200, {"lines": transcript.request_english(english)})

    def _rename_meeting(self, request: ApiRequest) -> ApiResponse:
        name = _name_request(request.body)
        if self._recorder.name_later(request.params["id"], name):
            return ApiResponse(200, {"id": request.params["id"], "later": True})
        folder = self._released_folder(request)
        try:
            renamed = rename_meeting(folder, name)
        except OSError as exc:
            raise ApiError(400, f"Couldn't rename it: {exc.strerror or exc}. Close anything using its files and try again.") from exc
        return ApiResponse(200, {"id": renamed.name})

    def _delete_meeting(self, request: ApiRequest) -> ApiResponse:
        folder = self._released_folder(request)
        try:
            self._recycle(folder)
        except OSError as exc:
            raise ApiError(400, f"Couldn't delete it: {exc}") from exc
        return _NO_CONTENT

    def _released_folder(self, request: ApiRequest) -> Path:
        """A saved meeting's folder, once the recorder no longer holds it."""
        folder = self._meeting_folder(request)
        try:
            self._recorder.let_go(folder.name)
        except MeetingError as exc:
            raise ApiError(400, str(exc)) from exc
        return folder

    def _open_meeting(self, request: ApiRequest) -> ApiResponse:
        self._open_path(self._meeting_folder(request))
        return _NO_CONTENT

    def _meeting_folder(self, request: ApiRequest) -> Path:
        folder = meeting_folder(self._folder(), request.params["id"])
        if folder is None:
            raise ApiError(404, "That meeting is no longer in the meetings folder.")
        return folder

    def _saved(self, request: ApiRequest, publish: Callable[[dict[str, object]], None] | None = None) -> Transcript:
        folder = self._meeting_folder(request)
        try:
            if publish is None:
                return Transcript.load(folder)
            meeting_id = folder.name
            return Transcript.load(folder, lambda event: publish({**event, "id": meeting_id}))
        except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(400, f"That meeting's transcript could not be read: {exc}") from exc


def _file_request(body: object) -> tuple[Path, str]:
    try:
        fields = Fields(body, "body")
        path, language = Path(fields.text("path").strip()), fields.text("language")
    except ValueError as exc:
        raise ApiError(400, "Say which file to transcribe and in which language.", str(exc)) from exc
    if not path.is_absolute() or not path.is_file():
        raise ApiError(400, f"{path.name or 'That file'} isn't there any more.")
    return path, language


def _stretch_request(query: dict[str, str]) -> tuple[float, float]:
    try:
        start, end = float(query["start"]), float(query["end"])
    except (KeyError, ValueError) as exc:
        raise ApiError(400, "Say which part of the meeting to play.", str(exc)) from exc
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ApiError(400, "Say which part of the meeting to play.", f"start={start}, end={end}")
    return start, end


def _name_request(body: object) -> str:
    try:
        return Fields(body, "body").text("name")
    except ValueError as exc:
        raise ApiError(400, "Say what to call the meeting.", str(exc)) from exc


def _rename_request(body: object) -> tuple[str, str]:
    try:
        fields = Fields(body, "body")
        return fields.text("key"), fields.text("name")[:_NAME_CHARS]
    except ValueError as exc:
        raise ApiError(400, "Say which speaker to rename and the new name.", str(exc)) from exc
