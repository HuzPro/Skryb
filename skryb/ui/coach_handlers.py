"""HTTP routes for the meeting coach: credentials, pre-meeting brief, live steering and summaries."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from skryb.coach.coordinator import CoachCoordinator
from skryb.coach.models import POINT_STATUSES, CoachBrief
from skryb.coach.provider import CoachProviderError
from skryb.coach.secrets import SecretError
from skryb.downloads.failure import in_words
from skryb.meetings.storage import meeting_folder
from skryb.ui.api_server import ApiError, ApiRequest, ApiResponse, Route
from skryb.ui.shapes import Fields


class CoachApi:
    """Routes under ``/api/coach/...`` and ``/api/meetings/{id}/coach/...``."""

    def __init__(
        self,
        coordinator: CoachCoordinator,
        *,
        folder: Callable[[], Path],
        live_folder: Callable[[str], Path | None],
        is_recording: Callable[[str], bool] = lambda _meeting_id: False,
    ) -> None:
        self._coordinator = coordinator
        self._folder = folder
        self._live_folder = live_folder
        self._is_recording = is_recording

    def publish_status(self) -> None:
        """Broadcast the latest coach readiness after settings change or import."""
        self._coordinator.publish_status()

    def routes(self) -> list[Route]:
        return [
            ("GET", "/api/coach/status", self._status),
            ("PUT", "/api/coach/api-key", self._set_api_key),
            ("DELETE", "/api/coach/api-key", self._clear_api_key),
            ("POST", "/api/coach/test", self._test),
            ("GET", "/api/coach/draft", self._get_draft),
            ("PUT", "/api/coach/draft", self._put_draft),
            ("GET", "/api/meetings/{id}/coach", self._meeting_state),
            ("PUT", "/api/meetings/{id}/coach/brief", self._update_brief),
            ("POST", "/api/meetings/{id}/coach/points/{point_id}/status", self._set_point_status),
            ("POST", "/api/meetings/{id}/coach/suggestions/{suggestion_id}/dismiss", self._dismiss_suggestion),
            ("POST", "/api/meetings/{id}/coach/nudge", self._nudge),
            ("POST", "/api/meetings/{id}/coach/pause", self._pause),
            ("POST", "/api/meetings/{id}/coach/resume", self._resume),
            ("POST", "/api/meetings/{id}/coach/summary", self._generate_summary),
        ]

    def _status(self, _request: ApiRequest) -> ApiResponse:
        return ApiResponse(200, self._coordinator.status())

    def _set_api_key(self, request: ApiRequest) -> ApiResponse:
        key = _required_text(request.body, "key", "Send the API key as text.")
        try:
            status = self._save_key(key)
        except SecretError as exc:
            raise ApiError(400, str(exc)) from exc
        return ApiResponse(200, status)

    def _save_key(self, key: str) -> dict[str, object]:
        return self._coordinator.set_api_key(key)

    def _clear_api_key(self, _request: ApiRequest) -> ApiResponse:
        return ApiResponse(200, self._coordinator.clear_api_key())

    def _test(self, _request: ApiRequest) -> ApiResponse:
        try:
            message = self._run_connection_test()
        except CoachProviderError as exc:
            raise ApiError(400, str(exc)) from exc
        return ApiResponse(200, {"message": message})

    def _run_connection_test(self) -> str:
        return self._coordinator.test_connection()

    def _get_draft(self, _request: ApiRequest) -> ApiResponse:
        return ApiResponse(200, self._coordinator.get_draft())

    def _put_draft(self, request: ApiRequest) -> ApiResponse:
        brief = _parse_brief_body(request.body)
        try:
            saved = self._save_draft_brief(brief)
        except OSError as exc:
            raise ApiError(400, f"Couldn't save what you wrote. {in_words(exc)}") from exc
        return ApiResponse(200, saved)

    def _save_draft_brief(self, brief: CoachBrief) -> dict[str, object]:
        return self._coordinator.save_draft(brief)

    def _meeting_state(self, request: ApiRequest) -> ApiResponse:
        meeting_id = request.params["id"]
        folder = self._resolve_folder(meeting_id)
        return ApiResponse(200, self._coordinator.state_for(meeting_id, folder))

    def _update_brief(self, request: ApiRequest) -> ApiResponse:
        meeting_id = request.params["id"]
        folder = self._resolve_folder(meeting_id)
        brief = _parse_brief_body(request.body)
        try:
            state = self._apply_brief_update(meeting_id, folder, brief)
        except FileNotFoundError as exc:
            raise ApiError(404, "That meeting isn't in your meetings folder any more.") from exc
        except OSError as exc:
            raise ApiError(400, f"Couldn't save what you wrote. {in_words(exc)}") from exc
        return ApiResponse(200, state)

    def _apply_brief_update(
        self,
        meeting_id: str,
        folder: Path,
        brief: CoachBrief,
    ) -> dict[str, object]:
        return self._coordinator.update_brief(meeting_id, folder, brief)

    def _set_point_status(self, request: ApiRequest) -> ApiResponse:
        meeting_id = request.params["id"]
        point_id = request.params["point_id"]
        folder = self._resolve_folder(meeting_id)
        status = _required_status(request.body)
        try:
            state = self._apply_point_status(meeting_id, folder, point_id, status)
        except KeyError as exc:
            raise ApiError(404, "That isn't on this meeting's list any more.") from exc
        except (ValueError, OSError) as exc:
            raise ApiError(400, f"Couldn't save that change. {in_words(exc)}") from exc
        return ApiResponse(200, state)

    def _apply_point_status(
        self,
        meeting_id: str,
        folder: Path,
        point_id: str,
        status: str,
    ) -> dict[str, object]:
        return self._coordinator.set_point_status(meeting_id, folder, point_id, status)

    def _dismiss_suggestion(self, request: ApiRequest) -> ApiResponse:
        meeting_id = request.params["id"]
        suggestion_id = request.params["suggestion_id"]
        try:
            state = self._apply_dismiss(meeting_id, suggestion_id)
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        return ApiResponse(200, state)

    def _apply_dismiss(self, meeting_id: str, suggestion_id: str) -> dict[str, object]:
        return self._coordinator.dismiss_suggestion(meeting_id, suggestion_id)

    def _nudge(self, request: ApiRequest) -> ApiResponse:
        meeting_id = request.params["id"]
        try:
            state = self._trigger_nudge(meeting_id)
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        return ApiResponse(200, state)

    def _trigger_nudge(self, meeting_id: str) -> dict[str, object]:
        return self._coordinator.nudge(meeting_id)

    def _pause(self, request: ApiRequest) -> ApiResponse:
        meeting_id = request.params["id"]
        try:
            state = self._trigger_pause(meeting_id)
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        return ApiResponse(200, state)

    def _trigger_pause(self, meeting_id: str) -> dict[str, object]:
        return self._coordinator.pause(meeting_id)

    def _resume(self, request: ApiRequest) -> ApiResponse:
        meeting_id = request.params["id"]
        try:
            state = self._trigger_resume(meeting_id)
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        return ApiResponse(200, state)

    def _trigger_resume(self, meeting_id: str) -> dict[str, object]:
        return self._coordinator.resume(meeting_id)

    def _generate_summary(self, request: ApiRequest) -> ApiResponse:
        meeting_id = request.params["id"]
        if self._is_recording(meeting_id):
            raise ApiError(400, "Stop the meeting first, then summarise it.")
        folder = self._resolve_folder(meeting_id)
        if not self._coordinator.status()["configured"]:
            raise ApiError(400, "Add your Claude API key in Settings first.")
        started = self._coordinator.start_summary_in_background(meeting_id, folder)
        return ApiResponse(202, {"started": started})

    def _resolve_folder(self, meeting_id: str) -> Path:
        folder = self._live_folder(meeting_id) or meeting_folder(self._folder(), meeting_id)
        if folder is None:
            raise ApiError(404, "That meeting isn't in your meetings folder any more.")
        return folder


def _required_text(body: object, name: str, message: str) -> str:
    try:
        return _extract_text_field(body, name)
    except ValueError as exc:
        raise ApiError(400, message, str(exc)) from exc


def _extract_text_field(body: object, name: str) -> str:
    return Fields(body, "body").text(name)


def _required_status(body: object) -> str:
    try:
        return _extract_status_field(body)
    except ValueError as exc:
        raise ApiError(400, "Pick open, partial or covered.", str(exc)) from exc


def _extract_status_field(body: object) -> str:
    return Fields(body, "body").one_of("status", POINT_STATUSES)


def _parse_brief_body(body: object) -> CoachBrief:
    if not isinstance(body, dict):
        raise ApiError(400, "Send the meeting brief as a JSON object.")
    context = body.get("context", "")
    points = body.get("points", [])
    if not isinstance(context, str):
        raise ApiError(400, "Meeting context must be text.")
    if not isinstance(points, list):
        raise ApiError(400, "Meeting points must be a list.")
    return CoachBrief.from_json({"context": context, "points": points})
