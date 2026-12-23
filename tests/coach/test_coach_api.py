"""End-to-end HTTP and SSE contract tests for CoachApi and secret isolation."""

from __future__ import annotations

import json
import time
import urllib.parse
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from skryb.coach.coordinator import CoachCoordinator
from skryb.coach.models import CoachPoint, CoachReply, CoachState, SummaryReply, TokenUsage, coach_settings_from
from skryb.coach.secrets import PassthroughCipher, SecretStore
from skryb.coach.storage import save_coach_state
from skryb.meetings.query import SUMMARY_MD
from skryb.meetings.segmenter import Segment
from skryb.meetings.transcript import Transcript
from skryb.ui.coach_handlers import CoachApi
from tests.ui.rig import Rig


class _FakeProvider:
    def check(self, **_kw: object) -> CoachReply:
        return CoachReply(
            raw_text='{"point_updates":[],"suggestions":[]}',
            point_updates=(),
            suggestions=(),
            usage=TokenUsage(input_tokens=100, output_tokens=20),
            model="claude-sonnet-5-5",
        )

    def summarize(self, **_kw: object) -> SummaryReply:
        return SummaryReply(
            markdown="## Overview\n\nSummary built over HTTP.",
            usage=TokenUsage(input_tokens=250, output_tokens=60),
            model="claude-sonnet-5-5",
        )

    def test_connection(self, *, model: str) -> str:
        return f"Connected to Claude ({model})."


def _make_coach_rig(tmp_path: Path):
    meetings_root = tmp_path / "Meetings"
    meetings_root.mkdir()
    recording_ids: set[str] = set()
    live_folders: dict[str, Path] = {}
    holder: dict[str, object] = {}

    def build_coach(rig_config, hub):
        secrets = SecretStore(tmp_path / "secrets.bin", cipher=PassthroughCipher())
        coordinator = CoachCoordinator(
            secrets=secrets,
            draft_path=tmp_path / "coach_draft.json",
            settings=lambda: coach_settings_from(rig_config),
            meetings_folder=lambda: meetings_root,
            publish=lambda event: hub.publish("coach", event),
            provider_builder=lambda _key: _FakeProvider(),
        )
        holder["coordinator"] = coordinator
        return CoachApi(
            coordinator,
            folder=lambda: meetings_root,
            live_folder=lambda meeting_id: live_folders.get(meeting_id),
            is_recording=lambda meeting_id: meeting_id in recording_ids,
        )

    return meetings_root, recording_ids, live_folders, holder, build_coach


def test_api_key_routes_work_and_the_raw_key_never_leaks_into_settings_or_exports(tmp_path: Path) -> None:
    meetings_root, recording_ids, live_folders, holder, build_coach = _make_coach_rig(tmp_path)
    raw_key = "sk-ant-api03-never-leak-this-secret-8899"

    rig = Rig(tmp_path / "rig", coach=build_coach)
    try:
        status, info = rig.call("GET", "/api/coach/status")
        assert status == 200 and info["configured"] is False

        status, saved = rig.call("PUT", "/api/coach/api-key", {"key": raw_key})
        assert status == 200
        assert saved["configured"] is True
        assert saved["hint"] == "sk-ant-…8899"
        assert raw_key not in json.dumps(saved)

        status, tested = rig.call("POST", "/api/coach/test")
        assert status == 200 and "Connected to Claude" in tested["message"]

        # Settings JSON and exported settings file must never include the API key.
        status, settings = rig.call("GET", "/api/settings")
        assert status == 200 and raw_key not in json.dumps(settings)

        # Updating coach settings via PUT /api/settings broadcasts updated coach status over SSE.
        stream = rig.events()
        stream.until("app")
        settings["coach"] = {
            "enabled": True,
            "model": "claude-fable-5-2",
            "interval_seconds": 15,
            "max_cost_usd": 5.0,
            "auto_summarize": True,
        }
        status, _ = rig.call("PUT", "/api/settings", settings)
        assert status == 200
        coach_event = stream.until("coach")
        stream.close()
        assert coach_event["type"] == "status"
        assert coach_event["status"]["ready"] is True
        assert coach_event["status"]["model"] == "claude-fable-5-2"
        assert coach_event["status"]["max_cost_usd"] == 5.0
        assert coach_event["status"]["auto_summarize"] is True

        # Dropped Haiku model is rejected by settings validation.
        bad_settings = {**settings, "coach": {**settings["coach"], "model": "claude-haiku-5-5"}}
        status, _ = rig.call("PUT", "/api/settings", bad_settings)
        assert status == 400

        exported = tmp_path / "exported-settings.json"
        status, _ = rig.call("POST", "/api/settings/export", {"path": str(exported)})
        assert status == 204
        assert raw_key not in exported.read_text(encoding="utf-8")

        # Deleting the key clears status immediately.
        status, cleared = rig.call("DELETE", "/api/coach/api-key")
        assert status == 200 and cleared["configured"] is False
    finally:
        if "coordinator" in holder:
            holder["coordinator"].dispose()
        rig.close()


def test_what_cannot_be_saved_is_told_in_sentences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    meetings_root, _recording_ids, _live_folders, holder, build_coach = _make_coach_rig(tmp_path)
    folder = meetings_root / "2026-12-19 16-00 Übergabe"
    folder.mkdir()
    Transcript(folder, datetime(2026, 12, 19, 16, 0), lambda _e: None).add("me", Segment(1.0, 3.0, 0), "The keys are with the caretaker.")
    save_coach_state(folder, CoachState(folder.name, points=[CoachPoint(id="p1", text="Agree dates")]))
    open_elsewhere = PermissionError(13, "Permission denied", str(folder / "coach.json"))
    monkeypatch.setattr("skryb.coach.storage.write_atomic", MagicMock(side_effect=open_elsewhere))
    rig = Rig(tmp_path / "rig", coach=build_coach)
    try:
        meeting = f"/api/meetings/{urllib.parse.quote(folder.name)}/coach"
        point = rig.call("POST", f"{meeting}/points/p1/status", {"status": "covered"})
        draft = rig.call("PUT", "/api/coach/draft", {"context": "Partner review", "points": []})
    finally:
        holder["coordinator"].dispose()
        rig.close()

    why = "Windows won't let Skryb use that file or folder. Close any program that has it open, or pick another folder."
    assert (point[0], point[1]["error"]) == (400, f"Couldn't save that change. {why}")
    assert (draft[0], draft[1]["error"]) == (400, f"Couldn't save what you wrote. {why}")


def test_brief_draft_live_controls_and_on_demand_summary_work_over_http(tmp_path: Path) -> None:
    meetings_root, recording_ids, live_folders, holder, build_coach = _make_coach_rig(tmp_path)
    rig = Rig(tmp_path / "rig", coach=build_coach)
    try:
        coord: CoachCoordinator = holder["coordinator"]

        rig.config.set("coach.enabled", True)
        rig.call("PUT", "/api/coach/api-key", {"key": "sk-ant-api03-http-flow-4455"})

        # Draft brief roundtrip.
        status, draft = rig.call(
            "PUT",
            "/api/coach/draft",
            {"context": "Partner review", "points": ["Confirm roadmap", "Agree dates"]},
        )
        assert status == 200 and len(draft["points"]) == 2

        # Start a live meeting folder and test pause/resume/point toggle/summary refusal while recording.
        meeting_id = "2026-12-19 14-00 Partner"
        folder = meetings_root / meeting_id
        folder.mkdir()
        transcript = Transcript(folder, datetime(2026, 12, 19, 14, 0), lambda _e: None)
        transcript.add("me", Segment(1.0, 5.0, 0), "Let's confirm the roadmap and launch dates.")
        recording_ids.add(meeting_id)
        live_folders[meeting_id] = folder
        coord.on_meeting_started(meeting_id, folder, is_file=False)

        encoded = urllib.parse.quote(meeting_id)
        status, state = rig.call("GET", f"/api/meetings/{encoded}/coach")
        assert status == 200 and state["context"] == "Partner review"

        point_id = state["points"][0]["id"]
        status, updated = rig.call("POST", f"/api/meetings/{encoded}/coach/points/{point_id}/status", {"status": "covered"})
        assert status == 200 and updated["points"][0]["status"] == "covered"

        status, paused = rig.call("POST", f"/api/meetings/{encoded}/coach/pause")
        assert status == 200 and paused["status"] == "paused"

        status, resumed = rig.call("POST", f"/api/meetings/{encoded}/coach/resume")
        assert status == 200 and resumed["status"] == "watching"

        # Cannot summarize while recording.
        status, refused = rig.call("POST", f"/api/meetings/{encoded}/coach/summary")
        assert status == 400 and "Stop the meeting" in refused["error"]

        # Stop recording -> summary endpoint returns 202 and writes summary.md.
        recording_ids.clear()
        coord.on_meeting_stopping(meeting_id)
        coord.on_meeting_saved(meeting_id, meeting_id, folder, is_file=False)
        status, reply = rig.call("POST", f"/api/meetings/{encoded}/coach/summary")
        assert status == 202 and reply["started"] is True

        deadline = time.monotonic() + 3.0
        while not (folder / SUMMARY_MD).is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert "Summary built over HTTP." in (folder / SUMMARY_MD).read_text(encoding="utf-8")
    finally:
        if "coordinator" in holder:
            holder["coordinator"].dispose()
        rig.close()
