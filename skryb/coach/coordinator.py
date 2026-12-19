"""Coordinates the pre-meeting brief, live coaching session and on-demand/auto meeting summaries."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from skryb.coach.models import (
    COACH_DRAFT_JSON,
    CoachBrief,
    CoachSettings,
    CoachState,
    TranscriptLine,
)
from skryb.coach.prompt import SUMMARY_SYSTEM_PROMPT, build_summary_prompt
from skryb.coach.provider import AnthropicApiProvider, CoachProvider, CoachProviderError
from skryb.coach.secrets import SecretStore
from skryb.coach.session import LiveCoachSession, Publish
from skryb.coach.storage import clear_draft, load_coach_state, load_draft, save_coach_state, save_draft
from skryb.meetings.query import (
    PREVIOUS_SUMMARY_MD,
    SUMMARY_MD,
    read_notes,
    write_atomic,
)
from skryb.meetings.storage import meeting_folder
from skryb.meetings.transcript import Transcript, default_label

_logger = logging.getLogger(__name__)
ProviderBuilder = Callable[[str], CoachProvider]


def _default_provider_builder(api_key: str) -> CoachProvider:
    return AnthropicApiProvider(api_key)


class CoachCoordinator:
    """Owns the staged brief, current live coach session and summary worker jobs."""

    def __init__(
        self,
        *,
        secrets: SecretStore,
        draft_path: Path,
        settings: Callable[[], CoachSettings],
        meetings_folder: Callable[[], Path],
        publish: Publish,
        provider_builder: ProviderBuilder = _default_provider_builder,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._secrets = secrets
        self._draft_path = draft_path
        self._settings = settings
        self._meetings_folder = meetings_folder
        self._publish = publish
        self._provider_builder = provider_builder
        self._clock = clock
        self._lock = threading.Lock()
        self._live: LiveCoachSession | None = None
        self._summarizing: set[str] = set()
        self._summary_errors: dict[str, str] = {}
        self._cached_key: str | None = None
        self._cached_provider: CoachProvider | None = None

    # ------------------------------------------------------------------
    # Secrets & readiness
    # ------------------------------------------------------------------

    def status(self) -> dict[str, object]:
        cfg = self._settings()
        secret = self._secrets.status()
        configured = bool(secret["configured"])
        return {
            "enabled": cfg.enabled,
            "configured": configured,
            "ready": cfg.enabled and configured,
            "hint": secret["hint"],
            "model": cfg.model,
            "interval_seconds": cfg.interval_seconds,
            "max_cost_usd": cfg.max_cost_usd,
            "auto_summarize": cfg.auto_summarize,
        }

    def publish_status(self) -> None:
        self._publish({"type": "status", "status": self.status()})

    def set_api_key(self, key: str) -> dict[str, object]:
        self._secrets.set_api_key(key)
        self._drop_cached_provider()
        status = self.status()
        self._publish({"type": "status", "status": status})
        return status

    def clear_api_key(self) -> dict[str, object]:
        self._secrets.clear_api_key()
        self._drop_cached_provider()
        status = self.status()
        self._publish({"type": "status", "status": status})
        return status

    def test_connection(self) -> str:
        provider = self._make_provider()
        if provider is None:
            raise CoachProviderError("Save your Claude API key first.", auth_failed=True)
        return provider.test_connection(model=self._settings().model)

    # ------------------------------------------------------------------
    # Pre-meeting staged brief
    # ------------------------------------------------------------------

    def get_draft(self) -> dict[str, object]:
        return load_draft(self._draft_path).json()

    def save_draft(self, brief: CoachBrief) -> dict[str, object]:
        save_draft(self._draft_path, brief)
        payload = brief.json()
        self._publish({"type": "draft", "draft": payload})
        return payload

    # ------------------------------------------------------------------
    # Meeting lifecycle hooks (called by MeetingRecorder / bootstrap)
    # ------------------------------------------------------------------

    def on_meeting_started(self, meeting_id: str, folder: Path, *, is_file: bool) -> None:
        if is_file:
            return
        brief = load_draft(self._draft_path)
        if not brief.is_empty:
            clear_draft(self._draft_path)
            self._publish({"type": "draft", "draft": CoachBrief().json()})
        session = LiveCoachSession(
            meeting_id,
            folder,
            brief,
            settings=self._settings,
            provider_factory=self._make_provider,
            publish=self._publish,
            clock=self._clock,
        )
        with self._lock:
            prior = self._live
            self._live = session
        if prior is not None:
            prior.finish()
        self._publish({"type": "state", "id": meeting_id, "coach": session.snapshot()})

    def on_meeting_event(self, event: dict[str, object]) -> None:
        event_type = event.get("type")
        meeting_id = str(event.get("id", "") or "")
        with self._lock:
            live = self._live
        if live is None or live.meeting_id != meeting_id:
            return
        if event_type == "entry":
            entry = event.get("entry")
            if isinstance(entry, dict):
                live.on_entry(entry)
        elif event_type == "names":
            names = event.get("names")
            if isinstance(names, dict):
                live.on_names({str(k): str(v) for k, v in names.items()})

    def on_meeting_stopping(self, meeting_id: str) -> None:
        """Stop background writes BEFORE MeetingRecorder renames the meeting folder on save."""
        with self._lock:
            live = self._live if self._live is not None and self._live.meeting_id == meeting_id else None
        if live is not None:
            live.finish()

    def on_meeting_saved(
        self,
        old_id: str,
        final_id: str,
        final_folder: Path,
        *,
        is_file: bool,
    ) -> None:
        with self._lock:
            live = self._live if self._live is not None and self._live.meeting_id == old_id else None
            if live is not None:
                self._live = None
        if live is not None:
            live.finish()
            if final_id != old_id or final_folder != live.folder:
                live.rebind_folder(final_id, final_folder)
            self._publish({"type": "state", "id": final_id, "coach": live.snapshot()})
        if is_file:
            return
        cfg = self._settings()
        if cfg.enabled and cfg.auto_summarize and self._secrets.api_key() is not None:
            self.start_summary_in_background(final_id, final_folder)

    def dispose(self) -> None:
        with self._lock:
            live, self._live = self._live, None
        if live is not None:
            live.finish()
        self._drop_cached_provider()

    # ------------------------------------------------------------------
    # Live and saved meeting queries & commands
    # ------------------------------------------------------------------

    def state_for(self, meeting_id: str, folder: Path | None) -> dict[str, object]:
        live = self._live_for(meeting_id)
        if live is not None:
            return self._with_summary_flags(live.snapshot(), meeting_id)
        loaded = load_coach_state(folder, meeting_id) if folder is not None else None
        if loaded is None:
            loaded = CoachState(meeting_id=meeting_id, status="idle")
        return self._with_summary_flags(loaded.json(), meeting_id)

    def update_brief(self, meeting_id: str, folder: Path | None, brief: CoachBrief) -> dict[str, object]:
        live = self._live_for(meeting_id)
        if live is not None:
            return self._with_summary_flags(live.update_brief(brief), meeting_id)
        if folder is None:
            raise FileNotFoundError(meeting_id)
        state = load_coach_state(folder, meeting_id) or CoachState(meeting_id=meeting_id, status="saved")
        state.context = brief.context
        state.points = list(brief.points)
        save_coach_state(folder, state)
        payload = self._with_summary_flags(state.json(), meeting_id)
        self._publish({"type": "state", "id": meeting_id, "coach": payload})
        return payload

    def set_point_status(self, meeting_id: str, folder: Path | None, point_id: str, status: str) -> dict[str, object]:
        live = self._live_for(meeting_id)
        if live is not None:
            return self._with_summary_flags(live.set_point_status(point_id, status), meeting_id)
        if folder is None:
            raise FileNotFoundError(meeting_id)
        state = load_coach_state(folder, meeting_id)
        if state is None:
            raise KeyError(point_id)
        target = next((point for point in state.points if point.id == point_id), None)
        if target is None:
            raise KeyError(point_id)
        target.status = status
        target.manual = True
        save_coach_state(folder, state)
        payload = self._with_summary_flags(state.json(), meeting_id)
        self._publish({"type": "state", "id": meeting_id, "coach": payload})
        return payload

    def dismiss_suggestion(self, meeting_id: str, suggestion_id: str) -> dict[str, object]:
        live = self._live_for(meeting_id)
        if live is None:
            raise ValueError("Suggestions can only be dismissed while a meeting is live.")
        return self._with_summary_flags(live.dismiss_suggestion(suggestion_id), meeting_id)

    def nudge(self, meeting_id: str) -> dict[str, object]:
        live = self._live_for(meeting_id)
        if live is None:
            raise ValueError("Nudge is only available while a meeting is being recorded.")
        return self._with_summary_flags(live.request_nudge(), meeting_id)

    def pause(self, meeting_id: str) -> dict[str, object]:
        live = self._live_for(meeting_id)
        if live is None:
            raise ValueError("Pause is only available while a meeting is being recorded.")
        return self._with_summary_flags(live.pause(), meeting_id)

    def resume(self, meeting_id: str) -> dict[str, object]:
        live = self._live_for(meeting_id)
        if live is None:
            raise ValueError("Resume is only available while a meeting is being recorded.")
        return self._with_summary_flags(live.resume(), meeting_id)

    # ------------------------------------------------------------------
    # Post-meeting summaries (manual button + opt-in auto-summarize)
    # ------------------------------------------------------------------

    def start_summary_in_background(self, meeting_id: str, folder: Path) -> bool:
        """Start generating ``summary.md`` on a daemon thread; returns False if already running."""
        with self._lock:
            if meeting_id in self._summarizing:
                return False
            self._summarizing.add(meeting_id)
            self._summary_errors.pop(meeting_id, None)
        self._publish({"type": "summary", "id": meeting_id, "status": "generating", "error": ""})
        threading.Thread(
            target=self._run_summary_job,
            args=(meeting_id, folder),
            name=f"coach-summary-{meeting_id[:16]}",
            daemon=True,
        ).start()
        return True

    def generate_summary(self, meeting_id: str, folder: Path | None = None) -> str:
        """Generate and write ``summary.md`` synchronously; raises CoachProviderError or ValueError on failure."""
        target_folder = folder or meeting_folder(self._meetings_folder(), meeting_id)
        if target_folder is None or not target_folder.is_dir():
            raise FileNotFoundError("That meeting is no longer in the meetings folder.")
        provider = self._make_provider()
        if provider is None:
            raise CoachProviderError("Add your Claude API key in Settings -> General first.", auth_failed=True)
        transcript = Transcript.load(target_folder)
        if not transcript.entries:
            raise ValueError("This meeting has no transcribed lines to summarize yet.")
        lines = [
            TranscriptLine(
                id=entry.id,
                speaker=transcript.names.get(entry.key) or default_label(entry.key),
                start=entry.start,
                text=entry.text,
            )
            for entry in transcript.entries
        ]
        notes = read_notes(target_folder)
        coach_state = load_coach_state(target_folder, meeting_id)
        prompt = build_summary_prompt(
            title=meeting_id,
            started=transcript.started.isoformat(timespec="seconds"),
            lines=lines,
            notes=notes,
            coach_state=coach_state,
        )
        reply = provider.summarize(
            system_prompt=SUMMARY_SYSTEM_PROMPT,
            user_prompt=prompt,
            model=self._settings().model,
        )
        write_atomic(
            target_folder / SUMMARY_MD,
            reply.markdown.rstrip() + "\n",
            keep_previous=target_folder / PREVIOUS_SUMMARY_MD,
        )
        if coach_state is not None:
            coach_state.usage.add(
                reply.model,
                input_tokens=reply.usage.input_tokens,
                cache_write_tokens=reply.usage.cache_write_tokens,
                cache_read_tokens=reply.usage.cache_read_tokens,
                output_tokens=reply.usage.output_tokens,
                count_check=False,
            )
            save_coach_state(target_folder, coach_state)
        return reply.markdown

    def _run_summary_job(self, meeting_id: str, folder: Path) -> None:
        try:
            self._execute_summary_job(meeting_id, folder)
        except (CoachProviderError, ValueError, OSError) as exc:
            self._handle_summary_failure(meeting_id, str(exc))
        except Exception as exc:
            _logger.exception("Unexpected error generating summary for %s", meeting_id)
            self._handle_summary_failure(meeting_id, f"Summary failed: {exc}")
        finally:
            self._finish_summary_job(meeting_id)

    def _execute_summary_job(self, meeting_id: str, folder: Path) -> None:
        self.generate_summary(meeting_id, folder)
        self._publish({"type": "summary", "id": meeting_id, "status": "ready", "error": ""})

    def _handle_summary_failure(self, meeting_id: str, message: str) -> None:
        with self._lock:
            self._summary_errors[meeting_id] = message
        self._publish({"type": "summary", "id": meeting_id, "status": "error", "error": message})

    def _finish_summary_job(self, meeting_id: str) -> None:
        with self._lock:
            self._summarizing.discard(meeting_id)

    def _live_for(self, meeting_id: str) -> LiveCoachSession | None:
        with self._lock:
            live = self._live
        return live if live is not None and live.meeting_id == meeting_id else None

    def _with_summary_flags(self, payload: dict[str, object], meeting_id: str) -> dict[str, object]:
        with self._lock:
            summarizing = meeting_id in self._summarizing
            summary_error = self._summary_errors.get(meeting_id, "")
        return {**payload, "summarizing": summarizing, "summary_error": summary_error}

    def _make_provider(self) -> CoachProvider | None:
        key = self._secrets.api_key()
        if not key:
            self._drop_cached_provider()
            return None
        with self._lock:
            if self._cached_key == key and self._cached_provider is not None:
                return self._cached_provider
            old = self._cached_provider
            provider = self._provider_builder(key)
            self._cached_key = key
            self._cached_provider = provider
        _close_provider(old)
        return provider

    def _drop_cached_provider(self) -> None:
        with self._lock:
            old = self._cached_provider
            self._cached_provider = None
            self._cached_key = None
        _close_provider(old)


def _close_provider(provider: CoachProvider | None) -> None:
    close = getattr(provider, "close", None)
    if callable(close):
        close()


def default_draft_path(base: Path) -> Path:
    return base / COACH_DRAFT_JSON
