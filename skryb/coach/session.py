"""One live meeting's coach worker: cadence, delta tracking, backoff, cost cap and atomic saves."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from skryb.coach.models import (
    MAX_DISMISSED,
    MAX_SUGGESTIONS,
    POINT_STATUSES,
    CoachBrief,
    CoachPoint,
    CoachSettings,
    CoachState,
    CoachSuggestion,
    PointUpdate,
    SuggestionDraft,
    TranscriptLine,
    normalize_suggestion_key,
)
from skryb.coach.prompt import (
    COACH_RESPONSE_SCHEMA,
    COACH_SYSTEM_PROMPT,
    build_delta_turn,
    build_initial_turn,
    compact_conversation_if_needed,
    format_brief_block,
)
from skryb.coach.provider import CoachProvider, CoachProviderError
from skryb.coach.storage import save_coach_state

_logger = logging.getLogger(__name__)
_MIN_NEW_WORDS = 20
_QUIET_TURN_SECONDS = 45.0
_NUDGE_COOLDOWN_SECONDS = 180.0
_BACKOFF_SCHEDULE = (30.0, 60.0, 120.0)
_FINISH_JOIN_SECONDS = 3.0
_POLL_SLICE_SECONDS = 1.0

Publish = Callable[[dict[str, object]], None]
ProviderFactory = Callable[[], CoachProvider | None]


class LiveCoachSession:
    """Runs background coaching checks for one live meeting without ever blocking recording."""

    def __init__(
        self,
        meeting_id: str,
        folder: Path,
        brief: CoachBrief,
        *,
        settings: Callable[[], CoachSettings],
        provider_factory: ProviderFactory,
        publish: Publish,
        clock: Callable[[], datetime] = datetime.now,
        monotonic: Callable[[], float] = time.monotonic,
        start_worker: bool = True,
    ) -> None:
        self._folder = folder
        self._settings = settings
        self._provider_factory = provider_factory
        self._publish = publish
        self._clock = clock
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._entries: dict[int, TranscriptLine] = {}
        self._entry_keys: dict[int, str] = {}
        self._names: dict[str, str] = {}
        self._conversation: list[dict[str, str]] = []
        self._last_sent_entry_id = -1
        self._last_check_monotonic = 0.0
        self._next_retry_at = 0.0
        self._failures = 0
        self._brief_dirty = False
        self._pending_dismissals: list[str] = []
        self._manual_requested = False
        self._suggestion_counter = 0
        self._point_nudge_cooldown_until: dict[str, float] = {}
        self._recent_suggestion_until: dict[str, float] = {}

        cfg = settings()
        can_auto_start = cfg.enabled and not brief.is_empty and provider_factory() is not None
        self.state = CoachState(
            meeting_id=meeting_id,
            status="watching" if can_auto_start else "idle",
            active=can_auto_start,
            context=brief.context,
            points=[
                CoachPoint(
                    id=p.id,
                    text=p.text,
                    status=p.status,
                    note=p.note,
                    entry_id=p.entry_id,
                    entry_time=p.entry_time,
                    manual=p.manual,
                )
                for p in brief.points
            ],
        )
        if not brief.is_empty:
            self._persist_locked()
        self._thread: threading.Thread | None = None
        if start_worker:
            self._thread = threading.Thread(target=self._run, name="meeting-coach", daemon=True)
            self._thread.start()

    @property
    def meeting_id(self) -> str:
        with self._lock:
            return self.state.meeting_id

    @property
    def folder(self) -> Path:
        with self._lock:
            return self._folder

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return self.state.json()

    def on_entry(self, raw_entry: dict[str, object]) -> None:
        """Record a new or updated transcript utterance from the live meeting."""
        entry_id = raw_entry.get("id")
        if isinstance(entry_id, bool) or not isinstance(entry_id, int):
            return
        text = str(raw_entry.get("text", "") or "").strip()
        if not text:
            return
        key = str(raw_entry.get("key", "") or "")
        start = raw_entry.get("start", 0.0)
        start_s = float(start) if isinstance(start, (int, float)) and not isinstance(start, bool) else 0.0
        with self._lock:
            speaker = self._speaker_label_locked(key)
            self._entry_keys[entry_id] = key
            self._entries[entry_id] = TranscriptLine(id=entry_id, speaker=speaker, start=start_s, text=text)
        self._wake.set()

    def on_names(self, names: dict[str, str]) -> None:
        with self._lock:
            self._names = dict(names)
            for entry_id, line in list(self._entries.items()):
                key = self._entry_keys.get(entry_id, "")
                if key:
                    self._entries[entry_id] = TranscriptLine(
                        id=line.id,
                        speaker=self._speaker_label_locked(key),
                        start=line.start,
                        text=line.text,
                    )

    def update_brief(self, brief: CoachBrief) -> dict[str, object]:
        """Edit goal/context or points mid-meeting, preserving existing statuses for matching point IDs."""
        with self._lock:
            existing = {point.id: point for point in self.state.points}
            merged: list[CoachPoint] = []
            for point in brief.points:
                prior = existing.get(point.id)
                if prior is not None:
                    merged.append(
                        CoachPoint(
                            id=point.id,
                            text=point.text,
                            status=prior.status,
                            note=prior.note,
                            entry_id=prior.entry_id,
                            entry_time=prior.entry_time,
                            manual=prior.manual,
                        ),
                    )
                else:
                    merged.append(
                        CoachPoint(
                            id=point.id,
                            text=point.text,
                            status=point.status,
                            note=point.note,
                            entry_id=point.entry_id,
                            entry_time=point.entry_time,
                            manual=point.manual,
                        ),
                    )
            self.state.context = brief.context
            self.state.points = merged
            self._brief_dirty = True
            self._point_nudge_cooldown_until.clear()
            if not self.state.active and self.state.status == "idle" and self.state.has_brief:
                cfg = self._settings()
                if cfg.enabled and self._provider_factory() is not None:
                    self.state.active = True
                    self.state.status = "watching"
                    self.state.error = ""
            self._persist_locked()
            payload = self.state.json()
        self._publish_state(payload)
        self._wake.set()
        return payload

    def set_point_status(self, point_id: str, status: str) -> dict[str, object]:
        if status not in POINT_STATUSES:
            raise ValueError(f"Unknown point status: {status}")
        with self._lock:
            target = next((point for point in self.state.points if point.id == point_id), None)
            if target is None:
                raise KeyError(point_id)
            target.status = status
            target.manual = True
            if status == "open":
                target.note = ""
                target.entry_id = None
                target.entry_time = None
            self._brief_dirty = True
            self._persist_locked()
            payload = self.state.json()
        self._publish_state(payload)
        return payload

    def dismiss_suggestion(self, suggestion_id: str) -> dict[str, object]:
        with self._lock:
            kept: list[CoachSuggestion] = []
            for item in self.state.suggestions:
                if item.id == suggestion_id:
                    key = normalize_suggestion_key(item.text)
                    if key and key not in self.state.dismissed:
                        self.state.dismissed.append(key)
                        self.state.dismissed = self.state.dismissed[-MAX_DISMISSED:]
                        self._pending_dismissals.append(item.text)
                else:
                    kept.append(item)
            self.state.suggestions = kept
            self._persist_locked()
            payload = self.state.json()
        self._publish_state(payload)
        return payload

    def pause(self) -> dict[str, object]:
        with self._lock:
            self.state.active = False
            self.state.status = "paused"
            self.state.error = ""
            self._manual_requested = False
            self._persist_locked()
            payload = self.state.json()
        self._publish_state(payload)
        return payload

    def resume(self) -> dict[str, object]:
        with self._lock:
            if not self._settings().enabled:
                raise ValueError("Turn on the coach in Settings first.")
            if self._provider_factory() is None:
                raise ValueError("Add your Claude API key in Settings first.")
            self.state.active = True
            self.state.status = "watching"
            self.state.error = ""
            self._failures = 0
            self._next_retry_at = 0.0
            self._persist_locked()
            payload = self.state.json()
        self._publish_state(payload)
        self._wake.set()
        return payload

    def request_nudge(self) -> dict[str, object]:
        """Trigger an immediate check right now, bypassing interval and word thresholds."""
        with self._lock:
            if not self._settings().enabled:
                raise ValueError("Turn on the coach in Settings first.")
            if self._provider_factory() is None:
                raise ValueError("Add your Claude API key in Settings first.")
            if self.state.status == "cap_reached":
                raise ValueError("This meeting reached your spending limit. Raise it in Settings to carry on.")
            self.state.active = True
            if self.state.status != "thinking":
                self.state.status = "watching"
            self.state.error = ""
            self._next_retry_at = 0.0
            self._manual_requested = True
            self._persist_locked()
            payload = self.state.json()
        self._publish_state(payload)
        self._wake.set()
        return payload

    def run_once(self) -> bool:
        """Execute one coaching cycle if due; exposed for deterministic unit testing."""
        plan = self._plan_next_check()
        if plan is None:
            return False
        provider, model, system_prompt, request_messages, highest_id, is_first, delta_turn, manual = plan
        try:
            reply = self._invoke_provider(provider, system_prompt, request_messages, model)
        except CoachProviderError as exc:
            self._record_provider_error(exc)
            return False
        except Exception as exc:
            _logger.exception("Unexpected error during meeting coach check")
            self._record_provider_error(CoachProviderError(f"The coach had a problem. {exc}", retryable=True))
            return False
        self._apply_reply(reply, highest_id=highest_id, is_first=is_first, user_turn=delta_turn, manual=manual)
        return True

    def finish(self) -> None:
        """Stop background checks and flush final ``coach.json`` before the meeting folder may be renamed."""
        self._stopping.set()
        self._wake.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(_FINISH_JOIN_SECONDS)
        with self._lock:
            self.state.active = False
            if self.state.has_brief or self.state.usage.checks > 0:
                self.state.status = "saved"
                self._persist_locked()
            payload = self.state.json()
        self._publish_state(payload)

    def rebind_folder(self, new_id: str, new_folder: Path) -> None:
        """Follow a meeting folder after ``rename_meeting`` renames it on save."""
        with self._lock:
            self.state.meeting_id = new_id
            self._folder = new_folder
            if self.state.has_brief or self.state.usage.checks > 0:
                self._persist_locked()

    def _run(self) -> None:
        while not self._stopping.is_set():
            self._wake.wait(_POLL_SLICE_SECONDS)
            self._wake.clear()
            if self._stopping.is_set():
                break
            self.run_once()

    def _plan_next_check(
        self,
    ) -> tuple[CoachProvider, str, str, list[dict[str, str]], int, bool, str, bool] | None:
        with self._lock:
            if self._stopping.is_set() or not self.state.active:
                return None
            cfg = self._settings()
            if not cfg.enabled:
                self.state.active = False
                self.state.status = "paused"
                return None
            if cfg.max_cost_usd > 0 and self.state.usage.estimated_cost_usd >= cfg.max_cost_usd:
                self.state.active = False
                self.state.status = "cap_reached"
                self.state.error = f"This meeting reached your ${cfg.max_cost_usd:.2f} spending limit. Raise it in Settings to carry on."
                self._persist_locked()
                self._publish_state(self.state.json())
                return None

            now = self._monotonic()
            manual = self._manual_requested
            if not manual and now < self._next_retry_at:
                return None

            ordered = [self._entries[eid] for eid in sorted(self._entries)]
            new_lines = [line for line in ordered if line.id > self._last_sent_entry_id]
            new_words = sum(len(line.text.split()) for line in new_lines)
            elapsed = now - self._last_check_monotonic if self._last_check_monotonic > 0 else cfg.interval_seconds

            if not manual:
                if not new_lines:
                    return None
                quiet_ready = elapsed >= max(_QUIET_TURN_SECONDS, float(cfg.interval_seconds))
                if elapsed < cfg.interval_seconds or (new_words < _MIN_NEW_WORDS and not quiet_ready):
                    return None
            elif not new_lines and not self.state.has_brief and not ordered:
                self._manual_requested = False
                return None

            provider = self._provider_factory()
            if provider is None:
                self._manual_requested = False
                self.state.active = False
                self.state.status = "error"
                self.state.error = "Add your Claude API key in Settings."
                self._persist_locked()
                self._publish_state(self.state.json())
                return None

            is_first = not self._conversation
            if is_first:
                turn_text = build_initial_turn(
                    context=self.state.context,
                    points=self.state.points,
                    lines=ordered,
                    dismissed=self.state.dismissed,
                    manual_request=manual,
                )
                request_messages = [{"role": "user", "content": turn_text}]
            else:
                brief_delta = (
                    format_brief_block(self.state.context, self.state.points)
                    if self._brief_dirty
                    else ""
                )
                turn_text = build_delta_turn(
                    new_lines=new_lines,
                    brief_delta=brief_delta,
                    newly_dismissed=self._pending_dismissals,
                    manual_request=manual,
                )
                base = compact_conversation_if_needed(
                    list(self._conversation),
                    context=self.state.context,
                    points=self.state.points,
                    all_lines=ordered,
                    dismissed=self.state.dismissed,
                )
                if len(base) == 1 and len(self._conversation) > 1:
                    is_first = True
                    turn_text = base[0]["content"]
                    request_messages = base
                else:
                    request_messages = [*base, {"role": "user", "content": turn_text}]

            self._manual_requested = False
            self.state.status = "thinking"
            self.state.error = ""
            highest_id = ordered[-1].id if ordered else self._last_sent_entry_id
            thinking_payload = self.state.json()
        self._publish_state(thinking_payload)
        return provider, cfg.model, COACH_SYSTEM_PROMPT, request_messages, highest_id, is_first, turn_text, manual

    def _invoke_provider(
        self,
        provider: CoachProvider,
        system_prompt: str,
        messages: list[dict[str, str]],
        model: str,
    ) -> object:
        return provider.check(
            system_prompt=system_prompt,
            messages=messages,
            schema=COACH_RESPONSE_SCHEMA,
            model=model,
        )

    def _apply_reply(
        self,
        reply: object,
        *,
        highest_id: int,
        is_first: bool,
        user_turn: str,
        manual: bool,
    ) -> None:
        from skryb.coach.models import CoachReply

        assert isinstance(reply, CoachReply)
        with self._lock:
            if self._stopping.is_set():
                return
            now = self._monotonic()
            self._last_check_monotonic = now
            self._last_sent_entry_id = max(self._last_sent_entry_id, highest_id)
            self._failures = 0
            self._next_retry_at = 0.0
            self._brief_dirty = False
            self._pending_dismissals.clear()

            if is_first:
                self._conversation = [
                    {"role": "user", "content": user_turn},
                    {"role": "assistant", "content": reply.raw_text},
                ]
            else:
                self._conversation.append({"role": "user", "content": user_turn})
                self._conversation.append({"role": "assistant", "content": reply.raw_text})

            changed_points = self._apply_point_updates_locked(reply.point_updates)
            self._apply_suggestions_locked(
                reply.suggestions,
                now=now,
                manual=manual,
                changed_points=changed_points,
            )
            self.state.usage.add(
                reply.model,
                input_tokens=reply.usage.input_tokens,
                cache_write_tokens=reply.usage.cache_write_tokens,
                cache_read_tokens=reply.usage.cache_read_tokens,
                output_tokens=reply.usage.output_tokens,
                count_check=True,
            )
            self.state.last_checked_at = self._clock().isoformat(timespec="seconds")
            self.state.error = ""

            cap = self._settings().max_cost_usd
            if cap > 0 and self.state.usage.estimated_cost_usd >= cap:
                self.state.active = False
                self.state.status = "cap_reached"
                self.state.error = f"This meeting reached your ${cap:.2f} spending limit. Raise it in Settings to carry on."
            else:
                self.state.status = "watching" if self.state.active else "paused"
            self._persist_locked()
            payload = self.state.json()
        self._publish_state(payload)

    def _apply_point_updates_locked(self, updates: tuple[PointUpdate, ...]) -> set[str]:
        by_id = {point.id: point for point in self.state.points}
        changed: set[str] = set()
        for update in updates:
            point = by_id.get(update.id)
            if point is None or point.manual:
                continue
            if point.status != update.status:
                changed.add(point.id)
            point.status = update.status
            point.note = update.note
            if update.entry_id is not None and update.entry_id in self._entries:
                point.entry_id = update.entry_id
                point.entry_time = self._entries[update.entry_id].start
            elif update.status == "open":
                point.entry_id = None
                point.entry_time = None
        return changed

    def _apply_suggestions_locked(
        self,
        drafts: tuple[SuggestionDraft, ...],
        *,
        now: float,
        manual: bool,
        changed_points: set[str],
    ) -> None:
        for point_id in changed_points:
            self._point_nudge_cooldown_until.pop(point_id, None)
        self._recent_suggestion_until = {
            key: until for key, until in self._recent_suggestion_until.items() if until > now
        }
        dismissed_keys = set(self.state.dismissed)
        existing_by_key = {
            normalize_suggestion_key(item.text): item
            for item in self.state.suggestions
        }
        valid_points = {point.id for point in self.state.points}
        seen_keys: set[str] = set()
        fresh: list[CoachSuggestion] = []
        stamp = self._clock().isoformat(timespec="seconds")
        for draft in drafts:
            key = normalize_suggestion_key(draft.text)
            if not key or key in dismissed_keys or key in seen_keys:
                continue
            point_id = draft.point_id if draft.point_id in valid_points else None
            if not manual:
                if point_id is not None and now < self._point_nudge_cooldown_until.get(point_id, 0.0):
                    continue
                if now < self._recent_suggestion_until.get(key, 0.0):
                    continue
            seen_keys.add(key)
            self._recent_suggestion_until[key] = now + _NUDGE_COOLDOWN_SECONDS
            if point_id is not None:
                self._point_nudge_cooldown_until[point_id] = now + _NUDGE_COOLDOWN_SECONDS
            prior = existing_by_key.get(key)
            if prior is not None:
                fresh.append(
                    CoachSuggestion(
                        id=prior.id,
                        kind=draft.kind,
                        text=draft.text,
                        point_id=point_id,
                        created_at=prior.created_at,
                    ),
                )
            else:
                self._suggestion_counter += 1
                fresh.append(
                    CoachSuggestion(
                        id=f"s{self._suggestion_counter}",
                        kind=draft.kind,
                        text=draft.text,
                        point_id=point_id,
                        created_at=stamp,
                    ),
                )
            if len(fresh) >= MAX_SUGGESTIONS:
                break
        self.state.suggestions = fresh

    def _record_provider_error(self, exc: CoachProviderError) -> None:
        with self._lock:
            if self._stopping.is_set():
                return
            self.state.error = str(exc)
            if exc.auth_failed or not exc.retryable:
                self.state.active = False
                self.state.status = "error"
            else:
                backoff = _BACKOFF_SCHEDULE[min(self._failures, len(_BACKOFF_SCHEDULE) - 1)]
                self._failures += 1
                self._next_retry_at = self._monotonic() + backoff
                self.state.status = "watching" if self.state.active else "paused"
            self._persist_locked()
            payload = self.state.json()
        self._publish_state(payload)

    def _speaker_label_locked(self, key: str) -> str:
        if key in self._names and self._names[key].strip():
            return self._names[key].strip()
        track, _, speaker = key.partition(":")
        if track == "me":
            return "Me"
        if speaker.isdigit():
            return f"Speaker {int(speaker) + 1}"
        return "Speaker"

    def _persist_locked(self) -> None:
        try:
            self._write_state_to_disk()
        except OSError as exc:
            _logger.warning("Could not save coach state to %s: %s", self._folder, exc)

    def _write_state_to_disk(self) -> None:
        save_coach_state(self._folder, self.state)

    def _publish_state(self, payload: dict[str, object]) -> None:
        self._publish({"type": "state", "id": payload["meeting_id"], "coach": payload})
