"""Behavior tests for live coaching cadence, overrides, backoff, spend caps and post-meeting summaries."""

from __future__ import annotations

import errno
import queue
from datetime import datetime
from pathlib import Path

import pytest

from skryb.coach.coordinator import CoachCoordinator
from skryb.coach.models import (
    COACH_JSON,
    CoachBrief,
    CoachPoint,
    CoachReply,
    CoachSettings,
    PointUpdate,
    SuggestionDraft,
    SummaryReply,
    TokenUsage,
)
from skryb.coach.provider import CoachProviderError
from skryb.coach.secrets import PassthroughCipher, SecretStore
from skryb.coach.session import LiveCoachSession
from skryb.downloads.failure import IN_THE_LOGS
from skryb.meetings.query import PREVIOUS_SUMMARY_MD, SUMMARY_MD
from skryb.meetings.segmenter import Segment
from skryb.meetings.transcript import Transcript


class _Clock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeProvider:
    def __init__(self) -> None:
        self.check_calls: list[list[dict[str, str]]] = []
        self.summary_calls: list[str] = []
        self.next_replies: list[CoachReply | Exception] = []
        self.next_summary: SummaryReply | Exception = SummaryReply(
            markdown="## Overview\n\nAligned on launch dates.",
            usage=TokenUsage(input_tokens=400, output_tokens=80),
            model="claude-sonnet-5-5",
        )

    def check(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, str]],
        schema: dict[str, object],
        model: str,
    ) -> CoachReply:
        self.check_calls.append(list(messages))
        if not self.next_replies:
            return CoachReply(
                raw_text='{"point_updates":[],"suggestions":[]}',
                point_updates=(),
                suggestions=(),
                usage=TokenUsage(input_tokens=100, output_tokens=20),
                model=model,
            )
        outcome = self.next_replies.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def summarize(self, *, system_prompt: str, user_prompt: str, model: str) -> SummaryReply:
        self.summary_calls.append(user_prompt)
        if isinstance(self.next_summary, Exception):
            raise self.next_summary
        return self.next_summary

    def test_connection(self, *, model: str) -> str:
        return f"Connected to Claude ({model})."


def _twenty_words(prefix: str = "We") -> str:
    return f"{prefix} reviewed the full LedgerLine onboarding schedule, confirmed FormDeck ownership, checked two regional beds, and agreed on the next review."


def test_coach_stays_completely_silent_without_brief_or_when_disabled(tmp_path: Path) -> None:
    folder = tmp_path / "2026-12-19 10-00"
    folder.mkdir()
    provider = _FakeProvider()
    events: list[dict[str, object]] = []
    clock = _Clock()

    # Empty brief -> idle, zero calls even when speech arrives.
    session = LiveCoachSession(
        folder.name,
        folder,
        CoachBrief(),
        settings=lambda: CoachSettings(enabled=True, interval_seconds=20),
        provider_factory=lambda: provider,
        publish=events.append,
        monotonic=clock,
        start_worker=False,
    )
    session.on_entry({"id": 0, "key": "them:0", "start": 1.0, "text": _twenty_words()})
    clock.advance(60)

    assert session.run_once() is False
    assert provider.check_calls == []
    assert not (folder / COACH_JSON).exists()


def test_coach_respects_word_threshold_interval_and_manual_nudge(tmp_path: Path) -> None:
    folder = tmp_path / "2026-12-19 10-05"
    folder.mkdir()
    provider = _FakeProvider()
    clock = _Clock()
    brief = CoachBrief(
        context="Keep scope tight.",
        points=(CoachPoint(id="p1", text="Confirm timeline"),),
    )

    session = LiveCoachSession(
        folder.name,
        folder,
        brief,
        settings=lambda: CoachSettings(enabled=True, interval_seconds=25),
        provider_factory=lambda: provider,
        publish=lambda _e: None,
        monotonic=clock,
        start_worker=False,
    )

    # Short 3-word utterance before the 45s quiet threshold -> does not run yet.
    session.on_entry({"id": 0, "key": "them:0", "start": 2.0, "text": "Hey everyone ready?"})
    assert session.run_once() is False
    assert len(provider.check_calls) == 0

    # Manual nudge bypasses the word threshold immediately.
    session.request_nudge()
    assert session.run_once() is True
    assert len(provider.check_calls) == 1

    # New speech before 25s interval -> waits.
    session.on_entry({"id": 1, "key": "me:0", "start": 8.0, "text": _twenty_words("I")})
    clock.advance(10)
    assert session.run_once() is False
    assert len(provider.check_calls) == 1

    # After 25s elapsed with >=20 new words -> runs delta turn automatically.
    clock.advance(20)
    assert session.run_once() is True
    assert len(provider.check_calls) == 2
    assert len(provider.check_calls[1]) == 3  # turn1 user, turn1 assistant, turn2 delta user


def test_manual_point_overrides_and_dismissed_suggestions_survive_ai_updates(tmp_path: Path) -> None:
    folder = tmp_path / "2026-12-19 10-10"
    folder.mkdir()
    provider = _FakeProvider()
    clock = _Clock()
    brief = CoachBrief(
        context="Sales discovery.",
        points=(
            CoachPoint(id="p1", text="Confirm budget"),
            CoachPoint(id="p2", text="Confirm launch date"),
        ),
    )
    session = LiveCoachSession(
        folder.name,
        folder,
        brief,
        settings=lambda: CoachSettings(enabled=True, interval_seconds=15),
        provider_factory=lambda: provider,
        publish=lambda _e: None,
        monotonic=clock,
        start_worker=False,
    )

    # User manually marks p1 covered before the AI weighs in.
    session.set_point_status("p1", "covered")
    session.on_entry({"id": 0, "key": "them:0", "start": 14.5, "text": _twenty_words("Marta")})

    provider.next_replies.append(
        CoachReply(
            raw_text='{"point_updates":[],"suggestions":[]}',
            point_updates=(
                PointUpdate(id="p1", status="open", note="AI tries to revert", entry_id=None),
                PointUpdate(id="p2", status="partial", note="Mentioned Q3 loosely", entry_id=0),
            ),
            suggestions=(
                SuggestionDraft(kind="ask", text="Ask for a firm Q3 launch date.", point_id="p2"),
                SuggestionDraft(kind="ask", text="Ask for a firm Q3 launch date!", point_id="p2"),  # duplicate
            ),
            usage=TokenUsage(input_tokens=200, output_tokens=40),
            model="claude-sonnet-5-5",
        ),
    )
    assert session.run_once() is True
    snap = session.snapshot()
    points = {p["id"]: p for p in snap["points"]}
    assert points["p1"]["status"] == "covered" and points["p1"]["manual"] is True
    assert points["p2"]["status"] == "partial" and points["p2"]["entry_time"] == 14.5
    assert len(snap["suggestions"]) == 1
    first_id = snap["suggestions"][0]["id"]

    # Dismiss that suggestion, then AI suggests the same wording with different case/punctuation -> suppressed.
    session.dismiss_suggestion(first_id)
    session.on_entry({"id": 1, "key": "me:0", "start": 35.0, "text": _twenty_words("We")})
    clock.advance(20)
    provider.next_replies.append(
        CoachReply(
            raw_text='{"point_updates":[],"suggestions":[]}',
            point_updates=(),
            suggestions=(
                SuggestionDraft(kind="ask", text="ask for a firm q3 launch date", point_id="p2"),
                SuggestionDraft(kind="steer", text="Wrap up and confirm next owner.", point_id=None),
            ),
            usage=TokenUsage(input_tokens=150, output_tokens=30),
            model="claude-sonnet-5-5",
        ),
    )
    assert session.run_once() is True
    snap2 = session.snapshot()
    assert snap2["suggestions"] == [{"id": "s2", "kind": "steer", "text": "Wrap up and confirm next owner.", "point_id": None, "created_at": snap2["suggestions"][0]["created_at"]}]


def test_repeat_nudges_for_same_open_point_are_suppressed_during_cooldown_unless_status_changes_or_manual(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "2026-12-19 10-15"
    folder.mkdir()
    provider = _FakeProvider()
    clock = _Clock()
    brief = CoachBrief(
        context="Quarterly review.",
        points=(
            CoachPoint(id="p1", text="Confirm release scope"),
            CoachPoint(id="p2", text="Confirm owner"),
        ),
    )
    session = LiveCoachSession(
        folder.name,
        folder,
        brief,
        settings=lambda: CoachSettings(enabled=True, interval_seconds=15),
        provider_factory=lambda: provider,
        publish=lambda _e: None,
        monotonic=clock,
        start_worker=False,
    )

    # Check 1: nudges p1 and a general watch item.
    session.on_entry({"id": 0, "key": "them:0", "start": 5.0, "text": _twenty_words("Marta")})
    provider.next_replies.append(
        CoachReply(
            raw_text='{"point_updates":[],"suggestions":[]}',
            point_updates=(),
            suggestions=(
                SuggestionDraft(kind="ask", text="Ask whether phase one includes mobile.", point_id="p1"),
                SuggestionDraft(kind="watch", text="Watch the Friday deadline risk.", point_id=None),
            ),
            usage=TokenUsage(input_tokens=100, output_tokens=20),
            model="claude-opus-5-5",
        ),
    )
    assert session.run_once() is True
    assert len(session.snapshot()["suggestions"]) == 2

    # Check 2 (30s later): rephrased nudge for same open point p1 and same general watch -> both suppressed.
    clock.advance(30)
    session.on_entry({"id": 1, "key": "me:0", "start": 35.0, "text": _twenty_words("We")})
    provider.next_replies.append(
        CoachReply(
            raw_text='{"point_updates":[],"suggestions":[]}',
            point_updates=(),
            suggestions=(
                SuggestionDraft(kind="ask", text="Clarify if mobile is inside phase one.", point_id="p1"),
                SuggestionDraft(kind="watch", text="Watch the Friday deadline risk!", point_id=None),
            ),
            usage=TokenUsage(input_tokens=100, output_tokens=20),
            model="claude-opus-5-5",
        ),
    )
    assert session.run_once() is True
    assert session.snapshot()["suggestions"] == []

    # Check 3 (30s later): p1 changes status open -> partial, so a new nudge for p1 is allowed.
    clock.advance(30)
    session.on_entry({"id": 2, "key": "them:0", "start": 65.0, "text": _twenty_words("Marta")})
    provider.next_replies.append(
        CoachReply(
            raw_text='{"point_updates":[],"suggestions":[]}',
            point_updates=(PointUpdate(id="p1", status="partial", note="Desktop agreed", entry_id=2),),
            suggestions=(
                SuggestionDraft(kind="ask", text="Confirm whether tablet is out of scope.", point_id="p1"),
            ),
            usage=TokenUsage(input_tokens=100, output_tokens=20),
            model="claude-opus-5-5",
        ),
    )
    assert session.run_once() is True
    assert [s["text"] for s in session.snapshot()["suggestions"]] == ["Confirm whether tablet is out of scope."]

    # Manual "Nudge now" bypasses cooldown immediately.
    clock.advance(10)
    session.request_nudge()
    provider.next_replies.append(
        CoachReply(
            raw_text='{"point_updates":[],"suggestions":[]}',
            point_updates=(),
            suggestions=(
                SuggestionDraft(kind="steer", text="Lock down phase one scope now.", point_id="p1"),
            ),
            usage=TokenUsage(input_tokens=100, output_tokens=20),
            model="claude-opus-5-5",
        ),
    )
    assert session.run_once() is True
    assert [s["text"] for s in session.snapshot()["suggestions"]] == ["Lock down phase one scope now."]

    # After cooldown expires (200s later), automatic nudge for p1 is allowed again.
    clock.advance(200)
    session.on_entry({"id": 3, "key": "them:0", "start": 275.0, "text": _twenty_words("Marta")})
    provider.next_replies.append(
        CoachReply(
            raw_text='{"point_updates":[],"suggestions":[]}',
            point_updates=(),
            suggestions=(
                SuggestionDraft(kind="ask", text="Final check on phase one sign-off.", point_id="p1"),
            ),
            usage=TokenUsage(input_tokens=100, output_tokens=20),
            model="claude-opus-5-5",
        ),
    )
    assert session.run_once() is True
    assert [s["text"] for s in session.snapshot()["suggestions"]] == ["Final check on phase one sign-off."]


def test_rate_limits_back_off_and_spend_cap_auto_pauses_the_coach(tmp_path: Path) -> None:
    folder = tmp_path / "2026-12-19 10-20"
    folder.mkdir()
    provider = _FakeProvider()
    clock = _Clock()
    brief = CoachBrief(context="Budget call", points=(CoachPoint(id="p1", text="Sign off"),))
    session = LiveCoachSession(
        folder.name,
        folder,
        brief,
        settings=lambda: CoachSettings(enabled=True, interval_seconds=10, max_cost_usd=0.05),
        provider_factory=lambda: provider,
        publish=lambda _e: None,
        monotonic=clock,
        start_worker=False,
    )
    session.on_entry({"id": 0, "key": "them:0", "start": 5.0, "text": _twenty_words()})

    # First check hits 429 -> backs off 30s without deactivating coach.
    provider.next_replies.append(CoachProviderError("Rate limit", retryable=True, status_code=429))
    assert session.run_once() is False
    assert session.snapshot()["active"] is True
    assert "Rate limit" in session.snapshot()["error"]

    clock.advance(15)
    assert session.run_once() is False  # still inside 30s backoff

    # After 30s, check succeeds with heavy token usage exceeding $0.05 cap -> auto-pauses with cap_reached.
    clock.advance(20)
    provider.next_replies.append(
        CoachReply(
            raw_text='{"point_updates":[],"suggestions":[]}',
            point_updates=(),
            suggestions=(),
            usage=TokenUsage(input_tokens=30_000, output_tokens=1_000),  # ~$0.07 on Sonnet 5.5
            model="claude-sonnet-5-5",
        ),
    )
    assert session.run_once() is True
    snap = session.snapshot()
    assert snap["status"] == "cap_reached"
    assert snap["active"] is False


def test_an_answer_the_coach_cannot_read_still_counts_towards_the_spending_limit(tmp_path: Path) -> None:
    folder = tmp_path / "2026-12-19 11-00"
    folder.mkdir()
    provider = _FakeProvider()
    clock = _Clock()
    session = LiveCoachSession(
        folder.name,
        folder,
        CoachBrief(context="Budget call", points=(CoachPoint(id="p1", text="Sign off"),)),
        settings=lambda: CoachSettings(enabled=True, model="claude-opus-5-5", interval_seconds=10, max_cost_usd=0.25),
        provider_factory=lambda: provider,
        publish=lambda _e: None,
        monotonic=clock,
        start_worker=False,
    )
    session.on_entry({"id": 0, "key": "them:0", "start": 5.0, "text": _twenty_words()})

    for _ in range(2):
        provider.next_replies.append(
            CoachProviderError("Couldn't read it.", retryable=True, usage=TokenUsage(input_tokens=30_000, output_tokens=1_000)),
        )
        session.run_once()
        clock.advance(600)
    usage = session.snapshot()["usage"]
    assert usage["estimated_cost_usd"] == pytest.approx(0.28)  # two answers at $0.14 on Opus
    assert usage["checks"] == 0

    assert session.run_once() is False
    assert session.snapshot()["status"] == "cap_reached"
    assert len(provider.check_calls) == 2


@pytest.mark.parametrize(("failure", "why"), [
    (CoachProviderError("Claude is busy. Try again in a moment.", retryable=True), "Claude is busy. Try again in a moment."),
    (OSError(errno.ENOSPC, "No space left on device"), "The disk is full. Free up some space, then try again."),
    (KeyError("content"), IN_THE_LOGS),
])
def test_a_summary_that_fails_is_told_in_sentences(tmp_path: Path, failure: Exception, why: str) -> None:
    folder = tmp_path / "2026-12-19 15-00 Übergabe"
    folder.mkdir()
    Transcript(folder, datetime(2026, 12, 19, 15, 0), lambda _e: None).add("me", Segment(0.5, 4.0, 0), "The keys are with the caretaker.")
    secrets = SecretStore(tmp_path / "secrets.bin", cipher=PassthroughCipher())
    secrets.set_api_key("sk-ant-api03-coord-test-1234")
    provider = _FakeProvider()
    provider.next_summary = failure
    told: queue.Queue[dict[str, object]] = queue.Queue()
    coord = CoachCoordinator(
        secrets=secrets, draft_path=tmp_path / "coach_draft.json", settings=lambda: CoachSettings(enabled=True),
        meetings_folder=lambda: tmp_path, publish=told.put, provider_builder=lambda _key: provider,
    )

    coord.start_summary_in_background(folder.name, folder)

    assert told.get(timeout=5)["status"] == "generating"
    assert told.get(timeout=5) == {
        "type": "summary", "id": folder.name, "status": "error", "error": f"Couldn't write the summary. {why}",
    }
    coord.dispose()


def test_coordinator_attaches_draft_renames_cleanly_and_only_auto_summarizes_when_toggled_on(tmp_path: Path) -> None:
    meetings_root = tmp_path / "Meetings"
    meetings_root.mkdir()
    folder = meetings_root / "2026-12-19 11-00"
    folder.mkdir()
    transcript = Transcript(folder, datetime(2026, 12, 19, 11, 0), lambda _e: None)
    transcript.add("me", Segment(0.5, 4.0, 0), "Let's finalize the Northwind delivery date.")
    transcript.add("them", Segment(5.0, 9.0, 0), "Thursday afternoon works for everyone.")

    secrets = SecretStore(tmp_path / "secrets.bin", cipher=PassthroughCipher())
    secrets.set_api_key("sk-ant-api03-coord-test-1234")
    provider = _FakeProvider()
    auto_flag = [False]
    events: list[dict[str, object]] = []

    coord = CoachCoordinator(
        secrets=secrets,
        draft_path=tmp_path / "coach_draft.json",
        settings=lambda: CoachSettings(enabled=True, auto_summarize=auto_flag[0]),
        meetings_folder=lambda: meetings_root,
        publish=events.append,
        provider_builder=lambda _key: provider,
    )

    # Save staged brief; file transcriptions must NOT consume it.
    brief = CoachBrief(context="Northwind kickoff", points=(CoachPoint(id="p1", text="Lock delivery date"),))
    coord.save_draft(brief)
    coord.on_meeting_started("2026-12-19 10-50 clip", meetings_root / "2026-12-19 10-50 clip", is_file=True)
    assert coord.get_draft()["context"] == "Northwind kickoff"

    # Real live meeting consumes the draft and attaches it to the folder.
    coord.on_meeting_started(folder.name, folder, is_file=False)
    assert coord.get_draft()["context"] == ""

    # Stopping flushes coach.json before rename; saved rebinds to the renamed folder.
    coord.on_meeting_stopping(folder.name)
    renamed = meetings_root / "2026-12-19 11-00 Northwind"
    folder.rename(renamed)
    coord.on_meeting_saved(folder.name, renamed.name, renamed, is_file=False)

    # auto_summarize=False -> no summary generated automatically.
    assert not (renamed / SUMMARY_MD).exists()
    assert provider.summary_calls == []
    saved_state = coord.state_for(renamed.name, renamed)
    assert saved_state["context"] == "Northwind kickoff"
    assert saved_state["status"] == "saved"

    # Manual generate_summary writes summary.md; running again preserves summary.previous.md.
    first = coord.generate_summary(renamed.name, renamed)
    assert "Aligned on launch dates." in first
    assert (renamed / SUMMARY_MD).is_file()
    assert not (renamed / PREVIOUS_SUMMARY_MD).exists()

    provider.next_summary = SummaryReply(
        markdown="## Overview\n\nUpdated Thursday delivery confirmation.",
        usage=TokenUsage(input_tokens=450, output_tokens=90),
        model="claude-sonnet-5-5",
    )
    coord.generate_summary(renamed.name, renamed)
    assert "Updated Thursday" in (renamed / SUMMARY_MD).read_text(encoding="utf-8")
    assert "Aligned on launch dates." in (renamed / PREVIOUS_SUMMARY_MD).read_text(encoding="utf-8")

    # With auto_summarize=True, saving a live meeting generates summary.md automatically.
    folder2 = meetings_root / "2026-12-19 12-00"
    folder2.mkdir()
    transcript2 = Transcript(folder2, datetime(2026, 12, 19, 12, 0), lambda _e: None)
    transcript2.add("me", Segment(1.0, 3.0, 0), "Quick check-in complete.")
    auto_flag[0] = True
    coord.on_meeting_started(folder2.name, folder2, is_file=False)
    coord.on_meeting_stopping(folder2.name)
    coord.on_meeting_saved(folder2.name, folder2.name, folder2, is_file=False)

    # Wait briefly for the background thread to finish writing summary.md.
    import time

    deadline = time.monotonic() + 3.0
    while not (folder2 / SUMMARY_MD).is_file() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert (folder2 / SUMMARY_MD).is_file()
    coord.dispose()
