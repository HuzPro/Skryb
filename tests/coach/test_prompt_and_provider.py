"""Behavior tests for prompt construction, static schema rules, reply parsing and Anthropic API handling."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import pytest
import requests

from skryb.coach.models import (
    DEFAULT_COACH_MODEL,
    DEFAULT_MAX_COST_USD,
    CoachPoint,
    CoachState,
    TokenUsage,
    TranscriptLine,
    coach_settings_from,
    effort_for_model,
    estimate_cost_usd,
)
from skryb.coach.prompt import (
    COACH_RESPONSE_SCHEMA,
    COACH_SYSTEM_PROMPT,
    MAX_CONVERSATION_CHARS,
    build_delta_turn,
    build_initial_turn,
    build_summary_prompt,
    compact_conversation_if_needed,
    parse_coach_reply,
)
from skryb.coach.provider import AnthropicApiProvider, CoachProviderError


class _FakeResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> object:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _walk_schema(node: object) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    if isinstance(node, dict):
        found.append(node)
        for value in node.values():
            found.extend(_walk_schema(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_walk_schema(item))
    return found


def test_opening_skryb_does_not_load_what_only_the_coachs_requests_need() -> None:
    probe = "import sys, skryb.coach.coordinator, skryb.ui.coach_handlers; print('requests' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "False"


def test_coach_response_schema_omits_keywords_anthropic_structured_outputs_reject() -> None:
    forbidden = {"maxItems", "minItems", "minLength", "maxLength", "minimum", "maximum", "pattern", "format"}
    nodes = _walk_schema(COACH_RESPONSE_SCHEMA)

    for node in nodes:
        assert forbidden.isdisjoint(node.keys())
        if node.get("type") == "object":
            assert node.get("additionalProperties") is False


def test_anthropic_provider_sends_ga_structured_output_and_keeps_cache_breakpoints_at_two() -> None:
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float) -> _FakeResponse:
        captured.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        reply = {
            "content": [{
                "type": "text",
                "text": (
                    '{"point_updates": [{"id": "p1", "status": "covered", "note": "Agreed budget", "entry_id": 4}],'
                    '"suggestions": [{"kind": "ask", "text": "Confirm the Q3 launch date.", "point_id": "p2"}]}'
                ),
            }],
            "usage": {
                "input_tokens": 120,
                "cache_creation_input_tokens": 800,
                "cache_read_input_tokens": 2400,
                "output_tokens": 65,
            },
        }
        return _FakeResponse(200, reply)

    provider = AnthropicApiProvider("sk-ant-test-key", post=fake_post)
    # 20 prior turns to verify cache_control is ONLY placed on system + final user turn (total 2, never >4).
    messages: list[dict[str, str]] = []
    for turn in range(20):
        messages.append({"role": "user", "content": f"Turn {turn} lines"})
        messages.append({"role": "assistant", "content": '{"point_updates":[],"suggestions":[]}'})
    messages.append({"role": "user", "content": "Latest turn lines"})

    reply = provider.check(
        system_prompt=COACH_SYSTEM_PROMPT,
        messages=messages,
        schema=COACH_RESPONSE_SCHEMA,
        model="claude-sonnet-5-5",
    )

    assert len(captured) == 1
    sent_headers = captured[0]["headers"]
    assert "anthropic-beta" not in sent_headers
    assert sent_headers["anthropic-version"] == "2023-06-01"
    payload = captured[0]["json"]
    assert payload["max_tokens"] == 2048
    assert payload["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": COACH_RESPONSE_SCHEMA},
    }

    # Count cache_control occurrences across the entire payload: must be exactly 2 (system + last user message).
    serialized = json.dumps(payload)
    assert serialized.count('"cache_control"') == 2
    assert reply.point_updates[0].id == "p1"
    assert reply.point_updates[0].entry_id == 4
    assert reply.suggestions[0].kind == "ask"
    assert reply.usage.cache_read_tokens == 2400


@pytest.mark.parametrize(
    ("status_code", "body", "expect_auth", "expect_retry"),
    [
        (401, {"error": {"message": "invalid x-api-key"}}, True, False),
        (403, {"error": {"message": "forbidden"}}, True, False),
        (429, {"error": {"message": "rate limit"}}, False, True),
        (529, {"error": {"message": "overloaded"}}, False, True),
        (400, {"error": {"message": "Your credit balance is too low"}}, True, False),
        (400, {"error": {"message": "invalid model"}}, False, False),
    ],
)
def test_anthropic_provider_maps_http_errors_to_clear_retry_and_auth_flags(
    status_code: int,
    body: dict[str, object],
    expect_auth: bool,
    expect_retry: bool,
) -> None:
    provider = AnthropicApiProvider(
        "sk-ant-test-key",
        post=lambda *_a, **_kw: _FakeResponse(status_code, body),
    )

    with pytest.raises(CoachProviderError) as exc_info:
        provider.check(
            system_prompt=COACH_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": "check"}],
            schema=COACH_RESPONSE_SCHEMA,
            model="claude-sonnet-5-5",
        )

    assert exc_info.value.auth_failed is expect_auth
    assert exc_info.value.retryable is expect_retry


@pytest.mark.parametrize(("status_code", "why"), [(429, "Claude is asking Skryb to slow down."), (529, "Claude is busy.")])
def test_only_the_checks_during_a_meeting_promise_that_skryb_asks_a_busy_claude_again(status_code: int, why: str) -> None:
    busy = _FakeResponse(status_code, {"error": {"message": "overloaded"}})
    provider = AnthropicApiProvider("sk-ant-test-key", post=lambda *_a, **_kw: busy)

    with pytest.raises(CoachProviderError) as check:
        provider.check(system_prompt="", messages=[{"role": "user", "content": "check"}], schema=COACH_RESPONSE_SCHEMA, model="claude-sonnet-5-5")
    with pytest.raises(CoachProviderError) as summary:
        provider.summarize(system_prompt="", user_prompt="summarise", model="claude-sonnet-5-5")

    assert str(check.value) == f"{why} Skryb will try again by itself."
    assert str(summary.value) == f"{why} Try again in a moment."


def test_what_claude_says_about_a_request_it_refuses_goes_to_the_log_only(app_caplog: pytest.LogCaptureFixture) -> None:
    refusal = _FakeResponse(400, {"error": {"message": "max_tokens: 64000 > 32000, which is the maximum allowed"}})
    provider = AnthropicApiProvider("sk-ant-test-key", post=lambda *_a, **_kw: refusal)

    with pytest.raises(CoachProviderError) as refused:
        provider.test_connection(model="claude-opus-5-5")

    assert str(refused.value) == "Claude answered with error 400. Try again in a moment."
    assert "max_tokens: 64000 > 32000" in app_caplog.text


def test_anthropic_provider_treats_timeouts_and_network_errors_as_retryable() -> None:
    def raise_timeout(*_a: object, **_kw: object) -> object:
        raise requests.Timeout("timed out")

    provider = AnthropicApiProvider("sk-ant-test-key", post=raise_timeout)

    with pytest.raises(CoachProviderError) as exc_info:
        provider.test_connection(model="claude-opus-5-5")

    assert exc_info.value.retryable is True
    assert exc_info.value.auth_failed is False


def test_anthropic_provider_sends_model_effort_higher_summary_limit_and_handles_refusals() -> None:
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float) -> _FakeResponse:
        captured.append(json)
        return _FakeResponse(
            200,
            {
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "## Overview\n\nSummary text."}],
                "usage": {"input_tokens": 500, "output_tokens": 2500},
            },
        )

    provider = AnthropicApiProvider("sk-ant-test-key", post=fake_post)
    reply = provider.summarize(
        system_prompt="Summarize.",
        user_prompt="Transcript.",
        model="claude-fable-5-2",
    )

    assert reply.markdown == "## Overview\n\nSummary text."
    assert captured[0]["max_tokens"] == 8192
    assert captured[0]["output_config"] == {"effort": "medium"}
    assert effort_for_model("claude-sonnet-5-5") == "low"
    assert effort_for_model("claude-opus-5-5") == "low"
    assert effort_for_model("claude-fable-5-2") == "medium"

    refusing_provider = AnthropicApiProvider(
        "sk-ant-test-key",
        post=lambda *_a, **_kw: _FakeResponse(
            200,
            {"stop_reason": "refusal", "content": [{"type": "text", "text": "Cannot comply."}]},
        ),
    )
    with pytest.raises(CoachProviderError) as check_refusal:
        refusing_provider.check(
            system_prompt=COACH_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": "check"}],
            schema=COACH_RESPONSE_SCHEMA,
            model="claude-opus-5-5",
        )
    assert check_refusal.value.retryable is False

    with pytest.raises(CoachProviderError) as summary_refusal:
        refusing_provider.summarize(
            system_prompt="Summarize.",
            user_prompt="Transcript.",
            model="claude-opus-5-5",
        )
    assert summary_refusal.value.retryable is False

    truncated_provider = AnthropicApiProvider(
        "sk-ant-test-key",
        post=lambda *_a, **_kw: _FakeResponse(
            200,
            {"stop_reason": "max_tokens", "content": [{"type": "text", "text": '{"point_updates":['}]},
        ),
    )
    with pytest.raises(CoachProviderError) as truncated_err:
        truncated_provider.check(
            system_prompt=COACH_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": "check"}],
            schema=COACH_RESPONSE_SCHEMA,
            model="claude-fable-5-2",
        )
    assert truncated_err.value.retryable is True
    assert "cut off" in str(truncated_err.value).lower()


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_an_answer_that_stops_early_is_thrown_away_but_its_cost_is_reported(stop_reason: str) -> None:
    complete = '{"point_updates":[],"suggestions":[]}'
    body = {
        "stop_reason": stop_reason,
        "content": [{"type": "text", "text": complete[:9] if stop_reason == "max_tokens" else complete}],
        "usage": {"input_tokens": 900, "cache_read_input_tokens": 4_000, "output_tokens": 60},
    }
    provider = AnthropicApiProvider("sk-ant-test-key", post=lambda *_a, **_kw: _FakeResponse(200, body))

    with pytest.raises(CoachProviderError) as stopped:
        provider.check(
            system_prompt=COACH_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": "check"}],
            schema=COACH_RESPONSE_SCHEMA,
            model="claude-sonnet-5-6",
        )

    assert stopped.value.usage == TokenUsage(input_tokens=900, cache_read_tokens=4_000, output_tokens=60)
    assert stopped.value.retryable is (stop_reason != "refusal")


def test_reply_parser_clamps_suggestions_handles_fences_unicode_and_ignores_bad_rows() -> None:
    raw = """```json
    {
      "point_updates": [
        {"id": "p1", "status": "covered", "note": "  Confirmed   timeline  ", "entry_id": 0},
        {"id": "p2", "status": "bogus", "note": "ignore", "entry_id": 3},
        {"id": "", "status": "open", "note": "blank id", "entry_id": -1},
        {"id": "p3", "status": "partial", "note": "Haan kal bhej denge — مختصر", "entry_id": -1}
      ],
      "suggestions": [
        {"kind": "ask", "text": "   Ask about   delivery   date. ", "point_id": "p2"},
        {"kind": "unknown_kind", "text": "Keep scope to phase one.", "point_id": ""},
        {"kind": "watch", "text": "   ", "point_id": ""},
        {"kind": "watch", "text": "They promised Friday without checking capacity.", "point_id": "p3"},
        {"kind": "steer", "text": "Fourth suggestion must be dropped.", "point_id": ""}
      ]
    }
    ```"""

    updates, suggestions = parse_coach_reply(raw)

    assert len(updates) == 2
    assert updates[0].id == "p1" and updates[0].entry_id == 0 and updates[0].note == "Confirmed timeline"
    assert updates[1].id == "p3" and updates[1].entry_id is None and "مختصر" in updates[1].note
    assert len(suggestions) == 3
    assert [s.kind for s in suggestions] == ["ask", "steer", "watch"]
    assert suggestions[0].text == "Ask about delivery date."
    assert suggestions[1].point_id is None


def test_marathon_conversation_compacts_below_context_ceiling_on_thousands_of_lines() -> None:
    points = [CoachPoint(id="p1", text="Confirm schedule"), CoachPoint(id="p2", text="Agree pricing")]
    lines = [
        TranscriptLine(
            id=index,
            speaker="Me" if index % 2 == 0 else "Marta",
            start=index * 4.0,
            text=f"Utterance {index}: reviewing LedgerLine schedule, Haan theek hai, وخلنا نراجع الخطة " + ("word " * 25),
        )
        for index in range(2_000)
    ]
    huge_messages = [
        {"role": "user", "content": build_initial_turn(context="Kickoff", points=points, lines=lines[:1000], dismissed=[], manual_request=False)},
        {"role": "assistant", "content": '{"point_updates":[],"suggestions":[]}'},
        {"role": "user", "content": build_delta_turn(new_lines=lines[1000:], brief_delta="", newly_dismissed=[], manual_request=False)},
    ]

    compacted = compact_conversation_if_needed(
        huge_messages,
        context="Kickoff",
        points=points,
        all_lines=lines,
        dismissed=["Old nudge"],
    )

    assert len(compacted) == 1
    assert len(compacted[0]["content"]) < MAX_CONVERSATION_CHARS
    assert "Utterance 1999" in compacted[0]["content"]
    assert "Confirm schedule" in compacted[0]["content"]


def test_summary_prompt_combines_brief_notes_and_transcript() -> None:
    state = CoachState(
        meeting_id="2026-12-19 13-00 Sync",
        context="Finalize scope with Northwind.",
        points=[CoachPoint(id="p1", text="Confirm timeline", status="covered", note="Agreed May 1")],
    )
    lines = [
        TranscriptLine(id=0, speaker="Me", start=2.0, text="Let's lock down the May 1 handoff."),
        TranscriptLine(id=1, speaker="Marta", start=9.5, text="May 1 works for our team."),
    ]

    prompt = build_summary_prompt(
        title="2026-12-19 13-00 Sync",
        started="2026-12-19T13:00:00",
        lines=lines,
        notes="[00:00:10] Marta confirmed May 1",
        coach_state=state,
    )

    assert "Finalize scope with Northwind." in prompt
    assert "Marta confirmed May 1" in prompt
    assert "[id=1 00:09 Marta] May 1 works for our team." in prompt


def test_cost_estimation_covers_sonnet_opus_fable_and_legacy_haiku_falls_back_to_default() -> None:
    sonnet_cached = estimate_cost_usd(
        "claude-sonnet-5-5",
        input_tokens=0,
        cache_write_tokens=0,
        cache_read_tokens=1_000_000,
        output_tokens=0,
    )
    assert sonnet_cached == pytest.approx(0.10)

    opus_cost = estimate_cost_usd(
        "claude-opus-5-5",
        input_tokens=100_000,
        cache_write_tokens=100_000,
        cache_read_tokens=1_000_000,
        output_tokens=10_000,
    )
    assert opus_cost == pytest.approx(0.40 + 0.50 + 0.20 + 0.20)

    fable_cost = estimate_cost_usd(
        "claude-fable-5-2",
        input_tokens=100_000,
        cache_write_tokens=100_000,
        cache_read_tokens=1_000_000,
        output_tokens=10_000,
    )
    assert fable_cost == pytest.approx(0.80 + 1.00 + 0.20 + 0.40)

    class _FakeConfig:
        def __init__(self, values: dict[str, object]) -> None:
            self._values = values

        def get(self, key: str, default: object = None) -> object:
            return self._values.get(key, default)

    migrated = coach_settings_from(_FakeConfig({"coach.model": "claude-haiku-5-5"}))  # type: ignore[arg-type]
    assert migrated.model == DEFAULT_COACH_MODEL == "claude-opus-5-5"
    assert migrated.max_cost_usd == DEFAULT_MAX_COST_USD == 2.5

    replaced = coach_settings_from(_FakeConfig({"coach.model": "claude-sonnet-5-5"}))  # type: ignore[arg-type]
    assert replaced.model == "claude-sonnet-5-6"
    assert coach_settings_from(_FakeConfig({"coach.model": ["claude-sonnet-5-5"]})).model == DEFAULT_COACH_MODEL  # type: ignore[arg-type]
