"""Prompt templates, static JSON schema, cache-friendly conversation builder and reply parser."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from skryb.coach.models import (
    MAX_SUGGESTIONS,
    POINT_STATUSES,
    SUGGESTION_KINDS,
    CoachPoint,
    CoachState,
    PointUpdate,
    SuggestionDraft,
    TranscriptLine,
)

# Static schema for Anthropic GA structured outputs (output_config.format).
# User text must never enter the schema itself, and keywords like maxItems/minLength/minimum
# are intentionally omitted because Anthropic's grammar compiler rejects them with HTTP 400.
COACH_RESPONSE_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["point_updates", "suggestions"],
    "properties": {
        "point_updates": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "status", "note", "entry_id"],
                "properties": {
                    "id": {"type": "string"},
                    "status": {"type": "string", "enum": list(POINT_STATUSES)},
                    "note": {"type": "string"},
                    "entry_id": {"type": "integer"},
                },
            },
        },
        "suggestions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["kind", "text", "point_id"],
                "properties": {
                    "kind": {"type": "string", "enum": list(SUGGESTION_KINDS)},
                    "text": {"type": "string"},
                    "point_id": {"type": "string"},
                },
            },
        },
    },
}

COACH_SYSTEM_PROMPT = (
    "You are a quiet, glanceable live meeting coach running alongside a real-time speech transcript.\n"
    "The user is actively talking in the meeting and can only spare half a second to glance at your output.\n"
    "\n"
    "Rules:\n"
    "- Transcripts come from live speech recognition and may include minor typos or mixed English, Roman Urdu or Arabic.\n"
    "- Speaker 'Me' is the user. Other speakers are the people they are talking with.\n"
    "- Track the user's numbered points to hit. In point_updates, include ONLY points whose status or note changed, "
    "or points being evaluated for the first time. Use status 'open', 'partial' or 'covered'. Keep note under 10 words "
    "(empty string if open). Set entry_id to the transcript line id where it was covered or partially covered, or -1 if none.\n"
    "- Never revert a point marked as manually overridden by the user.\n"
    "- In suggestions, output 0 to 3 ultra-short nudges, each 5 to 15 words, plain language, no markdown.\n"
    "- Suggestion kinds: 'ask' (a question to uncover missing info or hit an open point), 'steer' (transition, wrap-up "
    "or bring conversation back on track), 'watch' (risk, contradiction or commitment just made).\n"
    "- Set point_id to the related point id (like 'p2') or '' if general.\n"
    "- Silence beats filler: if the conversation is flowing well and nothing urgent needs saying, return an empty suggestions array.\n"
    "- Never repeat or rephrase a nudge you already gave in an earlier turn unless the conversation genuinely changed.\n"
    "- Do not keep nagging about the same open brief point on consecutive checks. Mention it once when there is a natural opening or near wrap-up, then stay quiet on it.\n"
    "- Only surface things the user should say or catch right now. Skip post-call follow-ups (like things someone already promised to send later); those belong in the summary.\n"
    "- Never repeat a suggestion the user already dismissed."
)

SUMMARY_SYSTEM_PROMPT = (
    "You write crisp, factual meeting summaries in clean Markdown.\n"
    "Rules:\n"
    "- Be concise and scannable: use short bullet points, not walls of prose.\n"
    "- Ground every claim in the transcript and notes. Do not invent facts, dates or commitments.\n"
    "- Transcripts come from speech recognition and may contain minor spelling errors or mixed languages.\n"
    "- Use these Markdown sections (omit any section that has nothing to report):\n"
    "  ## Overview (2 to 3 sentences)\n"
    "  ## Key points\n"
    "  ## Decisions\n"
    "  ## Action items (who does what, and when if mentioned)\n"
    "  ## Brief checklist (only if a pre-meeting brief or points to hit were provided: list what was covered and what stayed open)\n"
    "- Output Markdown only, with no preamble."
)

# Keeps live conversations safely below Haiku's 100K-token pricing tier (~280K chars ~ 70K tokens).
MAX_CONVERSATION_CHARS = 280_000
_SUMMARY_TRANSCRIPT_MAX_CHARS = 240_000
_SPACE = re.compile(r"\s+")


def format_timestamp(seconds: float) -> str:
    whole = max(0, int(seconds))
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def format_transcript_lines(lines: Sequence[TranscriptLine]) -> str:
    return "\n".join(
        f"[id={line.id} {format_timestamp(line.start)} {line.speaker}] {line.text}"
        for line in lines
        if line.text.strip()
    )


def format_brief_block(context: str, points: Sequence[CoachPoint]) -> str:
    parts: list[str] = []
    if context.strip():
        parts.append(f"Goal & context:\n{context.strip()}")
    if points:
        rows = []
        for point in points:
            tag = f"{point.status}, manual" if point.manual else point.status
            note = f" — {point.note}" if point.note else ""
            rows.append(f"- [{point.id}] ({tag}) {point.text}{note}")
        parts.append("Points to hit:\n" + "\n".join(rows))
    return "\n\n".join(parts) if parts else "(No pre-meeting brief was provided; offer only high-signal nudges.)"


def build_initial_turn(
    *,
    context: str,
    points: Sequence[CoachPoint],
    lines: Sequence[TranscriptLine],
    dismissed: Sequence[str],
    manual_request: bool,
) -> str:
    sections = [
        "=== Meeting Brief ===",
        format_brief_block(context, points),
    ]
    if dismissed:
        sections.append("=== Dismissed suggestions (do not repeat) ===\n" + "\n".join(f"- {item}" for item in dismissed))
    transcript_text = format_transcript_lines(lines)
    sections.append("=== Transcript so far ===\n" + (transcript_text or "(No speech transcribed yet.)"))
    if manual_request:
        sections.append("The user clicked 'Nudge now'. Give the most helpful immediate point updates and 1 to 3 concise nudges.")
    else:
        sections.append("Update point statuses and return 0 to 3 short nudges if helpful right now.")
    return "\n\n".join(sections)


def build_delta_turn(
    *,
    new_lines: Sequence[TranscriptLine],
    brief_delta: str,
    newly_dismissed: Sequence[str],
    manual_request: bool,
) -> str:
    sections: list[str] = []
    if brief_delta:
        sections.append("=== Brief / checklist update ===\n" + brief_delta)
    if newly_dismissed:
        sections.append("=== Newly dismissed suggestions (do not repeat) ===\n" + "\n".join(f"- {item}" for item in newly_dismissed))
    transcript_text = format_transcript_lines(new_lines)
    if transcript_text:
        sections.append("=== New transcript lines ===\n" + transcript_text)
    else:
        sections.append("=== New transcript lines ===\n(No new lines since the last check.)")
    if manual_request:
        sections.append("The user clicked 'Nudge now'. Give the most helpful immediate point updates and 1 to 3 concise nudges.")
    else:
        sections.append(
            "Update any changed point statuses and return ONLY genuinely new, urgent nudges triggered by the latest lines "
            "(or [] if nothing new needs saying).",
        )
    return "\n\n".join(sections)


def compact_conversation_if_needed(
    messages: list[dict[str, str]],
    *,
    context: str,
    points: Sequence[CoachPoint],
    all_lines: Sequence[TranscriptLine],
    dismissed: Sequence[str],
    max_chars: int = MAX_CONVERSATION_CHARS,
) -> list[dict[str, str]]:
    """Rebuild a compact single-turn base if a marathon meeting grows past *max_chars*.

    ponytail: keeps the newest transcript tail verbatim rather than adding a second summarizer LLM call.
    """
    total = sum(len(msg.get("content", "")) for msg in messages)
    if total <= max_chars:
        return messages
    budget = max(20_000, max_chars // 2)
    kept: list[TranscriptLine] = []
    used = 0
    for line in reversed(all_lines):
        size = len(line.text) + 32
        if used + size > budget:
            break
        kept.append(line)
        used += size
    kept.reverse()
    rebuilt = build_initial_turn(
        context=context,
        points=points,
        lines=kept,
        dismissed=dismissed,
        manual_request=False,
    )
    return [{"role": "user", "content": rebuilt}]


def parse_coach_reply(raw_text: str) -> tuple[tuple[PointUpdate, ...], tuple[SuggestionDraft, ...]]:
    """Parse structured JSON from the model, clamping lengths and dropping invalid entries."""
    payload = _decode_json_object(raw_text)
    updates: list[PointUpdate] = []
    raw_updates = payload.get("point_updates")
    if isinstance(raw_updates, list):
        for item in raw_updates:
            parsed = _parse_point_update(item)
            if parsed is not None:
                updates.append(parsed)

    suggestions: list[SuggestionDraft] = []
    raw_suggestions = payload.get("suggestions")
    if isinstance(raw_suggestions, list):
        for item in raw_suggestions:
            parsed_suggestion = _parse_suggestion(item)
            if parsed_suggestion is not None:
                suggestions.append(parsed_suggestion)
            if len(suggestions) >= MAX_SUGGESTIONS:
                break
    return tuple(updates), tuple(suggestions)


def _decode_json_object(raw_text: str) -> dict[str, object]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").removeprefix("json").strip()
    parsed: object = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Model reply was not a JSON object.")
    return parsed


def _parse_point_update(raw: object) -> PointUpdate | None:
    if not isinstance(raw, dict):
        return None
    point_id = str(raw.get("id", "") or "").strip()
    status = raw.get("status")
    if not point_id or status not in POINT_STATUSES:
        return None
    note = _SPACE.sub(" ", str(raw.get("note", "") or "")).strip()[:160]
    raw_entry = raw.get("entry_id")
    entry_id: int | None = None
    if not isinstance(raw_entry, bool) and isinstance(raw_entry, int) and raw_entry >= 0:
        entry_id = raw_entry
    return PointUpdate(id=point_id, status=str(status), note=note, entry_id=entry_id)


def _parse_suggestion(raw: object) -> SuggestionDraft | None:
    if not isinstance(raw, dict):
        return None
    kind = raw.get("kind")
    if kind not in SUGGESTION_KINDS:
        kind = "steer"
    text = _SPACE.sub(" ", str(raw.get("text", "") or "")).strip()[:180]
    if not text:
        return None
    raw_point = raw.get("point_id")
    point_id = str(raw_point).strip() if isinstance(raw_point, str) and raw_point.strip() else None
    return SuggestionDraft(kind=str(kind), text=text, point_id=point_id)


def build_summary_prompt(
    *,
    title: str,
    started: str,
    lines: Sequence[TranscriptLine],
    notes: str,
    coach_state: CoachState | None,
) -> str:
    sections = [f"Meeting: {title}\nStarted: {started}"]
    if coach_state is not None and coach_state.has_brief:
        sections.append("=== Pre-meeting brief & checklist ===\n" + format_brief_block(coach_state.context, coach_state.points))
    if notes.strip():
        sections.append("=== User's notes ===\n" + notes.strip()[:20_000])
    formatted = format_transcript_lines(lines)
    if len(formatted) > _SUMMARY_TRANSCRIPT_MAX_CHARS:
        formatted = formatted[:_SUMMARY_TRANSCRIPT_MAX_CHARS] + "\n... (earlier/later portion truncated for length)"
    sections.append("=== Transcript ===\n" + (formatted or "(Empty transcript)"))
    return "\n\n".join(sections)
