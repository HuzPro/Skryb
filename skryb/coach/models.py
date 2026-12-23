"""Data types, settings, pricing and JSON serialization for the meeting coach."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from skryb.core.config import ConfigurationStore

COACH_MODELS = ("claude-sonnet-5-6", "claude-opus-5-5", "claude-opus-5-6", "claude-fable-5-2")
DEFAULT_COACH_MODEL = "claude-opus-5-5"
# Models no longer offered, and the one at the same price that took their place.
_REPLACED_MODELS = {"claude-sonnet-5-5": "claude-sonnet-5-6"}
DEFAULT_INTERVAL_SECONDS = 25
MIN_INTERVAL_SECONDS = 10
MAX_INTERVAL_SECONDS = 120
DEFAULT_MAX_COST_USD = 2.5
MAX_SUGGESTIONS = 3
MAX_DISMISSED = 50
MAX_CONTEXT_CHARS = 8_000
MAX_POINTS = 40
MAX_POINT_CHARS = 240
POINT_STATUSES = ("open", "partial", "covered")
SUGGESTION_KINDS = ("ask", "steer", "watch")
COACH_JSON = "coach.json"
COACH_DRAFT_JSON = "coach_draft.json"

# USD per million tokens (5-minute ephemeral prompt caching).
# Cache reads are 0.025x input on Fable 5.2 and 0.05x on Opus and Sonnet.
# Haiku 5.5 stays in the table to price older records; it jumps 5x above 100K input tokens.
_MODEL_RATES: dict[str, tuple[float, float, float, float]] = {
    # (input, cache_write_5m, cache_read, output)
    "claude-fable-5-2": (8.00, 10.00, 0.20, 40.00),
    "claude-opus-5-6": (4.00, 5.00, 0.20, 20.00),
    "claude-opus-5-5": (4.00, 5.00, 0.20, 20.00),
    "claude-sonnet-5-6": (2.00, 2.50, 0.10, 10.00),
    "claude-sonnet-5-5": (2.00, 2.50, 0.10, 10.00),
    "claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50),
}
_MODEL_EFFORT: dict[str, str] = {"claude-fable-5-2": "medium"}
_SPACE = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")


def effort_for_model(model: str) -> str:
    """Reasoning effort paired with *model* for live coaching and summaries."""
    return _MODEL_EFFORT.get(model, "low")


@dataclass(frozen=True)
class CoachSettings:
    enabled: bool = False
    model: str = DEFAULT_COACH_MODEL
    interval_seconds: int = DEFAULT_INTERVAL_SECONDS
    max_cost_usd: float = DEFAULT_MAX_COST_USD
    auto_summarize: bool = False


def coach_settings_from(config: ConfigurationStore) -> CoachSettings:
    """Read coach settings from *config*, falling back to safe defaults for missing or bad values."""
    enabled = config.get("coach.enabled", False) is True
    model = config.get("coach.model", DEFAULT_COACH_MODEL)
    model = _REPLACED_MODELS.get(model, model) if isinstance(model, str) else DEFAULT_COACH_MODEL
    if model not in COACH_MODELS:
        model = DEFAULT_COACH_MODEL
    raw_interval = config.get("coach.interval_seconds", DEFAULT_INTERVAL_SECONDS)
    interval = _clamp_interval(raw_interval)
    raw_cap = config.get("coach.max_cost_usd", DEFAULT_MAX_COST_USD)
    max_cost = _clamp_cost(raw_cap)
    auto_summarize = config.get("coach.auto_summarize", False) is True
    return CoachSettings(
        enabled=enabled,
        model=model,
        interval_seconds=interval,
        max_cost_usd=max_cost,
        auto_summarize=auto_summarize,
    )


def _clamp_interval(raw: object) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return DEFAULT_INTERVAL_SECONDS
    if not math.isfinite(raw):
        return DEFAULT_INTERVAL_SECONDS
    return max(MIN_INTERVAL_SECONDS, min(MAX_INTERVAL_SECONDS, int(raw)))


def _clamp_cost(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return DEFAULT_MAX_COST_USD
    if not math.isfinite(raw) or raw < 0:
        return DEFAULT_MAX_COST_USD
    return round(float(raw), 4)


def estimate_cost_usd(
    model: str,
    *,
    input_tokens: int,
    cache_write_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
) -> float:
    """Estimated Anthropic API cost in USD for one request."""
    in_rate, write_rate, read_rate, out_rate = _MODEL_RATES.get(
        model, _MODEL_RATES[DEFAULT_COACH_MODEL],
    )
    total_input = input_tokens + cache_write_tokens + cache_read_tokens
    scale = 5.0 if model == "claude-haiku-5-5" and total_input > 100_000 else 1.0
    cost = (
        input_tokens * in_rate * scale
        + cache_write_tokens * write_rate * scale
        + cache_read_tokens * read_rate * scale
        + output_tokens * out_rate * scale
    ) / 1_000_000.0
    return max(0.0, cost)


def normalize_suggestion_key(text: str) -> str:
    """Canonical lowercase key used to suppress duplicate and dismissed suggestions."""
    cleaned = _PUNCT.sub(" ", text.casefold())
    return _SPACE.sub(" ", cleaned).strip()


@dataclass(frozen=True)
class TranscriptLine:
    id: int
    speaker: str
    start: float
    text: str


@dataclass
class CoachPoint:
    id: str
    text: str
    status: str = "open"
    note: str = ""
    entry_id: int | None = None
    entry_time: float | None = None
    manual: bool = False

    def json(self) -> dict[str, object]:
        return {
            "id": self.id,
            "text": self.text,
            "status": self.status,
            "note": self.note,
            "entry_id": self.entry_id,
            "entry_time": round(self.entry_time, 1) if self.entry_time is not None else None,
            "manual": self.manual,
        }

    @classmethod
    def from_json(cls, raw: object, fallback_id: str) -> CoachPoint | None:
        if not isinstance(raw, dict):
            return None
        text = str(raw.get("text", "") or "").strip()[:MAX_POINT_CHARS]
        if not text:
            return None
        point_id = str(raw.get("id", "") or "").strip() or fallback_id
        status = raw.get("status", "open")
        if status not in POINT_STATUSES:
            status = "open"
        note = str(raw.get("note", "") or "").strip()[:240]
        entry_id = raw.get("entry_id")
        if isinstance(entry_id, bool) or not isinstance(entry_id, int) or entry_id < 0:
            entry_id = None
        entry_time = raw.get("entry_time")
        if isinstance(entry_time, bool) or not isinstance(entry_time, (int, float)) or not math.isfinite(entry_time):
            entry_time = None
        else:
            entry_time = max(0.0, float(entry_time))
        manual = raw.get("manual") is True
        return cls(
            id=point_id,
            text=text,
            status=status,
            note=note,
            entry_id=entry_id,
            entry_time=entry_time,
            manual=manual,
        )


@dataclass
class CoachSuggestion:
    id: str
    kind: str
    text: str
    point_id: str | None = None
    created_at: str = ""

    def json(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "point_id": self.point_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json(cls, raw: object, fallback_id: str) -> CoachSuggestion | None:
        if not isinstance(raw, dict):
            return None
        text = str(raw.get("text", "") or "").strip()[:240]
        if not text:
            return None
        kind = raw.get("kind", "steer")
        if kind not in SUGGESTION_KINDS:
            kind = "steer"
        suggestion_id = str(raw.get("id", "") or "").strip() or fallback_id
        point_id = raw.get("point_id")
        if not isinstance(point_id, str) or not point_id.strip():
            point_id = None
        else:
            point_id = point_id.strip()
        created_at = str(raw.get("created_at", "") or "").strip()
        return cls(
            id=suggestion_id,
            kind=kind,
            text=text,
            point_id=point_id,
            created_at=created_at,
        )


@dataclass
class CoachUsage:
    checks: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def add(self, model: str, used: TokenUsage, *, count_check: bool) -> float:
        delta = estimate_cost_usd(
            model,
            input_tokens=used.input_tokens,
            cache_write_tokens=used.cache_write_tokens,
            cache_read_tokens=used.cache_read_tokens,
            output_tokens=used.output_tokens,
        )
        if count_check:
            self.checks += 1
        self.input_tokens += max(0, used.input_tokens)
        self.cache_write_tokens += max(0, used.cache_write_tokens)
        self.cache_read_tokens += max(0, used.cache_read_tokens)
        self.output_tokens += max(0, used.output_tokens)
        self.estimated_cost_usd = round(self.estimated_cost_usd + delta, 6)
        return delta

    def json(self) -> dict[str, object]:
        return {
            "checks": self.checks,
            "input_tokens": self.input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
        }

    @classmethod
    def from_json(cls, raw: object) -> CoachUsage:
        if not isinstance(raw, dict):
            return cls()
        return cls(
            checks=_nonneg_int(raw.get("checks")),
            input_tokens=_nonneg_int(raw.get("input_tokens")),
            cache_read_tokens=_nonneg_int(raw.get("cache_read_tokens")),
            cache_write_tokens=_nonneg_int(raw.get("cache_write_tokens")),
            output_tokens=_nonneg_int(raw.get("output_tokens")),
            estimated_cost_usd=_nonneg_float(raw.get("estimated_cost_usd")),
        )


def _nonneg_int(raw: object) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        return 0
    return raw


def _nonneg_float(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw < 0:
        return 0.0
    return float(raw)


@dataclass(frozen=True)
class CoachBrief:
    """Pre-meeting or mid-meeting brief: freeform goal/context plus numbered points to hit."""

    context: str = ""
    points: tuple[CoachPoint, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.context.strip() and not self.points

    def json(self) -> dict[str, object]:
        return {
            "context": self.context,
            "points": [point.json() for point in self.points],
        }

    @classmethod
    def from_json(cls, raw: object) -> CoachBrief:
        if not isinstance(raw, dict):
            return cls()
        context = str(raw.get("context", "") or "").strip()[:MAX_CONTEXT_CHARS]
        raw_points = raw.get("points")
        points: list[CoachPoint] = []
        seen_ids: set[str] = set()
        if isinstance(raw_points, list):
            for index, item in enumerate(raw_points, start=1):
                if len(points) >= MAX_POINTS:
                    break
                if isinstance(item, str):
                    text = item.strip()[:MAX_POINT_CHARS]
                    if not text:
                        continue
                    point_id = _unique_point_id(f"p{index}", seen_ids)
                    points.append(CoachPoint(id=point_id, text=text))
                else:
                    parsed = CoachPoint.from_json(item, fallback_id=f"p{index}")
                    if parsed is None:
                        continue
                    parsed.id = _unique_point_id(parsed.id, seen_ids)
                    points.append(parsed)
        return cls(context=context, points=tuple(points))


def _unique_point_id(candidate: str, seen: set[str]) -> str:
    point_id = candidate
    suffix = 2
    while point_id in seen:
        point_id = f"{candidate}_{suffix}"
        suffix += 1
    seen.add(point_id)
    return point_id


@dataclass
class CoachState:
    """Full live or saved state of the coach for one meeting."""

    meeting_id: str
    status: str = "idle"
    active: bool = False
    context: str = ""
    points: list[CoachPoint] = field(default_factory=list)
    suggestions: list[CoachSuggestion] = field(default_factory=list)
    dismissed: list[str] = field(default_factory=list)
    usage: CoachUsage = field(default_factory=CoachUsage)
    error: str = ""
    last_checked_at: str = ""
    summarizing: bool = False
    summary_error: str = ""

    @property
    def has_brief(self) -> bool:
        return bool(self.context.strip() or self.points)

    def json(self) -> dict[str, object]:
        return {
            "meeting_id": self.meeting_id,
            "status": self.status,
            "active": self.active,
            "context": self.context,
            "points": [point.json() for point in self.points],
            "suggestions": [suggestion.json() for suggestion in self.suggestions],
            "dismissed": list(self.dismissed),
            "usage": self.usage.json(),
            "error": self.error,
            "last_checked_at": self.last_checked_at,
            "summarizing": self.summarizing,
            "summary_error": self.summary_error,
        }

    @classmethod
    def from_json(cls, raw: object, meeting_id: str) -> CoachState | None:
        if not isinstance(raw, dict):
            return None
        brief = CoachBrief.from_json(raw)
        raw_suggestions = raw.get("suggestions")
        suggestions: list[CoachSuggestion] = []
        if isinstance(raw_suggestions, list):
            for index, item in enumerate(raw_suggestions, start=1):
                parsed = CoachSuggestion.from_json(item, fallback_id=f"s{index}")
                if parsed is not None:
                    suggestions.append(parsed)
                if len(suggestions) >= MAX_SUGGESTIONS:
                    break
        raw_dismissed = raw.get("dismissed")
        dismissed = (
            [str(item).strip() for item in raw_dismissed if isinstance(item, str) and item.strip()][-MAX_DISMISSED:]
            if isinstance(raw_dismissed, list)
            else []
        )
        return cls(
            meeting_id=meeting_id,
            status=str(raw.get("status", "saved") or "saved"),
            active=raw.get("active") is True,
            context=brief.context,
            points=list(brief.points),
            suggestions=suggestions,
            dismissed=dismissed,
            usage=CoachUsage.from_json(raw.get("usage")),
            error=str(raw.get("error", "") or "").strip(),
            last_checked_at=str(raw.get("last_checked_at", "") or "").strip(),
            summarizing=False,
            summary_error="",
        )


@dataclass(frozen=True)
class PointUpdate:
    id: str
    status: str
    note: str
    entry_id: int | None = None


@dataclass(frozen=True)
class SuggestionDraft:
    kind: str
    text: str
    point_id: str | None = None


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class CoachReply:
    raw_text: str
    point_updates: tuple[PointUpdate, ...]
    suggestions: tuple[SuggestionDraft, ...]
    usage: TokenUsage
    model: str


@dataclass(frozen=True)
class SummaryReply:
    markdown: str
    usage: TokenUsage
    model: str
