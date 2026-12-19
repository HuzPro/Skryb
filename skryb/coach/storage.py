"""Disk persistence for the pre-meeting brief draft and per-meeting coach state."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from skryb.coach.models import COACH_JSON, CoachBrief, CoachState
from skryb.meetings.query import write_atomic

_logger = logging.getLogger(__name__)


def load_draft(path: Path) -> CoachBrief:
    """Read the staged pre-meeting brief, returning an empty brief when missing or unreadable."""
    if not path.is_file():
        return CoachBrief()
    try:
        return _read_draft_file(path)
    except (OSError, ValueError) as exc:
        _logger.warning("Could not read staged meeting brief %s: %s", path, exc)
        return CoachBrief()


def _read_draft_file(path: Path) -> CoachBrief:
    return CoachBrief.from_json(json.loads(path.read_text(encoding="utf-8")))


def save_draft(path: Path, brief: CoachBrief) -> None:
    """Save the staged pre-meeting brief atomically; an empty brief clears the draft file."""
    if brief.is_empty:
        clear_draft(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(brief.json(), ensure_ascii=False, indent=2) + "\n")


def clear_draft(path: Path) -> None:
    try:
        _unlink_draft(path)
    except OSError as exc:
        _logger.warning("Could not clear staged meeting brief %s: %s", path, exc)


def _unlink_draft(path: Path) -> None:
    path.unlink(missing_ok=True)


def load_coach_state(folder: Path, meeting_id: str) -> CoachState | None:
    """Read ``coach.json`` from a meeting folder, or None when the meeting has no coach record."""
    target = folder / COACH_JSON
    if not target.is_file():
        return None
    try:
        return _read_state_file(target, meeting_id)
    except (OSError, ValueError) as exc:
        _logger.warning("Could not read %s: %s", target, exc)
        return None


def _read_state_file(path: Path, meeting_id: str) -> CoachState | None:
    return CoachState.from_json(json.loads(path.read_text(encoding="utf-8")), meeting_id)


def save_coach_state(folder: Path, state: CoachState) -> None:
    """Write ``coach.json`` atomically inside the meeting folder."""
    if not folder.is_dir():
        return
    write_atomic(folder / COACH_JSON, json.dumps(state.json(), ensure_ascii=False, indent=2) + "\n")
