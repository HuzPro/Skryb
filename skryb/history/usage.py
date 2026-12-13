"""How much has been dictated: the words kept in history, the time spent recording them, and what Home compares them with."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, timedelta

from skryb.history.entries import CANCELLED, EMPTY, FAILED, NOT_SAVED, HistoryEntry


def _median(values: Iterable[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return 0.5 * (ordered[mid - 1] + ordered[mid])

# Home's activity chart, pace, typical dictation and reliability cover this many days, today last.
CHART_DAYS = 30
# A usual day is the median of the days dictated in the four weeks before today, once there are this many.
USUAL_DAY_WINDOW = 28
USUAL_DAY_MINIMUM = 5
# A usual week is the median of up to eight earlier weeks, once there are two.
USUAL_WEEKS = 8
USUAL_WEEK_MINIMUM = 2
# Reliability means little over a handful of recordings.
RELIABILITY_MINIMUM = 10
# Recordings that took time and typed nothing; time saved pays for them.
_LOST = frozenset({CANCELLED, EMPTY, FAILED})


@dataclass(frozen=True)
class Usage:
    words: int = 0
    seconds: float = 0.0
    dictations: int = 0
    # Seconds spent on recordings that were cancelled, came back empty or failed.
    lost_seconds: float = 0.0


@dataclass(frozen=True)
class Reliability:
    """Recordings over the last 30 days that typed something, against those that came back empty or failed."""

    typed: int = 0
    empty: int = 0
    failed: int = 0

    @property
    def recorded(self) -> int:
        return self.typed + self.empty + self.failed


@dataclass(frozen=True)
class UsageReport:
    """Everything dictation Home shows, with "usual" figures to compare against; None where there is too little history."""

    all: Usage
    week: Usage
    today: Usage
    month: Usage
    streak: int
    longest_streak: int
    days: tuple[int, ...]
    usual_day: int | None
    usual_week: int | None
    typical_words: int | None
    typical_seconds: float | None
    reliability: Reliability


def usage(entries: Iterable[HistoryEntry]) -> Usage:
    """Words and recording time over the dictations that kept their text, and the time lost to ones that typed nothing.

    A dictation saved without its text (history off) has no words to count, so its time is left out of both.
    """
    words, seconds, dictations, lost = 0, 0.0, 0, 0.0
    for entry in entries:
        if entry.status in _LOST:
            lost += entry.audio_seconds
        if entry.status:
            continue
        words += len(entry.shown_text.split())
        seconds += entry.audio_seconds
        dictations += 1
    return Usage(words, seconds, dictations, lost)


def report(entries: list[HistoryEntry], today: date, day_of: Callable[[HistoryEntry], date]) -> UsageReport:
    """Home's numbers, with *day_of* giving the local day each dictation was made."""
    monday = week_start(today)
    first = today - timedelta(days=CHART_DAYS - 1)
    words_by_day: dict[date, int] = {}
    dictated: set[date] = set()
    recent_words: list[int] = []
    recent_seconds: list[float] = []
    all_w, all_s, all_d, all_l = 0, 0.0, 0, 0.0
    week_w, week_s, week_d, week_l = 0, 0.0, 0, 0.0
    today_w, today_s, today_d, today_l = 0, 0.0, 0, 0.0
    month_w, month_s, month_d, month_l = 0, 0.0, 0, 0.0
    rel_typed, rel_empty, rel_failed = 0, 0, 0

    for entry in entries:
        day = day_of(entry)
        status = entry.status
        secs = entry.audio_seconds
        in_week = monday <= day <= today
        is_today = day == today
        in_month = first <= day <= today

        if not status:
            w = len(entry.shown_text.split())
            words_by_day[day] = words_by_day.get(day, 0) + w
            dictated.add(day)
            all_w += w
            all_s += secs
            all_d += 1
            if in_week:
                week_w += w
                week_s += secs
                week_d += 1
            if is_today:
                today_w += w
                today_s += secs
                today_d += 1
            if in_month:
                month_w += w
                month_s += secs
                month_d += 1
                recent_words.append(w)
                recent_seconds.append(secs)
                rel_typed += 1
        else:
            if status == NOT_SAVED:
                dictated.add(day)
                if in_month:
                    rel_typed += 1
            elif status in _LOST:
                all_l += secs
                if in_week:
                    week_l += secs
                if is_today:
                    today_l += secs
                if in_month:
                    month_l += secs
                    if status == EMPTY:
                        rel_empty += 1
                    elif status == FAILED:
                        rel_failed += 1

    return UsageReport(
        all=Usage(all_w, all_s, all_d, all_l),
        week=Usage(week_w, week_s, week_d, week_l),
        today=Usage(today_w, today_s, today_d, today_l),
        month=Usage(month_w, month_s, month_d, month_l),
        streak=streak(dictated, today),
        longest_streak=longest_streak(dictated),
        days=tuple(words_by_day.get(first + timedelta(days=offset), 0) for offset in range(CHART_DAYS)),
        usual_day=usual_day(words_by_day, today),
        usual_week=usual_week(words_by_day, today),
        typical_words=round(_median(recent_words)) if recent_words else None,
        typical_seconds=round(_median(recent_seconds), 1) if recent_seconds else None,
        reliability=Reliability(typed=rel_typed, empty=rel_empty, failed=rel_failed),
    )


def usual_day(words_by_day: dict[date, int], today: date) -> int | None:
    """The median words on the days dictated in the four weeks before today; None with fewer than five such days."""
    start = today - timedelta(days=USUAL_DAY_WINDOW)
    days = [words for day, words in words_by_day.items() if start <= day < today and words > 0]
    return round(_median(days)) if len(days) >= USUAL_DAY_MINIMUM else None


def usual_week(words_by_day: dict[date, int], today: date) -> int | None:
    """The median words of earlier weeks from Monday to today's weekday, so a week so far meets its like.

    Only weeks since the first dictation count, so a new user's empty past doesn't drag it down.
    """
    if not words_by_day:
        return None
    began = week_start(min(words_by_day))
    monday = week_start(today)
    span = (today - monday).days
    totals = []
    for back in range(1, USUAL_WEEKS + 1):
        start = monday - timedelta(weeks=back)
        if start < began:
            break
        totals.append(sum(words_by_day.get(start + timedelta(days=offset), 0) for offset in range(span + 1)))
    return round(_median(totals)) if len(totals) >= USUAL_WEEK_MINIMUM else None


def streak(days: set[date], today: date) -> int:
    """Days in a row with a dictation, back from today; not having dictated yet today doesn't break it."""
    day = today if today in days else today - timedelta(days=1)
    count = 0
    while day in days:
        count += 1
        day -= timedelta(days=1)
    return count


def longest_streak(days: set[date]) -> int:
    """The most days in a row ever dictated."""
    longest = 0
    for day in days:
        if day - timedelta(days=1) in days:
            continue
        length = 1
        while day + timedelta(days=length) in days:
            length += 1
        longest = max(longest, length)
    return longest


def week_start(today: date) -> date:
    """The Monday of *today*'s week."""
    return today - timedelta(days=today.weekday())
