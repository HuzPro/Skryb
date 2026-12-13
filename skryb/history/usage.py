"""How much has been dictated: the words kept in history, the time spent recording them, and what Home compares them with."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from skryb.history.entries import CANCELLED, EMPTY, FAILED, NOT_SAVED, HistoryEntry


def _median(values: Iterable[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return 0.5 * (ordered[mid - 1] + ordered[mid])

# Home's activity chart, pace, typical dictation and reliability cover this many days, today last.
CHART_DAYS = 30
CHART_WEEKS = 12
CHART_MONTHS = 12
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
_MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@dataclass(frozen=True)
class Usage:
    words: int = 0
    seconds: float = 0.0
    dictations: int = 0
    # Seconds spent on recordings that were cancelled, came back empty or failed.
    lost_seconds: float = 0.0
    # Dictations recorded while "Save history" was off (counted in dictations, no words stored).
    not_saved: int = 0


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
    today_date: str = ""
    days_seconds: tuple[float, ...] = ()
    weeks_words: tuple[int, ...] = ()
    weeks_seconds: tuple[float, ...] = ()
    months_words: tuple[int, ...] = ()
    months_seconds: tuple[float, ...] = ()
    month_labels: tuple[str, ...] = ()
    heatmap: tuple[tuple[int, ...], ...] = ()


class _UsageCounter:
    __slots__ = ("words", "seconds", "dictations", "lost_seconds", "not_saved")

    def __init__(self) -> None:
        self.words = 0
        self.seconds = 0.0
        self.dictations = 0
        self.lost_seconds = 0.0
        self.not_saved = 0

    def add_kept(self, words: int, seconds: float) -> None:
        self.words += words
        self.seconds += seconds
        self.dictations += 1

    def add_not_saved(self) -> None:
        self.dictations += 1
        self.not_saved += 1

    def add_lost(self, seconds: float) -> None:
        self.lost_seconds += seconds

    def freeze(self) -> Usage:
        return Usage(self.words, self.seconds, self.dictations, self.lost_seconds, self.not_saved)


def _recent_months(today: date) -> tuple[tuple[int, int], ...]:
    total = today.year * 12 + (today.month - 1)
    return tuple(divmod(total - offset, 12) for offset in range(CHART_MONTHS - 1, -1, -1))


def _month_keys_and_labels(today: date) -> tuple[tuple[tuple[int, int], ...], tuple[str, ...]]:
    pairs = tuple((year, month_zero + 1) for year, month_zero in _recent_months(today))
    labels = tuple(_MONTH_NAMES[month - 1] for _year, month in pairs)
    return pairs, labels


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


def report(
    entries: list[HistoryEntry],
    today: date,
    day_of: Callable[[HistoryEntry], date],
    local_time_of: Callable[[HistoryEntry], datetime] | None = None,
) -> UsageReport:
    """Home's numbers, with *day_of* giving the local day each dictation was made."""
    monday = week_start(today)
    first = today - timedelta(days=CHART_DAYS - 1)
    first_week = monday - timedelta(weeks=CHART_WEEKS - 1)
    month_keys, month_labels = _month_keys_and_labels(today)
    month_index = {key: idx for idx, key in enumerate(month_keys)}
    words_by_day: dict[date, int] = {}
    seconds_by_day: dict[date, float] = {}
    weeks_w = [0] * CHART_WEEKS
    weeks_s = [0.0] * CHART_WEEKS
    months_w = [0] * CHART_MONTHS
    months_s = [0.0] * CHART_MONTHS
    heatmap = [[0] * 24 for _ in range(7)]
    dictated: set[date] = set()
    recent_words: list[int] = []
    recent_seconds: list[float] = []
    all_c, week_c, today_c, month_c = _UsageCounter(), _UsageCounter(), _UsageCounter(), _UsageCounter()
    rel_typed, rel_empty, rel_failed = 0, 0, 0

    for entry in entries:
        if local_time_of is not None:
            local_dt = local_time_of(entry)
            day = local_dt.date()
            hour = local_dt.hour
        else:
            day = day_of(entry)
            hour = entry.at.hour
        status = entry.status
        secs = entry.audio_seconds
        in_week = monday <= day <= today
        is_today = day == today
        in_month = first <= day <= today

        if not status:
            w = len(entry.shown_text.split())
            words_by_day[day] = words_by_day.get(day, 0) + w
            seconds_by_day[day] = seconds_by_day.get(day, 0.0) + secs
            dictated.add(day)
            heatmap[day.weekday()][hour] += 1
            if first_week <= day <= today:
                w_idx = (day - first_week).days // 7
                if 0 <= w_idx < CHART_WEEKS:
                    weeks_w[w_idx] += w
                    weeks_s[w_idx] += secs
            m_idx = month_index.get((day.year, day.month))
            if m_idx is not None:
                months_w[m_idx] += w
                months_s[m_idx] += secs
            all_c.add_kept(w, secs)
            if in_week:
                week_c.add_kept(w, secs)
            if is_today:
                today_c.add_kept(w, secs)
            if in_month:
                month_c.add_kept(w, secs)
                recent_words.append(w)
                recent_seconds.append(secs)
                rel_typed += 1
        elif status == NOT_SAVED:
            dictated.add(day)
            heatmap[day.weekday()][hour] += 1
            all_c.add_not_saved()
            if in_week:
                week_c.add_not_saved()
            if is_today:
                today_c.add_not_saved()
            if in_month:
                month_c.add_not_saved()
                rel_typed += 1
        elif status in _LOST:
            all_c.add_lost(secs)
            if in_week:
                week_c.add_lost(secs)
            if is_today:
                today_c.add_lost(secs)
            if in_month:
                month_c.add_lost(secs)
                if status == EMPTY:
                    rel_empty += 1
                elif status == FAILED:
                    rel_failed += 1

    day_dates = tuple(first + timedelta(days=offset) for offset in range(CHART_DAYS))
    return UsageReport(
        all=all_c.freeze(),
        week=week_c.freeze(),
        today=today_c.freeze(),
        month=month_c.freeze(),
        streak=streak(dictated, today),
        longest_streak=longest_streak(dictated),
        days=tuple(words_by_day.get(day, 0) for day in day_dates),
        usual_day=usual_day(words_by_day, today),
        usual_week=usual_week(words_by_day, today),
        typical_words=round(_median(recent_words)) if recent_words else None,
        typical_seconds=round(_median(recent_seconds), 1) if recent_seconds else None,
        reliability=Reliability(typed=rel_typed, empty=rel_empty, failed=rel_failed),
        today_date=today.isoformat(),
        days_seconds=tuple(round(seconds_by_day.get(day, 0.0), 1) for day in day_dates),
        weeks_words=tuple(weeks_w),
        weeks_seconds=tuple(round(val, 1) for val in weeks_s),
        months_words=tuple(months_w),
        months_seconds=tuple(round(val, 1) for val in months_s),
        month_labels=month_labels,
        heatmap=tuple(tuple(row) for row in heatmap),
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
