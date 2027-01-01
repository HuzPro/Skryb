//! How much has been dictated, and what Home compares it with.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::Serialize;

use super::entries::{Entry, Status};
use crate::time::Day;
use crate::words::{rounded, split_words};

const CHART_DAYS: i32 = 30;
const CHART_WEEKS: usize = 12;
const CHART_MONTHS: usize = 12;
/// A usual day is the median of the days dictated in the four weeks before today, once there are five.
const USUAL_DAY_WINDOW: i32 = 28;
const USUAL_DAY_MINIMUM: usize = 5;
/// A usual week is the median of up to eight earlier ones, once there are two.
const USUAL_WEEKS: i32 = 8;
const USUAL_WEEK_MINIMUM: usize = 2;
const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Usage {
    pub words: usize,
    pub seconds: f64,
    pub dictations: usize,
    /// Spent on recordings that were cancelled, came back empty or failed.
    pub lost_seconds: f64,
    /// Dictations whose text wasn't saved; they count, their words can't.
    pub not_saved: usize,
}

/// The recordings of the last 30 days that typed something, against those that came back empty or failed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Reliability {
    pub typed: usize,
    pub empty: usize,
    pub failed: usize,
}

/// Everything Home shows. "Usual" and "typical" are None where there is too little history to say.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Report {
    pub all: Usage,
    pub week: Usage,
    pub today: Usage,
    pub month: Usage,
    pub streak: i32,
    pub longest_streak: i32,
    pub days: Vec<usize>,
    pub days_seconds: Vec<f64>,
    pub weeks_words: Vec<usize>,
    pub weeks_seconds: Vec<f64>,
    pub months_words: Vec<usize>,
    pub months_seconds: Vec<f64>,
    pub month_labels: Vec<&'static str>,
    /// Dictations by weekday, from Monday, and hour.
    pub heatmap: [[usize; 24]; 7],
    pub today_date: String,
    pub usual_day: Option<i64>,
    pub usual_week: Option<i64>,
    pub typical_words: Option<i64>,
    pub typical_seconds: Option<f64>,
    pub reliability: Reliability,
}

impl Usage {
    fn add(&mut self, entry: &Entry, words: usize) {
        match entry.status {
            Status::Done => {
                self.words += words;
                self.seconds += entry.audio_seconds;
                self.dictations += 1;
            }
            Status::NotSaved => {
                self.dictations += 1;
                self.not_saved += 1;
            }
            Status::Cancelled | Status::Empty | Status::Failed => self.lost_seconds += entry.audio_seconds,
        }
    }

    fn shown(self) -> Self {
        Self { seconds: rounded(self.seconds, 1), lost_seconds: rounded(self.lost_seconds, 1), ..self }
    }
}

impl Report {
    pub fn of(entries: &[Arc<Entry>], today: Day) -> Self {
        let monday = week_start(today);
        let first_day = today.0 - (CHART_DAYS - 1);
        let first_week = monday.0 - 7 * (CHART_WEEKS as i32 - 1);
        let this_month = month_number(today);
        let first_month = this_month - (CHART_MONTHS as i32 - 1);
        let (mut all, mut week, mut on_today, mut month) =
            (Usage::default(), Usage::default(), Usage::default(), Usage::default());
        let mut by_day: BTreeMap<i32, (usize, f64)> = BTreeMap::new();
        let mut dictated = BTreeSet::new();
        let mut weeks = [(0usize, 0.0f64); CHART_WEEKS];
        let mut months = [(0usize, 0.0f64); CHART_MONTHS];
        let mut heatmap = [[0; 24]; 7];
        let (mut recent_words, mut recent_seconds) = (Vec::new(), Vec::new());
        let mut reliability = Reliability::default();
        for entry in entries {
            let local = entry.at.local();
            let day = local.day;
            let is_recent = (first_day..=today.0).contains(&day.0);
            let words = if entry.status == Status::Done { split_words(entry.shown_text()).count() } else { 0 };
            all.add(entry, words);
            if (monday.0..=today.0).contains(&day.0) {
                week.add(entry, words);
            }
            if day == today {
                on_today.add(entry, words);
            }
            if is_recent {
                month.add(entry, words);
                match entry.status {
                    Status::Done | Status::NotSaved => reliability.typed += 1,
                    Status::Empty => reliability.empty += 1,
                    Status::Failed => reliability.failed += 1,
                    Status::Cancelled => {}
                }
            }
            if matches!(entry.status, Status::Done | Status::NotSaved) {
                dictated.insert(day.0);
                heatmap[day.weekday() as usize][local.hour()] += 1;
            }
            if entry.status != Status::Done {
                continue;
            }
            let add = |sum: &mut (usize, f64)| {
                sum.0 += words;
                sum.1 += entry.audio_seconds;
            };
            add(by_day.entry(day.0).or_default());
            if day <= today
                && let Some(week) =
                    usize::try_from((day.0 - first_week).div_euclid(7)).ok().and_then(|at| weeks.get_mut(at))
            {
                add(week);
            }
            if let Some(month) = usize::try_from(month_number(day) - first_month).ok().and_then(|at| months.get_mut(at))
            {
                add(month);
            }
            if is_recent {
                recent_words.push(words as f64);
                recent_seconds.push(entry.audio_seconds);
            }
        }
        let days = || (first_day..=today.0).map(|day| by_day.get(&day).copied().unwrap_or_default());
        Self {
            all: all.shown(),
            week: week.shown(),
            today: on_today.shown(),
            month: month.shown(),
            streak: streak(&dictated, today.0),
            longest_streak: longest_streak(&dictated),
            days: days().map(|(words, _)| words).collect(),
            days_seconds: days().map(|(_, seconds)| rounded(seconds, 1)).collect(),
            weeks_words: weeks.iter().map(|(words, _)| *words).collect(),
            weeks_seconds: weeks.iter().map(|(_, seconds)| rounded(*seconds, 1)).collect(),
            months_words: months.iter().map(|(words, _)| *words).collect(),
            months_seconds: months.iter().map(|(_, seconds)| rounded(*seconds, 1)).collect(),
            month_labels: (first_month..=this_month).map(|month| MONTHS[month.rem_euclid(12) as usize]).collect(),
            heatmap,
            today_date: today.iso(),
            usual_day: usual_day(&by_day, today.0),
            usual_week: usual_week(&by_day, today),
            typical_words: median(recent_words).map(whole),
            typical_seconds: median(recent_seconds).map(|seconds| rounded(seconds, 1)),
            reliability,
        }
    }
}

fn week_start(day: Day) -> Day {
    Day(day.0 - day.weekday())
}

fn month_number(day: Day) -> i32 {
    let (year, month, _) = day.ymd();
    year * 12 + month as i32 - 1
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    let upper = *values.get(middle)?;
    Some(if values.len() % 2 == 1 { upper } else { 0.5 * (values[middle - 1] + upper) })
}

fn whole(value: f64) -> i64 {
    value.round_ties_even() as i64
}

fn usual_day(by_day: &BTreeMap<i32, (usize, f64)>, today: i32) -> Option<i64> {
    let before = by_day.range(today - USUAL_DAY_WINDOW..today).filter(|(_, (words, _))| *words > 0);
    let words: Vec<f64> = before.map(|(_, (words, _))| *words as f64).collect();
    (words.len() >= USUAL_DAY_MINIMUM).then(|| median(words).map(whole))?
}

/// Each earlier week counts from Monday to today's weekday, so that a week so far meets its like. Weeks before the
/// first dictation don't count.
fn usual_week(by_day: &BTreeMap<i32, (usize, f64)>, today: Day) -> Option<i64> {
    let began = week_start(Day(*by_day.first_key_value()?.0)).0;
    let monday = week_start(today).0;
    let so_far = today.0 - monday;
    let starts = (1..=USUAL_WEEKS).map(|back| monday - 7 * back).take_while(|start| *start >= began);
    let sum = |start: i32| by_day.range(start..=start + so_far).map(|(_, (words, _))| *words).sum::<usize>() as f64;
    let weeks: Vec<f64> = starts.map(sum).collect();
    (weeks.len() >= USUAL_WEEK_MINIMUM).then(|| median(weeks).map(whole))?
}

/// The days in a row with a dictation up to today, which doesn't break it while it has none yet.
fn streak(days: &BTreeSet<i32>, today: i32) -> i32 {
    let last = if days.contains(&today) { today } else { today - 1 };
    (0..).take_while(|back| days.contains(&(last - back))).count() as i32
}

fn longest_streak(days: &BTreeSet<i32>) -> i32 {
    let (mut longest, mut length, mut last) = (0, 0, None);
    for day in days {
        length = if last == Some(day - 1) { length + 1 } else { 1 };
        longest = longest.max(length);
        last = Some(*day);
    }
    longest
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::Stamp;

    fn day(year: u32, month: u32, date: u32) -> Day {
        Day::from_ymd(year, month, date).unwrap()
    }

    /// One at noon in this PC's time.
    fn entry(day: Day, words: usize, status: Status) -> Arc<Entry> {
        let noon = Stamp::from_micros((i64::from(day.0) * 86_400 + 43_200) * 1_000_000);
        let ahead = (0..=26).map(|half_hours| half_hours * 30).chain((1..=24).map(|half_hours| half_hours * -30));
        let at = ahead
            .map(|minutes: i64| Stamp::from_micros(noon.micros() - minutes * 60_000_000))
            .find(|at| at.local().day == day && at.local().hour() == 12)
            .unwrap();
        Arc::new(Entry {
            session: "20260920T080001Z-0123abcd".into(),
            line: 0,
            at,
            text: "word ".repeat(words),
            audio_seconds: 2.25,
            audio: None,
            status,
            error: None,
            seq: None,
            transcript: None,
            typed: String::new(),
        })
    }

    #[test]
    fn nothing_dictated_is_all_zeros_without_anything_usual() {
        let report = Report::of(&[], day(2026, 1, 5));
        assert_eq!((report.all, report.streak, report.longest_streak), (Usage::default(), 0, 0));
        assert_eq!((report.usual_day, report.usual_week, report.typical_words), (None, None, None));
        assert_eq!((report.days.len(), report.weeks_words.len(), report.months_words.len()), (30, 12, 12));
        assert_eq!(
            report.month_labels,
            ["Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan"]
        );
        assert_eq!(report.today_date, "2026-01-05");
    }

    #[test]
    fn each_kind_of_recording_counts_where_it_belongs() {
        let today = day(2026, 9, 23); // a Wednesday
        let entries = [
            entry(today, 10, Status::Done),
            entry(today, 0, Status::NotSaved),
            entry(today, 0, Status::Cancelled),
            entry(Day(today.0 - 2), 4, Status::Done),
            entry(Day(today.0 - 3), 7, Status::Empty),
            entry(Day(today.0 - 29), 6, Status::Failed),
            entry(Day(today.0 - 30), 100, Status::Done),
            entry(Day(today.0 + 1), 1000, Status::Done),
        ];
        let report = Report::of(&entries, today);
        assert_eq!(report.today, Usage { words: 10, seconds: 2.2, dictations: 2, lost_seconds: 2.2, not_saved: 1 });
        assert_eq!((report.week.words, report.week.dictations), (14, 3));
        assert_eq!((report.month.words, report.month.lost_seconds), (14, 6.8));
        assert_eq!((report.all.words, report.all.dictations), (1114, 5));
        assert_eq!(report.reliability, Reliability { typed: 3, empty: 1, failed: 1 });
        assert_eq!((report.typical_words, report.typical_seconds), (Some(7), Some(2.2)));
        assert_eq!((report.days[29], report.days[27], report.weeks_words[11]), (10, 4, 14));
        assert_eq!(report.months_words[11], 1014 + if day(2026, 9, 1).0 <= today.0 - 30 { 100 } else { 0 });
        assert_eq!((report.heatmap[2][12], report.heatmap[0][12]), (2, 2));
    }

    #[test]
    fn a_streak_goes_on_while_today_has_nothing_yet() {
        let today = day(2026, 3, 1);
        let on =
            |days: &[i32]| -> Vec<_> { days.iter().map(|back| entry(Day(today.0 - back), 1, Status::Done)).collect() };
        let streaks = |days: &[i32]| {
            let report = Report::of(&on(days), today);
            (report.streak, report.longest_streak)
        };
        assert_eq!(streaks(&[0, 1, 2, 5, 6, 7, 8]), (3, 4));
        assert_eq!(streaks(&[1, 2]), (2, 2));
        assert_eq!(streaks(&[2, 3]), (0, 2));
    }

    #[test]
    fn a_usual_day_and_week_need_enough_of_them_and_a_half_goes_to_the_even_number() {
        let today = day(2026, 9, 23);
        let on = |rows: &[(i32, usize)]| -> Report {
            let entries: Vec<_> =
                rows.iter().map(|(back, words)| entry(Day(today.0 - back), *words, Status::Done)).collect();
            Report::of(&entries, today)
        };
        assert_eq!(on(&[(1, 5), (2, 5), (3, 5), (4, 5)]).usual_day, None);
        assert_eq!(on(&[(1, 1), (2, 2), (3, 3), (4, 4), (28, 9), (29, 99), (0, 99)]).usual_day, Some(3));
        assert_eq!(on(&[(1, 1), (2, 2), (3, 3), (4, 8), (5, 9), (6, 2)]).usual_day, Some(2));
        // Last week to Wednesday 3 words, the week before 10, and Thursday's don't count.
        assert_eq!(on(&[(7, 3), (6, 50), (14, 10)]).usual_week, Some(6));
        assert_eq!(on(&[(7, 3)]).usual_week, None);
    }
}
