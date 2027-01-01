//! Moments as saved files write them, and as the clock on this PC shows them.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use windows::Win32::Foundation::SYSTEMTIME;
use windows::Win32::System::Time::SystemTimeToTzSpecificLocalTime;

const DAY_SECONDS: i64 = 86_400;
const MICROS: i64 = 1_000_000;

/// A moment, in microseconds since 1970 in UTC.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Stamp(i64);

/// A calendar day, counted from 1970-01-01.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Day(pub i32);

/// A moment on this PC's clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Local {
    pub day: Day,
    /// Seconds since midnight.
    second: u32,
    /// Seconds ahead of UTC.
    offset: i32,
}

impl Stamp {
    pub fn now() -> Self {
        SystemTime::now().into()
    }

    pub fn from_micros(micros: i64) -> Self {
        Self(micros)
    }

    pub fn micros(self) -> i64 {
        self.0
    }

    pub fn minus(self, time: Duration) -> Self {
        Self(self.0.saturating_sub(i64::try_from(time.as_micros()).unwrap_or(i64::MAX)))
    }

    /// Seconds from `earlier` to this.
    pub fn seconds_since(self, earlier: Self) -> f64 {
        (self.0 - earlier.0) as f64 / MICROS as f64
    }

    /// `2026-09-20T08:00:01.250000Z`, without the fraction on a whole second.
    pub fn utc_iso(self) -> String {
        self.iso_with("Z")
    }

    pub(crate) fn iso_with(self, zone: &str) -> String {
        let (day, second, micros) = self.parts();
        let (year, month, date) = day.ymd();
        let (hour, minute, second) = (second / 3600, second / 60 % 60, second % 60);
        let fraction = if micros == 0 { String::new() } else { format!(".{micros:06}") };
        format!("{year:04}-{month:02}-{date:02}T{hour:02}:{minute:02}:{second:02}{fraction}{zone}")
    }

    /// `20260920T080001Z`, how a session's folder is named.
    pub fn compact(self) -> String {
        let (day, second, _) = self.parts();
        let (year, month, date) = day.ymd();
        format!("{year:04}{month:02}{date:02}T{:02}{:02}{:02}Z", second / 3600, second / 60 % 60, second % 60)
    }

    /// `20260920T080001250000`, how an unfinished recording is named.
    pub fn compact_micros(self) -> String {
        format!("{}{:06}", self.compact().trim_end_matches('Z'), self.parts().2)
    }

    pub fn parse_compact(text: &str) -> Option<Self> {
        let digits = |range: std::ops::Range<usize>| number(text.get(range)?);
        let shaped = text.len() == 16 && text.as_bytes()[8] == b'T' && text.ends_with('Z');
        shaped
            .then(|| {
                let day = Day::from_ymd(digits(0..4)?, digits(4..6)?, digits(6..8)?)?;
                Self::from_parts(day, digits(9..11)?, digits(11..13)?, digits(13..15)?, 0)
            })
            .flatten()
    }

    /// An ISO 8601 date and time; one that names no zone is in UTC.
    pub fn parse_iso(text: &str) -> Option<Self> {
        if !text.is_ascii() || text.len() < 10 {
            return None;
        }
        let (date, rest) = text.split_at(10);
        let mut date = date.split('-');
        let mut part = |digits: usize| number(date.next().filter(|part| part.len() == digits)?);
        let day = Day::from_ymd(part(4)?, part(2)?, part(2)?)?;
        if rest.is_empty() {
            return Self::from_parts(day, 0, 0, 0, 0);
        }
        let clock = &rest[1..];
        let (clock, offset) = match clock.find(['Z', '+', '-']) {
            None => (clock, 0),
            Some(at) if &clock[at..] == "Z" => (&clock[..at], 0),
            Some(at) => {
                let (hour, minute, second, micros) = clock_parts(&clock[at + 1..])?;
                if micros != 0 || hour > 23 {
                    return None;
                }
                let seconds = i64::from(hour * 3600 + minute * 60 + second);
                (&clock[..at], if clock[at..].starts_with('-') { -seconds } else { seconds })
            }
        };
        let (hour, minute, second, micros) = clock_parts(clock)?;
        let here = Self::from_parts(day, hour, minute, second, micros)?;
        Some(Self(here.0 - offset * MICROS))
    }

    pub fn local(self) -> Local {
        let offset = self.local_offset().unwrap_or(0);
        let (day, second, _) = Self(self.0 + i64::from(offset) * MICROS).parts();
        Local { day, second, offset }
    }

    fn local_offset(self) -> Option<i32> {
        let (day, second, _) = self.parts();
        let (year, month, date) = day.ymd();
        let utc = SYSTEMTIME {
            wYear: u16::try_from(year).ok()?,
            wMonth: month as u16,
            wDay: date as u16,
            wHour: (second / 3600) as u16,
            wMinute: (second / 60 % 60) as u16,
            wSecond: (second % 60) as u16,
            ..Default::default()
        };
        let mut local = SYSTEMTIME::default();
        // SAFETY: both structures are live for the call; no zone given means the one Windows is set to.
        unsafe { SystemTimeToTzSpecificLocalTime(None, &utc, &mut local) }.ok()?;
        let there = Self::from_parts(
            Day::from_ymd(local.wYear.into(), local.wMonth.into(), local.wDay.into())?,
            local.wHour.into(),
            local.wMinute.into(),
            local.wSecond.into(),
            0,
        )?;
        i32::try_from(there.0.div_euclid(MICROS) - self.0.div_euclid(MICROS)).ok()
    }

    fn parts(self) -> (Day, u32, u32) {
        let seconds = self.0.div_euclid(MICROS);
        (
            Day(seconds.div_euclid(DAY_SECONDS) as i32),
            seconds.rem_euclid(DAY_SECONDS) as u32,
            self.0.rem_euclid(MICROS) as u32,
        )
    }

    fn from_parts(day: Day, hour: u32, minute: u32, second: u32, micros: u32) -> Option<Self> {
        let fits = hour < 24 && minute < 60 && second < 60;
        fits.then(|| {
            let seconds = i64::from(day.0) * DAY_SECONDS + i64::from(hour * 3600 + minute * 60 + second);
            Self(seconds * MICROS + i64::from(micros))
        })
    }
}

impl From<SystemTime> for Stamp {
    fn from(time: SystemTime) -> Self {
        match time.duration_since(UNIX_EPOCH) {
            Ok(since) => Self(since.as_micros() as i64),
            Err(before) => Self(-(before.duration().as_micros() as i64)),
        }
    }
}

impl Local {
    pub fn hour(self) -> usize {
        (self.second / 3600) as usize
    }

    /// `2026-09-20T12:00:01+04:00`
    pub fn iso(self) -> String {
        let (year, month, date) = self.day.ymd();
        let (hour, minute, second) = (self.second / 3600, self.second / 60 % 60, self.second % 60);
        let sign = if self.offset < 0 { '-' } else { '+' };
        let ahead = self.offset.unsigned_abs();
        format!(
            "{year:04}-{month:02}-{date:02}T{hour:02}:{minute:02}:{second:02}{sign}{:02}:{:02}",
            ahead / 3600,
            ahead / 60 % 60
        )
    }

    /// `2026-09-20-120001`, for the name of a file that is kept aside.
    pub fn for_a_file_name(self) -> String {
        let (year, month, date) = self.day.ymd();
        format!(
            "{year:04}-{month:02}-{date:02}-{:02}{:02}{:02}",
            self.second / 3600,
            self.second / 60 % 60,
            self.second % 60
        )
    }

    /// `2026-09-20 12:00:01`
    pub fn for_the_log(self) -> String {
        self.iso()[..19].replace('T', " ")
    }
}

impl Day {
    pub fn today() -> Self {
        Stamp::now().local().day
    }

    // Howard Hinnant's days_from_civil and civil_from_days.
    pub fn from_ymd(year: u32, month: u32, date: u32) -> Option<Self> {
        let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
        let length = match month {
            2 => 28 + u32::from(leap),
            4 | 6 | 9 | 11 => 30,
            1..=12 => 31,
            _ => return None,
        };
        if year == 0 || year > 9999 || date == 0 || date > length {
            return None;
        }
        let (year, month, date) = (year as i32 - i32::from(month <= 2), month as i32, date as i32);
        let era = year.div_euclid(400);
        let of_era = year.rem_euclid(400);
        let of_year = (153 * ((month + 9) % 12) + 2) / 5 + date - 1;
        Some(Self(era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year - 719_468))
    }

    pub fn ymd(self) -> (i32, u32, u32) {
        let days = self.0 + 719_468;
        let era = days.div_euclid(146_097);
        let day = days.rem_euclid(146_097);
        let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
        let of_year = day - (365 * year + year / 4 - year / 100);
        let month = (5 * of_year + 2) / 153;
        let date = of_year - (153 * month + 2) / 5 + 1;
        let month = (month + 2) % 12 + 1;
        (year + era * 400 + i32::from(month <= 2), month as u32, date as u32)
    }

    /// 0 for Monday to 6 for Sunday.
    pub fn weekday(self) -> i32 {
        (self.0 + 3).rem_euclid(7)
    }

    pub fn iso(self) -> String {
        let (year, month, date) = self.ymd();
        format!("{year:04}-{month:02}-{date:02}")
    }
}

fn number(text: &str) -> Option<u32> {
    text.bytes().all(|byte| byte.is_ascii_digit()).then(|| text.parse().ok()).flatten()
}

/// `08`, `08:00`, `08:00:01` or `08:00:01.25`.
fn clock_parts(text: &str) -> Option<(u32, u32, u32, u32)> {
    let (clock, fraction) = text.split_once(['.', ',']).unwrap_or((text, ""));
    let mut values = [0; 3];
    let mut count = 0;
    for part in clock.split(':') {
        *values.get_mut(count)? = number(part).filter(|_| part.len() == 2)?;
        count += 1;
    }
    let has_fraction = clock.len() != text.len();
    if has_fraction && (count != 3 || fraction.is_empty() || number(&fraction[..1]).is_none()) {
        return None;
    }
    if !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let micros = number(&format!("{fraction:0<6}")[..6])?;
    Some((values[0], values[1], values[2], micros))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moment_is_written_as_it_was_read() {
        for text in [
            "2026-09-20T08:00:01Z",
            "2026-09-20T08:00:01.000250Z",
            "1999-12-31T23:59:59.999999Z",
            "2024-02-29T00:00:00Z",
        ] {
            assert_eq!(Stamp::parse_iso(text).unwrap().utc_iso(), text);
        }
        let named = Stamp::parse_compact("20260920T080001Z").unwrap();
        assert_eq!(named.compact(), "20260920T080001Z");
        assert_eq!(named.utc_iso(), "2026-09-20T08:00:01Z");
        assert_eq!(named.compact_micros(), "20260920T080001000000");
    }

    #[test]
    fn a_moment_with_a_zone_is_the_same_moment_and_without_one_it_is_utc() {
        let utc = Stamp::parse_iso("2026-09-20T08:00:01Z");
        for same in [
            "2026-09-20T12:00:01+04:00",
            "2026-09-20 03:30:01-04:30",
            "2026-09-20T08:00:01",
            "2026-09-20T08:00:01.0+00:00",
        ] {
            assert_eq!(Stamp::parse_iso(same), utc, "{same}");
        }
        assert_eq!(Stamp::parse_iso("2026-09-20").unwrap().utc_iso(), "2026-09-20T00:00:00Z");
    }

    #[test]
    fn what_is_no_moment_is_refused() {
        for text in [
            "",
            "yesterday",
            "2026-02-30T00:00:00Z",
            "2026-09-20T25:00:00Z",
            "2026-09-20T08:00:01.Z",
            "2026-09-20T0é:00",
        ] {
            assert_eq!(Stamp::parse_iso(text), None, "{text}");
        }
        assert_eq!(Stamp::parse_compact("20261320T080001Z"), None);
        assert_eq!(Stamp::parse_compact("2026092éT08000Z"), None);
    }

    #[test]
    fn every_day_of_four_centuries_has_its_own_date_and_weekday() {
        let first = Day::from_ymd(1800, 1, 1).unwrap();
        let last = Day::from_ymd(2200, 1, 1).unwrap();
        for day in first.0..last.0 {
            let (year, month, date) = Day(day).ymd();
            assert_eq!(Day::from_ymd(year as u32, month, date), Some(Day(day)));
        }
        assert_eq!(Day::from_ymd(2026, 12, 21).unwrap().weekday(), 0);
        assert_eq!(Day::from_ymd(1969, 12, 28).unwrap().weekday(), 6);
        assert_eq!(Day::from_ymd(2026, 9, 5).unwrap().iso(), "2026-09-05");
    }
}
