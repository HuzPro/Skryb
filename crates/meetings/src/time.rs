//! Wall-clock timestamps as saved meeting files and folder names write them.

use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

use windows::Win32::Foundation::SYSTEMTIME;
use windows::Win32::System::Time::SystemTimeToTzSpecificLocalTime;

const DAY_SECONDS: i64 = 86_400;

fn valid_calendar_date(year: i32, month: u8, day: u8) -> bool {
    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) || day == 0 {
        return false;
    }
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let max_day = match month {
        2 => 28 + u8::from(leap),
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    day <= max_day
}

// Howard Hinnant's civil_from_days (days since 1970-01-01).
fn civil_from_days(days: i64) -> (i32, u8, u8) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year as i32, m as u8, d as u8)
}

/// A calendar date and time of day, optionally carrying a UTC offset in seconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MeetingDateTime {
    pub year: i32,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub offset_seconds: Option<i32>,
}

impl MeetingDateTime {
    /// Construct a naive timestamp after validating calendar date and time bounds.
    pub fn new(year: i32, month: u8, day: u8, hour: u8, minute: u8, second: u8) -> Option<Self> {
        Self::with_offset(year, month, day, hour, minute, second, None)
    }

    /// Construct a timestamp with an optional UTC offset in seconds.
    pub fn with_offset(
        year: i32,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        second: u8,
        offset_seconds: Option<i32>,
    ) -> Option<Self> {
        if !valid_calendar_date(year, month, day) {
            return None;
        }
        if hour >= 24 || minute >= 60 || second >= 60 {
            return None;
        }
        if let Some(offset) = offset_seconds
            && offset.abs() >= 86_400
        {
            return None;
        }
        Some(Self { year, month, day, hour, minute, second, offset_seconds })
    }

    /// Current local wall-clock time, naive.
    pub fn now() -> Self {
        Self::from_system_time(SystemTime::now())
    }

    /// Local naive date and time corresponding to `time`.
    pub fn from_system_time(time: SystemTime) -> Self {
        let secs = match time.duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_secs() as i64,
            Err(e) => -(e.duration().as_secs() as i64),
        };
        let days = secs.div_euclid(DAY_SECONDS);
        let rem = secs.rem_euclid(DAY_SECONDS) as u32;
        let (year, month, day) = civil_from_days(days);
        let hour = (rem / 3600) as u8;
        let minute = ((rem / 60) % 60) as u8;
        let second = (rem % 60) as u8;
        if let Ok(w_year) = u16::try_from(year) {
            let utc = SYSTEMTIME {
                wYear: w_year,
                wMonth: u16::from(month),
                wDay: u16::from(day),
                wHour: u16::from(hour),
                wMinute: u16::from(minute),
                wSecond: u16::from(second),
                ..Default::default()
            };
            let mut local = SYSTEMTIME::default();
            // SAFETY: both SYSTEMTIME structs are valid; None uses the system local timezone.
            if unsafe { SystemTimeToTzSpecificLocalTime(None, &utc, &mut local) }.is_ok()
                && let Some(dt) = Self::new(
                    i32::from(local.wYear),
                    local.wMonth as u8,
                    local.wDay as u8,
                    local.wHour as u8,
                    local.wMinute as u8,
                    local.wSecond as u8,
                )
            {
                return dt;
            }
        }
        Self::new(year, month, day, hour, minute, second).unwrap_or(Self {
            year: 1970,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            offset_seconds: None,
        })
    }

    /// Parse an ISO 8601 date or date-time string as Python's `datetime.fromisoformat` does.
    pub fn parse_iso(text: &str) -> Option<Self> {
        let text = text.trim();
        if !text.is_ascii() || text.len() < 10 {
            return None;
        }
        let bytes = text.as_bytes();
        if bytes[4] != b'-' || bytes[7] != b'-' {
            return None;
        }
        let year = parse_digits(&text[0..4])? as i32;
        let month = parse_digits(&text[5..7])? as u8;
        let day = parse_digits(&text[8..10])? as u8;
        if text.len() == 10 {
            return Self::new(year, month, day, 0, 0, 0);
        }
        if !matches!(bytes[10], b'T' | b't' | b' ') {
            return None;
        }
        let rest = &text[11..];
        let (clock, offset) = split_offset(rest)?;
        let (hour, minute, second) = parse_clock(clock)?;
        Self::with_offset(year, month, day, hour, minute, second, offset)
    }

    /// Parse a leading `YYYY-MM-DD` or `YYYY-MM-DD HH-MM` timestamp from a meeting folder name.
    pub fn parse_folder_prefix(name: &str) -> Option<Self> {
        let stamp = leading_folder_stamp(name)?;
        let year = parse_digits(&stamp[0..4])? as i32;
        let month = parse_digits(&stamp[5..7])? as u8;
        let day = parse_digits(&stamp[8..10])? as u8;
        let (hour, minute) = if stamp.len() == 16 {
            (parse_digits(&stamp[11..13])? as u8, parse_digits(&stamp[14..16])? as u8)
        } else {
            (0, 0)
        };
        Self::new(year, month, day, hour, minute, 0)
    }

    /// `YYYY-MM-DDTHH:MM:SS` (with `±HH:MM` when an offset is present).
    pub fn isoformat_seconds(&self) -> String {
        let base = format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        );
        match self.offset_seconds {
            None => base,
            Some(offset) => {
                let sign = if offset < 0 { '-' } else { '+' };
                let abs = offset.unsigned_abs();
                let hh = abs / 3600;
                let mm = abs / 60 % 60;
                let ss = abs % 60;
                if ss == 0 {
                    format!("{base}{sign}{hh:02}:{mm:02}")
                } else {
                    format!("{base}{sign}{hh:02}:{mm:02}:{ss:02}")
                }
            }
        }
    }

    /// `YYYY-MM-DD HH-MM` for meeting folder names.
    pub fn folder_stamp(&self) -> String {
        format!("{:04}-{:02}-{:02} {:02}-{:02}", self.year, self.month, self.day, self.hour, self.minute)
    }

    /// `YYYY-MM-DD HH:MM` for Markdown headings.
    pub fn markdown_stamp(&self) -> String {
        format!("{:04}-{:02}-{:02} {:02}:{:02}", self.year, self.month, self.day, self.hour, self.minute)
    }

    /// `YYYYMMDD-HHMMSS` for rename-stable meeting ids.
    pub fn id_stamp(&self) -> String {
        format!("{:04}{:02}{:02}-{:02}{:02}{:02}", self.year, self.month, self.day, self.hour, self.minute, self.second)
    }
}

impl fmt::Display for MeetingDateTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.isoformat_seconds())
    }
}

/// Extract a leading `YYYY-MM-DD` or `YYYY-MM-DD HH-MM` prefix from `name`.
pub(crate) fn leading_folder_stamp(name: &str) -> Option<&str> {
    let bytes = name.as_bytes();
    if bytes.len() < 10 {
        return None;
    }
    let is_digits = |range: std::ops::Range<usize>| bytes[range].iter().all(u8::is_ascii_digit);
    if !is_digits(0..4) || bytes[4] != b'-' || !is_digits(5..7) || bytes[7] != b'-' || !is_digits(8..10) {
        return None;
    }
    if bytes.len() >= 16 && bytes[10] == b' ' && is_digits(11..13) && bytes[13] == b'-' && is_digits(14..16) {
        return Some(&name[..16]);
    }
    Some(&name[..10])
}

fn parse_digits(s: &str) -> Option<u32> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

fn split_offset(rest: &str) -> Option<(&str, Option<i32>)> {
    if let Some(clock) = rest.strip_suffix('Z').or_else(|| rest.strip_suffix('z')) {
        return Some((clock, Some(0)));
    }
    if let Some(pos) = rest.find(['+', '-']) {
        let sign = if rest.as_bytes()[pos] == b'-' { -1 } else { 1 };
        let zone = &rest[pos + 1..];
        let (hh, mm, ss) = parse_offset_parts(zone)?;
        let secs = sign * i32::try_from(hh * 3600 + mm * 60 + ss).ok()?;
        return Some((&rest[..pos], Some(secs)));
    }
    Some((rest, None))
}

fn parse_offset_parts(zone: &str) -> Option<(u32, u32, u32)> {
    if zone.contains(':') {
        let mut parts = zone.split(':');
        let hh = parse_two_digits(parts.next()?)?;
        let mm = parse_two_digits(parts.next()?)?;
        let ss = match parts.next() {
            None => 0,
            Some(s) => {
                if parts.next().is_some() {
                    return None;
                }
                parse_two_digits(s)?
            }
        };
        return (hh < 24 && mm < 60 && ss < 60).then_some((hh, mm, ss));
    }
    match zone.len() {
        4 => {
            let hh = parse_two_digits(&zone[0..2])?;
            let mm = parse_two_digits(&zone[2..4])?;
            (hh < 24 && mm < 60).then_some((hh, mm, 0))
        }
        6 => {
            let hh = parse_two_digits(&zone[0..2])?;
            let mm = parse_two_digits(&zone[2..4])?;
            let ss = parse_two_digits(&zone[4..6])?;
            (hh < 24 && mm < 60 && ss < 60).then_some((hh, mm, ss))
        }
        _ => None,
    }
}

fn parse_clock(clock: &str) -> Option<(u8, u8, u8)> {
    let (hms, frac) = clock.split_once(['.', ',']).unwrap_or((clock, ""));
    if hms.len() != clock.len() && (frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit())) {
        return None;
    }
    let parts: Vec<&str> = hms.split(':').collect();
    match parts.as_slice() {
        [hh, mm] => {
            if hms.len() != clock.len() {
                return None;
            }
            Some((parse_two_digits(hh)? as u8, parse_two_digits(mm)? as u8, 0))
        }
        [hh, mm, ss] => Some((parse_two_digits(hh)? as u8, parse_two_digits(mm)? as u8, parse_two_digits(ss)? as u8)),
        _ => None,
    }
}

fn parse_two_digits(s: &str) -> Option<u32> {
    (s.len() == 2).then(|| parse_digits(s)).flatten()
}
