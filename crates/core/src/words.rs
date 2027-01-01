//! Text handled the way saved files and the window expect it: case folding, word splitting, rounding,
//! and what failed in words for people.

use std::error::Error;
use std::io;

pub const IN_THE_LOGS: &str = "What went wrong is in Skryb's logs. You can open them in Settings.";
const DISK_FULL: &str = "The disk is full. Free up some space, then try again.";
const IN_USE: &str = "Another program is using the file. Close that program, then try again.";
const NOT_THERE: &str =
    "That file or folder isn't there. It may have been moved or deleted, or its drive is unplugged.";
const REFUSED: &str =
    "Windows won't let Skryb use that file or folder. Close any program that has it open, or pick another folder.";
const NO_MEMORY: &str = "There isn't enough memory. Close a few programs, then try again.";
const NO_GRAPHICS_MEMORY: &str =
    "There isn't enough graphics memory. Close a game or another program that uses it, then try again.";
const PART_MISSING: &str = "Part of Skryb is missing. Install Skryb again to get it back.";

/// Text with every difference of case removed, for comparing.
pub fn fold(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    let mut folded = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            'ı' => folded.push(c),
            'ẞ' => folded.push_str("ss"),
            _ if c.is_ascii() => folded.push(c.to_ascii_lowercase()),
            _ => folded.extend(c.to_uppercase().flat_map(char::to_lowercase)),
        }
    }
    folded
}

/// Whitespace, and the four separators U+001C to U+001F.
fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

pub fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

pub fn split_words(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_space).filter(|word| !word.is_empty())
}

/// `value` with `places` decimals, a tie going to the even digit.
pub fn rounded(value: f64, places: usize) -> f64 {
    format!("{value:.places$}").parse().unwrap_or(value)
}

/// Why `error` came about and what to do about it, to follow what failed.
///
/// Skryb's own errors are whole sentences and stay as they are. The text of any other goes to the log.
pub fn in_words(error: &(dyn Error + 'static)) -> String {
    let mut cur: Option<&(dyn Error + 'static)> = Some(error);
    let mut depth = 0usize;
    while let Some(err) = cur
        && depth < 10
    {
        if let Some(io_error) = err.downcast_ref::<io::Error>()
            && let Some(said) = said_of_io(io_error)
        {
            return said_or_logs(Some(said), &error.to_string());
        }
        cur = err.source();
        depth += 1;
    }

    let mut cur: Option<&(dyn Error + 'static)> = Some(error);
    let mut depth = 0usize;
    while let Some(err) = cur
        && depth < 10
    {
        if let Some(said) = said_of_text(&err.to_string()) {
            return said_or_logs(Some(said), &error.to_string());
        }
        cur = err.source();
        depth += 1;
    }

    said_or_logs(None, &error.to_string())
}

/// The same for an error that only left its text.
pub fn text_in_words(text: &str) -> String {
    said_or_logs(said_of_text(text), text)
}

fn said_or_logs(said: Option<String>, text: &str) -> String {
    match said {
        Some(said) => {
            if said != text {
                log::warn!("{said} It was {text}");
            }
            said
        }
        None => {
            log::warn!("No words for this error: {text}");
            IN_THE_LOGS.to_owned()
        }
    }
}

fn said_of_io(error: &io::Error) -> Option<String> {
    let by_number = error.raw_os_error().and_then(|code| match code {
        39 | 112 => Some(DISK_FULL),
        32 | 33 | 1224 => Some(IN_USE),
        21 | 59 | 64 | 1117 | 1167 => Some(NOT_THERE),
        8 | 14 | 1455 => Some(NO_MEMORY),
        _ => None,
    });
    if let Some(said) = by_number {
        return Some(said.to_owned());
    }
    if error.raw_os_error().is_none()
        && let Some(said) = said_of_text(&error.to_string())
    {
        return Some(said);
    }
    match error.kind() {
        io::ErrorKind::NotFound => Some(NOT_THERE.to_owned()),
        io::ErrorKind::PermissionDenied => Some(REFUSED.to_owned()),
        io::ErrorKind::StorageFull => Some(DISK_FULL.to_owned()),
        io::ErrorKind::OutOfMemory => Some(NO_MEMORY.to_owned()),
        _ => None,
    }
}

fn said_of_text(text: &str) -> Option<String> {
    let lower = text.to_lowercase();
    let says = |parts: &[&str]| parts.iter().any(|part| lower.contains(part));
    if says(&["part of skryb is missing (", "could not find module '"]) {
        return Some(PART_MISSING.to_owned());
    }
    if says(&["not enough memory", "bad allocation", "os error 1455"]) {
        return Some(NO_MEMORY.to_owned());
    }
    if says(&["out of memory"]) {
        return Some(NO_GRAPHICS_MEMORY.to_owned());
    }
    // An error that passes on what another one said has a colon before it. No sentence for people has one.
    let is_a_sentence = text.ends_with('.') && !text.contains(": ") && !text.contains('\n');
    is_a_sentence.then(|| text.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_that_differ_only_in_case_fold_to_the_same_text_in_any_script() {
        for (one, other) in [
            ("CAFÉ WITH AÏSHA", "Café with Aïsha"),
            ("STRASSE", "straße"),
            ("ΟΔΟΣ", "οδος"),
            ("οδος", "οδοσ"),
            ("ﬁne", "FINE"),
            ("ẞ", "ss"),
        ] {
            assert_eq!(fold(one), fold(other), "{one} / {other}");
        }
        assert_ne!(fold("ılık"), fold("ilik"));
        assert_eq!(fold(""), "");
    }

    #[test]
    fn words_split_on_every_kind_of_space() {
        let words: Vec<_> = split_words(" one\u{a0}two\u{3000}three\n\u{1f}four ").collect();
        assert_eq!(words, ["one", "two", "three", "four"]);
        assert_eq!(strip("\u{1c} hi \u{2003}"), "hi");
    }

    #[test]
    fn a_tie_rounds_to_the_even_digit() {
        assert_eq!(rounded(0.25, 1), 0.2);
        assert_eq!(rounded(0.35, 1), 0.3);
        assert_eq!(rounded(2.675, 2), 2.67);
        assert_eq!(rounded(1234.05, 1), 1234.0);
    }

    #[test]
    fn a_failure_is_told_in_words_a_person_can_act_on() {
        for (code, said) in [
            (112, DISK_FULL),
            (32, IN_USE),
            (2, NOT_THERE),
            (3, NOT_THERE),
            (5, REFUSED),
            (1455, NO_MEMORY),
            (1784, IN_THE_LOGS),
        ] {
            assert_eq!(in_words(&io::Error::from_raw_os_error(code)), said);
        }
        assert_eq!(text_in_words("CUDA out of memory"), NO_GRAPHICS_MEMORY);
        assert_eq!(text_in_words("The engine is still loading."), "The engine is still loading.");
        assert_eq!(text_in_words("load failed: bad magic."), IN_THE_LOGS);
        assert_eq!(text_in_words("KeyError 7"), IN_THE_LOGS);
    }

    #[test]
    fn in_words_walks_error_source_chain_to_translate_wrapped_io_errors() {
        #[derive(Debug)]
        struct Wrapper(io::Error);
        impl std::fmt::Display for Wrapper {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "outer failure: {}", self.0)
            }
        }
        impl Error for Wrapper {
            fn source(&self) -> Option<&(dyn Error + 'static)> {
                Some(&self.0)
            }
        }
        let wrapped = Wrapper(io::Error::from_raw_os_error(112));
        assert_eq!(in_words(&wrapped), DISK_FULL);
        let locked = Wrapper(io::Error::from_raw_os_error(32));
        assert_eq!(in_words(&locked), IN_USE);
    }
}
