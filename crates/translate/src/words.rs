//! Plain-language error wording and Unicode whitespace helpers.

use std::io;

pub const IN_THE_LOGS: &str = "What went wrong is in Skryb's logs. You can open them in Settings.";
const DISK_FULL: &str = "The disk is full. Free up some space, then try again.";
const IN_USE: &str = "Another program is using the file. Close that program, then try again.";
const NOT_THERE: &str =
    "That file or folder isn't there. It may have been moved or deleted, or its drive is unplugged.";
const REFUSED: &str =
    "Windows won't let Skryb use that file or folder. Close any program that has it open, or pick another folder.";
const NO_MEMORY: &str = "There isn't enough memory. Close a few programs, then try again.";

/// Whitespace, including ASCII file/group/record/unit separators U+001C..U+001F.
pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// Split text into whitespace-delimited words, matching Python's `str.split()`.
pub(crate) fn split_words(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_space).filter(|word| !word.is_empty())
}

/// Collapse runs of whitespace to single ASCII spaces and trim ends.
pub(crate) fn collapse_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (index, word) in split_words(text).enumerate() {
        if index > 0 {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

/// Translate an OS error into a plain sentence explaining what to do.
pub(crate) fn in_words(error: &io::Error) -> String {
    let said = match error.raw_os_error() {
        Some(39 | 112) => Some(DISK_FULL),
        Some(32 | 33 | 1224) => Some(IN_USE),
        Some(21 | 59 | 64 | 1117 | 1167) => Some(NOT_THERE),
        Some(8 | 14 | 1455) => Some(NO_MEMORY),
        _ => match error.kind() {
            io::ErrorKind::NotFound => Some(NOT_THERE),
            io::ErrorKind::PermissionDenied => Some(REFUSED),
            io::ErrorKind::StorageFull => Some(DISK_FULL),
            io::ErrorKind::OutOfMemory => Some(NO_MEMORY),
            _ => None,
        },
    };
    match said {
        Some(sentence) => {
            log::warn!("{sentence} It was {error}");
            sentence.to_owned()
        }
        None => {
            log::warn!("No words for this error: {error}");
            IN_THE_LOGS.to_owned()
        }
    }
}
