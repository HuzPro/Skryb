//! Reads the text around the caret in the window in front.
//!
//! Read-only throughout: no window is activated and no input is sent, so asking can never disturb
//! what the user is typing into.

mod automation;
mod edit_control;
pub mod last_box;
mod range;
mod reader;

use std::fmt;
use std::thread;

use log::debug;

pub use edit_control::menu_is_open;
pub use last_box::{BoxLooks, Focus, LastTextBox};
use reader::BEFORE_READING_AGAIN;
pub use reader::CaretReader;

/// The text on each side of the caret, no more than 40 characters each, and what is selected.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CaretText {
    pub before: String,
    pub selected: String,
    pub after: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Caret {
    Text(CaretText),
    /// The box can't be read, or is empty.
    Nothing,
    /// What is selected lies outside the box with the focus.
    OutsideField,
    /// It hides its letters: never read, and what is dictated into it is not kept.
    PasswordBox,
}

impl From<CaretText> for Caret {
    fn from(text: CaretText) -> Self {
        if text == CaretText::default() { Self::Nothing } else { Self::Text(text) }
    }
}

/// How much was read, for the log. Never the text itself.
impl fmt::Display for Caret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(CaretText { before, selected, after }) => {
                let count = |text: &str| text.chars().count();
                let (before, selected, after) = (count(before), count(selected), count(after));
                write!(f, "{before} characters before, {selected} selected, {after} after")
            }
            Self::Nothing => f.write_str("nothing"),
            Self::OutsideField => f.write_str("the selection lies outside the field"),
            Self::PasswordBox => f.write_str("a password box"),
        }
    }
}

/// The text around the caret as the box with the focus tells it.
///
/// UI Automation reaches every modern framework; what it can't see, the edit control itself may say.
pub fn read() -> Caret {
    let found = automation::read().unwrap_or_else(|error| {
        debug!("Reading the caret context failed: {error}");
        Caret::Nothing
    });
    if matches!(found, Caret::Text(_) | Caret::PasswordBox) {
        return found;
    }
    match edit_control::read() {
        Caret::Nothing => found,
        fallback => fallback,
    }
}

/// Whether the box with the focus hides its letters. One that doesn't say counts as one that does: what may be a
/// password is kept nowhere.
pub fn may_be_password_box() -> bool {
    let ask = || {
        automation::focus_hides_letters().unwrap_or_else(|error| {
            debug!("UI Automation could not say whether the focus is a password box: {error}");
            None
        })
    };
    edit_control::focus_hides_letters() || hides_letters(ask, || thread::sleep(BEFORE_READING_AGAIN))
}

/// Asks once more where nobody knew: a web view only starts to describe its page when it is asked.
fn hides_letters(mut ask: impl FnMut() -> Option<bool>, wait: impl FnOnce()) -> bool {
    ask()
        .or_else(|| {
            wait();
            ask()
        })
        .unwrap_or(true)
}

/// Whether the keyboard focus is somewhere text can be pasted.
///
/// A system caret answers first and cheaply. When nobody can answer the paste goes ahead: an app
/// that can't be read must not lose a dictation. `in_skryb` says Skryb's own window is in front.
pub fn text_field_focused(in_skryb: bool) -> bool {
    edit_control::has_system_caret()
        || automation::focus_takes_text(in_skryb).unwrap_or_else(|error| {
            debug!("UI Automation could not describe the focus: {error}");
            true
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_box_that_does_not_say_what_it_is_even_when_asked_again_counts_as_a_password_box() {
        for (answers, hides, waits) in [
            ([Some(true), None], true, 0),
            ([Some(false), None], false, 0),
            ([None, Some(false)], false, 1),
            ([None, Some(true)], true, 1),
            ([None, None], true, 1),
        ] {
            let (mut answer, mut waited) = (answers.into_iter(), 0);
            assert_eq!(hides_letters(|| answer.next().flatten(), || waited += 1), hides, "{answers:?}");
            assert_eq!(waited, waits, "{answers:?}");
        }
    }
}
