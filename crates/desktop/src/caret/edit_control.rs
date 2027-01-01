//! Asks a classic edit control for the text around its caret.
//!
//! `EDIT` and `RichEdit` windows answer these messages themselves, which reaches controls that
//! publish no text to UI Automation; WinForms' `TextBox` is the one that matters.

use log::debug;
use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::UI::Controls::EM_GETSEL;
use windows::Win32::UI::WindowsAndMessaging::{
    ES_PASSWORD, FindWindowExW, GA_ROOT, GUI_INMENUMODE, GUI_POPUPMENUMODE, GUITHREADINFO, GWL_STYLE, GetAncestor,
    GetClassNameW, GetDesktopWindow, GetForegroundWindow, GetGUIThreadInfo, GetWindowLongW, GetWindowThreadProcessId,
    SMTO_ABORTIFHUNG, SMTO_BLOCK, SendMessageTimeoutW, WM_GETTEXT, WM_GETTEXTLENGTH,
};
use windows::core::PCWSTR;

use super::{Caret, CaretText};
use crate::paste::CONTEXT_CHARS;
use crate::win::{from_wide, wide};

const ANSWER_LIMIT_MS: u32 = 200;

/// The caret in the control with the focus.
pub(super) fn read() -> Caret {
    let Some((control, class)) = focus() else {
        return Caret::Nothing;
    };
    if hides_letters(control) {
        return Caret::PasswordBox;
    }
    let Some((selection, text)) = selection(control).zip(text(control)) else {
        debug!("The edit control did not answer.");
        return Caret::Nothing;
    };
    let caret = around(selection, text, class.contains("RICHEDIT"));
    debug!("Edit control context: {caret}");
    caret
}

pub(super) fn focus_hides_letters() -> bool {
    focus().is_some_and(|(control, _)| hides_letters(control))
}

/// The edit control with the focus, and its class in capitals. Any other window answers a request for its text with its
/// title.
fn focus() -> Option<(HWND, String)> {
    let control = gui_state().map(|state| state.hwndFocus).filter(|control| !control.is_invalid())?;
    let class = class_name(control).to_uppercase();
    class.contains("EDIT").then_some((control, class))
}

fn hides_letters(control: HWND) -> bool {
    // SAFETY: a plain question.
    let style = unsafe { GetWindowLongW(control, GWL_STYLE) };
    style & ES_PASSWORD != 0
}

/// Whether the program in front shows a system caret, the classic sign of a text field.
pub(super) fn has_system_caret() -> bool {
    gui_state().is_some_and(|state| !state.hwndCaret.is_invalid())
}

/// Whether the foreground app currently has a menu open that would capture keyboard input.
pub fn menu_is_open() -> bool {
    let Some(info) = gui_state() else {
        return false;
    };
    if info.flags.0 & (GUI_INMENUMODE.0 | GUI_POPUPMENUMODE.0) != 0 {
        return true;
    }
    if info.hwndCapture.is_invalid() {
        return false;
    }
    // SAFETY: plain queries on window handles.
    unsafe {
        let holds_mouse = GetAncestor(info.hwndCapture, GA_ROOT);
        !holds_mouse.is_invalid() && holds_mouse != GetForegroundWindow()
    }
}

/// Whether a window directly inside `window` has one of these classes. Not deeper: every window is a
/// descendant of the desktop, so a search there would find any browser that happens to be open.
pub(super) fn has_child_of_class(window: HWND, classes: &[&str]) -> bool {
    // SAFETY: plain questions; the names outlive the calls.
    unsafe {
        window != GetDesktopWindow()
            && classes.iter().any(|class| {
                let class = wide(class);
                FindWindowExW(Some(window), None, PCWSTR(class.as_ptr()), None).is_ok_and(|child| !child.is_invalid())
            })
    }
}

/// `selection` counts UTF-16 units, as Windows does. RichEdit counts a paragraph break as one
/// character, a lone CR, while its text spells it CRLF.
fn around((start, end): (u32, u32), mut text: Vec<u16>, is_rich: bool) -> Caret {
    const CR: u16 = 0x0D;
    const LF: u16 = 0x0A;
    if is_rich {
        let mut previous = 0;
        text.retain(|&unit| std::mem::replace(&mut previous, unit) != CR || unit != LF);
    }
    let start = (start as usize).min(text.len());
    let end = (end as usize).clamp(start, text.len());
    let before = from_units(&text[start.saturating_sub(2 * CONTEXT_CHARS)..start]);
    let skipped = before.chars().count().saturating_sub(CONTEXT_CHARS);
    Caret::from(CaretText {
        before: before.chars().skip(skipped).collect(),
        selected: from_units(&text[start..end]),
        after: from_units(&text[end..text.len().min(end + 2 * CONTEXT_CHARS)]).chars().take(CONTEXT_CHARS).collect(),
    })
}

fn from_units(units: &[u16]) -> String {
    String::from_utf16_lossy(units)
}

fn gui_state() -> Option<GUITHREADINFO> {
    let mut state = GUITHREADINFO { cbSize: size_of::<GUITHREADINFO>() as u32, ..Default::default() };
    // SAFETY: `state` says how large it is.
    unsafe { GetGUIThreadInfo(GetWindowThreadProcessId(GetForegroundWindow(), None), &mut state) }.ok()?;
    Some(state)
}

fn class_name(window: HWND) -> String {
    let mut name = [0u16; 256];
    // SAFETY: the buffer knows its own length.
    unsafe { GetClassNameW(window, &mut name) };
    from_wide(&name)
}

fn selection(control: HWND) -> Option<(u32, u32)> {
    let (mut start, mut end) = (0u32, 0u32);
    ask(control, EM_GETSEL, (&raw mut start).expose_provenance(), (&raw mut end).expose_provenance())?;
    Some((start, end))
}

fn text(control: HWND) -> Option<Vec<u16>> {
    let length = ask(control, WM_GETTEXTLENGTH, 0, 0)?;
    let mut text = vec![0u16; length + 1];
    ask(control, WM_GETTEXT, text.len(), text.as_mut_ptr().expose_provenance())?;
    let end = text.iter().position(|&unit| unit == 0).unwrap_or(text.len());
    text.truncate(end);
    Some(text)
}

fn ask(control: HWND, message: u32, wparam: usize, lparam: usize) -> Option<usize> {
    let mut answer = 0;
    // SAFETY: Windows copies the buffers named in these messages between the two programs, and both
    // outlive the call.
    let answered = unsafe {
        SendMessageTimeoutW(
            control,
            message,
            WPARAM(wparam),
            LPARAM(lparam as isize),
            SMTO_BLOCK | SMTO_ABORTIFHUNG,
            ANSWER_LIMIT_MS,
            Some(&mut answer),
        )
    };
    (answered.0 != 0).then_some(answer)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str, start: u32, end: u32, is_rich: bool) -> (String, String, String) {
        match around((start, end), text.encode_utf16().collect(), is_rich) {
            Caret::Text(CaretText { before, selected, after }) => (before, selected, after),
            other => panic!("{other:?}"),
        }
    }

    fn parts(before: &str, selected: &str, after: &str) -> (String, String, String) {
        (before.into(), selected.into(), after.into())
    }

    #[test]
    fn the_text_is_split_around_the_selection() {
        assert_eq!(read("Hello there, world", 6, 11, false), parts("Hello ", "there", ", world"));
        assert_eq!(read("Hello", 5, 5, false), parts("Hello", "", ""));
        assert_eq!(read("Hello", 90, 99, false), parts("Hello", "", ""));
        assert_eq!(around((0, 0), vec![], false), Caret::Nothing);
        let long = "é".repeat(5000);
        assert_eq!(read(&long, 2500, 2500, false), parts(&"é".repeat(40), "", &"é".repeat(40)));
    }

    #[test]
    fn emoji_before_the_caret_do_not_put_it_in_the_wrong_place() {
        assert_eq!(read("😀😀 ok then", 5, 7, false), parts("😀😀 ", "ok", " then"));
        let long = "😀".repeat(300);
        assert_eq!(read(&long, 300, 300, false), parts(&"😀".repeat(40), "", &"😀".repeat(40)));
    }

    #[test]
    fn a_rich_edit_counts_a_paragraph_break_as_one_character() {
        let text = "One.\r\nTwo.\r\nThree";
        assert_eq!(read(text, 10, 15, true), parts("One.\rTwo.\r", "Three", ""));
        assert_eq!(read(text, 12, 17, false), parts("One.\r\nTwo.\r\n", "Three", ""));
        assert_eq!(read("a\r\r\nb", 3, 3, true), parts("a\r\r", "", "b"));
    }
}
