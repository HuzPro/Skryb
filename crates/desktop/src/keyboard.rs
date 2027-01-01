//! Sends keys to the window in front.

use skryb_core::settings::PasteMethod;
use windows::Win32::Foundation::{ERROR_ACCESS_DENIED, LPARAM, WPARAM};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBD_EVENT_FLAGS, KEYBDINPUT, KEYEVENTF_EXTENDEDKEY,
    KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, SendInput, VIRTUAL_KEY,
};
use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, PostMessageW, RegisterWindowMessageW};
use windows::core::w;

use crate::hotkeys::keys::{MODIFIER_VKS, VK_LWIN, VK_RCONTROL, VK_RMENU, VK_RWIN, Vk};

/// Marks what Skryb sends, so its own shortcut hook leaves it alone. The "injected" flag wouldn't
/// do: AutoHotkey, PowerToys and the on-screen keyboard set it too.
pub const INPUT_TAG: usize = 0x5632_5458;

const VK_BACK: Vk = 0x08;
const VK_TAB: Vk = 0x09;
const VK_RETURN: Vk = 0x0D;
const VK_SHIFT: Vk = 0x10;
const VK_CONTROL: Vk = 0x11;
const VK_ESCAPE: Vk = 0x1B;
const VK_INSERT: Vk = 0x2D;
const VK_V: Vk = b'V';
/// Reserved to mean "no key": apps ignore it, yet it still counts as a key pressed between a Win or
/// Alt press and its release.
const VK_NONE: Vk = 0xFF;

/// Characters sent in one go: small enough that a long dictation lets other input in between.
const CHUNK_UNITS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stroke {
    Down(Vk),
    Up(Vk),
    UnitDown(u16),
    UnitUp(u16),
}

const MENU_MASK: [Stroke; 2] = [Stroke::Down(VK_NONE), Stroke::Up(VK_NONE)];

pub(crate) fn send_paste(method: PasteMethod, text: &str) -> Result<(), String> {
    let keys: &[Vk] = match method {
        PasteMethod::CtrlV => &[VK_CONTROL, VK_V],
        PasteMethod::CtrlShiftV => &[VK_CONTROL, VK_SHIFT, VK_V],
        PasteMethod::ShiftInsert => &[VK_SHIFT, VK_INSERT],
        PasteMethod::Type => {
            for batch in typed(text) {
                send_bare(&batch, "typed")?;
            }
            return Ok(());
        }
    };
    let mut strokes = Vec::with_capacity(2 * keys.len());
    press_together(keys, &mut strokes);
    send_bare(&strokes, "paste")
}

pub(crate) fn send_backspaces(count: usize) -> Result<(), String> {
    let batch = [Stroke::Down(VK_BACK), Stroke::Up(VK_BACK)].repeat(count.min(CHUNK_UNITS));
    let mut left = count;
    while left > 0 {
        let now = left.min(CHUNK_UNITS);
        send_bare(&batch[..2 * now], "backspace")?;
        left -= now;
    }
    Ok(())
}

/// Taps Escape to dismiss an open menu before restoring focus or pasting.
pub fn send_escape() -> Result<(), String> {
    send_bare(&[Stroke::Down(VK_ESCAPE), Stroke::Up(VK_ESCAPE)], "escape")
}

/// Taps a key that does nothing, so releasing a held Win or Alt is not a lone tap that opens the
/// Start menu or the focused app's menu bar.
pub(crate) fn send_menu_mask() -> Result<(), String> {
    send(&MENU_MASK, "menu mask", send_input)
}

/// Whether Windows drops every key Skryb sends to the window in front.
///
/// It does when that program runs above Skryb, as one started with "Run as administrator" does, and
/// `SendInput` reports success all the same. The same rule covers messages, and for those Windows
/// does say so. The message is registered under Skryb's own name, so no program acts on it.
pub fn window_in_front_refuses_keys() -> bool {
    // SAFETY: the message carries nothing, and a window that is gone only makes the call fail.
    unsafe {
        let window = GetForegroundWindow();
        !window.is_invalid()
            && PostMessageW(Some(window), RegisterWindowMessageW(w!("SkrybAsksIfKeysArrive")), WPARAM(0), LPARAM(0))
                .is_err_and(|error| error.code() == ERROR_ACCESS_DENIED.to_hresult())
    }
}

pub(crate) fn is_down(vk: Vk) -> bool {
    // SAFETY: only asks for the state of a key.
    unsafe { GetAsyncKeyState(i32::from(vk)) < 0 }
}

pub(crate) fn any_modifier_down() -> bool {
    MODIFIER_VKS.into_iter().any(is_down)
}

fn typed(text: &str) -> impl Iterator<Item = Vec<Stroke>> {
    let units: Vec<u16> = text.replace("\r\n", "\n").encode_utf16().collect();
    chunk_lengths(&units).into_iter().scan(0, move |from, length| {
        let chunk = &units[*from..*from + length];
        *from += length;
        let mut strokes = Vec::with_capacity(4 * length);
        for &unit in chunk {
            type_unit(unit, &mut strokes);
        }
        Some(strokes)
    })
}

/// A surrogate pair stays in one chunk.
fn chunk_lengths(units: &[u16]) -> Vec<usize> {
    let mut lengths = Vec::with_capacity(units.len() / CHUNK_UNITS + 1);
    let mut from = 0;
    while from < units.len() {
        let mut to = (from + CHUNK_UNITS).min(units.len());
        if to < units.len() && (0xD800..0xDC00).contains(&units[to - 1]) {
            to -= 1;
        }
        lengths.push(to - from);
        from = to;
    }
    lengths
}

/// A line break or tab sent as a character is not the key: a terminal gets no new line and a form
/// stays on its field. With Shift, because Enter alone sends the message in a chat.
fn type_unit(unit: u16, strokes: &mut Vec<Stroke>) {
    match unit {
        0x0A => press_together(&[VK_SHIFT, VK_RETURN], strokes),
        0x09 => press_together(&[VK_TAB], strokes),
        _ => strokes.extend([Stroke::UnitDown(unit), Stroke::UnitUp(unit)]),
    }
}

fn press_together(keys: &[Vk], strokes: &mut Vec<Stroke>) {
    strokes.extend(keys.iter().map(|&vk| Stroke::Down(vk)));
    strokes.extend(keys.iter().rev().map(|&vk| Stroke::Up(vk)));
}

fn send_bare(strokes: &[Stroke], what: &str) -> Result<(), String> {
    send(&bare(strokes, is_down), what, send_input)
}

/// `strokes` with every modifier up, whatever is still held down.
///
/// A shortcut held too long, or a key Windows wrongly believes is down, would turn Ctrl+V into
/// Ctrl+Alt+V, which most apps ignore. It all goes out as one batch, so a held key repeating can't
/// get in between.
fn bare(strokes: &[Stroke], is_down: impl Fn(Vk) -> bool) -> Vec<Stroke> {
    let mut let_go: Vec<_> = MODIFIER_VKS.into_iter().filter(|&vk| is_down(vk)).map(Stroke::Up).collect();
    if !let_go.is_empty() {
        let_go.splice(0..0, MENU_MASK);
    }
    let_go.extend_from_slice(strokes);
    let_go
}

/// Sends all of `strokes`, going on from where Windows stopped if it takes only some: giving up
/// half-way would leave Ctrl down and turn whatever is typed next into shortcuts.
fn send(strokes: &[Stroke], what: &str, mut accept: impl FnMut(&[INPUT]) -> usize) -> Result<(), String> {
    let inputs: Vec<INPUT> = strokes.iter().map(|&stroke| input(stroke)).collect();
    let mut sent = 0;
    while sent < inputs.len() {
        match accept(&inputs[sent..]) {
            0 => {
                let all = inputs.len();
                return Err(format!("SendInput injected {sent} of {all} {what} key events"));
            }
            accepted => sent += accepted,
        }
    }
    Ok(())
}

fn send_input(inputs: &[INPUT]) -> usize {
    // SAFETY: the size given is that of the entries passed.
    unsafe { SendInput(inputs, size_of::<INPUT>() as i32) as usize }
}

fn input(stroke: Stroke) -> INPUT {
    let (vk, unit, mut flags) = match stroke {
        Stroke::Down(vk) => (vk, 0, KEYBD_EVENT_FLAGS(0)),
        Stroke::Up(vk) => (vk, 0, KEYEVENTF_KEYUP),
        Stroke::UnitDown(unit) => (0, unit, KEYEVENTF_UNICODE),
        Stroke::UnitUp(unit) => (0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP),
    };
    if is_extended(vk) {
        flags |= KEYEVENTF_EXTENDEDKEY;
    }
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VIRTUAL_KEY(vk.into()),
                wScan: unit,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: INPUT_TAG,
            },
        },
    }
}

/// Insert sits on the navigation block; without the extended flag an app reading the scan code sees
/// numpad 0. A right-hand Ctrl or Alt sent without it is taken for the left one.
fn is_extended(vk: Vk) -> bool {
    matches!(vk, VK_INSERT | VK_RCONTROL | VK_RMENU | VK_LWIN | VK_RWIN)
}

#[cfg(test)]
mod tests {
    use super::Stroke::{Down, Up};
    use super::*;
    use crate::hotkeys::keys::{VK_LMENU, VK_RSHIFT};

    fn decoded(inputs: &[INPUT]) -> Vec<(u16, u16, u32)> {
        inputs
            .iter()
            .map(|input| {
                // SAFETY: every input here is a keyboard one.
                let key = unsafe { input.Anonymous.ki };
                assert_eq!(key.dwExtraInfo, INPUT_TAG);
                (key.wVk.0, key.wScan, key.dwFlags.0)
            })
            .collect()
    }

    fn all_sent(strokes: &[Stroke], at_a_time: usize) -> Vec<(u16, u16, u32)> {
        let mut sent = Vec::new();
        send(strokes, "paste", |inputs| {
            let taken = inputs.len().min(at_a_time);
            sent.extend(decoded(&inputs[..taken]));
            taken
        })
        .expect("sent");
        sent
    }

    #[test]
    fn the_rest_of_a_paste_follows_when_windows_takes_only_some_of_it() {
        let mut strokes = Vec::new();
        press_together(&[VK_CONTROL, VK_V], &mut strokes);
        for at_a_time in 1..=4 {
            assert_eq!(all_sent(&strokes, at_a_time), [(0x11, 0, 0), (0x56, 0, 0), (0x56, 0, 2), (0x11, 0, 2)]);
        }
        let mut answers = [1, 0].into_iter();
        assert_eq!(
            send(&strokes, "paste", |_| answers.next().unwrap_or(0)),
            Err("SendInput injected 1 of 4 paste key events".into())
        );
    }

    #[test]
    fn insert_and_the_right_hand_keys_go_out_as_themselves() {
        let strokes = [Down(VK_SHIFT), Down(VK_INSERT), Up(VK_RCONTROL), Up(VK_LMENU)];
        assert_eq!(all_sent(&strokes, 9), [(0x10, 0, 0), (0x2D, 0, 1), (0xA3, 0, 3), (0xA4, 0, 2)]);
    }

    #[test]
    fn held_keys_are_let_go_behind_the_menu_mask_in_the_same_batch() {
        let paste = [Down(VK_V), Up(VK_V)];
        assert_eq!(bare(&paste, |_| false), paste);
        assert_eq!(
            bare(&paste, |vk| matches!(vk, VK_RMENU | VK_RSHIFT | VK_LWIN)),
            [Down(VK_NONE), Up(VK_NONE), Up(VK_LWIN), Up(VK_RSHIFT), Up(VK_RMENU), Down(VK_V), Up(VK_V)]
        );
    }

    #[test]
    fn typing_sends_characters_and_presses_the_keys_for_breaks_and_tabs() {
        let strokes: Vec<_> = typed("é\r\n\t😀").flatten().collect();
        let unit = |unit| [Stroke::UnitDown(unit), Stroke::UnitUp(unit)];
        let expected = [
            &unit(0xE9)[..],
            &[Down(VK_SHIFT), Down(VK_RETURN), Up(VK_RETURN), Up(VK_SHIFT)],
            &[Down(VK_TAB), Up(VK_TAB)],
            &unit(0xD83D),
            &unit(0xDE00),
        ]
        .concat();
        assert_eq!(strokes, expected);
        assert_eq!(typed("").count(), 0);
    }

    #[test]
    fn a_long_text_goes_out_in_chunks_that_never_split_a_character() {
        let text = format!("a{}", "😀".repeat(3000));
        let chunks: Vec<_> = typed(&text).collect();
        assert_eq!(chunks[0].len(), 2 * 63);
        assert!(chunks.iter().all(|chunk| chunk.len() <= 2 * CHUNK_UNITS));
        let units: Vec<u16> = chunks
            .iter()
            .flatten()
            .filter_map(|stroke| match stroke {
                Stroke::UnitDown(unit) => Some(*unit),
                _ => None,
            })
            .collect();
        assert_eq!(String::from_utf16_lossy(&units), text);
    }
}
