//! Shortcuts as they are saved, shown and checked. Listening for them is the app's work.

use serde::Serialize;
use serde_json::{Value, json};

use crate::config::Data;
use crate::names::named;

const LEFT_CTRL: u16 = 0xA2;
const RIGHT_CTRL: u16 = 0xA3;
const LEFT_ALT: u16 = 0xA4;
const RIGHT_ALT: u16 = 0xA5;
const LEFT_SHIFT: u16 = 0xA0;
const RIGHT_SHIFT: u16 = 0xA1;
const LEFT_WIN: u16 = 0x5B;
const RIGHT_WIN: u16 = 0x5C;
const SPACE: u16 = 0x20;
const F1: u16 = 0x70;

/// Keys by the name they are saved under, but for letters, digits and F1 to F24.
/// A modifier without a side is the left one.
const KEYS: [(&str, u16); 26] = [
    ("ctrl", LEFT_CTRL),
    ("ctrl_l", LEFT_CTRL),
    ("ctrl_r", RIGHT_CTRL),
    ("alt", LEFT_ALT),
    ("alt_l", LEFT_ALT),
    ("alt_r", RIGHT_ALT),
    ("shift", LEFT_SHIFT),
    ("shift_l", LEFT_SHIFT),
    ("shift_r", RIGHT_SHIFT),
    ("cmd", LEFT_WIN),
    ("cmd_r", RIGHT_WIN),
    ("space", SPACE),
    ("mouse_middle", 0x04),
    ("mouse4", 0x05),
    ("mouse5", 0x06),
    ("semicolon", 0xBA),
    ("equals", 0xBB),
    ("comma", 0xBC),
    ("minus", 0xBD),
    ("period", 0xBE),
    ("slash", 0xBF),
    ("backtick", 0xC0),
    ("bracket_left", 0xDB),
    ("backslash", 0xDC),
    ("bracket_right", 0xDD),
    ("quote", 0xDE),
];

/// What a key cap reads where that isn't the key's own name.
const CAPS: [(&str, &str); 15] = [
    ("cmd", "Win"),
    ("mouse_middle", "Middle mouse"),
    ("mouse4", "Mouse 4"),
    ("mouse5", "Mouse 5"),
    ("semicolon", ";"),
    ("equals", "="),
    ("comma", ","),
    ("minus", "-"),
    ("period", "."),
    ("slash", "/"),
    ("backtick", "`"),
    ("bracket_left", "["),
    ("backslash", "\\"),
    ("bracket_right", "]"),
    ("quote", "'"),
];

named! {
    pub enum Mode { Toggle = "toggle", Hold = "hold", Press = "press" }
}

named! {
    pub enum Action {
        Dictate = "dictate",
        PasteLast = "paste_last",
        CopyLast = "copy_last",
        UndoLast = "undo_last",
        RestoreRaw = "restore_raw",
        ToggleMeeting = "toggle_meeting",
    }
}

/// One shortcut: the keys as typed, how it fires, what it does.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Binding {
    pub keys: String,
    pub mode: Mode,
    pub action: Action,
}

impl Binding {
    /// A shortcut whose mode is one `action` can have: only dictating can be held or toggled.
    pub fn new(keys: impl Into<String>, mode: &str, action: Action) -> Self {
        let mode = match action {
            Action::Dictate if mode == Mode::Hold.name() => Mode::Hold,
            Action::Dictate => Mode::Toggle,
            _ => Mode::Press,
        };
        Self { keys: keys.into(), mode, action }
    }
}

/// The virtual-key codes in `combo`, or the name of the first key there is none for.
pub fn key_codes(combo: &str) -> Result<Vec<u16>, String> {
    combo.to_lowercase().split('+').map(|part| key_code(part.trim())).collect()
}

fn key_code(name: &str) -> Result<u16, String> {
    if let [key @ (b'a'..=b'z' | b'0'..=b'9')] = name.as_bytes() {
        return Ok(u16::from(key.to_ascii_uppercase()));
    }
    if let Some((_, code)) = KEYS.iter().find(|(key, _)| *key == name) {
        return Ok(*code);
    }
    let function_key = name.strip_prefix('f').filter(|number| !number.starts_with(['0', '+']));
    match function_key.and_then(|number| number.parse::<u16>().ok()) {
        Some(number @ 1..=24) => Ok(F1 + number - 1),
        _ => Err(name.to_owned()),
    }
}

pub fn is_modifier(code: u16) -> bool {
    matches!(code, LEFT_SHIFT..=RIGHT_ALT | LEFT_WIN | RIGHT_WIN)
}

fn is_for_typing(code: u16) -> bool {
    matches!(code, SPACE | 0x30..=0x39 | 0x41..=0x5A)
}

/// `"ctrl_r+shift+m"` as the key caps read: `"Right Ctrl + Shift + M"`.
pub fn shown(combo: &str) -> String {
    let caps: Vec<String> =
        combo.split('+').map(str::trim).filter(|part| !part.is_empty()).map(|part| cap(&part.to_lowercase())).collect();
    caps.join(" + ")
}

fn cap(key: &str) -> String {
    if let Some((name @ ("ctrl" | "alt" | "shift" | "cmd"), side @ ("l" | "r"))) = key.rsplit_once('_') {
        return format!("{} {}", if side == "l" { "Left" } else { "Right" }, cap(name));
    }
    if let Some((_, cap)) = CAPS.iter().find(|(name, _)| *name == key) {
        return (*cap).to_owned();
    }
    let mut letters = key.chars();
    letters.next().map(|first| first.to_uppercase().chain(letters).collect()).unwrap_or_default()
}

/// The shortcuts in the settings, without any that cannot work.
pub fn from_config(data: &Data) -> Vec<Binding> {
    let Some(Value::Array(rows)) = data.get("hotkey.bindings") else {
        log::warn!("hotkey.bindings is not a list; no shortcuts are active.");
        return Vec::new();
    };
    rows.iter().filter_map(from_row).collect()
}

fn from_row(row: &Value) -> Option<Binding> {
    let keys = row.get("keys")?.as_str().filter(|keys| !keys.trim().is_empty())?;
    let Some(action) = row.get("action").and_then(Value::as_str).and_then(Action::from_name) else {
        log::warn!("Ignoring shortcut {keys:?}: unknown action.");
        return None;
    };
    if let Err(unknown) = key_codes(keys) {
        log::warn!("Ignoring shortcut {keys:?}: Unknown key: {unknown}.");
        return None;
    }
    Some(Binding::new(keys, row.get("mode").and_then(Value::as_str).unwrap_or_default(), action))
}

/// Why these shortcuts cannot be saved together, unless every one can fire on its own.
pub fn check(bindings: &[Binding]) -> Result<(), String> {
    if !bindings.iter().any(|binding| binding.action == Action::Dictate) {
        return Err("You need at least one shortcut for dictating.".into());
    }
    let codes = bindings.iter().map(codes_that_work_alone).collect::<Result<Vec<_>, _>>()?;
    for (one, first) in codes.iter().enumerate() {
        for (other, second) in codes.iter().enumerate().filter(|(other, _)| *other != one) {
            let (first_shown, second_shown) = (shown(&bindings[one].keys), shown(&bindings[other].keys));
            if first.len() == second.len() && first.iter().all(|code| second.contains(code)) {
                return Err(format!("You've used {second_shown} twice. Pick different keys for one of them."));
            }
            if fires_while_pressing(first, second) {
                return Err(format!("Pressing {second_shown} would also trigger {first_shown}. Change one of them."));
            }
        }
    }
    Ok(())
}

fn codes_that_work_alone(binding: &Binding) -> Result<Vec<u16>, String> {
    let shown = shown(&binding.keys);
    let codes =
        key_codes(&binding.keys).map_err(|unknown| format!("{shown} can't be a shortcut. Unknown key: {unknown}."))?;
    match codes[..] {
        [code] if is_modifier(code) => {
            Err(format!("{shown} needs another key with it. On its own it would go off every time you press it."))
        }
        [code] if is_for_typing(code) => {
            Err(format!("{shown} on its own would stop you typing it. Add Ctrl, Alt, Shift or Win."))
        }
        _ if codes.iter().enumerate().any(|(at, code)| codes[..at].contains(code)) => {
            Err(format!("{shown} has the same key in it twice."))
        }
        _ => Ok(codes),
    }
}

/// Whether pressing the keys of `other` in order completes `combo`, whose leading modifiers may come in any order.
fn fires_while_pressing(combo: &[u16], other: &[u16]) -> bool {
    let modifiers = combo.iter().take_while(|code| is_modifier(**code)).count();
    let mut held: Vec<u16> = Vec::new();
    for code in other {
        if held.contains(code) {
            continue;
        }
        let expected = if held.len() < modifiers { &combo[..modifiers] } else { &combo[held.len()..=held.len()] };
        if !expected.contains(code) {
            held.clear();
            continue;
        }
        held.push(*code);
        if held.len() == combo.len() {
            return true;
        }
    }
    false
}

/// Turn a single `hotkey.combination` and `hotkey.mode` into `hotkey.bindings`. True when something changed.
///
/// The old pair wins over bindings that are still the default, which loading an old file fills in beside it.
pub(crate) fn fold_single_hotkey(data: &mut Data) -> bool {
    if data.get("hotkey.combination").is_none() && data.get("hotkey.mode").is_none() {
        return false;
    }
    let defaults = Data::defaults();
    if data.get("hotkey.bindings").is_none_or(|rows| Some(rows) == defaults.get("hotkey.bindings")) {
        let combination = data.text("hotkey.combination").filter(|keys| !keys.is_empty()).unwrap_or("ctrl+alt+m");
        let mode = if data.text("hotkey.mode") == Some("push_to_talk") { Mode::Hold } else { Mode::Toggle };
        let row = json!([{"keys": combination, "mode": mode, "action": Action::Dictate}]);
        data.set("hotkey.bindings", row);
    }
    data.remove("hotkey", "combination");
    data.remove("hotkey", "mode");
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dictate(keys: &str) -> Binding {
        Binding::new(keys, "toggle", Action::Dictate)
    }

    fn paste(keys: &str) -> Binding {
        Binding::new(keys, "toggle", Action::PasteLast)
    }

    #[test]
    fn shortcuts_that_cannot_work_are_refused_with_the_reason() {
        for (bindings, reason) in [
            (vec![paste("ctrl+alt+v")], "You need at least one shortcut for dictating."),
            (vec![], "You need at least one shortcut for dictating."),
            (
                vec![dictate("ctrl")],
                "Ctrl needs another key with it. On its own it would go off every time you press it.",
            ),
            (vec![dictate("m")], "M on its own would stop you typing it. Add Ctrl, Alt, Shift or Win."),
            (vec![dictate("space")], "Space on its own would stop you typing it. Add Ctrl, Alt, Shift or Win."),
            (vec![dictate("ctrl+ctrl_l+m")], "Ctrl + Left Ctrl + M has the same key in it twice."),
            (vec![dictate("ctrl+ñ")], "Ctrl + Ñ can't be a shortcut. Unknown key: ñ."),
            (vec![dictate("ctrl++m")], "Ctrl + M can't be a shortcut. Unknown key: ."),
            (
                vec![dictate("ctrl+alt+m"), paste("alt+ctrl+m")],
                "You've used Alt + Ctrl + M twice. Pick different keys for one of them.",
            ),
            (
                vec![dictate("ctrl+m"), paste("shift+ctrl+m")],
                "Pressing Shift + Ctrl + M would also trigger Ctrl + M. Change one of them.",
            ),
            (
                vec![paste("shift+cmd+mouse4"), dictate("cmd+shift")],
                "Pressing Shift + Win + Mouse 4 would also trigger Win + Shift. Change one of them.",
            ),
        ] {
            assert_eq!(check(&bindings), Err(reason.to_owned()));
        }
    }

    #[test]
    fn shortcuts_that_work_together_pass() {
        let together = [
            dictate("ctrl+alt+m"),
            Binding::new("mouse5", "hold", Action::Dictate),
            dictate("ctrl_r+shift"),
            paste("f13"),
            paste("ctrl+shift+m"),
            paste("ctrl+m+k"),
        ];
        assert_eq!(check(&together), Ok(()));
    }

    #[test]
    fn a_shortcut_reads_as_the_key_caps_do() {
        for (combo, caps) in [
            ("ctrl_r+shift+m", "Right Ctrl + Shift + M"),
            ("cmd+semicolon", "Win + ;"),
            ("cmd_r+f24", "Right Win + F24"),
            (" ALT_L + mouse_middle", "Left Alt + Middle mouse"),
            ("", ""),
        ] {
            assert_eq!(shown(combo), caps);
        }
    }

    #[test]
    fn only_dictating_can_be_held() {
        assert_eq!(Binding::new("f1", "hold", Action::Dictate).mode, Mode::Hold);
        assert_eq!(Binding::new("f1", "press", Action::Dictate).mode, Mode::Toggle);
        assert_eq!(Binding::new("f1", "hold", Action::UndoLast).mode, Mode::Press);
    }

    #[test]
    fn saved_shortcuts_that_cannot_work_are_left_out() {
        let mut data = Data::default();
        data.set(
            "hotkey.bindings",
            json!([
                {"keys": "ctrl+alt+m", "mode": "hold", "action": "dictate"},
                {"keys": "ctrl+alt+m", "mode": "hold", "action": "sing"},
                {"keys": "ctrl+pause", "mode": "hold", "action": "dictate"},
                {"keys": "  ", "mode": "hold", "action": "dictate"},
                "ctrl+m",
                {"keys": "f8", "action": "copy_last"},
            ]),
        );
        let expected = [Binding::new("ctrl+alt+m", "hold", Action::Dictate), Binding::new("f8", "", Action::CopyLast)];
        assert_eq!(from_config(&data), expected);
        data.set("hotkey.bindings", "ctrl+m");
        assert_eq!(from_config(&data), []);
    }
}
