//! Keys by their virtual-key code, and the names shortcuts are written with.
//!
//! Windows reports left and right modifiers apart, and so do shortcuts: a plain "ctrl" is the left
//! one. Either side doing for a plain name would fire on AltGr, which is Left Ctrl plus Right Alt.

/// A virtual-key code.
pub type Vk = u8;

pub const VK_LSHIFT: Vk = 0xA0;
pub const VK_RSHIFT: Vk = 0xA1;
pub const VK_LCONTROL: Vk = 0xA2;
pub const VK_RCONTROL: Vk = 0xA3;
pub const VK_LMENU: Vk = 0xA4;
pub const VK_RMENU: Vk = 0xA5;
pub const VK_LWIN: Vk = 0x5B;
pub const VK_RWIN: Vk = 0x5C;
pub const VK_SPACE: Vk = 0x20;
pub const VK_ESCAPE: Vk = 0x1B;
pub const VK_F1: Vk = 0x70;
pub const VK_MBUTTON: Vk = 0x04;
pub const VK_XBUTTON1: Vk = 0x05;
pub const VK_XBUTTON2: Vk = 0x06;

const F_KEYS: [&str; 24] = [
    "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12", "f13", "f14", "f15", "f16", "f17",
    "f18", "f19", "f20", "f21", "f22", "f23", "f24",
];
const LETTERS: &str = "abcdefghijklmnopqrstuvwxyz";
const DIGITS: &str = "0123456789";

const MODIFIERS: [(Vk, &str); 8] = [
    (VK_LCONTROL, "ctrl"),
    (VK_RCONTROL, "ctrl_r"),
    (VK_LMENU, "alt"),
    (VK_RMENU, "alt_r"),
    (VK_LSHIFT, "shift"),
    (VK_RSHIFT, "shift_r"),
    (VK_LWIN, "cmd"),
    (VK_RWIN, "cmd_r"),
];
/// Punctuation goes by what it prints on a US layout; another layout prints something else on the
/// same physical key.
const OTHERS: [(Vk, &str); 15] = [
    (VK_SPACE, "space"),
    (VK_MBUTTON, "mouse_middle"),
    (VK_XBUTTON1, "mouse4"),
    (VK_XBUTTON2, "mouse5"),
    (0xBA, "semicolon"),
    (0xBB, "equals"),
    (0xBC, "comma"),
    (0xBD, "minus"),
    (0xBE, "period"),
    (0xBF, "slash"),
    (0xC0, "backtick"),
    (0xDB, "bracket_left"),
    (0xDC, "backslash"),
    (0xDD, "bracket_right"),
    (0xDE, "quote"),
];

/// Every modifier, the lowest code first.
pub const MODIFIER_VKS: [Vk; 8] =
    [VK_LWIN, VK_RWIN, VK_LSHIFT, VK_RSHIFT, VK_LCONTROL, VK_RCONTROL, VK_LMENU, VK_RMENU];

pub fn is_modifier(vk: Vk) -> bool {
    MODIFIER_VKS.contains(&vk)
}

pub fn is_mouse_button(vk: Vk) -> bool {
    matches!(vk, VK_MBUTTON | VK_XBUTTON1 | VK_XBUTTON2)
}

/// The name a recorded shortcut is saved with, or nothing for a key that can't be in one.
pub fn name_for_vk(vk: Vk) -> Option<&'static str> {
    match vk {
        VK_ESCAPE => Some("esc"),
        b'A'..=b'Z' => character(LETTERS, vk - b'A'),
        b'0'..=b'9' => character(DIGITS, vk - b'0'),
        VK_F1..=0x87 => F_KEYS.get(usize::from(vk - VK_F1)).copied(),
        _ => MODIFIERS.iter().chain(&OTHERS).find(|(key, _)| *key == vk).map(|(_, name)| *name),
    }
}

fn character(characters: &'static str, index: u8) -> Option<&'static str> {
    characters.get(usize::from(index)..=usize::from(index))
}

/// A set of keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct VkSet([u64; 4]);

impl VkSet {
    pub(crate) fn insert(&mut self, vk: Vk) {
        self.0[usize::from(vk >> 6)] |= 1 << (vk & 63);
    }

    pub(crate) fn remove(&mut self, vk: Vk) {
        self.0[usize::from(vk >> 6)] &= !(1 << (vk & 63));
    }

    pub(crate) fn contains(self, vk: Vk) -> bool {
        self.0[usize::from(vk >> 6)] & (1 << (vk & 63)) != 0
    }

    pub(crate) fn is_empty(self) -> bool {
        self.0 == [0; 4]
    }

    pub(crate) fn iter(self) -> impl Iterator<Item = Vk> {
        (0..=u8::MAX).filter(move |&vk| self.contains(vk))
    }
}

#[cfg(test)]
mod tests {
    use skryb_core::bindings::key_codes;

    use super::*;

    #[test]
    fn every_key_that_has_a_name_parses_back_from_it_except_escape() {
        let mut named = 0;
        for vk in 0..=u8::MAX {
            let Some(name) = name_for_vk(vk) else {
                continue;
            };
            named += 1;
            let parsed = key_codes(name);
            if vk == VK_ESCAPE {
                assert!(parsed.is_err());
            } else {
                assert_eq!(parsed, Ok(vec![u16::from(vk)]), "{name}");
            }
        }
        assert_eq!(named, 8 + 15 + 1 + 24 + 26 + 10);
    }

    #[test]
    fn a_set_of_keys_holds_each_once() {
        let mut keys = VkSet::default();
        for vk in [0, 63, 64, 255, 64] {
            keys.insert(vk);
        }
        keys.remove(63);
        assert_eq!(keys.iter().collect::<Vec<_>>(), [0, 64, 255]);
    }
}
