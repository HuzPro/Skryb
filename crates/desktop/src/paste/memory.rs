//! The text just before the caret, as far as Skryb saw it go in.

use std::collections::BTreeSet;
use std::sync::{Mutex, MutexGuard, PoisonError};

use skryb_core::bindings::Binding;

use crate::foreground::{click_count, foreground_window, key_character};
use crate::hotkeys::keys::Vk;
use crate::hotkeys::{KeySeen, vks};
use crate::keyboard::INPUT_TAG;

/// How much text on each side of the caret is looked at.
pub const CONTEXT_CHARS: usize = 40;

const VK_BACK: u32 = 0x08;
const INJECTED: u32 = 0x10;

pub(crate) trait Surroundings: Send + Sync {
    /// The window with the focus, or 0.
    fn window(&self) -> isize;
    /// Grows with every mouse click.
    fn clicks(&self) -> u64;
    /// The character a key types, or nothing.
    fn character(&self, vk: Vk, shift: bool) -> String;
}

struct Desktop;

impl Surroundings for Desktop {
    fn window(&self) -> isize {
        foreground_window()
    }
    fn clicks(&self) -> u64 {
        click_count()
    }
    fn character(&self, vk: Vk, shift: bool) -> String {
        key_character(vk, shift)
    }
}

/// Stands in for a text box that cannot be read: what Skryb pasted, followed along as the user types
/// and deletes with Backspace, or what the user typed since the caret was last put somewhere.
///
/// It only vouches for the caret while nothing could have moved it. Any other key, any mouse click
/// and any change of window forget it, so it never invents context for a caret put somewhere else.
pub struct PasteMemory {
    around: Box<dyn Surroundings>,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    text: String,
    last_paste: String,
    before_last_paste: String,
    window: isize,
    clicks: u64,
    keys: u64,
    held: BTreeSet<u32>,
    shortcuts: Vec<Vec<Vk>>,
}

impl Default for PasteMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl PasteMemory {
    pub fn new() -> Self {
        Self::around(Box::new(Desktop))
    }

    pub(crate) fn around(around: Box<dyn Surroundings>) -> Self {
        Self { around, state: Mutex::default() }
    }

    /// The shortcuts' keys, whose presses are not typing.
    pub fn set_shortcuts(&self, shortcuts: &[Binding]) {
        self.lock().shortcuts = shortcuts.iter().filter_map(vks).collect();
    }

    /// Follows what the user types; for the keyboard hook.
    pub fn key_seen(&self, key: KeySeen) {
        if key.extra == INPUT_TAG {
            return;
        }
        let mut state = self.lock();
        if !key.is_down {
            state.held.remove(&key.vk);
        } else if is_modifier(key.vk) {
            state.held.insert(key.vk);
        } else if !state.is_shortcut(key.vk) {
            state.follow_typing(key, &*self.around);
        }
    }

    /// Forgets the paste if the mouse was clicked since this was last asked.
    ///
    /// Asked on every frame while the pill is up, so a click elsewhere is caught before a click on
    /// the pill could be excused along with it.
    pub fn sync_clicks(&self) {
        let mut state = self.lock();
        if self.around.clicks() != state.clicks {
            state.forget();
        }
    }

    /// A click on the pill, which never takes the focus, leaves the paste in place.
    pub fn excuse_click(&self) {
        let mut state = self.lock();
        if state.knows_something() {
            state.clicks = self.around.clicks();
        }
    }

    /// Grows with every key and click that can put the caret somewhere else.
    pub(crate) fn moves(&self) -> u64 {
        self.lock().keys + self.around.clicks()
    }

    pub(crate) fn window(&self) -> isize {
        self.around.window()
    }

    /// Notes a paste that is about to land in the window in front.
    pub(crate) fn remember(&self, text: &str) {
        let mut state = self.lock();
        let previous =
            if state.still_in_place(&*self.around) { std::mem::take(&mut state.text) } else { String::new() };
        state.text = tail(format!("{previous}{text}"));
        state.last_paste = text.into();
        state.before_last_paste = previous;
        state.window = self.around.window();
        state.clicks = self.around.clicks();
    }

    pub(crate) fn forget(&self) {
        self.lock().forget();
    }

    /// The latest paste while the caret is still right after it.
    pub(crate) fn last_paste(&self) -> Option<String> {
        let state = self.in_place()?;
        (!state.last_paste.is_empty()).then(|| state.last_paste.clone())
    }

    /// The same, which also forgets it: it is being taken back.
    pub(crate) fn take_last_paste(&self) -> Option<String> {
        let mut state = self.in_place()?;
        if state.last_paste.is_empty() {
            return None;
        }
        state.text = std::mem::take(&mut state.before_last_paste);
        Some(std::mem::take(&mut state.last_paste))
    }

    /// The text before the caret, or nothing when that isn't known.
    pub(crate) fn before_caret(&self) -> Option<String> {
        let state = self.in_place()?;
        (!state.text.is_empty()).then(|| state.text.clone())
    }

    fn in_place(&self) -> Option<MutexGuard<'_, State>> {
        let mut state = self.lock();
        if state.still_in_place(&*self.around) {
            return Some(state);
        }
        state.forget();
        None
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl State {
    /// Any key typed by hand also ends taking back the last paste, so that never deletes what was
    /// typed since.
    fn follow_typing(&mut self, key: KeySeen, around: &dyn Surroundings) {
        self.keys += 1;
        self.last_paste.clear();
        self.before_last_paste.clear();
        // Keys another program injects and shortcuts with Ctrl or Alt can change the text in ways
        // that can't be followed.
        if key.flags & INJECTED != 0 || self.held.iter().any(|&vk| is_ctrl_or_alt(vk)) {
            self.text.clear();
            return;
        }
        if key.vk == VK_BACK {
            self.text.pop();
            return;
        }
        let shift = self.held.iter().any(|&vk| is_shift(vk));
        let typed = Vk::try_from(key.vk).map_or_else(|_| String::new(), |vk| around.character(vk, shift));
        if typed.is_empty() {
            self.text.clear();
            return;
        }
        if !self.still_in_place(around) {
            // The caret is right after what is typed from here on.
            self.text.clear();
            self.window = around.window();
            self.clicks = around.clicks();
        }
        self.text.push_str(&typed);
        self.text = tail(std::mem::take(&mut self.text));
    }

    fn is_shortcut(&self, vk: u32) -> bool {
        self.shortcuts.iter().any(|shortcut| {
            shortcut.iter().any(|&key| u32::from(key) == vk)
                && shortcut.iter().map(|&key| u32::from(key)).all(|key| key == vk || self.held.contains(&key))
        })
    }

    fn knows_something(&self) -> bool {
        !self.text.is_empty() || !self.last_paste.is_empty()
    }

    fn still_in_place(&self, around: &dyn Surroundings) -> bool {
        let window = around.window();
        self.knows_something() && window != 0 && window == self.window && around.clicks() == self.clicks
    }

    fn forget(&mut self) {
        self.text.clear();
        self.last_paste.clear();
        self.before_last_paste.clear();
    }
}

fn is_shift(vk: u32) -> bool {
    matches!(vk, 0x10 | 0xA0 | 0xA1)
}

fn is_ctrl_or_alt(vk: u32) -> bool {
    matches!(vk, 0x11 | 0x12 | 0xA2..=0xA5)
}

/// Shift, Ctrl, Alt, Win and Caps Lock.
fn is_modifier(vk: u32) -> bool {
    is_shift(vk) || is_ctrl_or_alt(vk) || matches!(vk, 0x5B | 0x5C | 0x14)
}

/// The last characters, as many as are looked at.
fn tail(mut text: String) -> String {
    if let Some((start, _)) = text.char_indices().rev().nth(CONTEXT_CHARS - 1) {
        text.drain(..start);
    }
    text
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicIsize, AtomicU64, Ordering::SeqCst};

    use skryb_core::bindings::Action;

    use super::*;

    const CTRL: u32 = 0xA2;
    const SHIFT: u32 = 0xA0;
    const ALT: u32 = 0xA4;
    const F13: u32 = 0x7C;
    const ENTER: u32 = 0x0D;
    const LEFT: u32 = 0x25;
    const DELETE: u32 = 0x2E;
    const CAPS: u32 = 0x14;
    const CHAT: isize = 101;
    const BROWSER: isize = 202;

    pub(crate) struct Fake {
        pub(crate) window: AtomicIsize,
        pub(crate) clicks: AtomicU64,
    }

    impl Surroundings for Arc<Fake> {
        fn window(&self) -> isize {
            self.window.load(SeqCst)
        }
        fn clicks(&self) -> u64 {
            self.clicks.load(SeqCst)
        }
        fn character(&self, vk: Vk, shift: bool) -> String {
            let character = match (vk, shift) {
                (b'A'..=b'Z', true) => char::from(vk),
                (b'A'..=b'Z', false) => char::from(vk).to_ascii_lowercase(),
                (0x20, _) => ' ',
                (0xBE, false) => '.',
                (0xBF, true) => '?',
                (0xBF, false) => '/',
                _ => return String::new(),
            };
            character.into()
        }
    }

    pub(crate) fn desk() -> (Arc<Fake>, PasteMemory) {
        let fake = Arc::new(Fake { window: CHAT.into(), clicks: 0.into() });
        let memory = PasteMemory::around(Box::new(Arc::clone(&fake)));
        let shortcut = |keys: &str| Binding::new(keys, "toggle", Action::Dictate);
        memory.set_shortcuts(&[shortcut("ctrl+shift+alt+m"), shortcut("f13")]);
        (fake, memory)
    }

    pub(crate) fn key(memory: &PasteMemory, is_down: bool, vk: u32, flags: u32, extra: usize) {
        memory.key_seen(KeySeen { is_down, vk, flags, extra });
    }

    fn press(memory: &PasteMemory, vks: &[u32]) {
        vks.iter().for_each(|&vk| key(memory, true, vk, 0, 0));
    }

    fn tap(memory: &PasteMemory, vks: &[u32]) {
        press(memory, vks);
        vks.iter().rev().for_each(|&vk| key(memory, false, vk, 0, 0));
    }

    fn type_text(memory: &PasteMemory, text: &str) {
        for character in text.chars() {
            let shifted = character.is_uppercase() || character == '?';
            let vk = match character {
                ' ' => 0x20,
                '.' => 0xBE,
                '/' | '?' => 0xBF,
                letter => letter.to_ascii_uppercase() as u32,
            };
            let keys = [SHIFT, vk];
            tap(memory, if shifted { &keys } else { &keys[1..] });
        }
    }

    #[test]
    fn pastes_into_the_same_window_join_and_only_the_end_of_them_is_kept() {
        let (_, memory) = desk();
        assert_eq!(memory.before_caret(), None);
        memory.remember("Okay. ");
        memory.remember("Okay. ");
        assert_eq!(memory.before_caret().as_deref(), Some("Okay. Okay. "));
        for index in 0..2000 {
            memory.remember(&format!("café {index} ✓ "));
        }
        let before = memory.before_caret().expect("known");
        assert_eq!(before.chars().count(), CONTEXT_CHARS);
        assert!(before.ends_with("café 1999 ✓ "));
    }

    #[test]
    fn a_click_another_window_or_no_window_forgets_the_paste_for_good() {
        let (fake, memory) = desk();
        memory.remember("okay");
        fake.clicks.fetch_add(1, SeqCst);
        assert_eq!(memory.before_caret(), None);
        for window in [BROWSER, 0] {
            memory.remember("okay");
            fake.window.store(window, SeqCst);
            assert_eq!(memory.before_caret(), None);
            fake.window.store(CHAT, SeqCst);
            assert_eq!(memory.before_caret(), None);
        }
        memory.remember("in the chat");
        fake.window.store(BROWSER, SeqCst);
        memory.remember("in the browser");
        assert_eq!(memory.before_caret().as_deref(), Some("in the browser"));
    }

    #[test]
    fn keys_that_cannot_be_followed_forget_the_paste() {
        for vks in [&[ENTER][..], &[LEFT], &[DELETE], &[CTRL, 0x56], &[ALT, 0x41]] {
            let (_, memory) = desk();
            memory.remember("okay");
            press(&memory, vks);
            assert_eq!(memory.before_caret(), None, "{vks:?}");
        }
        let (_, memory) = desk();
        memory.remember("okay");
        key(&memory, true, 0x41, INJECTED, 0);
        assert_eq!(memory.before_caret(), None);
    }

    #[test]
    fn shortcuts_modifiers_and_our_own_keys_leave_the_paste_alone() {
        let (_, memory) = desk();
        memory.remember("Keep this ready. ");
        tap(&memory, &[CTRL, SHIFT, ALT, 0x4D]);
        tap(&memory, &[F13]);
        for modifier in [SHIFT, CTRL, CAPS] {
            tap(&memory, &[modifier]);
        }
        key(&memory, true, CTRL, INJECTED, INPUT_TAG);
        key(&memory, true, 0x56, INJECTED, INPUT_TAG);
        assert_eq!(memory.take_last_paste().as_deref(), Some("Keep this ready. "));
    }

    #[test]
    fn typing_and_backspacing_after_a_paste_is_followed() {
        let (fake, memory) = desk();
        memory.remember("Okay. ");
        tap(&memory, &[VK_BACK]);
        tap(&memory, &[VK_BACK]);
        type_text(&memory, "? Omar");
        assert_eq!(memory.before_caret().as_deref(), Some("Okay? Omar"));

        fake.clicks.fetch_add(1, SeqCst);
        type_text(&memory, "tobias");
        assert_eq!(memory.before_caret().as_deref(), Some("tobias"));
        for _ in 0..9 {
            tap(&memory, &[VK_BACK]);
        }
        assert_eq!(memory.before_caret(), None);

        type_text(&memory, &"word ".repeat(3000));
        let before = memory.before_caret().expect("known");
        assert_eq!(before.chars().count(), CONTEXT_CHARS);
    }

    #[test]
    fn the_last_paste_can_be_taken_back_once_and_whole() {
        let (_, memory) = desk();
        let long = "Grüße aus 東京, naïve café ✓ ".repeat(120);
        memory.remember("First sentence. ");
        memory.remember(&long);
        assert_eq!(memory.last_paste().as_deref(), Some(&*long));
        assert_eq!(memory.take_last_paste().as_deref(), Some(&*long));
        assert_eq!(memory.take_last_paste(), None);
        assert_eq!(memory.before_caret().as_deref(), Some("First sentence. "));
    }

    #[test]
    fn a_click_on_the_pill_is_excused_but_never_one_made_elsewhere_before_it() {
        let (fake, memory) = desk();
        fake.clicks.fetch_add(1, SeqCst);
        memory.excuse_click();
        assert_eq!(memory.before_caret(), None);

        memory.remember("okay");
        for _ in 0..1000 {
            memory.sync_clicks();
        }
        fake.clicks.fetch_add(1, SeqCst);
        memory.excuse_click();
        assert_eq!(memory.before_caret().as_deref(), Some("okay"));

        fake.clicks.fetch_add(1, SeqCst);
        memory.sync_clicks();
        fake.clicks.fetch_add(1, SeqCst);
        memory.excuse_click();
        assert_eq!(memory.before_caret(), None);
    }
}
