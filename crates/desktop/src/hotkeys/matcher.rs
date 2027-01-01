//! Decides, key by key, which shortcut fires and what the app in front gets to see.

use std::time::{Duration, Instant};

use skryb_core::bindings::{Action, Binding, Mode, key_codes};

use super::keys::{VK_ESCAPE, VK_LMENU, VK_LWIN, VK_RMENU, VK_RWIN, Vk, VkSet, is_modifier};

/// Two full presses within this lock a hold on.
const DOUBLE_TAP: Duration = Duration::from_millis(400);
/// Windows' clock moves in steps of ~16 ms.
const CLOCK_STEP: Duration = Duration::from_millis(16);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotkeyEvent {
    /// A shortcut was pressed. For dictating it is a toggle request: it starts when idle and stops
    /// what is running. A hold sends it when pressed, and on the press that ends a double-tap lock.
    Pressed(Action),
    /// A held shortcut was let go.
    Released(Action),
    /// Esc, while something was being recorded.
    Cancel,
    /// A key or mouse button while the settings window records a shortcut.
    Captured { name: &'static str, is_down: bool },
    /// Nothing to act on, only to write down with the timing data.
    Odd(Oddity),
}

/// How a key reached Skryb otherwise than it should.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Oddity {
    /// Windows asked the keyboard hook this long after the key moved.
    LateHook {
        late_by_ms: u32,
    },
    /// Raw input told of a key before the keyboard hook did.
    HeardWithoutHook {
        late_by_ms: u32,
    },
    HookPutBack {
        device: &'static str,
        reason: &'static str,
        dropped_by_windows: bool,
        elevated_window: bool,
    },
    CopilotRepeatIgnored,
}

/// Follows one combination: the modifiers it starts with in any order, then its other keys in theirs.
///
/// The matched keys are exactly the combination keys still held, so a repeated key-down of one of
/// them is autorepeat and changes nothing. Releasing a held key drops the match back to just before
/// it, which lets the last key be tapped again while the others stay down. Any other key pressed
/// mid-sequence starts the match over; once the whole combination is down, other keys are ignored
/// until it breaks.
///
/// A foreign modifier held first doesn't count, so of Ctrl+Shift+M and Ctrl+Alt+Shift+M both fire
/// when Alt goes down first.
#[derive(Debug)]
pub(crate) struct Combination {
    keys: Vec<Vk>,
    modifiers: usize,
    held: Vec<Vk>,
}

impl Combination {
    pub(crate) fn new(keys: Vec<Vk>) -> Self {
        let modifiers = keys.iter().take_while(|&&key| is_modifier(key)).count();
        let held = Vec::with_capacity(keys.len());
        Self { keys, modifiers, held }
    }

    /// True when `key` completes the combination.
    pub(crate) fn press(&mut self, key: Vk) -> bool {
        if self.is_complete() || self.held.contains(&key) {
            return false;
        }
        let held = self.held.len();
        let expected = if held < self.modifiers { &self.keys[..self.modifiers] } else { &self.keys[held..=held] };
        if expected.contains(&key) {
            self.held.push(key);
            return self.is_complete();
        }
        self.held.clear();
        false
    }

    /// Counts a modifier that went down before anybody listened, unless nothing would be left to press.
    fn begin_with(&mut self, key: Vk) -> bool {
        let begins = self.held.len() + 1 < self.keys.len()
            && self.keys[..self.modifiers].contains(&key)
            && !self.held.contains(&key);
        if begins {
            self.held.push(key);
        }
        begins
    }

    /// True when releasing `key` breaks a fully held combination.
    fn release(&mut self, key: Vk) -> bool {
        let Some(at) = self.held.iter().position(|&held| held == key) else {
            return false;
        };
        let was_complete = self.is_complete();
        let modifiers = &self.keys[..self.modifiers];
        if modifiers.contains(&key) {
            self.held.retain(|held| *held != key && modifiers.contains(held));
        } else {
            self.held.truncate(at);
        }
        was_complete
    }

    fn is_complete(&self) -> bool {
        self.held.len() == self.keys.len()
    }
}

/// The keys of a shortcut, or nothing when one of them doesn't exist.
pub(crate) fn vks(binding: &Binding) -> Option<Vec<Vk>> {
    let codes = key_codes(&binding.keys).ok()?;
    codes.into_iter().map(|code| Vk::try_from(code).ok()).collect()
}

/// How a hold shortcut stands.
///
/// A first press released quickly may be the start of a double tap, so its stop waits for the window
/// to close; a press held longer is an ordinary hold and stops the moment it is released.
///
/// The press after a lock is a toggle request rather than a release: if the recording was already
/// ended some other way that press starts a new one instead of being wasted.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Hold {
    Idle { last_pressed_at: Option<Instant> },
    Down { since: Instant },
    StopsAt { at: Instant, since: Instant },
    Locked,
}

#[derive(Debug)]
struct Shortcut {
    combination: Combination,
    action: Action,
    /// Nothing for a shortcut that only fires on press.
    hold: Option<Hold>,
}

/// What becomes of one key event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Answer {
    /// The app in front never sees it.
    pub(crate) swallow: bool,
    /// A held Win or Alt would otherwise read as a lone tap when let go, which opens a menu.
    pub(crate) mask_menus: bool,
}

/// All shortcuts at once.
///
/// The key or button that completes a shortcut is swallowed, down, repeats and up: Ctrl+Alt+M
/// reaches the app as a bare Ctrl+Alt, and a side button bound to dictation does not also send the
/// browser back a page. Every other key reaches the app, the shortcut's modifiers included. Esc is
/// swallowed too, but only when it cancels a recording.
#[derive(Debug, Default)]
pub(crate) struct Shortcuts {
    shortcuts: Vec<Shortcut>,
    double_tap_locks_hold: bool,
    swallowed: VkSet,
    held_menu_keys: VkSet,
    swallowing_escape: bool,
}

impl Shortcuts {
    /// A binding whose action is not in `wired` is left inert, so its keys pass through untouched.
    pub(crate) fn new(bindings: &[Binding], wired: &[Action], double_tap_locks_hold: bool) -> Self {
        let shortcuts = bindings
            .iter()
            .filter(|binding| wired.contains(&binding.action))
            .filter_map(|binding| {
                Some(Shortcut {
                    combination: Combination::new(vks(binding)?),
                    action: binding.action,
                    hold: (binding.mode == Mode::Hold).then_some(Hold::Idle { last_pressed_at: None }),
                })
            })
            .collect();
        Self { shortcuts, double_tap_locks_hold, ..Self::default() }
    }

    /// True when a shortcut goes on from `vk`, which was down before anybody listened.
    pub(crate) fn begin_with(&mut self, vk: Vk) -> bool {
        self.track_menu_key(true, vk);
        let mut begins = false;
        for shortcut in &mut self.shortcuts {
            begins |= shortcut.combination.begin_with(vk);
        }
        begins
    }

    #[cfg(test)]
    pub(crate) fn key(
        &mut self,
        is_down: bool,
        vk: Vk,
        now: Instant,
        recording: bool,
        tell: impl FnMut(HotkeyEvent),
    ) -> Answer {
        self.key_at(is_down, vk, now, Duration::ZERO, recording, tell)
    }

    /// Processes a key event that occurred `late_by` before `now` (e.g. from raw input fallback or a delayed hook).
    pub(crate) fn key_at(
        &mut self,
        is_down: bool,
        vk: Vk,
        now: Instant,
        late_by: Duration,
        recording: bool,
        mut tell: impl FnMut(HotkeyEvent),
    ) -> Answer {
        self.track_menu_key(is_down, vk);
        if vk == VK_ESCAPE && self.escape(is_down, recording, &mut tell) {
            return Answer { swallow: true, mask_menus: false };
        }
        if is_down {
            let mut completed = false;
            for shortcut in &mut self.shortcuts {
                completed |= shortcut.press(vk, now, late_by, self.double_tap_locks_hold, &mut tell);
            }
            return self.swallow_down(vk, completed);
        }
        for shortcut in &mut self.shortcuts {
            shortcut.release(vk, now, late_by, self.double_tap_locks_hold, &mut tell);
        }
        let swallow = self.swallowed.contains(vk);
        self.swallowed.remove(vk);
        Answer { swallow, mask_menus: false }
    }

    /// When [`Shortcuts::expire`] is due.
    pub(crate) fn deadline(&self) -> Option<Instant> {
        self.shortcuts
            .iter()
            .filter_map(|shortcut| match shortcut.hold {
                Some(Hold::StopsAt { at, .. }) => Some(at),
                _ => None,
            })
            .min()
    }

    /// Stops each quick tap that no second one followed.
    pub(crate) fn expire(&mut self, now: Instant, mut tell: impl FnMut(HotkeyEvent)) {
        for shortcut in &mut self.shortcuts {
            if let Some(Hold::StopsAt { at, since }) = shortcut.hold
                && at <= now
            {
                shortcut.hold = Some(Hold::Idle { last_pressed_at: Some(since) });
                tell(HotkeyEvent::Released(shortcut.action));
            }
        }
    }

    /// A key released while nobody listens never reports it, and one left behind would swallow its
    /// next press. A stale held Win or Alt only sends a needless mask key, so those are kept.
    pub(crate) fn forget_swallowed(&mut self) {
        self.swallowed = VkSet::default();
    }

    pub(crate) fn forget_swallowed_key(&mut self, vk: Vk) {
        self.swallowed.remove(vk);
    }

    fn track_menu_key(&mut self, is_down: bool, vk: Vk) {
        if !matches!(vk, VK_LMENU | VK_RMENU | VK_LWIN | VK_RWIN) {
            return;
        }
        if is_down {
            self.held_menu_keys.insert(vk);
        } else {
            self.held_menu_keys.remove(vk);
        }
    }

    fn swallow_down(&mut self, vk: Vk, completed_a_shortcut: bool) -> Answer {
        let repeats = self.swallowed.contains(vk);
        if completed_a_shortcut {
            self.swallowed.insert(vk);
        }
        Answer {
            swallow: repeats || completed_a_shortcut,
            mask_menus: !repeats && completed_a_shortcut && !self.held_menu_keys.is_empty(),
        }
    }

    /// The release of a swallowed Esc is swallowed too, so the app never sees half a keystroke.
    fn escape(&mut self, is_down: bool, recording: bool, tell: &mut impl FnMut(HotkeyEvent)) -> bool {
        if !is_down {
            return std::mem::take(&mut self.swallowing_escape);
        }
        if !self.swallowing_escape && recording {
            self.swallowing_escape = true;
            tell(HotkeyEvent::Cancel);
        }
        self.swallowing_escape
    }
}

impl Shortcut {
    fn press(
        &mut self,
        vk: Vk,
        now: Instant,
        late_by: Duration,
        double_tap_locks: bool,
        tell: &mut impl FnMut(HotkeyEvent),
    ) -> bool {
        if !self.combination.press(vk) {
            return false;
        }
        let pressed_at = now.checked_sub(late_by).unwrap_or(now);
        if let Some(hold) = &mut self.hold {
            match *hold {
                Hold::Locked => {
                    *hold = Hold::Idle { last_pressed_at: None };
                    tell(HotkeyEvent::Pressed(self.action));
                    return true;
                }
                Hold::StopsAt { since, .. } => {
                    if pressed_at.saturating_duration_since(since) <= DOUBLE_TAP + CLOCK_STEP {
                        *hold = Hold::Locked;
                        return true;
                    }
                    tell(HotkeyEvent::Released(self.action));
                    *hold = Hold::Down { since: pressed_at };
                    tell(HotkeyEvent::Pressed(self.action));
                    return true;
                }
                Hold::Idle { last_pressed_at } => {
                    // The second tap of two, if a stall held Skryb up until after the timer fired.
                    let late_double_tap = double_tap_locks
                        && last_pressed_at.is_some_and(|prev| pressed_at.saturating_duration_since(prev) < DOUBLE_TAP);
                    *hold = if late_double_tap { Hold::Locked } else { Hold::Down { since: pressed_at } };
                    tell(HotkeyEvent::Pressed(self.action));
                    return true;
                }
                Hold::Down { .. } => {
                    *hold = Hold::Down { since: pressed_at };
                }
            }
        }
        tell(HotkeyEvent::Pressed(self.action));
        true
    }

    fn release(
        &mut self,
        vk: Vk,
        now: Instant,
        late_by: Duration,
        double_tap_locks: bool,
        tell: &mut impl FnMut(HotkeyEvent),
    ) {
        if !self.combination.release(vk) {
            return;
        }
        let Some(Hold::Down { since }) = self.hold else {
            return;
        };
        let released_at = now.checked_sub(late_by).unwrap_or(now);
        let held_for = released_at.saturating_duration_since(since);
        if double_tap_locks && held_for <= DOUBLE_TAP {
            // Wait from `now` so a second tap queued behind a delayed release can still lock.
            self.hold = Some(Hold::StopsAt { at: now + (DOUBLE_TAP - held_for), since });
        } else {
            self.hold = Some(Hold::Idle { last_pressed_at: None });
            tell(HotkeyEvent::Released(self.action));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::keys::*;
    use super::*;
    use HotkeyEvent::{Cancel, Pressed, Released};

    const ON: HotkeyEvent = Pressed(Action::Dictate);
    const OFF: HotkeyEvent = Released(Action::Dictate);
    const WIRED: [Action; 3] = [Action::Dictate, Action::PasteLast, Action::ToggleMeeting];
    const F13: Vk = 0x7C;
    const F23: Vk = 0x86;
    const QUOTE: Vk = 0xDE;
    const CTRL_ALT_M: [Vk; 3] = [VK_LCONTROL, VK_LMENU, b'M'];

    struct Keyboard {
        shortcuts: Shortcuts,
        now: Instant,
        recording: bool,
        told: Vec<HotkeyEvent>,
        masks: usize,
    }

    impl Keyboard {
        fn with(bindings: &[Binding], double_tap_locks_hold: bool) -> Self {
            Self {
                shortcuts: Shortcuts::new(bindings, &WIRED, double_tap_locks_hold),
                now: Instant::now(),
                recording: false,
                told: Vec::new(),
                masks: 0,
            }
        }
        fn toggle(combination: &str) -> Self {
            Self::with(&[dictate(combination, "toggle")], false)
        }
        fn hold(combination: &str) -> Self {
            Self::with(&[dictate(combination, "hold")], false)
        }
        fn lockable(combination: &str) -> Self {
            Self::with(&[dictate(combination, "hold")], true)
        }
        fn key(&mut self, is_down: bool, vk: Vk) -> bool {
            let told = &mut self.told;
            let answer = self.shortcuts.key(is_down, vk, self.now, self.recording, |event| {
                told.push(event);
            });
            self.masks += usize::from(answer.mask_menus);
            answer.swallow
        }
        fn press(&mut self, vks: &[Vk]) -> Vec<bool> {
            vks.iter().map(|&vk| self.key(true, vk)).collect()
        }
        fn release(&mut self, vks: &[Vk]) -> Vec<bool> {
            vks.iter().map(|&vk| self.key(false, vk)).collect()
        }
        fn tap(&mut self, vks: &[Vk]) -> Vec<bool> {
            let mut swallowed = self.press(vks);
            swallowed.extend(vks.iter().rev().map(|&vk| self.key(false, vk)));
            swallowed
        }
        fn wait(&mut self, milliseconds: u64) {
            self.now += Duration::from_millis(milliseconds);
            let told = &mut self.told;
            self.shortcuts.expire(self.now, |event| told.push(event));
        }
        fn hold_for(&mut self, milliseconds: u64, vks: &[Vk]) {
            self.press(vks);
            self.wait(milliseconds);
            for &vk in vks.iter().rev() {
                self.key(false, vk);
            }
        }
    }

    fn dictate(combination: &str, mode: &str) -> Binding {
        Binding::new(combination, mode, Action::Dictate)
    }

    fn every_order<const N: usize>(keys: [Vk; N]) -> Vec<Vec<Vk>> {
        if N == 0 {
            return vec![vec![]];
        }
        let mut orders = vec![vec![]];
        for _ in 0..N {
            orders = orders
                .into_iter()
                .flat_map(|order: Vec<Vk>| {
                    keys.into_iter()
                        .filter(|key| !order.contains(key))
                        .map(|key| [&order[..], &[key]].concat())
                        .collect::<Vec<_>>()
                })
                .collect();
        }
        orders
    }

    #[test]
    fn several_shortcuts_work_independently_of_each_other() {
        let mut keyboard = Keyboard::with(
            &[
                dictate("ctrl+alt+m", "toggle"),
                dictate("mouse4", "hold"),
                Binding::new("ctrl+f13", "press", Action::PasteLast),
                Binding::new("ctrl+alt+f13", "press", Action::ToggleMeeting),
            ],
            false,
        );
        keyboard.tap(&CTRL_ALT_M);
        keyboard.tap(&CTRL_ALT_M);
        keyboard.key(true, VK_XBUTTON1);
        for _ in 0..3 {
            keyboard.tap(b"X");
        }
        keyboard.key(false, VK_XBUTTON1);
        assert_eq!(keyboard.told, [ON, ON, ON, OFF]);

        keyboard.told.clear();
        keyboard.key(true, VK_LCONTROL);
        keyboard.tap(&[F13]);
        keyboard.tap(&[F13]);
        keyboard.key(false, VK_LCONTROL);
        keyboard.tap(&[VK_LMENU, VK_LCONTROL, F13]);
        assert_eq!(
            keyboard.told,
            [
                Pressed(Action::PasteLast),
                Pressed(Action::PasteLast),
                Pressed(Action::PasteLast),
                Pressed(Action::ToggleMeeting)
            ]
        );
    }

    #[test]
    fn a_shortcut_whose_action_does_nothing_yet_reaches_the_app() {
        let copy = Binding::new("mouse5", "press", Action::CopyLast);
        let mut keyboard = Keyboard::with(&[dictate("f9", "toggle"), copy], false);
        assert_eq!(keyboard.tap(&[VK_XBUTTON2]), [false, false]);
        assert_eq!(keyboard.told, []);
    }

    #[test]
    fn only_the_key_that_completes_a_shortcut_is_swallowed_down_and_up() {
        let mut keyboard = Keyboard::toggle("ctrl+alt+m");
        assert_eq!(keyboard.tap(&CTRL_ALT_M), [false, false, true, true, false, false]);
        assert_eq!(keyboard.tap(b"M"), [false; 2]);
        assert_eq!(keyboard.tap(&[VK_LCONTROL, b'M']), [false; 4]);
        assert_eq!(keyboard.tap(&[VK_LCONTROL, VK_RMENU, b'M']), [false; 6]);
        assert_eq!(keyboard.told, [ON]);

        let mut mouse = Keyboard::toggle("ctrl+mouse4");
        assert_eq!(mouse.tap(&[VK_XBUTTON1]), [false; 2]);
        assert_eq!(mouse.tap(&[VK_LCONTROL, VK_XBUTTON1]), [false, true, true, false]);
        assert_eq!(mouse.tap(&[VK_MBUTTON]), [false; 2]);
    }

    #[test]
    fn a_shortcut_fires_whichever_modifier_goes_down_first() {
        for order in every_order([VK_LCONTROL, VK_LMENU, VK_LSHIFT]) {
            let mut keyboard = Keyboard::hold("ctrl+alt+shift+m");
            keyboard.press(&order);
            keyboard.tap(b"M");
            assert_eq!(keyboard.told, [ON, OFF], "{order:?}");
        }
        for order in every_order([VK_LCONTROL, VK_LWIN]) {
            let mut keyboard = Keyboard::toggle("ctrl+cmd");
            keyboard.tap(&order);
            assert_eq!(keyboard.told, [ON]);
        }
    }

    #[test]
    fn a_shortcut_on_the_right_hand_keys_does_not_fire_on_the_left_ones() {
        let mut keyboard = Keyboard::toggle("ctrl_r+shift_r+m");
        assert_eq!(keyboard.tap(&[VK_LCONTROL, VK_LSHIFT, b'M']), [false; 6]);
        keyboard.tap(&[VK_RCONTROL, VK_RSHIFT, b'M']);
        assert_eq!(keyboard.told, [ON]);
    }

    #[test]
    fn keys_in_the_wrong_order_or_with_another_in_between_do_not_fire() {
        for (combination, pressed) in [
            ("ctrl+m", &[b'M', VK_LCONTROL][..]),
            ("ctrl+m", &[VK_LCONTROL, b'X', b'M']),
            ("ctrl+x+shift+m", &[VK_LCONTROL, VK_LSHIFT, b'X', b'M']),
            ("alt+1+2+3+4+5", &[VK_LMENU, b'1', b'2', b'W', b'3', b'4', b'5']),
        ] {
            let mut keyboard = Keyboard::hold(combination);
            keyboard.press(pressed);
            assert_eq!(keyboard.told, [], "{combination}");
        }
        let mut keyboard = Keyboard::hold("ctrl+m");
        keyboard.press(&[VK_LCONTROL, b'X']);
        keyboard.release(&[b'X', VK_LCONTROL]);
        keyboard.press(&[VK_LCONTROL, b'M']);
        assert_eq!(keyboard.told, [ON]);
    }

    #[test]
    fn a_held_shortcut_is_not_fooled_by_repeats_or_by_typing() {
        let mut keyboard = Keyboard::hold("ctrl+alt+m");
        keyboard.press(&CTRL_ALT_M);
        for _ in 0..2000 {
            assert_eq!(keyboard.press(&[b'M', VK_LCONTROL]), [true, false]);
        }
        for letter in *b"HELLO THERE 42" {
            keyboard.tap(&[letter]);
        }
        assert_eq!(keyboard.release(&[b'M', VK_LMENU, VK_LCONTROL]), [true, false, false]);
        assert_eq!(keyboard.told, [ON, OFF]);
        assert_eq!(keyboard.masks, 1);
        assert_eq!(keyboard.tap(b"M"), [false, false]);
    }

    #[test]
    fn every_order_of_letting_go_ends_a_hold_exactly_once() {
        for order in every_order(CTRL_ALT_M) {
            let mut keyboard = Keyboard::hold("ctrl+alt+m");
            keyboard.press(&CTRL_ALT_M);
            keyboard.release(&order);
            assert_eq!(keyboard.told, [ON, OFF], "{order:?}");
        }
    }

    #[test]
    fn letting_go_of_one_key_and_pressing_it_again_starts_a_new_hold() {
        for released in CTRL_ALT_M {
            let mut keyboard = Keyboard::hold("ctrl+alt+m");
            keyboard.press(&[VK_LMENU, VK_LCONTROL, b'M']);
            keyboard.release(&[released]);
            keyboard.press(&[released]);
            if released != b'M' {
                keyboard.release(b"M");
                keyboard.press(b"M");
            }
            assert_eq!(keyboard.told, [ON, OFF, ON]);
        }
    }

    #[test]
    fn a_double_tap_locks_a_hold_on_and_the_next_press_toggles_it_off() {
        let ctrl_m = [VK_LCONTROL, b'M'];
        let mut keyboard = Keyboard::lockable("ctrl+m");
        keyboard.hold_for(120, &ctrl_m);
        keyboard.wait(150);
        keyboard.hold_for(100, &ctrl_m);
        keyboard.wait(30_000);
        assert_eq!(keyboard.told, [ON]);

        keyboard.hold_for(100, &ctrl_m);
        keyboard.wait(1000);
        assert_eq!(keyboard.told, [ON, ON]);

        keyboard.hold_for(1000, &ctrl_m);
        assert_eq!(keyboard.told, [ON, ON, ON, OFF]);
    }

    #[test]
    fn double_tapping_only_the_last_key_also_locks() {
        let mut keyboard = Keyboard::lockable("ctrl+m");
        keyboard.press(&[VK_LCONTROL, b'M']);
        keyboard.wait(80);
        keyboard.release(b"M");
        keyboard.wait(80);
        keyboard.tap(b"M");
        keyboard.release(&[VK_LCONTROL]);
        keyboard.wait(1000);
        assert_eq!(keyboard.told, [ON]);
    }

    #[test]
    fn a_single_quick_tap_stops_when_the_window_closes_and_a_long_press_at_once() {
        let mut keyboard = Keyboard::lockable("f12");
        let started = keyboard.now;
        keyboard.hold_for(100, &[0x7B]);
        assert_eq!(keyboard.shortcuts.deadline(), Some(started + Duration::from_millis(400)));
        keyboard.wait(299);
        assert_eq!(keyboard.told, [ON]);
        keyboard.wait(1);
        assert_eq!(keyboard.told, [ON, OFF]);
        assert_eq!(keyboard.shortcuts.deadline(), None);

        keyboard.hold_for(401, &[0x7B]);
        assert_eq!(keyboard.told, [ON, OFF, ON, OFF]);
    }

    #[test]
    fn without_the_setting_a_quick_tap_stops_at_once() {
        let mut keyboard = Keyboard::hold("f12");
        keyboard.tap(&[0x7B]);
        assert_eq!(keyboard.told, [ON, OFF]);
    }

    /// Copilot + ' on a laptop whose Copilot key is set to act as Right Ctrl. Windows releases
    /// Win+Shift+F23 at once and holds Right Ctrl instead.
    const COPILOT_QUOTE_AS_RIGHT_CTRL: [(bool, Vk); 13] = [
        (true, VK_LWIN),
        (true, VK_LSHIFT),
        (true, F23),
        (false, VK_LWIN),
        (false, VK_LSHIFT),
        (false, F23),
        (true, VK_RCONTROL),
        (true, QUOTE),
        (false, QUOTE),
        (false, F23),
        (false, VK_RCONTROL),
        (false, VK_LSHIFT),
        (false, VK_LWIN),
    ];

    #[test]
    fn a_copilot_key_that_acts_as_right_ctrl_fires_a_right_ctrl_shortcut_on_each_press() {
        let mut keyboard = Keyboard::toggle("ctrl_r+quote");
        for _ in 0..2 {
            for (is_down, vk) in COPILOT_QUOTE_AS_RIGHT_CTRL {
                assert_eq!(keyboard.key(is_down, vk), vk == QUOTE);
            }
        }
        assert_eq!((&keyboard.told[..], keyboard.masks), (&[ON, ON][..], 0));

        let mut raw = Keyboard::toggle("cmd+shift+f23+quote");
        for (is_down, vk) in COPILOT_QUOTE_AS_RIGHT_CTRL {
            assert!(!raw.key(is_down, vk));
        }
    }

    #[test]
    fn copilot_then_quote_dictates_while_copilot_alone_and_copilot_c_reach_windows() {
        let copilot = [VK_LWIN, VK_LSHIFT, F23];
        let mut keyboard = Keyboard::toggle("cmd+shift+f23+quote");
        assert_eq!(keyboard.tap(&copilot), [false; 6]);
        assert_eq!(keyboard.tap(&[&copilot[..], b"C"].concat()), [false; 8]);
        assert_eq!(keyboard.told, []);
        keyboard.tap(&[&copilot[..], &[QUOTE]].concat());
        assert_eq!((&keyboard.told[..], keyboard.masks), (&[ON][..], 1));
    }

    #[test]
    fn one_mask_key_goes_out_when_a_shortcut_is_swallowed_under_win_or_alt_and_only_then() {
        for (combination, pressed, masks) in [
            ("ctrl+alt+m", &CTRL_ALT_M[..], 1),
            ("alt_r+x", &[VK_RMENU, b'X'], 1),
            ("cmd+mouse4", &[VK_LWIN, VK_XBUTTON1], 1),
            ("ctrl+shift+m", &[VK_LCONTROL, VK_LSHIFT, b'M'], 0),
            ("ctrl+alt+m", &[VK_LMENU, b'X'], 0),
        ] {
            let mut keyboard = Keyboard::toggle(combination);
            keyboard.tap(pressed);
            assert_eq!(keyboard.masks, masks, "{combination}");
        }
    }

    #[test]
    fn escape_cancels_a_recording_once_and_is_swallowed_until_it_is_let_go() {
        let mut keyboard = Keyboard::toggle("f9");
        assert_eq!(keyboard.tap(&[VK_ESCAPE]), [false, false]);
        keyboard.recording = true;
        assert!(!keyboard.key(true, b'M'));
        assert_eq!(keyboard.press(&[VK_ESCAPE; 30]), [true; 30]);
        keyboard.recording = false;
        assert!(keyboard.key(false, VK_ESCAPE));
        assert_eq!(keyboard.tap(&[VK_ESCAPE]), [false, false]);
        assert_eq!(keyboard.told, [Cancel]);
    }

    #[test]
    fn a_key_swallowed_before_a_pause_does_not_swallow_its_next_press() {
        let mut keyboard = Keyboard::toggle("ctrl+alt+m");
        keyboard.press(&CTRL_ALT_M);
        keyboard.shortcuts.forget_swallowed();
        assert_eq!(keyboard.tap(b"M"), [false, false]);
    }

    #[test]
    fn thousands_of_random_keys_swallow_exactly_those_that_fired_a_shortcut() {
        let mut keyboard = Keyboard::with(
            &[
                dictate("alt+m", "toggle"),
                dictate("mouse4", "hold"),
                Binding::new("ctrl+f13", "press", Action::PasteLast),
            ],
            false,
        );
        let pool = [VK_LCONTROL, VK_LMENU, VK_RMENU, VK_LSHIFT, VK_LWIN, b'M', b'X', QUOTE, F13, F23, VK_XBUTTON1];
        let mut seed = 20_261_021u64;
        let mut random = move |below: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as usize % below
        };
        let (mut held, mut swallowed) = (Vec::new(), VkSet::default());
        let (mut fresh, mut last) = (0, 0);
        for _ in 0..20_000 {
            if !held.is_empty() && random(100) < 45 {
                let vk = held.swap_remove(random(held.len()));
                assert_eq!(keyboard.key(false, vk), swallowed.contains(vk));
                swallowed.remove(vk);
                continue;
            }
            let vk = pool[random(pool.len())];
            let repeats = held.contains(&vk);
            // Windows repeats only the key pressed last, and never a mouse button.
            if repeats && (vk != last || vk == VK_XBUTTON1) {
                continue;
            }
            let gone = keyboard.key(true, vk);
            last = vk;
            if repeats {
                assert_eq!(gone, swallowed.contains(vk));
                continue;
            }
            held.push(vk);
            if gone {
                swallowed.insert(vk);
                fresh += 1;
            }
        }
        let fired = keyboard.told.iter().filter(|&&event| event != OFF).count();
        assert_eq!(fresh, fired);
        assert!(fired > 100 && keyboard.masks > 0 && keyboard.masks <= fresh);
    }

    #[test]
    fn late_by_preserves_double_tap_hold_lock_across_delayed_delivery() {
        let mut keyboard = Keyboard::lockable("f12");
        let f12 = 0x7B;
        // First tap held 100ms, released, then timer expires before a delayed second tap arrives.
        keyboard.hold_for(100, &[f12]);
        keyboard.wait(350); // timer fired -> Released
        assert_eq!(keyboard.told, [ON, OFF]);
        // Second tap actually occurred 200ms ago (within 400ms of first press at t=0, i.e. t=250ms).
        let told = &mut keyboard.told;
        keyboard.shortcuts.key_at(true, f12, keyboard.now, Duration::from_millis(200), false, |ev| told.push(ev));
        keyboard.shortcuts.key_at(false, f12, keyboard.now, Duration::from_millis(150), false, |ev| told.push(ev));
        keyboard.wait(1000);
        // Locked hands-free: second tap started and did NOT release on key-up.
        assert_eq!(keyboard.told, [ON, OFF, ON]);
    }
}
