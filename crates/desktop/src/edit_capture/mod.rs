//! Edit capture: watches edits to pasted transcriptions and records what was sent.

pub mod input;
pub mod observer;
pub mod recorder;
pub mod replay;
pub mod window;

pub use input::{caps_lock_enabled, clicked_since_last_check, key_character};
pub use observer::{EditsWriter, Win32EditObserver};
pub use recorder::{DELIVERY_TIMEOUT, DENIED_PROCESSES, EditRecorder, IDLE_TIMEOUT};
pub use replay::{EditFlag, EditReplay, EditState, KeyStroke, PasteSpan};
pub use window::{ForegroundWindow, foreground_hwnd, foreground_window};

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use serde_json::Value;
    use skryb_core::time::Stamp;

    use super::observer::CaptureEnv;
    use super::replay::*;
    use super::*;
    use crate::hotkeys::KeySeen;
    use crate::keyboard::INPUT_TAG;

    const VK_OEM_PUNCT: u32 = 0xBA;

    fn chat() -> ForegroundWindow {
        ForegroundWindow { hwnd: 11, pid: 100, process: "notepad.exe".into(), title: "Notepad".into() }
    }

    fn other() -> ForegroundWindow {
        ForegroundWindow { hwnd: 22, pid: 200, process: "discord.exe".into(), title: "Discord".into() }
    }

    fn terminal() -> ForegroundWindow {
        ForegroundWindow { hwnd: 33, pid: 300, process: "windowsterminal.exe".into(), title: "pwsh".into() }
    }

    fn type_chars(replay: &mut EditReplay, text: &str) -> EditState {
        let mut state = replay.snapshot();
        for ch in text.chars() {
            let vk = if ch.is_ascii_alphanumeric() { ch.to_ascii_uppercase() as u32 } else { VK_OEM_PUNCT };
            state = replay.apply_key(&KeyStroke::new(vk, ch.to_string()));
        }
        state
    }

    struct TestClock {
        at: Arc<Mutex<Stamp>>,
    }

    impl TestClock {
        fn new() -> Self {
            let start = Stamp::parse_iso("2026-09-07T12:00:00Z").expect("iso");
            Self { at: Arc::new(Mutex::new(start)) }
        }
        fn advance(&self, delta: Duration) {
            let mut guard = self.at.lock().expect("lock");
            *guard = Stamp::from_micros(guard.micros() + delta.as_micros() as i64);
        }
        fn boxed(&self) -> Box<dyn FnMut() -> Stamp + Send> {
            let at = Arc::clone(&self.at);
            Box::new(move || *at.lock().expect("lock"))
        }
    }

    #[test]
    fn replay_handles_typing_deletions_ctrl_shortcuts_altgr_and_shift_enter() {
        let mut replay = EditReplay::new();
        replay.apply_paste("hello world");
        // Ctrl+Back removes "world", typing replaces it, AltGr types "€", Shift+Enter adds newline.
        replay.apply_key(&KeyStroke { vk: VK_BACK, ctrl: true, ..Default::default() });
        type_chars(&mut replay, "price ");
        let state = replay.apply_key(&KeyStroke {
            vk: b'E' as u32,
            ch: "€".into(),
            ctrl: true,
            alt: true,
            ..Default::default()
        });
        assert_eq!(state.text, "hello price €");
        assert!(state.reliable());

        let state = replay.apply_key(&KeyStroke { vk: VK_RETURN, shift: true, ..Default::default() });
        assert!(!state.committed);
        assert_eq!(state.text, "hello price €\n");

        // Ctrl+Home + Ctrl+Delete removes first word and trailing space.
        replay.apply_key(&KeyStroke { vk: VK_HOME, ctrl: true, ..Default::default() });
        let state = replay.apply_key(&KeyStroke { vk: VK_DELETE, ctrl: true, ..Default::default() });
        assert_eq!(state.text, "price €\n");
        assert!(state.flags.contains(&EditFlag::CaretBeforeSpan));
        assert!(state.reliable());

        // Ctrl+A + Ctrl+X cuts selection; typing replaces; Ctrl+Enter commits.
        replay.apply_key(&KeyStroke { vk: VK_A, ctrl: true, ..Default::default() });
        let cut = replay.apply_key(&KeyStroke { vk: VK_X, ctrl: true, ..Default::default() });
        assert_eq!(cut.text, "");
        assert!(cut.flags.contains(&EditFlag::SelectAll));
        type_chars(&mut replay, "done");
        let sent = replay.apply_key(&KeyStroke { vk: VK_RETURN, ctrl: true, ..Default::default() });
        assert!(sent.committed);
        assert_eq!(sent.text, "done");
    }

    #[test]
    fn replay_multi_paste_spans_selection_collapse_and_unreliable_flags() {
        // Multi-paste span attribution and inner split paste.
        let mut replay = EditReplay::new();
        replay.apply_paste("alpha beta");
        for _ in 0.." beta".len() {
            replay.apply_key(&KeyStroke::new(VK_LEFT, ""));
        }
        let split = replay.apply_paste("XX");
        assert!(split.flags.contains(&EditFlag::SplitPaste));
        assert!(!split.reliable());
        assert_eq!(
            split.spans,
            vec![
                PasteSpan { ordinal: 0, pasted_text: "alpha beta".into(), final_text: "alpha".into() },
                PasteSpan { ordinal: 1, pasted_text: "XX".into(), final_text: "XX".into() },
            ]
        );

        // Selection collapse to right edge with unshifted Right.
        let mut sel = EditReplay::new();
        sel.apply_paste("hello world");
        for _ in 0.."world".len() {
            sel.apply_key(&KeyStroke { vk: VK_LEFT, shift: true, ..Default::default() });
        }
        sel.apply_key(&KeyStroke::new(VK_RIGHT, ""));
        let after = type_chars(&mut sel, "Z");
        assert_eq!(after.text, "hello worldZ");

        // All unreliable flag triggers: Undo (Ctrl+Z, Ctrl+Y, Alt+Back), ForeignPaste (Ctrl+V),
        // VerticalArrow (Up), Tab, Escape, IME (VK_PROCESSKEY), MouseClick.
        let cases: &[(KeyStroke, EditFlag)] = &[
            (KeyStroke { vk: VK_Z, ctrl: true, ..Default::default() }, EditFlag::Undo),
            (KeyStroke { vk: VK_Y, ctrl: true, ..Default::default() }, EditFlag::Undo),
            (KeyStroke { vk: VK_BACK, alt: true, ..Default::default() }, EditFlag::Undo),
            (KeyStroke { vk: VK_V, ctrl: true, ..Default::default() }, EditFlag::ForeignPaste),
            (KeyStroke::new(VK_UP, ""), EditFlag::VerticalArrow),
            (KeyStroke::new(VK_TAB, "\t"), EditFlag::Tab),
            (KeyStroke::new(VK_ESCAPE, ""), EditFlag::Escape),
            (KeyStroke::new(VK_PROCESSKEY, "x"), EditFlag::Ime),
            (
                KeyStroke { vk: b'A' as u32, ch: "a".into(), click_since_last: true, ..Default::default() },
                EditFlag::MouseClick,
            ),
        ];
        for (stroke, expected) in cases {
            let mut r = EditReplay::new();
            r.apply_paste("hello");
            let state = r.apply_key(stroke);
            assert!(state.flags.contains(expected), "missing {expected:?}");
            assert!(!state.reliable(), "expected unreliable for {expected:?}");
        }
    }

    #[test]
    fn replay_flags_arrows_in_arabic_and_hebrew_but_not_ltr_or_backspacing() {
        for rtl in ["خلنا نراجع الـ budget قبل الاجتماع.", "שלום", "\u{1EE00}"] {
            let mut replay = EditReplay::new();
            replay.apply_paste(rtl);
            let state = replay.apply_key(&KeyStroke::new(VK_LEFT, ""));
            assert!(state.flags.contains(&EditFlag::RightToLeftArrow));
            assert!(!state.reliable());
        }
        // Typing/backspacing in Arabic without arrows stays reliable.
        let mut arabic = EditReplay::new();
        arabic.apply_paste("شلونك اليوم");
        arabic.apply_key(&KeyStroke::new(VK_BACK, ""));
        let state = type_chars(&mut arabic, "م؟");
        assert!(state.reliable());
        assert_eq!(state.text, "شلونك اليوم؟");

        // LTR / CJK / Cyrillic / Rumi numerals / combining marks arrows stay reliable.
        for ltr in ["Café au lait, naïve résumé", "日本語のテキスト", "Привет", "\u{10E60}", "a\u{064B}", ""]
        {
            let mut replay = EditReplay::new();
            replay.apply_paste(ltr);
            let state = replay.apply_key(&KeyStroke::new(VK_LEFT, ""));
            assert!(!state.flags.contains(&EditFlag::RightToLeftArrow));
        }
    }

    #[test]
    fn recorder_enforces_consent_denylist_hwnd_zero_timeouts_and_block_closings() {
        let clock = TestClock::new();
        let events: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let consent = Arc::new(AtomicBool::new(true));
        let ev_out = Arc::clone(&events);
        let gate = Arc::clone(&consent);
        let mut rec = EditRecorder::new(
            Box::new(move |val| {
                ev_out.lock().expect("lock").push(val);
                Ok(())
            }),
            clock.boxed(),
            Box::new(move || gate.load(Ordering::SeqCst)),
        );

        // 1. Denied process and hwnd == 0 are skipped.
        rec.delivered("secret", "batch", "direct_paste").unwrap();
        rec.pasted(terminal()).unwrap();
        rec.delivered("elevated", "batch", "direct_paste").unwrap();
        rec.pasted(ForegroundWindow::unknown()).unwrap();
        assert_eq!(rec.watching_hwnd(), 0);
        {
            let log = events.lock().unwrap();
            let skipped: Vec<&Value> = log.iter().filter(|v| v["event"] == "skipped").collect();
            assert_eq!(skipped.len(), 2);
            assert_eq!(skipped[0]["reason"], "denied_process");
            assert_eq!(skipped[1]["reason"], "unknown_window");
        }

        // 2. Delivery slot timeout (5s) drops stale delivery; second delivery overwrites unclaimed first.
        rec.delivered("stale", "batch", "clipboard_only").unwrap();
        clock.advance(DELIVERY_TIMEOUT * 2);
        rec.pasted(chat()).unwrap();
        assert_eq!(rec.watching_hwnd(), 0);

        rec.delivered("never pasted", "batch", "direct_paste").unwrap();
        rec.delivered("actually pasted", "batch", "direct_paste").unwrap();
        rec.pasted(chat()).unwrap();
        rec.keyed(&KeyStroke::new(VK_RETURN, ""), chat().hwnd).unwrap();
        {
            let log = events.lock().unwrap();
            let sent = log.iter().rfind(|v| v["event"] == "sent").unwrap();
            assert_eq!(sent["reason"], "enter");
            assert_eq!(sent["spans"][0]["pasted_text"], "actually pasted");
        }

        // 3. unchanged_until_click on click abandon without edits, omitted when keys were typed.
        rec.delivered("Is this working.", "batch", "direct_paste").unwrap();
        rec.pasted(chat()).unwrap();
        rec.abandon(EditFlag::MouseClick).unwrap();
        {
            let log = events.lock().unwrap();
            let sent = log.iter().rfind(|v| v["event"] == "sent").unwrap();
            assert_eq!(sent["reliable"], false);
            assert_eq!(sent["unchanged_until_click"], true);
        }

        // 4. Paste elsewhere closes previous block; 15m idle closes next block.
        rec.delivered("first", "batch", "direct_paste").unwrap();
        rec.pasted(chat()).unwrap();
        rec.delivered("second", "batch", "direct_paste").unwrap();
        rec.pasted(other()).unwrap();
        clock.advance(IDLE_TIMEOUT * 2);
        rec.expire_idle_block().unwrap();
        {
            let log = events.lock().unwrap();
            let sents: Vec<&Value> = log.iter().filter(|v| v["event"] == "sent").collect();
            assert_eq!(sents[sents.len() - 2]["reason"], "paste_elsewhere");
            assert_eq!(sents[sents.len() - 1]["reason"], "idle");
        }

        // 5. Tab/Esc end block; live consent revocation discards pending and block immediately.
        rec.delivered("tab away", "batch", "direct_paste").unwrap();
        rec.pasted(chat()).unwrap();
        rec.keyed(&KeyStroke::new(VK_TAB, "\t"), chat().hwnd).unwrap();
        assert_eq!(rec.watching_hwnd(), 0);

        rec.delivered("live block", "batch", "direct_paste").unwrap();
        rec.pasted(chat()).unwrap();
        let before_revoke = events.lock().unwrap().len();
        consent.store(false, Ordering::SeqCst);
        rec.keyed(&KeyStroke::new(b'A' as u32, "a"), chat().hwnd).unwrap();
        rec.delivered("private", "batch", "direct_paste").unwrap();
        rec.pasted(chat()).unwrap();
        consent.store(true, Ordering::SeqCst);
        rec.dispose().unwrap();
        assert_eq!(events.lock().unwrap().len(), before_revoke);
        assert_eq!(rec.watching_hwnd(), 0);

        // 6. Write failure still closes the block.
        let mut failing = EditRecorder::new(
            Box::new(|ev| if ev["event"] == "key" { Err(io::Error::other("disk full")) } else { Ok(()) }),
            clock.boxed(),
            Box::new(|| true),
        );
        failing.delivered("hello", "batch", "direct_paste").unwrap();
        failing.pasted(chat()).unwrap();
        assert!(failing.keyed(&KeyStroke::new(VK_RETURN, ""), chat().hwnd).is_err());
        assert_eq!(failing.watching_hwnd(), 0);
    }

    struct FakeEnv {
        hwnd: AtomicIsize,
        clicked: AtomicBool,
    }

    impl CaptureEnv for FakeEnv {
        fn foreground_hwnd(&self) -> isize {
            self.hwnd.load(Ordering::SeqCst)
        }
        fn foreground_window(&self) -> ForegroundWindow {
            ForegroundWindow {
                hwnd: self.hwnd.load(Ordering::SeqCst),
                pid: 100,
                process: "notepad.exe".into(),
                title: "Notepad".into(),
            }
        }
        fn caps_lock_enabled(&self) -> bool {
            false
        }
        fn key_character(&self, vk: u32, shift: bool, _ctrl: bool, _alt: bool, caps_lock: bool) -> String {
            match vk {
                0x41..=0x5A => {
                    let upper = shift ^ caps_lock;
                    let ch = char::from(vk as u8);
                    if upper { ch.to_string() } else { ch.to_ascii_lowercase().to_string() }
                }
                _ => String::new(),
            }
        }
        fn clicked_since_last_check(&self) -> bool {
            self.clicked.swap(false, Ordering::SeqCst)
        }
    }

    #[test]
    fn observer_orders_deliveries_and_keys_on_single_queue_and_writes_edits_jsonl() {
        let dir = std::env::temp_dir().join(format!("skryb-edits-test-{}", std::process::id()));
        let path = dir.join("edits.jsonl");
        let _ = std::fs::remove_dir_all(&dir);

        let writer = EditsWriter::new(&path);
        let recorder =
            EditRecorder::new(Box::new(move |ev| writer.append(&ev)), Box::new(Stamp::now), Box::new(|| true));
        let env = Box::new(FakeEnv { hwnd: AtomicIsize::new(11), clicked: AtomicBool::new(false) });
        let mut observer = Win32EditObserver::with_env(recorder, env);
        observer.start();
        let mut sees = observer.key_observer();

        observer.observe_delivery("helo", "batch", "direct_paste");
        // Skryb's own Ctrl+V paste (tagged with INPUT_TAG) pairs delivery -> paste.
        sees(KeySeen { is_down: true, vk: VK_V, flags: 0x10, extra: INPUT_TAG });
        sees(KeySeen { is_down: true, vk: VK_BACK, flags: 0, extra: 0 });
        sees(KeySeen { is_down: true, vk: b'L' as u32, flags: 0, extra: 0 });
        sees(KeySeen { is_down: true, vk: b'O' as u32, flags: 0, extra: 0 });
        sees(KeySeen { is_down: true, vk: VK_RETURN, flags: 0, extra: 0 });
        observer.stop();

        let lines: Vec<Value> = std::fs::read_to_string(&path)
            .expect("edits.jsonl written")
            .lines()
            .map(|line| serde_json::from_str(line).expect("json"))
            .collect();
        let sent = lines.iter().find(|v| v["event"] == "sent").expect("sent event");
        assert_eq!(sent["text"], "hello");
        assert_eq!(sent["reason"], "enter");
        assert_eq!(sent["reliable"], true);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nothing_of_a_password_box_is_recorded_even_in_a_window_that_was_being_watched() {
        let lines: Arc<Mutex<Vec<Value>>> = Arc::default();
        let written = Arc::clone(&lines);
        let write = move |event| {
            written.lock().expect("lock").push(event);
            Ok(())
        };
        let recorder = EditRecorder::new(Box::new(write), Box::new(Stamp::now), Box::new(|| true));
        let env = Box::new(FakeEnv { hwnd: AtomicIsize::new(11), clicked: AtomicBool::new(false) });
        let mut observer = Win32EditObserver::with_env(recorder, env);
        observer.start();
        let mut sees = observer.key_observer();
        let paste = KeySeen { is_down: true, vk: VK_V, flags: 0x10, extra: INPUT_TAG };

        observer.observe_delivery("a name", "batch", "direct_paste");
        sees(paste);
        observer.observe_delivery("never pasted", "batch", "direct_paste");
        observer.look_away();
        sees(paste);
        for letter in b"SECRET" {
            sees(KeySeen { is_down: true, vk: u32::from(*letter), flags: 0, extra: 0 });
        }
        observer.stop();

        let lines = lines.lock().expect("lock");
        let events: Vec<_> = lines.iter().map(|line| line["event"].as_str().expect("event")).collect();
        assert_eq!(events, ["delivered", "paste", "delivered", "sent"]);
        assert_eq!(lines[3]["text"], "a name");
    }
}
