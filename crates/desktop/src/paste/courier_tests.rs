use std::cell::RefCell;
use std::collections::VecDeque;

use super::super::memory::tests::{Fake, desk as surroundings, key};
use super::*;

const TEXT: u32 = 13;
const PICTURE: u32 = 0xC123;

/// What another program does at a moment.
enum Elsewhere {
    Reads,
    Copies(&'static str),
}

#[derive(Default)]
struct FakeDesk {
    start: Option<Instant>,
    passed: Duration,
    process: &'static str,
    refuses_keys: bool,
    no_text_field: bool,
    in_password_box: bool,
    caps_lock: bool,
    held_for: Duration,
    keys_fail: bool,
    panic_on_paste: bool,
    copy_fails: bool,
    save_fails: bool,
    promise_fails: bool,
    in_use_until: Duration,
    clipboard: Saved,
    changes: u32,
    promised: Option<Receipts>,
    promised_text: String,
    later: VecDeque<(Duration, Elsewhere)>,
    pasted: Vec<(String, Duration)>,
    backspaces: Vec<usize>,
    kept_out: Vec<bool>,
    what_apps_read: Vec<String>,
}

fn text(text: &str) -> Saved {
    vec![(TEXT, text.as_bytes().to_vec())]
}

impl FakeDesk {
    fn new(clipboard: &str) -> Self {
        Self { start: Some(Instant::now()), process: "notepad.exe", clipboard: text(clipboard), ..Self::default() }
    }

    fn holds(&self) -> String {
        let text = self.clipboard.iter().find(|(format, _)| *format == TEXT);
        text.map_or_else(String::new, |(_, bytes)| String::from_utf8_lossy(bytes).into_owned())
    }

    fn put(&mut self, content: Saved) {
        if let Some(receipts) = &mut self.promised {
            receipts.ownership_lost = true;
        }
        self.clipboard = content;
        self.changes += 1;
    }

    fn elsewhere(&mut self, what: &Elsewhere) {
        match what {
            Elsewhere::Reads => {
                let now = self.now();
                if let Some(receipts) = self.promised.as_mut().filter(|receipts| !receipts.ownership_lost) {
                    receipts.read_at.push(now);
                    self.what_apps_read.push(self.promised_text.clone());
                } else {
                    self.what_apps_read.push(self.holds());
                }
            }
            Elsewhere::Copies(copied) => self.put(text(copied)),
        }
    }
}

impl Desk for FakeDesk {
    fn now(&self) -> Instant {
        self.start.expect("started") + self.passed
    }
    fn wait(&mut self, duration: Duration) {
        let until = self.passed + duration;
        while self.later.front().is_some_and(|(at, _)| *at <= until) {
            let (at, what) = self.later.pop_front().expect("there");
            self.passed = self.passed.max(at);
            self.elsewhere(&what);
        }
        self.passed = until;
    }
    fn process(&self) -> String {
        self.process.into()
    }
    fn refuses_keys(&self) -> bool {
        self.refuses_keys
    }
    fn text_field_focused(&self, in_skryb: bool) -> bool {
        assert_eq!(in_skryb, self.process.starts_with("skryb"));
        !self.no_text_field
    }
    fn may_be_in_password_box(&mut self) -> bool {
        self.in_password_box
    }
    fn caps_lock(&self) -> bool {
        self.caps_lock
    }
    fn modifier_is_down(&self) -> bool {
        self.passed < self.held_for
    }
    fn send_paste(&mut self, method: PasteMethod, text: &str) -> Result<(), String> {
        if self.panic_on_paste {
            self.panic_on_paste = false;
            panic!("simulated paste panic");
        }
        if self.keys_fail {
            return Err("refused".into());
        }
        let what = if method == PasteMethod::Type { text.to_owned() } else { method.name().to_owned() };
        self.pasted.push((what, self.passed));
        Ok(())
    }
    fn send_backspaces(&mut self, count: usize) -> Result<(), String> {
        self.backspaces.push(count);
        Ok(())
    }
    fn clipboard_in_use(&self) -> bool {
        self.passed < self.in_use_until
    }
    fn clipboard_changes(&self) -> u32 {
        self.changes
    }
    fn save_clipboard(&mut self) -> Result<Saved, String> {
        if self.save_fails { Err("frozen".into()) } else { Ok(self.clipboard.clone()) }
    }
    fn copy(&mut self, copied: &str, keep_out_of_history: bool) -> Result<(), String> {
        if self.copy_fails {
            return Err("Another app is using the clipboard.".into());
        }
        self.kept_out.push(keep_out_of_history);
        self.put(text(copied));
        Ok(())
    }
    fn restore_clipboard(&mut self, saved: &Saved, ours: u32) {
        if !saved.is_empty() && ours == self.changes {
            self.put(saved.clone());
        }
    }
    fn promise(&mut self, text: &str, _saved: &Saved) -> Result<(), String> {
        if self.promise_fails {
            return Err("refused".into());
        }
        self.put(vec![]);
        self.promised_text = text.into();
        self.promised = Some(Receipts::new(self.now()));
        Ok(())
    }
    fn receipts(&self) -> Option<Receipts> {
        self.promised.clone()
    }
    fn owns_clipboard(&self) -> bool {
        self.promised.as_ref().is_some_and(|receipts| !receipts.ownership_lost)
    }
    fn end_promise(&mut self) {
        if self.owns_clipboard() {
            self.clipboard = text(&self.promised_text);
        }
        self.promised = None;
    }
}

struct Bench {
    memory: PasteMemory,
    fake: std::sync::Arc<Fake>,
    settings: RefCell<DeliverySettings>,
    told: RefCell<Vec<DeliveryEvent>>,
}

impl Bench {
    fn new() -> Self {
        let (fake, memory) = surroundings();
        let settings = DeliverySettings {
            mode: OutputMode::DirectPaste,
            paste_methods: vec![],
            reliable_paste: false,
            keep_out_of_history: false,
        };
        Self { memory, fake, settings: settings.into(), told: RefCell::default() }
    }
    fn reliable() -> Self {
        let bench = Self::new();
        bench.settings.borrow_mut().reliable_paste = true;
        bench
    }
    fn mode(mode: OutputMode) -> Self {
        let bench = Self::new();
        bench.settings.borrow_mut().mode = mode;
        bench
    }
    fn courier(&self, desk: FakeDesk) -> Courier<'_, FakeDesk> {
        Courier::new(desk, &self.memory, || self.settings.borrow().clone(), |event| self.told.borrow_mut().push(event))
    }
    fn told(&self) -> Vec<DeliveryEvent> {
        let is_ahead = |event: &_| matches!(event, DeliveryEvent::Pasting(_) | DeliveryEvent::PastingSecretly);
        self.told.take().into_iter().filter(|event| !is_ahead(event)).collect()
    }
    /// What was about to be pasted.
    fn pasting(&self) -> Vec<String> {
        let text = |event| if let DeliveryEvent::Pasting(text) = event { Some(text) } else { None };
        self.told.take().into_iter().filter_map(text).collect()
    }
}

fn said(text: &str) -> Dictation {
    Dictation { text: text.into(), raw: text.trim().to_lowercase(), secret: false }
}

/// Waits as the delivery thread does, waking up when something is due.
fn pass(courier: &mut Courier<'_, FakeDesk>, milliseconds: u64) {
    let until = courier.desk.passed + Duration::from_millis(milliseconds);
    while courier.desk.passed < until {
        courier.desk.wait(Duration::from_millis(1));
        courier.tick();
    }
}

fn not_pasted(failure: Failure, text: &str) -> DeliveryEvent {
    DeliveryEvent::NotPasted { failure, text: text.into(), process: "notepad.exe".into() }
}

fn at(milliseconds: u64) -> Duration {
    Duration::from_millis(milliseconds)
}

#[test]
fn a_paste_puts_the_text_on_the_clipboard_settles_and_gives_the_old_one_back_half_a_second_later() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk::new("grüße 東京"));
    courier.desk.clipboard.push((PICTURE, vec![7; 90_000]));
    let before = courier.desk.clipboard.clone();
    courier.deliver(said("Good morning. "));
    assert_eq!(courier.desk.pasted, [("ctrl_v".to_owned(), at(15))]);
    assert_eq!(courier.desk.holds(), "Good morning. ");
    pass(&mut courier, 499);
    assert_eq!(courier.desk.holds(), "Good morning. ");
    pass(&mut courier, 1);
    assert_eq!(courier.desk.clipboard, before);
    assert_eq!(bench.told(), [DeliveryEvent::Pasted]);
}

#[test]
fn something_copied_right_after_a_paste_is_left_alone() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk::new("old"));
    courier.desk.later.push_back((at(300), Elsewhere::Copies("newer")));
    courier.deliver(said("Good morning. "));
    pass(&mut courier, 2000);
    assert_eq!(courier.desk.holds(), "newer");
}

#[test]
fn a_dictation_straight_after_another_waits_until_the_first_was_read_and_keeps_the_persons_own_copy() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk::new("my own copy"));
    for _ in 0..20 {
        courier.deliver(said("Okay. "));
    }
    let gaps: Vec<_> = courier.desk.pasted.windows(2).map(|pair| pair[1].1 - pair[0].1).collect();
    assert_eq!(gaps, [at(515); 19]);
    pass(&mut courier, 600);
    assert_eq!(courier.desk.holds(), "my own copy");
}

#[test]
fn the_keys_wait_for_a_clipboard_tool_but_hardly_for_a_shortcut_that_is_still_held() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk::new(""));
    courier.desk.in_use_until = at(100);
    courier.desk.held_for = at(110);
    courier.deliver(said("Okay. "));
    assert_eq!(courier.desk.pasted[0].1, at(110));

    let mut courier = bench.courier(FakeDesk::new(""));
    courier.desk.in_use_until = at(60_000);
    courier.desk.held_for = at(60_000);
    courier.deliver(said("Okay. "));
    assert_eq!(courier.desk.pasted[0].1, at(15 + 500 + 20));
}

#[test]
fn without_a_text_field_or_behind_an_administrator_window_the_text_is_copied_and_reported() {
    for (refuses_keys, failure) in [(false, Failure::NoTextField), (true, Failure::AdminWindow)] {
        let bench = Bench::new();
        let mut courier = bench.courier(FakeDesk { refuses_keys, no_text_field: true, ..FakeDesk::new("old") });
        courier.deliver(said("Okay. "));
        pass(&mut courier, 9000);
        assert_eq!(courier.desk.pasted, []);
        assert_eq!(courier.desk.holds(), "Okay. ");
        assert_eq!(bench.told(), [not_pasted(failure, "Okay. ")]);
        assert_eq!(bench.memory.before_caret(), None);
    }
}

#[test]
fn an_app_with_its_own_paste_keys_counts_as_a_text_field_but_skrybs_window_is_always_asked() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk { process: "mintty.exe", no_text_field: true, ..FakeDesk::new("") });
    courier.deliver(said("ls"));
    assert_eq!(courier.desk.pasted[0].0, "shift_insert");

    bench.settings.borrow_mut().paste_methods = vec![("skryb-ui.exe".into(), PasteMethod::CtrlV)];
    courier.desk.process = "skryb-ui.exe";
    courier.deliver(said("ls"));
    assert_eq!(courier.desk.pasted.len(), 1);
}

#[test]
fn a_paste_that_fails_leaves_the_text_on_the_clipboard_and_nothing_to_undo() {
    for bench in [Bench::new(), Bench::reliable()] {
        let mut courier = bench.courier(FakeDesk { keys_fail: true, ..FakeDesk::new("old") });
        courier.deliver(said("Okay. "));
        pass(&mut courier, 9000);
        assert_eq!(courier.desk.holds(), "Okay. ");
        assert_eq!(bench.told(), [not_pasted(Failure::PasteFailed, "Okay. ")]);
        courier.undo_last();
        assert_eq!(bench.told(), [DeliveryEvent::UndoUnavailable]);
        assert!(courier.desk.backspaces.is_empty());
    }
}

#[test]
fn a_clipboard_that_stays_busy_is_reported_and_the_dictation_can_still_be_sent_again() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk { copy_fails: true, ..FakeDesk::new("old") });
    courier.deliver(said("Okay. "));
    assert_eq!(bench.told(), [not_pasted(Failure::ClipboardBusy, "Okay. ")]);
    courier.copy_last();
    assert_eq!(bench.told(), [DeliveryEvent::ClipboardFailed("Another app is using the clipboard.".into())]);
    courier.desk.copy_fails = false;
    courier.copy_last();
    assert_eq!(courier.desk.holds(), "Okay.");
    courier.paste_last(None);
    assert_eq!(bench.told(), [DeliveryEvent::Pasted]);
}

#[test]
fn a_clipboard_that_cannot_be_saved_does_not_hold_the_dictation_back() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk { save_fails: true, ..FakeDesk::new("old") });
    courier.deliver(said("Okay. "));
    pass(&mut courier, 9000);
    assert_eq!((courier.desk.pasted.len(), &*courier.desk.holds()), (1, "Okay. "));
}

#[test]
fn caps_lock_writes_in_capitals_but_a_copy_keeps_its_case() {
    let bench = Bench::mode(OutputMode::PasteAndClipboard);
    let mut courier = bench.courier(FakeDesk { caps_lock: true, ..FakeDesk::new("") });
    courier.deliver(said("Straße café. "));
    assert_eq!(courier.desk.holds(), "STRASSE CAFÉ. ");
    courier.copy_last();
    assert_eq!(courier.desk.holds(), "Straße café.");
}

#[test]
fn clipboard_only_never_sends_a_key() {
    let bench = Bench::mode(OutputMode::ClipboardOnly);
    let mut courier = bench.courier(FakeDesk { refuses_keys: true, no_text_field: true, ..FakeDesk::new("old") });
    courier.deliver(said("Okay. "));
    courier.undo_last();
    pass(&mut courier, 9000);
    assert_eq!((&*courier.desk.holds(), courier.desk.pasted.len()), ("Okay. ", 0));
    assert_eq!(bench.told(), [DeliveryEvent::UndoUnavailable]);
}

#[test]
fn a_dictation_into_a_password_box_is_kept_nowhere() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk::new(""));
    courier.deliver(Dictation { secret: true, ..said("correct horse") });
    assert_eq!(courier.desk.kept_out, [true]);
    assert_eq!(bench.memory.before_caret(), None);
    courier.paste_last(None);
    assert_eq!(bench.told(), [DeliveryEvent::Pasted, DeliveryEvent::NoLastDictation]);
    courier.deliver(said("Okay. "));
    assert_eq!(courier.desk.kept_out, [true, false]);
}

#[test]
fn whatever_is_pasted_again_into_a_password_box_is_kept_nowhere() {
    let pastes: [fn(&mut Courier<'_, FakeDesk>); 3] = [
        |courier| courier.paste_last(None),
        |courier| courier.paste_last(Some("Older. ".into())),
        |courier| courier.restore_raw(),
    ];
    for paste in pastes {
        let bench = Bench::new();
        let mut courier = bench.courier(FakeDesk::new(""));
        courier.deliver(said("Okay. "));
        key(&bench.memory, true, 0x09, 0, 0);
        courier.desk.in_password_box = true;
        paste(&mut courier);
        assert_eq!(courier.desk.kept_out, [false, true]);
        assert!(bench.told.borrow().contains(&DeliveryEvent::PastingSecretly));
        assert_eq!(bench.pasting(), ["Okay. "]);
        assert_eq!(bench.memory.before_caret(), None);

        courier.desk.in_password_box = false;
        paste(&mut courier);
        assert_eq!(courier.desk.kept_out, [false, true, false]);
        assert_eq!(bench.pasting().len(), 1);
    }
}

#[test]
fn nothing_is_taken_back_out_of_a_password_box_that_was_reached_without_a_key_or_a_click() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk::new(""));
    courier.deliver(said("Okay. "));
    courier.desk.in_password_box = true;
    courier.paste_last(Some("A longer one. ".into()));
    assert_eq!(bench.memory.before_caret(), None);
    courier.undo_last();
    assert!(courier.desk.backspaces.is_empty());
}

#[test]
fn an_older_dictation_can_be_pasted_again_without_becoming_the_last_one() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk::new(""));
    courier.paste_last(Some("From last week.".into()));
    courier.copy_last();
    assert_eq!(bench.told(), [DeliveryEvent::Pasted, DeliveryEvent::NoLastDictation]);
    courier.deliver(said("  \n"));
    courier.copy_last();
    assert_eq!(bench.told(), [DeliveryEvent::Pasted, DeliveryEvent::NoLastDictation]);
}

#[test]
fn undo_erases_the_last_paste_once_and_only_while_the_caret_is_there() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk::new(""));
    courier.undo_last();
    assert_eq!(bench.told(), [DeliveryEvent::NoLastDictation]);
    courier.deliver(said("Naïve 😀\r\nplan. "));
    courier.undo_last();
    courier.undo_last();
    assert_eq!(courier.desk.backspaces, [14]);
    assert_eq!(bench.told(), [DeliveryEvent::Pasted, DeliveryEvent::UndoUnavailable]);
    courier.deliver(said("Okay. "));
    key(&bench.memory, true, 0x41, 0, 0);
    courier.undo_last();
    assert_eq!(courier.desk.backspaces, [14]);
}

#[test]
fn what_the_engine_heard_replaces_the_paste_with_the_same_space_around_it() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk::new(""));
    courier.deliver(Dictation { text: " Hello there. ".into(), raw: "um hello there".into(), secret: false });
    courier.restore_raw();
    assert_eq!(courier.desk.backspaces, [14]);
    assert_eq!(courier.desk.holds(), " um hello there ");
    courier.restore_raw();
    assert_eq!((courier.desk.backspaces.len(), courier.desk.pasted.len()), (1, 2));

    bench.fake.clicks.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    courier.restore_raw();
    assert_eq!(courier.desk.holds(), "um hello there");
    assert_eq!(courier.desk.backspaces.len(), 1);
}

#[test]
fn a_reliable_paste_gives_the_clipboard_back_once_the_app_has_read_it_however_late() {
    let bench = Bench::reliable();
    let mut courier = bench.courier(FakeDesk::new("old"));
    courier.desk.later.push_back((at(3000), Elsewhere::Reads));
    courier.desk.later.push_back((at(3100), Elsewhere::Reads));
    courier.deliver(said("Okay. "));
    pass(&mut courier, 3280);
    assert_eq!(courier.desk.holds(), "");
    pass(&mut courier, 10);
    assert_eq!(courier.desk.holds(), "old");
    assert_eq!(courier.desk.what_apps_read, ["Okay. ", "Okay. "]);
    assert!(courier.desk.promised.is_none());
}

#[test]
fn a_reliable_paste_nobody_reads_ends_after_eight_seconds() {
    let bench = Bench::reliable();
    let mut courier = bench.courier(FakeDesk::new("old"));
    courier.deliver(said("Okay. "));
    pass(&mut courier, 7984);
    assert_eq!(courier.desk.holds(), "");
    pass(&mut courier, 1);
    assert_eq!(courier.desk.holds(), "old");

    let mut courier = bench.courier(FakeDesk { clipboard: vec![], ..FakeDesk::new("") });
    courier.deliver(said("Okay. "));
    pass(&mut courier, 9000);
    assert_eq!(courier.desk.holds(), "Okay. ");
}

#[test]
fn something_copied_before_a_reliable_paste_was_read_is_never_overwritten() {
    let bench = Bench::reliable();
    let mut courier = bench.courier(FakeDesk::new("old"));
    courier.desk.later.push_back((at(200), Elsewhere::Copies("newer")));
    courier.deliver(said("Okay. "));
    pass(&mut courier, 9000);
    assert_eq!(courier.desk.holds(), "newer");
}

#[test]
fn reliable_pastes_in_a_row_each_wait_for_the_one_before_and_never_longer_than_half_a_second() {
    let bench = Bench::reliable();
    let mut courier = bench.courier(FakeDesk::new("my own copy"));
    courier.desk.later.push_back((at(100), Elsewhere::Reads));
    for _ in 0..3 {
        courier.deliver(said("Okay. "));
    }
    let sent: Vec<_> = courier.desk.pasted.iter().map(|(_, at)| *at).collect();
    assert_eq!(sent, [at(15), at(300 + 15), at(315 + 500 + 15)]);
    pass(&mut courier, 9000);
    assert_eq!(courier.desk.holds(), "my own copy");
}

#[test]
fn a_promise_that_cannot_be_made_and_typed_text_go_the_usual_way() {
    let bench = Bench::reliable();
    let mut courier = bench.courier(FakeDesk { promise_fails: true, ..FakeDesk::new("old") });
    courier.deliver(said("Okay. "));
    assert_eq!(courier.desk.holds(), "Okay. ");
    pass(&mut courier, 600);
    assert_eq!(courier.desk.holds(), "old");

    bench.settings.borrow_mut().paste_methods = vec![("notepad.exe".into(), PasteMethod::Type)];
    courier.desk.promise_fails = false;
    courier.deliver(said("Typed 😀"));
    assert_eq!(courier.desk.pasted[1].0, "Typed 😀");
    assert!(courier.desk.promised.is_none());
}

#[test]
fn what_is_pasted_is_told_beforehand_and_nothing_else_is() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk::new("before"));
    courier.deliver(said("Hello. "));
    assert_eq!(bench.pasting(), ["Hello. "]);

    let mut courier = bench.courier(FakeDesk { no_text_field: true, ..FakeDesk::new("before") });
    courier.deliver(said("Nowhere to go. "));
    assert_eq!(bench.pasting(), Vec::<String>::new());

    let mut courier = bench.courier(FakeDesk::new("before"));
    courier.deliver(Dictation { secret: true, ..said("A password. ") });
    courier.type_on("Another. ", true);
    assert_eq!(bench.pasting(), Vec::<String>::new());
}

#[test]
fn pieces_of_live_text_are_typed_wherever_the_caret_is_and_are_no_dictation_to_repeat() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk { no_text_field: true, ..FakeDesk::new("before") });
    courier.type_on("one ", false);
    courier.type_on("two ", false);
    assert_eq!(bench.told(), [DeliveryEvent::Pasted, DeliveryEvent::Pasted]);
    courier.paste_last(None);
    assert_eq!(bench.told(), [DeliveryEvent::NoLastDictation]);
}

#[test]
fn live_text_refused_keys_does_not_report_clipboard_failure() {
    let bench = Bench::new();
    let mut courier = bench.courier(FakeDesk { keys_fail: true, ..FakeDesk::new("before") });
    courier.type_on("hello ", false);
    assert!(
        !bench.told().iter().any(|e| matches!(e, DeliveryEvent::ClipboardFailed(_))),
        "refused key press in live text must not be reported as a clipboard failure"
    );

    let bench2 = Bench::new();
    let mut courier2 = bench2.courier(FakeDesk { copy_fails: true, ..FakeDesk::new("before") });
    courier2.type_on("hello ", false);
    assert!(
        bench2.told().iter().any(|e| matches!(e, DeliveryEvent::ClipboardFailed(_))),
        "actual clipboard failure in live text must still emit ClipboardFailed"
    );
}

#[test]
fn delivery_panic_clears_secret_flag_last_paste_and_restores_clipboard() {
    use std::sync::mpsc::channel;

    let bench = Bench::reliable();
    let desk = FakeDesk { panic_on_paste: true, ..FakeDesk::new("user clipboard") };
    let courier = bench.courier(desk);
    let (tx, rx) = channel();
    let wake = crate::win::Event::new().unwrap();

    // 1. Secret reliable paste panics mid-send_paste after making a clipboard promise and recording last_paste.
    let (told, is_told) = channel();
    let secret = Dictation { text: "secret123".into(), raw: "secret123".into(), secret: true };
    tx.send(super::super::delivery::Command::Deliver(secret, told)).unwrap();
    // 2. Non-secret follow-up paste must NOT inherit into_password_box=true, and clipboard must have been restored.
    tx.send(super::super::delivery::Command::PasteLast(Some("hello world".into()))).unwrap();
    let (done_tx, done_rx) = channel();
    tx.send(super::super::delivery::Command::Finish(done_tx)).unwrap();

    super::super::delivery::run(courier, &rx, &wake, |_, _, _| {});
    done_rx.recv_timeout(Duration::from_secs(5)).expect("delivery worker finished cleanly");
    is_told.try_recv().expect("whoever waits for the text hears of its end");

    assert!(
        bench.pasting().iter().any(|p| p == "hello world"),
        "into_password_box stayed stuck true after panic, suppressing Pasting event: {:?}",
        bench.pasting()
    );
    assert!(
        bench.memory.last_paste().as_deref() != Some("secret123"),
        "stale secret last_paste must not remain after panic"
    );
}

#[test]
fn whoever_gives_a_text_to_the_delivery_hears_whether_it_had_its_turn() {
    use super::super::delivery::{Command, Delivery, run};
    use std::sync::mpsc::channel;

    let bench = Bench::new();
    let (give, given) = channel();
    let (before, is_before) = channel();
    let (finish, is_finished) = channel();
    let (after, is_after) = channel();
    give.send(Command::Deliver(said("In time. "), before)).unwrap();
    give.send(Command::Finish(finish)).unwrap();
    give.send(Command::Deliver(said("Too late. "), after)).unwrap();
    run(bench.courier(FakeDesk::new("")), &given, &crate::win::Event::new().unwrap(), |_, _, _| {});
    drop(given);
    assert!(is_before.recv_timeout(Duration::from_secs(5)).is_ok());
    assert!(is_finished.recv_timeout(Duration::from_secs(5)).is_ok());
    assert!(is_after.recv_timeout(Duration::from_secs(5)).is_err());
    assert_eq!(bench.pasting(), ["In time. "]);

    let settings = bench.settings.borrow().clone();
    let delivery = Delivery::to_nowhere(std::sync::Arc::default(), move || settings.clone(), |_| {}).unwrap();
    assert!(delivery.deliver(said("In time. ")).wait());
    delivery.finish();
    assert!(!delivery.deliver(said("Too late. ")).wait());
}
