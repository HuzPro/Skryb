//! Decides which reading of the text around the caret to believe.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use log::debug;

use super::{Caret, CaretText};
use crate::paste::PasteMemory;

const LONGEST_AGE: Duration = Duration::from_secs(60);
/// Long enough for a box that had to be read twice.
const WAIT_FOR_EARLY_READING: Duration = Duration::from_millis(150);
pub(super) const BEFORE_READING_AGAIN: Duration = Duration::from_millis(100);
/// How much of the last paste a reading has to end with to be believed.
const AGREEING_LETTERS: usize = 12;

/// Reads the text around the caret, early if asked to, and checks it against what was last pasted.
pub struct CaretReader {
    text_box: Arc<TextBox>,
    early: Sender<Sender<Caret>>,
    pending: Mutex<Option<Early>>,
}

/// The box with the caret, and where it last had nothing to say.
struct TextBox {
    memory: Arc<PasteMemory>,
    read: fn() -> Caret,
    nothing_at: Mutex<Option<(isize, u64)>>,
}

struct Early {
    window: isize,
    moves: u64,
    started_at: Instant,
    caret: Receiver<Caret>,
    cached: Option<Caret>,
}

impl CaretReader {
    pub fn new(memory: Arc<PasteMemory>) -> std::io::Result<Self> {
        Self::reading(memory, super::read)
    }

    /// One that can't read any box, for tests: they run on a PC that somebody is using.
    pub fn blind(memory: Arc<PasteMemory>) -> std::io::Result<Self> {
        Self::reading(memory, || Caret::Nothing)
    }

    fn reading(memory: Arc<PasteMemory>, read: fn() -> Caret) -> std::io::Result<Self> {
        let text_box = Arc::new(TextBox { memory, read, nothing_at: Mutex::default() });
        let its = Arc::clone(&text_box);
        let (early, asked) = channel::<Sender<Caret>>();
        thread::Builder::new().name("caret-prefetch".into()).spawn(move || {
            for answer in asked {
                let _ = answer.send(its.read());
            }
        })?;
        Ok(Self { text_box, early, pending: Mutex::new(None) })
    }

    /// Starts reading while the words are still being worked out, so the paste needn't wait for it.
    pub fn read_ahead(&self) {
        let (window, moves) = self.text_box.place();
        if window == 0 {
            return;
        }
        let (answer, caret) = channel();
        let early = Early { window, moves, started_at: Instant::now(), caret, cached: None };
        if self.early.send(answer).is_ok() {
            *self.pending.lock().unwrap_or_else(PoisonError::into_inner) = Some(early);
        }
    }

    /// Reads the in-flight prefetched caret without consuming it, so `read()` still reuses the same result.
    pub fn peek(&self, timeout: Duration) -> Option<Caret> {
        let mut early = {
            let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
            let current = pending.as_ref()?;
            if self.text_box.place() != (current.window, current.moves) || current.started_at.elapsed() > LONGEST_AGE {
                *pending = None;
                return None;
            }
            if let Some(cached) = &current.cached {
                return Some(cached.clone());
            }
            pending.take()?
        };
        let found = early.caret.recv_timeout(timeout).ok();
        if let Some(caret) = &found {
            early.cached = Some(caret.clone());
        }
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        if pending.is_none() && self.text_box.place() == (early.window, early.moves) {
            *pending = Some(early);
        }
        found
    }

    /// Discards any prefetched or cached empty reading (e.g. after `LastTextBox` restored focus).
    pub fn forget(&self) {
        *self.pending.lock().unwrap_or_else(PoisonError::into_inner) = None;
        *self.text_box.nothing_at() = None;
    }

    /// The text around the caret, for fitting a dictation to it.
    ///
    /// While nothing has moved the caret since Skryb put text there, that text is what stands before
    /// it. A box that can't be read goes by it, and so does a reading that doesn't end with it:
    /// Monaco (VS Code) reads as an empty box whatever it holds.
    pub fn read(&self) -> Caret {
        let found = self.take_early().unwrap_or_else(|| self.text_box.read());
        if found == Caret::PasswordBox {
            return found;
        }
        let Some(before) = self.text_box.memory.before_caret() else {
            return found;
        };
        if let Caret::Text(text) = &found
            && (!text.selected.is_empty() || ends_like(&text.before, &before))
        {
            return found;
        }
        debug!("Going by the last paste instead of what the box says is before the caret.");
        Caret::Text(CaretText { before, ..CaretText::default() })
    }

    /// Whether the box with the caret hides its letters, so nothing said into it may be kept.
    pub fn is_in_password_box(&self) -> bool {
        self.text_box.read() == Caret::PasswordBox
    }

    /// The early reading, unless the window, a key or a click may have put the caret elsewhere since.
    fn take_early(&self) -> Option<Caret> {
        let early = self.pending.lock().unwrap_or_else(PoisonError::into_inner).take()?;
        if self.text_box.place() != (early.window, early.moves) || early.started_at.elapsed() > LONGEST_AGE {
            return None;
        }
        early.cached.or_else(|| early.caret.recv_timeout(WAIT_FOR_EARLY_READING).ok())
    }
}

impl TextBox {
    /// The window, and a number that changes when the caret may have moved.
    fn place(&self) -> (isize, u64) {
        (self.memory.window(), self.memory.moves())
    }

    /// A box may say nothing until it has been asked once, so it is asked again, unless that was done here already.
    /// A selection outside the field never read differently a moment later, and a password box won't.
    fn read(&self) -> Caret {
        let place = self.place();
        let found = (self.read)();
        if found != Caret::Nothing || *self.nothing_at() == Some(place) {
            return found;
        }
        thread::sleep(BEFORE_READING_AGAIN);
        let found = (self.read)();
        *self.nothing_at() = (found == Caret::Nothing).then_some(place);
        found
    }

    fn nothing_at(&self) -> MutexGuard<'_, Option<(isize, u64)>> {
        self.nothing_at.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Only letters and digits are compared: an editor may hand back other spaces, other quotes or none
/// of its invisible markers, and none of that makes the reading wrong.
fn ends_like(read: &str, pasted: &str) -> bool {
    let letters = |text: &str| -> Vec<char> { text.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect() };
    let pasted = letters(pasted);
    letters(read).ends_with(&pasted[pasted.len().saturating_sub(AGREEING_LETTERS)..])
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

    use super::*;
    use crate::paste::tests::{desk, key};

    fn text(before: &str, selected: &str, after: &str) -> Caret {
        Caret::Text(CaretText { before: before.into(), selected: selected.into(), after: after.into() })
    }

    #[test]
    fn a_reading_that_ends_with_the_letters_of_the_last_paste_is_believed() {
        for (pasted, read) in [
            ("Pack the lantern, and ", "Pack the lantern, and "),
            ("Pack the lantern, and ", "Earlier line.\nPack the lantern, and"),
            ("Pack the lantern, and ", "Pack the lantern,\u{a0}and\u{a0}"),
            ("Don't wait for الطرد. ", "Don\u{2019}t wait for الطرد. "),
            ("naïve old mill ", "\u{feff}NAÏVE old mill "),
            ("... ", "anything at all"),
        ] {
            assert!(ends_like(read, pasted), "{read}");
        }
        for read in ["", "Some page text above the box.", "\u{feff}", "and"] {
            assert!(!ends_like(read, "Pack the lantern, and "), "{read}");
        }
    }

    #[test]
    fn an_empty_or_unrelated_reading_gives_way_to_the_last_paste_until_something_moves_the_caret() {
        let reads: [fn() -> Caret; 3] =
            [|| Caret::OutsideField, || text("", "", "Editor content"), || text("Some page text.", "", "")];
        for read in reads {
            let (_, memory) = desk();
            let memory = Arc::new(memory);
            let reader = CaretReader::reading(Arc::clone(&memory), read).expect("reader");
            assert_eq!(reader.read(), read());
            memory.remember("Pack the lantern, and ");
            assert_eq!(reader.read(), text("Pack the lantern, and ", "", ""));
            key(&memory, true, 0x0D, 0, 0);
            assert_eq!(reader.read(), read());
        }
    }

    #[test]
    fn a_selection_and_a_password_box_are_believed_whatever_was_pasted() {
        let reads: [fn() -> Caret; 2] = [|| text("", "old words", ""), || Caret::PasswordBox];
        for read in reads {
            let (_, memory) = desk();
            memory.remember("Pack the lantern, and ");
            let reader = CaretReader::reading(Arc::new(memory), read).expect("reader");
            assert_eq!(reader.read(), read());
        }
    }

    #[test]
    fn an_early_reading_is_used_once_and_only_while_the_caret_cannot_have_moved() {
        static READS: AtomicU32 = AtomicU32::new(0);
        fn numbered() -> Caret {
            text(&READS.fetch_add(1, SeqCst).to_string(), "", "")
        }
        let (fake, memory) = desk();
        let memory = Arc::new(memory);
        let reader = CaretReader::reading(Arc::clone(&memory), numbered).expect("reader");
        reader.read_ahead();
        assert_eq!(reader.read(), text("0", "", ""));
        assert_eq!(reader.read(), text("1", "", ""));

        let moves: [&dyn Fn(); 3] = [
            &|| key(&memory, true, 0x09, 0, 0),
            &|| {
                fake.clicks.fetch_add(1, SeqCst);
            },
            &|| fake.window.store(7, SeqCst),
        ];
        for moved in moves {
            let before = READS.load(SeqCst);
            reader.read_ahead();
            while READS.load(SeqCst) == before {
                thread::yield_now();
            }
            moved();
            assert_eq!(reader.read(), text(&(before + 1).to_string(), "", ""));
        }
    }

    #[test]
    fn a_box_that_reads_as_nothing_at_first_is_read_once_more() {
        static READS: AtomicU32 = AtomicU32::new(0);
        let (_, memory) = desk();
        let reader = CaretReader::reading(Arc::new(memory), || {
            if READS.fetch_add(1, SeqCst).is_multiple_of(2) { Caret::Nothing } else { text("Hello ", "", "") }
        })
        .expect("reader");
        assert_eq!(reader.read(), text("Hello ", "", ""));
        assert_eq!(READS.load(SeqCst), 2);
        assert!(!reader.is_in_password_box());
    }

    #[test]
    fn an_empty_box_is_read_once_more_only_the_first_time_and_after_the_caret_may_have_moved() {
        static READS: AtomicU32 = AtomicU32::new(0);
        let (_, memory) = desk();
        let memory = Arc::new(memory);
        let reader = CaretReader::reading(Arc::clone(&memory), || {
            READS.fetch_add(1, SeqCst);
            Caret::Nothing
        })
        .expect("reader");
        for reads in [2, 3, 4] {
            assert_eq!(reader.read(), Caret::Nothing);
            assert_eq!(READS.load(SeqCst), reads);
        }
        key(&memory, true, 0x0D, 0, 0);
        assert_eq!(reader.read(), Caret::Nothing);
        assert_eq!(READS.load(SeqCst), 6);
    }

    #[test]
    fn peek_reuses_in_flight_reading_without_consuming_and_forget_clears_prefetch() {
        static PEEK_READS: AtomicU32 = AtomicU32::new(0);
        fn count_read() -> Caret {
            text(&format!("read-{}", PEEK_READS.fetch_add(1, SeqCst)), "", "")
        }
        let (_, memory) = desk();
        let reader = CaretReader::reading(Arc::new(memory), count_read).expect("reader");

        reader.read_ahead();
        let peeked = reader.peek(Duration::from_secs(1));
        assert_eq!(peeked, Some(text("read-0", "", "")));
        // Second peek and consuming read both reuse the exact same prefetched result.
        assert_eq!(reader.peek(Duration::from_secs(1)), Some(text("read-0", "", "")));
        assert_eq!(reader.read(), text("read-0", "", ""));
        assert_eq!(PEEK_READS.load(SeqCst), 1);

        // forget() drops a prefetched reading so the next read() fetches fresh state.
        reader.read_ahead();
        assert_eq!(reader.peek(Duration::from_secs(1)), Some(text("read-1", "", "")));
        reader.forget();
        assert_eq!(reader.peek(Duration::from_millis(10)), None);
        assert_eq!(reader.read(), text("read-2", "", ""));
        assert_eq!(LONGEST_AGE, Duration::from_secs(60));
    }
}
