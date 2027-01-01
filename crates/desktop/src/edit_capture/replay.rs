//! Pure text-box edit replay built from pasted transcriptions and subsequent keystrokes.

use std::collections::BTreeSet;

pub const VK_BACK: u32 = 0x08;
pub const VK_TAB: u32 = 0x09;
pub const VK_RETURN: u32 = 0x0D;
pub const VK_ESCAPE: u32 = 0x1B;
pub const VK_PRIOR: u32 = 0x21;
pub const VK_NEXT: u32 = 0x22;
pub const VK_END: u32 = 0x23;
pub const VK_HOME: u32 = 0x24;
pub const VK_LEFT: u32 = 0x25;
pub const VK_UP: u32 = 0x26;
pub const VK_RIGHT: u32 = 0x27;
pub const VK_DOWN: u32 = 0x28;
pub const VK_DELETE: u32 = 0x2E;
pub const VK_A: u32 = 0x41;
pub const VK_V: u32 = 0x56;
pub const VK_X: u32 = 0x58;
pub const VK_Y: u32 = 0x59;
pub const VK_Z: u32 = 0x5A;
pub const VK_PROCESSKEY: u32 = 0xE5;

const TYPED_ORIGIN: i32 = -1;

/// A reason the replayed buffer may not match what the box really holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EditFlag {
    MouseClick,
    ExternalInput,
    FocusChanged,
    Undo,
    ForeignPaste,
    SplitPaste,
    SelectAll,
    CaretBeforeSpan,
    CaretAfterSpan,
    VerticalArrow,
    Tab,
    Escape,
    Ime,
    RightToLeftArrow,
}

impl EditFlag {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MouseClick => "mouse_click",
            Self::ExternalInput => "external_input",
            Self::FocusChanged => "focus_changed",
            Self::Undo => "undo",
            Self::ForeignPaste => "foreign_paste",
            Self::SplitPaste => "split_paste",
            Self::SelectAll => "select_all",
            Self::CaretBeforeSpan => "caret_before_span",
            Self::CaretAfterSpan => "caret_after_span",
            Self::VerticalArrow => "vertical_arrow",
            Self::Tab => "tab",
            Self::Escape => "escape",
            Self::Ime => "ime",
            Self::RightToLeftArrow => "right_to_left_arrow",
        }
    }

    /// True for flags after which the replay can no longer know the exact caret offset or text.
    /// `SelectAll`, `CaretBeforeSpan`, and `CaretAfterSpan` only note that edits may have reached outside our span.
    pub const fn is_unreliable(self) -> bool {
        !matches!(self, Self::SelectAll | Self::CaretBeforeSpan | Self::CaretAfterSpan)
    }
}

/// One key-down event, already translated to the character it types.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeyStroke {
    pub vk: u32,
    pub ch: String,
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub click_since_last: bool,
}

impl KeyStroke {
    pub fn new(vk: u32, ch: impl Into<String>) -> Self {
        Self { vk, ch: ch.into(), ..Self::default() }
    }
}

/// What one pasted transcription became by the time the text was sent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PasteSpan {
    pub ordinal: usize,
    pub pasted_text: String,
    pub final_text: String,
}

/// The replayed buffer after one input, and whether that input sent it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditState {
    pub committed: bool,
    pub text: String,
    pub spans: Vec<PasteSpan>,
    pub flags: BTreeSet<EditFlag>,
}

impl EditState {
    pub fn reliable(&self) -> bool {
        !self.flags.iter().any(|flag| flag.is_unreliable())
    }

    pub fn pasted_text(&self) -> String {
        self.spans.iter().map(|span| span.pasted_text.as_str()).collect()
    }
}

/// Rebuilds what a text box holds from pasted transcriptions and the keystrokes that follow.
#[derive(Default)]
pub struct EditReplay {
    chars: Vec<char>,
    origins: Vec<i32>,
    pasted_texts: Vec<String>,
    cursor: usize,
    anchor: usize,
    flags: BTreeSet<EditFlag>,
}

impl EditReplay {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn apply_paste(&mut self, text: &str) -> EditState {
        if self.lands_inside_earlier_text() {
            self.flags.insert(EditFlag::SplitPaste);
        }
        let origin = self.pasted_texts.len() as i32;
        self.insert(text, origin);
        self.pasted_texts.push(text.to_owned());
        self.snapshot()
    }

    pub fn apply_key(&mut self, stroke: &KeyStroke) -> EditState {
        if stroke.click_since_last {
            self.flags.insert(EditFlag::MouseClick);
        }
        if stroke.vk == VK_PROCESSKEY {
            self.flags.insert(EditFlag::Ime);
        } else if matches!(stroke.vk, VK_UP | VK_DOWN | VK_PRIOR | VK_NEXT) {
            self.flags.insert(EditFlag::VerticalArrow);
        } else if stroke.vk == VK_TAB {
            self.flags.insert(EditFlag::Tab);
        } else if stroke.vk == VK_ESCAPE {
            self.flags.insert(EditFlag::Escape);
        } else if stroke.vk == VK_RETURN {
            return self.apply_return(stroke);
        } else if stroke.ctrl && !stroke.alt {
            self.apply_control_key(stroke);
        } else if stroke.alt {
            self.apply_alt_key(stroke);
        } else {
            self.apply_plain_key(stroke);
        }
        self.snapshot()
    }

    pub fn snapshot(&self) -> EditState {
        EditState {
            committed: false,
            text: self.chars.iter().collect(),
            spans: self.spans(),
            flags: self.flags.clone(),
        }
    }

    fn lands_inside_earlier_text(&self) -> bool {
        self.anchor.max(self.cursor) != self.chars.len()
    }

    fn apply_return(&mut self, stroke: &KeyStroke) -> EditState {
        if stroke.shift {
            self.insert("\n", TYPED_ORIGIN);
            return self.snapshot();
        }
        let mut sent = self.snapshot();
        sent.committed = true;
        self.insert("\n", TYPED_ORIGIN);
        sent
    }

    fn apply_control_key(&mut self, stroke: &KeyStroke) {
        match stroke.vk {
            VK_A => self.select_all(),
            VK_Z | VK_Y => {
                self.flags.insert(EditFlag::Undo);
            }
            VK_V => {
                self.flags.insert(EditFlag::ForeignPaste);
            }
            VK_X => self.delete_selection(),
            VK_BACK => self.delete_word_before_cursor(),
            VK_DELETE => self.delete_word_after_cursor(),
            VK_LEFT | VK_RIGHT => self.move_by_word(stroke),
            VK_HOME => {
                self.flags.insert(EditFlag::CaretBeforeSpan);
                self.move_caret(0, stroke.shift);
            }
            VK_END => {
                self.flags.insert(EditFlag::CaretAfterSpan);
                self.move_caret(self.chars.len(), stroke.shift);
            }
            _ => {}
        }
    }

    fn apply_alt_key(&mut self, stroke: &KeyStroke) {
        // Windows sends AltGr as Ctrl+Alt, so that pair still types characters; Alt+Back is undo.
        if stroke.vk == VK_BACK {
            self.flags.insert(EditFlag::Undo);
        } else if stroke.ctrl && !stroke.ch.is_empty() {
            self.insert(&stroke.ch, TYPED_ORIGIN);
        }
    }

    fn apply_plain_key(&mut self, stroke: &KeyStroke) {
        match stroke.vk {
            VK_BACK => self.delete_before_cursor(),
            VK_DELETE => self.delete_at_cursor(),
            VK_LEFT | VK_RIGHT => self.move_by_character(stroke),
            VK_HOME | VK_END => self.move_to_line_edge(stroke),
            _ if !stroke.ch.is_empty() => self.insert(&stroke.ch, TYPED_ORIGIN),
            _ => {}
        }
    }

    fn select_all(&mut self) {
        self.flags.insert(EditFlag::SelectAll);
        self.anchor = 0;
        self.cursor = self.chars.len();
    }

    fn move_by_character(&mut self, stroke: &KeyStroke) {
        self.flag_right_to_left_text();
        if self.collapses_a_selection(stroke) {
            self.collapse_selection_toward(stroke);
            return;
        }
        let target = if stroke.vk == VK_LEFT {
            if self.cursor == 0 {
                self.flags.insert(EditFlag::CaretBeforeSpan);
                0
            } else {
                self.cursor - 1
            }
        } else if self.cursor >= self.chars.len() {
            self.flags.insert(EditFlag::CaretAfterSpan);
            self.chars.len()
        } else {
            self.cursor + 1
        };
        self.move_caret(target, stroke.shift);
    }

    fn move_by_word(&mut self, stroke: &KeyStroke) {
        self.flag_right_to_left_text();
        if self.collapses_a_selection(stroke) {
            self.collapse_selection_toward(stroke);
            return;
        }
        let target =
            if stroke.vk == VK_LEFT { self.word_start_before_cursor() } else { self.next_word_start_after_cursor() };
        self.move_caret(target, stroke.shift);
    }

    fn flag_right_to_left_text(&mut self) {
        if self.chars.iter().copied().any(is_rtl_char) {
            self.flags.insert(EditFlag::RightToLeftArrow);
        }
    }

    fn collapses_a_selection(&self, stroke: &KeyStroke) -> bool {
        self.has_selection() && !stroke.shift
    }

    fn collapse_selection_toward(&mut self, stroke: &KeyStroke) {
        let target = if stroke.vk == VK_LEFT { self.anchor.min(self.cursor) } else { self.anchor.max(self.cursor) };
        self.move_caret(target, false);
    }

    fn move_to_line_edge(&mut self, stroke: &KeyStroke) {
        let target = if stroke.vk == VK_HOME { self.line_start() } else { self.line_end() };
        if target == 0 {
            self.flags.insert(EditFlag::CaretBeforeSpan);
        }
        if target == self.chars.len() {
            self.flags.insert(EditFlag::CaretAfterSpan);
        }
        self.move_caret(target, stroke.shift);
    }

    fn move_caret(&mut self, position: usize, extend_selection: bool) {
        self.cursor = position;
        if !extend_selection {
            self.anchor = position;
        }
    }

    fn line_start(&self) -> usize {
        let mut pos = self.cursor;
        while pos > 0 && self.chars[pos - 1] != '\n' {
            pos -= 1;
        }
        pos
    }

    fn line_end(&self) -> usize {
        let mut pos = self.cursor;
        while pos < self.chars.len() && self.chars[pos] != '\n' {
            pos += 1;
        }
        pos
    }

    fn word_start_before_cursor(&self) -> usize {
        let mut pos = self.cursor;
        while pos > 0 && self.chars[pos - 1].is_whitespace() {
            pos -= 1;
        }
        while pos > 0 && !self.chars[pos - 1].is_whitespace() {
            pos -= 1;
        }
        pos
    }

    fn next_word_start_after_cursor(&self) -> usize {
        let mut pos = self.cursor;
        let end = self.chars.len();
        while pos < end && !self.chars[pos].is_whitespace() {
            pos += 1;
        }
        while pos < end && self.chars[pos].is_whitespace() {
            pos += 1;
        }
        pos
    }

    fn delete_before_cursor(&mut self) {
        if self.has_selection() {
            self.delete_selection();
        } else if self.cursor == 0 {
            self.flags.insert(EditFlag::CaretBeforeSpan);
        } else {
            self.delete_range(self.cursor - 1, self.cursor);
        }
    }

    fn delete_at_cursor(&mut self) {
        if self.has_selection() {
            self.delete_selection();
        } else if self.cursor == self.chars.len() {
            self.flags.insert(EditFlag::CaretAfterSpan);
        } else {
            self.delete_range(self.cursor, self.cursor + 1);
        }
    }

    fn delete_word_before_cursor(&mut self) {
        if self.has_selection() {
            self.delete_selection();
        } else {
            let start = self.word_start_before_cursor();
            self.delete_range(start, self.cursor);
        }
    }

    fn delete_word_after_cursor(&mut self) {
        if self.has_selection() {
            self.delete_selection();
        } else {
            let stop = self.next_word_start_after_cursor();
            self.delete_range(self.cursor, stop);
        }
    }

    fn has_selection(&self) -> bool {
        self.anchor != self.cursor
    }

    fn delete_selection(&mut self) {
        if self.has_selection() {
            let start = self.anchor.min(self.cursor);
            let stop = self.anchor.max(self.cursor);
            self.delete_range(start, stop);
        }
    }

    fn delete_range(&mut self, start: usize, stop: usize) {
        self.chars.drain(start..stop);
        self.origins.drain(start..stop);
        self.move_caret(start, false);
    }

    fn insert(&mut self, text: &str, origin: i32) {
        self.delete_selection();
        let at = self.cursor;
        let inserted: Vec<char> = text.chars().collect();
        let count = inserted.len();
        self.chars.splice(at..at, inserted);
        self.origins.splice(at..at, std::iter::repeat_n(origin, count));
        self.move_caret(at + count, false);
    }

    fn spans(&self) -> Vec<PasteSpan> {
        let owners = self.paste_owners();
        self.pasted_texts
            .iter()
            .enumerate()
            .map(|(ordinal, pasted)| PasteSpan {
                ordinal,
                pasted_text: pasted.clone(),
                final_text: self.text_owned_by(&owners, ordinal as i32),
            })
            .collect()
    }

    fn paste_owners(&self) -> Vec<i32> {
        let mut owners = self.origins.clone();
        let mut preceding = TYPED_ORIGIN;
        for slot in &mut owners {
            if *slot == TYPED_ORIGIN {
                *slot = preceding;
            } else {
                preceding = *slot;
            }
        }
        let mut following = TYPED_ORIGIN;
        for slot in owners.iter_mut().rev() {
            if *slot == TYPED_ORIGIN {
                *slot = following;
            } else {
                following = *slot;
            }
        }
        owners
    }

    fn text_owned_by(&self, owners: &[i32], ordinal: i32) -> String {
        let Some(first) = self.origins.iter().position(|&o| o == ordinal) else {
            return String::new();
        };
        let mut start = first;
        while start > 0 && owners[start - 1] == ordinal {
            start -= 1;
        }
        let mut stop = start;
        while stop < owners.len() && owners[stop] == ordinal {
            stop += 1;
        }
        self.chars[start..stop].iter().collect()
    }
}

/// True for Unicode right-to-left characters (Bidi classes `R` and `AL`, e.g. Arabic and Hebrew).
pub(crate) fn is_rtl_char(ch: char) -> bool {
    let cp = u32::from(ch);
    matches!(
        cp,
        0x05BE
            | 0x05C0
            | 0x05C3
            | 0x05C6
            | 0x05D0..=0x05EA
            | 0x05EF..=0x05F4
            | 0x0608
            | 0x060B
            | 0x060D
            | 0x061B..=0x064A
            | 0x066D..=0x066F
            | 0x0671..=0x06D5
            | 0x06E5..=0x06E6
            | 0x06EE..=0x06EF
            | 0x06FA..=0x06FF
            | 0x0700..=0x070D
            | 0x070F..=0x0710
            | 0x0712..=0x072F
            | 0x074D..=0x07A5
            | 0x07B1
            | 0x07C0..=0x07EA
            | 0x07F4..=0x07F5
            | 0x07FA
            | 0x07FE..=0x0815
            | 0x081A
            | 0x0824
            | 0x0828
            | 0x0830..=0x0858
            | 0x085E
            | 0x0860..=0x086A
            | 0x0870..=0x088E
            | 0x08A0..=0x08C9
            | 0x200F
            | 0xFB1D
            | 0xFB1F..=0xFB28
            | 0xFB2A..=0xFB4F
            | 0xFB50..=0xFD3D
            | 0xFD40..=0xFDCF
            | 0xFDF0..=0xFDFC
            | 0xFE70..=0xFEFC
            | 0x10800..=0x10AE4
            | 0x10AE7..=0x10D23
            | 0x10D28..=0x10E5F
            | 0x10E7F..=0x10EAA
            | 0x10EAD..=0x10EFC
            | 0x10F00..=0x10FFF
            | 0x1E800..=0x1E8CF
            | 0x1E8D7..=0x1E943
            | 0x1E94B..=0x1EFFF
    )
}
