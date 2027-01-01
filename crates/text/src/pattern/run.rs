//! Compiling a parsed pattern to steps and running them with backtracking.

use super::class::{FirstChars, One};
use super::parse::{Greed, Node, Place, UNLIMITED};
use crate::unicode::{is_word, lower_char};

pub const UNSET: usize = usize::MAX;

#[derive(Debug, Clone)]
pub enum Step {
    One(One),
    Place(Place),
    /// Goes on at the first; when that fails, at the second.
    Try(usize, usize),
    Jump(usize),
    Save(usize),
    RepeatOne {
        one: One,
        min: u32,
        max: u32,
        greed: Greed,
    },
    /// Clears the loop's count and the place its last turn began.
    LoopStart(usize),
    Loop {
        slot: usize,
        min: u32,
        max: u32,
        greedy: bool,
        exit: usize,
    },
    SameAsGroup {
        group: usize,
        any_case: bool,
    },
    /// Its body follows and ends with `Done`; the pattern goes on at `next`.
    Look {
        behind: Option<usize>,
        negated: bool,
        next: usize,
    },
    Atomic {
        next: usize,
    },
    IfGroup {
        group: usize,
        no: usize,
    },
    Done,
}

pub struct Program {
    steps: Vec<Step>,
    slots: usize,
    first: Option<FirstChars>,
}

impl Program {
    pub fn new(root: &Node, groups: usize) -> Program {
        let mut program = Program { steps: Vec::new(), slots: groups * 2, first: None };
        program.add(root);
        program.steps.push(Step::Done);
        let mut first = FirstChars::default();
        if !can_be_empty(root, &mut first) {
            program.first = Some(first);
        }
        program
    }

    fn add(&mut self, node: &Node) {
        match node {
            Node::One(one) => self.steps.push(Step::One(one.clone())),
            Node::Place(place) => self.steps.push(Step::Place(*place)),
            Node::Sequence(nodes) => nodes.iter().for_each(|node| self.add(node)),
            Node::Either(branches) => self.add_either(branches),
            Node::Group(group, body) => {
                self.steps.push(Step::Save(group * 2));
                self.add(body);
                self.steps.push(Step::Save(group * 2 + 1));
            }
            Node::Repeat { body, min, max, greed } => self.add_repeat(body, *min, *max, *greed),
            Node::SameAsGroup { group, any_case } => {
                self.steps.push(Step::SameAsGroup { group: *group, any_case: *any_case })
            }
            Node::Look { behind, negated, body } => {
                let at = self.steps.len();
                self.steps.push(Step::Done);
                self.add(body);
                self.steps.push(Step::Done);
                self.steps[at] = Step::Look { behind: *behind, negated: *negated, next: self.steps.len() };
            }
            Node::Atomic(body) => self.add_atomic(|program| program.add(body)),
            Node::IfGroup { group, yes, no } => {
                let at = self.steps.len();
                self.steps.push(Step::Done);
                self.add(yes);
                let skip = self.steps.len();
                self.steps.push(Step::Done);
                self.steps[at] = Step::IfGroup { group: *group, no: self.steps.len() };
                self.add(no);
                self.steps[skip] = Step::Jump(self.steps.len());
            }
        }
    }

    fn add_atomic(&mut self, add_body: impl FnOnce(&mut Program)) {
        let at = self.steps.len();
        self.steps.push(Step::Done);
        add_body(self);
        self.steps.push(Step::Done);
        self.steps[at] = Step::Atomic { next: self.steps.len() };
    }

    fn add_either(&mut self, branches: &[Node]) {
        let mut ends = Vec::new();
        for (index, branch) in branches.iter().enumerate() {
            if index + 1 == branches.len() {
                self.add(branch);
                break;
            }
            let at = self.steps.len();
            self.steps.push(Step::Done);
            self.add(branch);
            ends.push(self.steps.len());
            self.steps.push(Step::Done);
            self.steps[at] = Step::Try(at + 1, self.steps.len());
        }
        let end = self.steps.len();
        for at in ends {
            self.steps[at] = Step::Jump(end);
        }
    }

    fn add_repeat(&mut self, body: &Node, min: u32, max: u32, greed: Greed) {
        if let Node::One(one) = body {
            self.steps.push(Step::RepeatOne { one: one.clone(), min, max, greed });
            return;
        }
        if greed == Greed::Possessive {
            self.add_atomic(|program| program.add_repeat(body, min, max, Greed::Most));
            return;
        }
        if (min, max) == (0, 1) {
            let at = self.steps.len();
            self.steps.push(Step::Done);
            self.add(body);
            let end = self.steps.len();
            self.steps[at] = match greed {
                Greed::Fewest => Step::Try(end, at + 1),
                _ => Step::Try(at + 1, end),
            };
            return;
        }
        let slot = self.slots;
        self.slots += 2;
        self.steps.push(Step::LoopStart(slot));
        let at = self.steps.len();
        self.steps.push(Step::Done);
        self.add(body);
        self.steps.push(Step::Jump(at));
        self.steps[at] = Step::Loop { slot, min, max, greedy: greed == Greed::Most, exit: self.steps.len() };
    }
}

/// Collects what `node` can start with; true when it can match nothing at all.
fn can_be_empty(node: &Node, first: &mut FirstChars) -> bool {
    match node {
        Node::One(one) => {
            first.add(one);
            false
        }
        Node::Place(_) | Node::Look { .. } => true,
        Node::Sequence(nodes) => nodes.iter().all(|node| can_be_empty(node, first)),
        // Not `any`: every branch has to be collected.
        Node::Either(branches) => branches.iter().fold(false, |empty, branch| can_be_empty(branch, first) | empty),
        Node::Group(_, body) | Node::Atomic(body) => can_be_empty(body, first),
        Node::Repeat { body, min, .. } => can_be_empty(body, first) | (*min == 0),
        // Whatever the group held, this can start with: only safe to say nothing.
        Node::SameAsGroup { .. } => {
            first.add(&One::Any);
            true
        }
        Node::IfGroup { yes, no, .. } => can_be_empty(yes, first) | can_be_empty(no, first),
    }
}

enum Retry {
    At {
        step: usize,
        at: usize,
    },
    Slot {
        slot: usize,
        old: usize,
    },
    /// A greedy run of single characters gives back one at a time, down to `least`.
    GiveBack {
        step: usize,
        least: usize,
        at: usize,
    },
    /// A reluctant run takes one more at a time.
    TakeMore {
        step: usize,
        at: usize,
        left: u32,
    },
}

/// How a match has to end.
#[derive(Clone, Copy, PartialEq)]
pub enum Ending {
    Anywhere,
    /// Not where it started: right after an empty match the next one there has to hold something.
    NotEmpty,
    AtTextEnd,
}

pub struct Runner<'p, 't> {
    program: &'p Program,
    text: &'t str,
    retries: Vec<Retry>,
    pub slots: Vec<usize>,
}

impl<'p, 't> Runner<'p, 't> {
    pub fn new(program: &'p Program, text: &'t str) -> Runner<'p, 't> {
        Runner { program, text, retries: Vec::new(), slots: vec![UNSET; program.slots] }
    }

    pub fn search(&mut self, from: usize, not_empty_at_start: bool) -> Option<(usize, usize)> {
        let mut start = from;
        loop {
            if let Some(first) = &self.program.first {
                start = first.next_in(self.text, start)?;
            }
            let ending = if not_empty_at_start && start == from { Ending::NotEmpty } else { Ending::Anywhere };
            if let Some(end) = self.match_at(start, ending) {
                return Some((start, end));
            }
            start += self.char_at(start)?.1;
        }
    }

    pub fn match_at(&mut self, start: usize, ending: Ending) -> Option<usize> {
        self.slots.fill(UNSET);
        self.retries.clear();
        self.run(0, start, ending)
    }

    fn char_at(&self, at: usize) -> Option<(char, usize)> {
        let byte = *self.text.as_bytes().get(at)?;
        if byte < 0x80 {
            return Some((byte as char, 1));
        }
        self.text[at..].chars().next().map(|c| (c, c.len_utf8()))
    }

    fn char_before(&self, at: usize) -> Option<char> {
        let byte = *self.text.as_bytes().get(at.checked_sub(1)?)?;
        if byte < 0x80 {
            return Some(byte as char);
        }
        self.text[..at].chars().next_back()
    }

    fn set(&mut self, slot: usize, value: usize) {
        let old = std::mem::replace(&mut self.slots[slot], value);
        self.retries.push(Retry::Slot { slot, old });
    }

    fn run(&mut self, step: usize, at: usize, ending: Ending) -> Option<usize> {
        let base = self.retries.len();
        let start = at;
        let (mut step, mut at) = (step, at);
        loop {
            let next = match &self.program.steps[step] {
                Step::One(one) => {
                    self.char_at(at).filter(|(c, _)| one.matches(*c)).map(|(_, width)| (step + 1, at + width))
                }
                Step::Place(place) => self.is_place(*place, at).then_some((step + 1, at)),
                Step::Try(first, second) => {
                    self.retries.push(Retry::At { step: *second, at });
                    Some((*first, at))
                }
                Step::Jump(to) => Some((*to, at)),
                Step::Save(slot) => {
                    self.set(*slot, at);
                    Some((step + 1, at))
                }
                Step::RepeatOne { one, min, max, greed } => {
                    self.repeat_one(step, at, one, *min, *max, *greed).map(|at| (step + 1, at))
                }
                Step::LoopStart(slot) => {
                    self.set(*slot, 0);
                    self.set(*slot + 1, UNSET);
                    Some((step + 1, at))
                }
                Step::Loop { slot, min, max, greedy, exit } => self.turn(step, at, *slot, (*min, *max), *greedy, *exit),
                Step::SameAsGroup { group, any_case } => {
                    self.same_as_group(at, *group, *any_case).map(|at| (step + 1, at))
                }
                Step::Look { behind, negated, next } => {
                    self.look(step + 1, at, *behind, *negated).then_some((*next, at))
                }
                Step::Atomic { next } => self.committed(step + 1, at).map(|at| (*next, at)),
                Step::IfGroup { group, no } => {
                    let matched = self.slots[group * 2 + 1] != UNSET;
                    Some((if matched { step + 1 } else { *no }, at))
                }
                Step::Done => {
                    let accepted = match ending {
                        Ending::Anywhere => true,
                        Ending::NotEmpty => at != start,
                        Ending::AtTextEnd => at == self.text.len(),
                    };
                    if accepted {
                        return Some(at);
                    }
                    None
                }
            };
            (step, at) = match next {
                Some(next) => next,
                None => self.retry(base)?,
            };
        }
    }

    /// Goes back to the last choice made since `base`, undoing what was saved after it.
    fn retry(&mut self, base: usize) -> Option<(usize, usize)> {
        while self.retries.len() > base {
            match self.retries.pop()? {
                Retry::At { step, at } => return Some((step, at)),
                Retry::Slot { slot, old } => self.slots[slot] = old,
                Retry::GiveBack { step, least, at } => {
                    let at = at - self.char_before(at).map_or(1, char::len_utf8);
                    if at > least {
                        self.retries.push(Retry::GiveBack { step, least, at });
                    }
                    return Some((step + 1, at));
                }
                Retry::TakeMore { step, at, left } => {
                    let Step::RepeatOne { one, .. } = &self.program.steps[step] else {
                        continue;
                    };
                    let Some((_, width)) = self.char_at(at).filter(|(c, _)| one.matches(*c)) else {
                        continue;
                    };
                    let at = at + width;
                    if left > 1 {
                        let left = if left == UNLIMITED { left } else { left - 1 };
                        self.retries.push(Retry::TakeMore { step, at, left });
                    }
                    return Some((step + 1, at));
                }
            }
        }
        None
    }

    fn repeat_one(&mut self, step: usize, start: usize, one: &One, min: u32, max: u32, greed: Greed) -> Option<usize> {
        let mut at = start;
        let mut taken = 0;
        let mut least = start;
        let wanted = if greed == Greed::Fewest { min } else { max };
        while taken < wanted {
            let Some((_, width)) = self.char_at(at).filter(|(c, _)| one.matches(*c)) else {
                break;
            };
            at += width;
            taken += 1;
            if taken == min {
                least = at;
            }
        }
        if taken < min {
            return None;
        }
        match greed {
            Greed::Most if at > least => self.retries.push(Retry::GiveBack { step, least, at }),
            Greed::Fewest if max > min => {
                let left = if max == UNLIMITED { max } else { max - min };
                self.retries.push(Retry::TakeMore { step, at, left });
            }
            _ => {}
        }
        Some(at)
    }

    /// One more turn of a loop, or the way out of it.
    fn turn(
        &mut self,
        step: usize,
        at: usize,
        slot: usize,
        (min, max): (u32, u32),
        greedy: bool,
        exit: usize,
    ) -> Option<(usize, usize)> {
        let turns = self.slots[slot];
        if turns < min as usize {
            self.set(slot, turns + 1);
            return Some((step + 1, at));
        }
        // A turn that began where the last one did would go round for ever.
        let another = (max == UNLIMITED || turns < max as usize) && self.slots[slot + 1] != at;
        if !another {
            return Some((exit, at));
        }
        if greedy {
            self.retries.push(Retry::At { step: exit, at });
            self.set(slot, turns + 1);
            self.set(slot + 1, at);
            return Some((step + 1, at));
        }
        self.set(slot, turns);
        self.set(slot + 1, self.slots[slot + 1]);
        self.retries.push(Retry::At { step: step + 1, at });
        // Undone, and so in force, once the way out has failed and the turn is taken after all.
        self.retries.push(Retry::Slot { slot, old: turns + 1 });
        self.retries.push(Retry::Slot { slot: slot + 1, old: at });
        Some((exit, at))
    }

    fn look(&mut self, step: usize, at: usize, behind: Option<usize>, negated: bool) -> bool {
        let mut from = at;
        for _ in 0..behind.unwrap_or(0) {
            match self.char_before(from) {
                Some(c) => from -= c.len_utf8(),
                None => return negated,
            }
        }
        let base = self.retries.len();
        let found = self.committed(step, from).is_some();
        if found && negated {
            self.undo(base);
        }
        found != negated
    }

    /// Runs a body to its first match and forgets the other ways it could have matched.
    fn committed(&mut self, step: usize, at: usize) -> Option<usize> {
        let base = self.retries.len();
        let end = self.run(step, at, Ending::Anywhere)?;
        let mut kept = base;
        for index in base..self.retries.len() {
            if matches!(self.retries[index], Retry::Slot { .. }) {
                self.retries.swap(kept, index);
                kept += 1;
            }
        }
        self.retries.truncate(kept);
        Some(end)
    }

    fn undo(&mut self, base: usize) {
        while self.retries.len() > base {
            if let Some(Retry::Slot { slot, old }) = self.retries.pop() {
                self.slots[slot] = old;
            }
        }
    }

    fn same_as_group(&self, at: usize, group: usize, any_case: bool) -> Option<usize> {
        let (start, end) = (self.slots[group * 2], self.slots[group * 2 + 1]);
        if start == UNSET || end == UNSET || end < start {
            return None;
        }
        let held = &self.text[start..end];
        if !any_case {
            return self.text[at..].starts_with(held).then_some(at + held.len());
        }
        let mut at = at;
        for wanted in held.chars() {
            let (c, width) = self.char_at(at)?;
            if lower_char(c) != lower_char(wanted) {
                return None;
            }
            at += width;
        }
        Some(at)
    }

    fn is_place(&self, place: Place, at: usize) -> bool {
        let rest = self.text.as_bytes().get(at..).unwrap_or_default();
        match place {
            Place::TextStart => at == 0,
            Place::LineStart => at == 0 || self.char_before(at) == Some('\n'),
            Place::TextEnd => rest.is_empty(),
            Place::LastLineEnd => rest.is_empty() || rest == b"\n",
            Place::LineEnd => rest.first().is_none_or(|byte| *byte == b'\n'),
            Place::WordEdge | Place::NoWordEdge | Place::AsciiWordEdge | Place::AsciiNoWordEdge
                if self.text.is_empty() =>
            {
                false
            }
            Place::WordEdge => self.is_word_edge(at),
            Place::NoWordEdge => !self.is_word_edge(at),
            Place::AsciiWordEdge => self.is_ascii_word_edge(at),
            Place::AsciiNoWordEdge => !self.is_ascii_word_edge(at),
        }
    }

    fn is_word_edge(&self, at: usize) -> bool {
        self.char_before(at).is_some_and(is_word) != self.char_at(at).is_some_and(|(c, _)| is_word(c))
    }

    fn is_ascii_word_edge(&self, at: usize) -> bool {
        let is_ascii_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        self.char_before(at).is_some_and(is_ascii_word) != self.char_at(at).is_some_and(|(c, _)| is_ascii_word(c))
    }
}
