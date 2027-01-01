use crate::unicode::{case_key, is_decimal, is_space, is_word, lower_char, same_letters};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Item {
    Range(char, char),
    Word(bool),
    Decimal(bool),
    Space(bool),
}

/// What one character of the text is tested against.
#[derive(Debug, Clone)]
pub enum One {
    Char(char),
    /// Holds the character's case key.
    CharAnyCase(char),
    Any,
    AnyButNewline,
    Class(Box<Class>),
}

#[derive(Debug, Clone)]
pub struct Class {
    ascii: u128,
    items: Vec<Item>,
    negated: bool,
    any_case: bool,
    ascii_only: bool,
}

impl Class {
    pub fn new_with_ascii(items: Vec<Item>, negated: bool, any_case: bool, ascii_only: bool) -> Class {
        let mut class = Class { ascii: 0, items, negated, any_case, ascii_only };
        for code in 0..128u8 {
            if class.holds(code as char) {
                class.ascii |= 1 << code;
            }
        }
        class
    }

    fn matches(&self, c: char) -> bool {
        if c.is_ascii() {
            return self.ascii >> (c as u32) & 1 == 1;
        }
        self.holds(c)
    }

    fn holds(&self, c: char) -> bool {
        self.items.iter().any(|item| self.item_holds(*item, c)) != self.negated
    }

    fn item_holds(&self, item: Item, c: char) -> bool {
        let tested = if self.any_case { lower_char(c) } else { c };
        match item {
            Item::Word(positive) => {
                let matched =
                    if self.ascii_only { tested.is_ascii_alphanumeric() || tested == '_' } else { is_word(tested) };
                matched == positive
            }
            Item::Decimal(positive) => {
                let matched = if self.ascii_only { tested.is_ascii_digit() } else { is_decimal(tested) };
                matched == positive
            }
            Item::Space(positive) => {
                let matched = if self.ascii_only {
                    matches!(tested, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c')
                } else {
                    is_space(tested)
                };
                matched == positive
            }
            Item::Range(low, high) if !self.any_case => (low..=high).contains(&c),
            Item::Range(low, high) => {
                let holds = |c: char| (low..=high).contains(&c);
                let any_form = |c: char| holds(c) || upper_char(c).is_some_and(holds);
                holds(c)
                    || any_form(tested)
                    || same_letters(tested).is_some_and(|group| group.iter().copied().any(any_form))
            }
        }
    }
}

impl One {
    pub fn matches(&self, c: char) -> bool {
        match self {
            One::Char(wanted) => *wanted == c,
            One::CharAnyCase(wanted) => {
                if c.is_ascii() {
                    c.to_ascii_lowercase() == *wanted
                } else {
                    case_key(c) == *wanted
                }
            }
            One::Any => true,
            One::AnyButNewline => c != '\n',
            One::Class(class) => class.matches(c),
        }
    }
}

/// The capital of a letter that has a single one; "ß" has none.
fn upper_char(c: char) -> Option<char> {
    let mut upper = c.to_uppercase();
    upper.next().filter(|_| upper.next().is_none())
}

/// The characters a match can start with, to skip over the rest of a text quickly.
#[derive(Debug, Clone, Default)]
pub struct FirstChars {
    ascii: u128,
    beyond_ascii: bool,
}

impl FirstChars {
    pub fn add(&mut self, one: &One) {
        for code in 0..128u8 {
            if one.matches(code as char) {
                self.ascii |= 1 << code;
            }
        }
        self.beyond_ascii |= match one {
            One::Char(c) => !c.is_ascii(),
            One::CharAnyCase(key) => !key.is_ascii() || same_letters(*key).is_some() || *key == 'k',
            One::Any | One::AnyButNewline | One::Class(_) => true,
        };
    }

    /// Where the next character of this kind is, from `at` on.
    pub fn next_in(&self, text: &str, at: usize) -> Option<usize> {
        let bytes = text.as_bytes();
        let mut index = at;
        while let Some(&byte) = bytes.get(index) {
            let found = match byte {
                0..=127 => self.ascii >> byte & 1 == 1,
                // The later bytes of a character are 0x80 to 0xBF.
                _ => self.beyond_ascii && byte >= 0xC0,
            };
            if found {
                return Some(index);
            }
            index += 1;
        }
        None
    }
}
