use super::class::{Class, Item, One};
use crate::unicode::{case_key, char_named};

pub const UNLIMITED: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Greed {
    Most,
    Fewest,
    /// Takes the most and never gives any back.
    Possessive,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Place {
    TextStart,
    LineStart,
    TextEnd,
    /// The end of the text, or before a newline that ends it.
    LastLineEnd,
    LineEnd,
    WordEdge,
    NoWordEdge,
    AsciiWordEdge,
    AsciiNoWordEdge,
}

#[derive(Debug, Clone)]
pub enum Node {
    One(One),
    Place(Place),
    Sequence(Vec<Node>),
    Either(Vec<Node>),
    Group(usize, Box<Node>),
    Repeat {
        body: Box<Node>,
        min: u32,
        max: u32,
        greed: Greed,
    },
    SameAsGroup {
        group: usize,
        any_case: bool,
    },
    Look {
        /// How many characters back the body starts, for a look behind.
        behind: Option<usize>,
        negated: bool,
        body: Box<Node>,
    },
    Atomic(Box<Node>),
    IfGroup {
        group: usize,
        yes: Box<Node>,
        no: Box<Node>,
    },
}

pub struct Parsed {
    pub root: Node,
    pub groups: usize,
    pub names: Vec<(String, usize)>,
}

#[derive(Clone, Copy, Default)]
struct Flags {
    any_case: bool,
    multiline: bool,
    dot_all: bool,
    verbose: bool,
    ascii: bool,
}

struct Parser {
    chars: Vec<char>,
    at: usize,
    /// Each group's width in characters once it is closed; group 0 is the whole pattern.
    widths: Vec<Option<(u64, u64)>>,
    names: Vec<(String, usize)>,
    conditions: Vec<usize>,
    /// How many groups there were when the outermost look-behind opened.
    behind_from: Option<usize>,
}

pub fn parse(pattern: &str, any_case: bool) -> Result<Parsed, String> {
    let mut parser = Parser {
        chars: pattern.chars().collect(),
        at: 0,
        widths: vec![None],
        names: Vec::new(),
        conditions: Vec::new(),
        behind_from: None,
    };
    let mut flags = Flags { any_case, ..Flags::default() };
    parser.leading_flags(&mut flags)?;
    let root = parser.either(flags)?;
    if parser.at < parser.chars.len() {
        return Err("unbalanced parenthesis".into());
    }
    let groups = parser.widths.len();
    if parser.conditions.iter().any(|group| *group >= groups) {
        return Err("invalid group reference".into());
    }
    Ok(Parsed { root, groups, names: parser.names })
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek();
        self.at += usize::from(c.is_some());
        c
    }

    fn take(&mut self, wanted: char) -> bool {
        let found = self.peek() == Some(wanted);
        self.at += usize::from(found);
        found
    }

    fn take_text(&mut self, wanted: &str) -> bool {
        let found = self.chars[self.at..].iter().take(wanted.len()).copied().eq(wanted.chars());
        self.at += if found { wanted.len() } else { 0 };
        found
    }

    fn until(&mut self, end: char, what: &str) -> Result<String, String> {
        let mut taken = String::new();
        loop {
            match self.next() {
                Some(c) if c == end => break,
                Some(c) => taken.push(c),
                None => return Err(format!("missing {end}, unterminated {what}")),
            }
        }
        if taken.is_empty() {
            return Err(format!("missing {what}"));
        }
        Ok(taken)
    }

    /// `(?i)` and the like, which stand only at the very start of a pattern.
    fn leading_flags(&mut self, flags: &mut Flags) -> Result<(), String> {
        loop {
            let start = self.at;
            if !self.take_text("(?") {
                return Ok(());
            }
            let mut set = *flags;
            let mut any = false;
            while let Some(c) = self.peek() {
                if !set_flag(&mut set, c, true) {
                    break;
                }
                any = true;
                self.at += 1;
            }
            if !any || !self.take(')') {
                self.at = start;
                return Ok(());
            }
            *flags = set;
        }
    }

    fn either(&mut self, flags: Flags) -> Result<Node, String> {
        let mut branches = vec![self.sequence(flags)?];
        while self.take('|') {
            branches.push(self.sequence(flags)?);
        }
        Ok(if branches.len() == 1 { branches.remove(0) } else { Node::Either(branches) })
    }

    fn sequence(&mut self, flags: Flags) -> Result<Node, String> {
        let mut nodes: Vec<Node> = Vec::new();
        let mut repeated_last = false;
        while let Some(c) = self.peek() {
            if matches!(c, '|' | ')') {
                break;
            }
            self.at += 1;
            if flags.verbose {
                if matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{b}' | '\u{c}') {
                    continue;
                }
                if c == '#' {
                    while self.next().is_some_and(|c| c != '\n') {}
                    continue;
                }
            }
            if matches!(c, '*' | '+' | '?' | '{') {
                let Some((min, max)) = self.repeat_range(c)? else {
                    nodes.push(literal('{', flags));
                    repeated_last = false;
                    continue;
                };
                let body = match nodes.pop() {
                    None | Some(Node::Place(_)) => return Err("nothing to repeat".into()),
                    Some(_) if repeated_last => return Err("multiple repeat".into()),
                    Some(node) => Box::new(node),
                };
                let greed = if self.take('?') {
                    Greed::Fewest
                } else if self.take('+') {
                    Greed::Possessive
                } else {
                    Greed::Most
                };
                nodes.push(Node::Repeat { body, min, max, greed });
                repeated_last = true;
                continue;
            }
            let node = match c {
                '\\' => Some(self.escape(flags)?),
                '[' => Some(self.class(flags)?),
                '.' if flags.dot_all => Some(Node::One(One::Any)),
                '.' => Some(Node::One(One::AnyButNewline)),
                '^' if flags.multiline => Some(Node::Place(Place::LineStart)),
                '^' => Some(Node::Place(Place::TextStart)),
                '$' if flags.multiline => Some(Node::Place(Place::LineEnd)),
                '$' => Some(Node::Place(Place::LastLineEnd)),
                '(' => self.parenthesis(flags)?,
                _ => Some(literal(c, flags)),
            };
            if let Some(node) = node {
                nodes.push(node);
                repeated_last = false;
            }
        }
        Ok(if nodes.len() == 1 { nodes.remove(0) } else { Node::Sequence(nodes) })
    }

    /// The bounds after a repeat sign, or `None` for a brace that is only a brace.
    fn repeat_range(&mut self, sign: char) -> Result<Option<(u32, u32)>, String> {
        match sign {
            '*' => return Ok(Some((0, UNLIMITED))),
            '+' => return Ok(Some((1, UNLIMITED))),
            '?' => return Ok(Some((0, 1))),
            _ => {}
        }
        let start = self.at;
        if self.peek() == Some('}') {
            return Ok(None);
        }
        let low = self.digits();
        let high = if self.take(',') { self.digits() } else { low.clone() };
        if !self.take('}') {
            self.at = start;
            return Ok(None);
        }
        let bound = |digits: &str, otherwise: u32| {
            if digits.is_empty() {
                return Ok(otherwise);
            }
            digits.parse::<u32>().ok().filter(|count| *count < UNLIMITED).ok_or("the repetition number is too large")
        };
        let (min, max) = (bound(&low, 0)?, bound(&high, UNLIMITED)?);
        if max < min {
            return Err("min repeat greater than max repeat".into());
        }
        Ok(Some((min, max)))
    }

    fn digits(&mut self) -> String {
        let mut digits = String::new();
        while let Some(c) = self.peek().filter(char::is_ascii_digit) {
            digits.push(c);
            self.at += 1;
        }
        digits
    }

    /// What follows an opening parenthesis; `None` for a comment.
    fn parenthesis(&mut self, flags: Flags) -> Result<Option<Node>, String> {
        if !self.take('?') {
            return self.group(None, flags).map(Some);
        }
        let kind = self.next().ok_or("unexpected end of pattern")?;
        match kind {
            'P' => match self.next() {
                Some('<') => {
                    let name = self.until('>', "group name")?;
                    self.group(Some(name), flags).map(Some)
                }
                Some('=') => {
                    let name = self.until(')', "group name")?;
                    let group = self.named(&name)?;
                    self.same_as(group, flags).map(Some)
                }
                _ => Err("unknown extension ?P".into()),
            },
            ':' => self.plain_group(flags).map(Some),
            '#' => {
                while self.next().ok_or("missing ), unterminated comment")? != ')' {}
                Ok(None)
            }
            '=' | '!' => {
                let body = Box::new(self.closed(flags)?);
                Ok(Some(Node::Look { behind: None, negated: kind == '!', body }))
            }
            '<' => {
                let negated = match self.next() {
                    Some('=') => false,
                    Some('!') => true,
                    _ => return Err("unknown extension ?<".into()),
                };
                let outermost = self.behind_from.is_none();
                self.behind_from.get_or_insert(self.widths.len());
                let body = Box::new(self.closed(flags)?);
                if outermost {
                    self.behind_from = None;
                }
                let (min, max) = self.width(&body);
                if min != max {
                    return Err("look-behind requires fixed-width pattern".into());
                }
                Ok(Some(Node::Look { behind: Some(min as usize), negated, body }))
            }
            '>' => Ok(Some(Node::Atomic(Box::new(self.closed(flags)?)))),
            '(' => self.condition(flags).map(Some),
            _ => {
                self.at -= 1;
                let scoped = self.scoped_flags(flags)?;
                self.plain_group(scoped).map(Some)
            }
        }
    }

    fn scoped_flags(&mut self, mut flags: Flags) -> Result<Flags, String> {
        let mut on = true;
        loop {
            match self.next() {
                Some(':') => return Ok(flags),
                Some('-') if on => on = false,
                Some(c) if set_flag(&mut flags, c, on) => {}
                Some(')') => {
                    return Err("global flags not at the start of the expression".into());
                }
                _ => return Err("unknown flag".into()),
            }
        }
    }

    fn condition(&mut self, flags: Flags) -> Result<Node, String> {
        let name = self.until(')', "group name")?;
        let group = match name.parse::<usize>() {
            Ok(0) => return Err("bad group number".into()),
            Ok(number) => {
                self.conditions.push(number);
                number
            }
            Err(_) => self.named(&name)?,
        };
        self.check_behind(group)?;
        let yes = self.sequence(flags)?;
        let no = if self.take('|') { self.sequence(flags)? } else { Node::Sequence(Vec::new()) };
        if self.peek() == Some('|') {
            return Err("conditional backref with more than two branches".into());
        }
        self.close()?;
        Ok(Node::IfGroup { group, yes: Box::new(yes), no: Box::new(no) })
    }

    fn group(&mut self, name: Option<String>, flags: Flags) -> Result<Node, String> {
        let number = self.widths.len();
        self.widths.push(None);
        if let Some(name) = name {
            let mut chars = name.chars();
            let starts_well = chars.next().is_some_and(|c| crate::unicode::is_word(c) && !c.is_numeric());
            if !starts_well || !chars.all(crate::unicode::is_word) {
                return Err(format!("bad character in group name {name:?}"));
            }
            if self.names.iter().any(|(known, _)| *known == name) {
                return Err(format!("redefinition of group name {name:?}"));
            }
            self.names.push((name, number));
        }
        let body = self.closed(flags)?;
        self.widths[number] = Some(self.width(&body));
        Ok(Node::Group(number, Box::new(body)))
    }

    fn plain_group(&mut self, flags: Flags) -> Result<Node, String> {
        Ok(match self.closed(flags)? {
            // "^*" is an error and "(?:^)*" is not.
            place @ Node::Place(_) => Node::Sequence(vec![place]),
            body => body,
        })
    }

    fn closed(&mut self, flags: Flags) -> Result<Node, String> {
        let body = self.either(flags)?;
        self.close()?;
        Ok(body)
    }

    fn close(&mut self) -> Result<(), String> {
        if self.take(')') { Ok(()) } else { Err("missing ), unterminated subpattern".into()) }
    }

    fn named(&self, name: &str) -> Result<usize, String> {
        self.names
            .iter()
            .find(|(known, _)| known == name)
            .map(|(_, group)| *group)
            .ok_or_else(|| format!("unknown group name {name:?}"))
    }

    fn same_as(&self, group: usize, flags: Flags) -> Result<Node, String> {
        match self.widths.get(group) {
            None => Err(format!("invalid group reference {group}")),
            Some(None) => Err("cannot refer to an open group".into()),
            Some(Some(_)) => {
                self.check_behind(group)?;
                Ok(Node::SameAsGroup { group, any_case: flags.any_case })
            }
        }
    }

    fn check_behind(&self, group: usize) -> Result<(), String> {
        if self.behind_from.is_some_and(|from| group >= from) {
            return Err("cannot refer to group defined in the same lookbehind subpattern".into());
        }
        Ok(())
    }

    fn escape(&mut self, flags: Flags) -> Result<Node, String> {
        let c = self.next().ok_or("bad escape (end of pattern)")?;
        let place = match c {
            'A' => Some(Place::TextStart),
            'Z' => Some(Place::TextEnd),
            'b' => Some(if flags.ascii { Place::AsciiWordEdge } else { Place::WordEdge }),
            'B' => Some(if flags.ascii { Place::AsciiNoWordEdge } else { Place::NoWordEdge }),
            _ => None,
        };
        if let Some(place) = place {
            return Ok(Node::Place(place));
        }
        if let Some(item) = category(c) {
            let class = Class::new_with_ascii(vec![item], false, flags.any_case, flags.ascii);
            return Ok(Node::One(One::Class(Box::new(class))));
        }
        if let Some(control) = control(c) {
            return Ok(literal(control, flags));
        }
        match c {
            'x' | 'u' | 'U' => self.hex(c).map(|c| literal(c, flags)),
            'N' => self.named_char().map(|c| literal(c, flags)),
            '0' => Ok(literal(self.octal(0, 2)?, flags)),
            '1'..='9' => {
                let mut number = c as usize - '0' as usize;
                if let Some(second) = self.peek().and_then(|c| c.to_digit(10)) {
                    self.at += 1;
                    let third = self.peek().and_then(|c| c.to_digit(8));
                    if number < 8 && second < 8 && third.is_some() {
                        self.at -= 1;
                        return Ok(literal(self.octal(number as u32, 2)?, flags));
                    }
                    number = number * 10 + second as usize;
                }
                self.same_as(number, flags)
            }
            _ if c.is_ascii_alphabetic() => Err(format!("bad escape \\{c}")),
            _ => Ok(literal(c, flags)),
        }
    }

    /// What follows `\N`, such as `{DEGREE SIGN}`.
    fn named_char(&mut self) -> Result<char, String> {
        if !self.take('{') {
            return Err("missing {".into());
        }
        let name = self.until('}', "character name")?;
        char_named(&name).ok_or_else(|| format!("undefined character name {name:?}"))
    }

    fn hex(&mut self, kind: char) -> Result<char, String> {
        let length = match kind {
            'x' => 2,
            'u' => 4,
            _ => 8,
        };
        let digits: String = self.chars[self.at..].iter().take(length).collect();
        let whole = digits.len() == length && digits.bytes().all(|b| b.is_ascii_hexdigit());
        self.at += if whole { length } else { 0 };
        whole
            .then(|| u32::from_str_radix(&digits, 16).ok().and_then(char::from_u32))
            .flatten()
            .ok_or_else(|| format!("incomplete or bad escape \\{kind}{digits}"))
    }

    fn octal(&mut self, start: u32, most: usize) -> Result<char, String> {
        let mut value = start;
        for _ in 0..most {
            let Some(digit) = self.peek().and_then(|c| c.to_digit(8)) else {
                break;
            };
            self.at += 1;
            value = value * 8 + digit;
        }
        if value > 0o377 {
            return Err("octal escape value outside of range 0-0o377".into());
        }
        char::from_u32(value).ok_or_else(|| "bad octal escape".into())
    }

    fn class(&mut self, flags: Flags) -> Result<Node, String> {
        const UNTERMINATED: &str = "unterminated character set";
        let negated = self.take('^');
        let mut items = Vec::new();
        let first = self.at;
        loop {
            let c = self.next().ok_or(UNTERMINATED)?;
            if c == ']' && self.at - 1 != first {
                break;
            }
            let low = self.class_item(c)?;
            if !self.take('-') {
                items.push(low);
                continue;
            }
            let c = self.next().ok_or(UNTERMINATED)?;
            if c == ']' {
                items.push(low);
                items.push(Item::Range('-', '-'));
                break;
            }
            match (low, self.class_item(c)?) {
                (Item::Range(low, _), Item::Range(high, _)) if low <= high => {
                    items.push(Item::Range(low, high));
                }
                _ => return Err("bad character range".into()),
            }
        }
        let class = Class::new_with_ascii(items, negated, flags.any_case, flags.ascii);
        Ok(Node::One(One::Class(Box::new(class))))
    }

    fn class_item(&mut self, c: char) -> Result<Item, String> {
        if c != '\\' {
            return Ok(Item::Range(c, c));
        }
        let c = self.next().ok_or("bad escape (end of pattern)")?;
        if let Some(item) = category(c) {
            return Ok(item);
        }
        let literal = match c {
            'b' => '\u{8}',
            'x' | 'u' | 'U' => self.hex(c)?,
            'N' => self.named_char()?,
            '0'..='7' => self.octal(c as u32 - '0' as u32, 2)?,
            _ => match control(c) {
                Some(control) => control,
                None if c.is_ascii_alphanumeric() => return Err(format!("bad escape \\{c}")),
                None => c,
            },
        };
        Ok(Item::Range(literal, literal))
    }

    /// The fewest and the most characters `node` can take.
    fn width(&self, node: &Node) -> (u64, u64) {
        let widest = |a: (u64, u64), b: (u64, u64)| (a.0.min(b.0), a.1.max(b.1));
        match node {
            Node::One(_) => (1, 1),
            Node::Place(_) | Node::Look { .. } => (0, 0),
            Node::Sequence(nodes) => nodes.iter().fold((0, 0), |total, node| {
                let width = self.width(node);
                (total.0 + width.0, total.1.saturating_add(width.1))
            }),
            Node::Either(branches) => branches.iter().map(|branch| self.width(branch)).reduce(widest).unwrap_or((0, 0)),
            Node::Group(_, body) | Node::Atomic(body) => self.width(body),
            Node::Repeat { body, min, max, .. } => {
                let width = self.width(body);
                let most = if *max == UNLIMITED { u64::MAX } else { u64::from(*max) };
                (width.0.saturating_mul(u64::from(*min)), width.1.saturating_mul(most))
            }
            Node::SameAsGroup { group, .. } => self.widths[*group].unwrap_or((0, u64::MAX)),
            Node::IfGroup { yes, no, .. } => widest(self.width(yes), self.width(no)),
        }
    }
}

fn literal(c: char, flags: Flags) -> Node {
    Node::One(if flags.any_case { One::CharAnyCase(case_key(c)) } else { One::Char(c) })
}

fn category(c: char) -> Option<Item> {
    Some(match c {
        'd' => Item::Decimal(true),
        'D' => Item::Decimal(false),
        's' => Item::Space(true),
        'S' => Item::Space(false),
        'w' => Item::Word(true),
        'W' => Item::Word(false),
        _ => return None,
    })
}

/// The character behind a letter escape such as `\n`.
pub fn control(c: char) -> Option<char> {
    Some(match c {
        'a' => '\u{7}',
        'f' => '\u{c}',
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        'v' => '\u{b}',
        _ => return None,
    })
}

fn set_flag(flags: &mut Flags, c: char, on: bool) -> bool {
    match c {
        'i' => flags.any_case = on,
        'm' => flags.multiline = on,
        's' => flags.dot_all = on,
        'x' => flags.verbose = on,
        'a' => flags.ascii = on,
        'u' if on => flags.ascii = false,
        _ => return false,
    }
    true
}
