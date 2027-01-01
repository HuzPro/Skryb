//! Cleaning engine transcripts for characters Parakeet has no word piece for.

use std::sync::LazyLock;

use regex::Regex;

const UNKNOWN: &str = "<unk>";

static SENTENCEPIECE_UNK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r" ?\u{2047} ?").unwrap());
static ONLY_IN_MALTESE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)[ħġċ]").unwrap());
static WITH_SPACE_BEFORE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?:^|\s+)<unk>|<unk>").unwrap());

fn is_greek(c: char) -> bool {
    ('\u{0370}'..='\u{03ff}').contains(&c) || ('\u{1f00}'..='\u{1fff}').contains(&c)
}

fn is_python_word(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

fn is_maltese_letter(c: char) -> bool {
    c.is_alphabetic()
}

/// Replaces `<unk>` (and SentencePiece's ` ⁇ `) with the missing Greek or Maltese letter where context determines it,
/// and drops it elsewhere without leaving doubled spaces.
pub fn in_known_letters(text: &str) -> String {
    let mut current = SENTENCEPIECE_UNK.replace_all(text, UNKNOWN).into_owned();
    if !current.contains(UNKNOWN) {
        return current;
    }

    current = replace_greek_unknowns(&current);
    if ONLY_IN_MALTESE.is_match(&current) {
        current = replace_maltese_apostrophes(&current);
    }

    // Remove remaining `<unk>`, eating leading whitespace when not followed by a word char.
    let mut out = String::with_capacity(current.len());
    let mut last = 0;
    for m in WITH_SPACE_BEFORE.find_iter(&current) {
        let after = current[m.end()..].chars().next();
        if m.as_str() != UNKNOWN && after.is_some_and(is_python_word) {
            let unk_at = m.end() - UNKNOWN.len();
            out.push_str(&current[last..unk_at]);
        } else {
            out.push_str(&current[last..m.start()]);
        }
        last = m.end();
    }
    out.push_str(&current[last..]);
    out.trim().to_owned()
}

fn replace_greek_unknowns(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find(UNKNOWN) {
        let before = &rest[..pos];
        let after = &rest[pos + UNKNOWN.len()..];
        let prev = before.chars().next_back();
        let next = after.chars().next();
        out.push_str(before);
        if prev.is_some_and(is_greek) && !next.is_some_and(is_python_word) {
            out.push('ς');
        } else if prev == Some('ο') && next.is_some_and(is_greek) {
            out.push('ϋ');
        } else if prev.is_some_and(is_greek) && next.is_some_and(is_greek) {
            out.push('ΐ');
        } else {
            out.push_str(UNKNOWN);
        }
        rest = after;
    }
    out.push_str(rest);
    out
}

fn replace_maltese_apostrophes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find(UNKNOWN) {
        let before = &rest[..pos];
        let prev = before.chars().next_back();
        out.push_str(before);
        if prev.is_some_and(is_maltese_letter) {
            out.push('\'');
        } else {
            out.push_str(UNKNOWN);
        }
        rest = &rest[pos + UNKNOWN.len()..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Transcript;

    #[test]
    fn transcript_stores_fields_and_detects_empty() {
        let t = Transcript::new("hello world", Some("en"), 0.95, 1.5);
        assert_eq!(t.text, "hello world");
        assert_eq!(t.language.as_deref(), Some("en"));
        assert_eq!(t.language_probability, 0.95);
        assert_eq!(t.seconds, 1.5);
        assert!(!t.is_empty());

        assert!(Transcript::new("", Some("en"), 0.0, 0.0).is_empty());
        assert!(Transcript::new("   \n\t  ", Some("en"), 0.0, 0.0).is_empty());
    }

    #[test]
    fn greek_words_end_in_their_sigma_and_keep_diaeresis() {
        for unk in ["<unk>", " \u{2047} "] {
            let heard = format!("Ο ζαμπίτο{unk} του Βελίδη είναι καλό{unk}, είπε ο Μάρτο{unk}. Τι{unk}; Τη{unk}");
            assert_eq!(in_known_letters(heard.trim()), "Ο ζαμπίτος του Βελίδη είναι καλός, είπε ο Μάρτος. Τις; Της");
            assert_eq!(
                in_known_letters(&format!("Ο προ{unk}πολογισμός του Μα{unk}ου.")),
                "Ο προϋπολογισμός του Μαΐου."
            );
        }
    }

    #[test]
    fn maltese_apostrophes_come_back() {
        for unk in ["<unk>", " \u{2047} "] {
            assert_eq!(
                in_known_letters(&format!("Il-ħanut ta{unk} Zorbit b{unk}kollox.")),
                "Il-ħanut ta' Zorbit b'kollox."
            );
        }
    }

    #[test]
    fn unknown_marks_elsewhere_disappear_without_a_trace() {
        let cases = [
            ("The Zorbit{} is new.", "The Zorbit is new."),
            ("The Zorbit{}{} is new.", "The Zorbit is new."),
            ("Write to zorbit{}example.", "Write to zorbitexample."),
            ("One {} two", "One two"),
            ("One {}, two", "One, two"),
            ("{} one", "one"),
            ("{}urbo and {}ora", "urbo and ora"),
            ("one {}", "one"),
            ("a {}Zorbit{}, he said", "a Zorbit, he said"),
            ("και {} ζαμπίτο", "και ζαμπίτο"),
            ("{}", ""),
        ];
        for unk in ["<unk>", " \u{2047} "] {
            for (template, expected) in cases {
                let heard = template.replace("{}", unk);
                assert_eq!(in_known_letters(heard.trim()), expected, "unk={unk:?} input={heard:?}");
            }
        }
    }

    #[test]
    fn text_without_unknown_marks_stays_untouched() {
        let text = "  Two  spaces,\na line and ζαμπίτο \n";
        assert_eq!(in_known_letters(text), text);
        assert_eq!(Transcript::new(text, Some("en"), 0.0, 0.0).text, text);
    }
}
