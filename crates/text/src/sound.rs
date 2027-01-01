//! Which words sound alike: the metaphone key and the number of edits between two spellings.
//!
//! From the jellyfish library 1.2.1 (MIT, see THIRD-PARTY.txt), giving the same keys and distances.

use std::collections::HashMap;

use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

fn is_vowel(c: char) -> bool {
    matches!(c, 'A' | 'E' | 'I' | 'O' | 'U')
}

fn softens(c: char) -> bool {
    matches!(c, 'I' | 'E' | 'Y')
}

/// Stands after the last letter.
const END: char = '*';

pub fn metaphone(text: &str) -> String {
    let upper = text.to_uppercase();
    let letters: Vec<char> = upper.nfkd().collect();
    let starts_silent = ["KN", "GN", "PN", "WR", "AE"].iter().any(|silent| upper.starts_with(silent));
    let letters = &letters[usize::from(starts_silent)..];
    let at = |index: usize| letters.get(index).copied().unwrap_or(END);

    let mut key = String::new();
    let mut i = 0;
    while i < letters.len() {
        let (c, next, after) = (letters[i], at(i + 1), at(i + 2));
        let previous = i.checked_sub(1).map(|before| letters[before]);
        if c == next && c != 'C' {
            i += 1;
            continue;
        }
        let sh_sound = next == 'I' && matches!(after, 'O' | 'A');
        match c {
            _ if is_vowel(c) => {
                if previous.is_none_or(|p| p == ' ') {
                    key.push(c);
                }
            }
            'B' if previous != Some('M') || next != END => key.push('B'),
            'C' => {
                if next == 'I' && after == 'A' || next == 'H' {
                    i += 1;
                    key.push('X');
                } else if softens(next) {
                    i += 1;
                    key.push('S');
                } else {
                    key.push('K');
                }
            }
            'D' => {
                if next == 'G' && softens(after) {
                    i += 2;
                    key.push('J');
                } else {
                    key.push('T');
                }
            }
            'F' | 'J' | 'L' | 'M' | 'N' | 'R' => key.push(c),
            'G' => {
                if softens(next) {
                    key.push('J');
                } else if (next == 'H' && after != END && !is_vowel(after)) || (next == 'N' && after == END) {
                    i += 1;
                } else {
                    key.push('K');
                }
            }
            'H' if previous.is_none_or(|p| !is_vowel(p)) || is_vowel(next) => key.push('H'),
            'K' if previous != Some('C') => key.push('K'),
            'P' if next == 'H' => {
                i += 1;
                key.push('F');
            }
            'P' => key.push('P'),
            'Q' => key.push('K'),
            'S' if next == 'H' => {
                i += 1;
                key.push('X');
            }
            'S' if sh_sound => {
                i += 2;
                key.push('X');
            }
            'S' | 'Z' => key.push('S'),
            'T' if sh_sound => key.push('X'),
            'T' if next == 'H' => {
                i += 1;
                key.push('0');
            }
            'T' if next != 'C' || after != 'H' => key.push('T'),
            'V' => key.push('F'),
            'W' if i == 0 && next == 'H' => {
                i += 1;
                key.push('W');
            }
            'W' if is_vowel(next) => key.push('W'),
            'X' if i > 0 => key.push_str("KS"),
            'X' if next == 'H' || sh_sound => key.push('X'),
            'X' => key.push('S'),
            'Y' if is_vowel(next) => key.push('Y'),
            ' ' if !key.is_empty() && !key.ends_with(' ') => key.push(' '),
            _ => {}
        }
        i += 1;
    }
    key
}

/// The share of letters two spellings differ by, a swap of two neighbours counting once.
pub fn distance(first: &str, second: &str) -> f64 {
    let longest = first.chars().count().max(second.chars().count());
    if longest == 0 {
        return 0.0;
    }
    edits(first, second) as f64 / longest as f64
}

pub(crate) fn edits(first: &str, second: &str) -> usize {
    if first == second {
        return 0;
    }
    let first: Vec<&str> = first.graphemes(true).collect();
    let second: Vec<&str> = second.graphemes(true).collect();
    let width = second.len() + 2;
    let far = first.len() + second.len();
    let cell = |row: usize, column: usize| width * row + column;
    let mut edits = vec![0; (first.len() + 2) * width];
    for row in 0..=first.len() {
        edits[cell(row + 1, 0)] = far;
        edits[cell(row + 1, 1)] = row;
    }
    for column in 0..=second.len() {
        edits[cell(0, column + 1)] = far;
        edits[cell(1, column + 1)] = column;
    }
    let mut last_row: HashMap<&str, usize> = HashMap::new();
    for row in 1..=first.len() {
        let mut last_column = 0;
        for column in 1..=second.len() {
            let same_row = last_row.get(second[column - 1]).copied().unwrap_or(0);
            let same_column = last_column;
            let is_same = first[row - 1] == second[column - 1];
            if is_same {
                last_column = column;
            }
            let replaced = edits[cell(row, column)] + usize::from(!is_same);
            let inserted = edits[cell(row + 1, column)] + 1;
            let deleted = edits[cell(row, column + 1)] + 1;
            let swapped = edits[cell(same_row, same_column)] + (row - same_row - 1) + 1 + (column - same_column - 1);
            edits[cell(row + 1, column + 1)] = replaced.min(inserted).min(deleted).min(swapped);
        }
        last_row.insert(first[row - 1], row);
    }
    edits[cell(first.len() + 1, second.len() + 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_that_sound_alike_share_a_key() {
        assert_eq!(metaphone("mikaela"), metaphone("Mykaela"));
        assert_eq!(metaphone("knight"), "NT");
        assert_eq!(metaphone("Thumb"), "0M");
        assert_eq!(metaphone(""), "");
    }

    #[test]
    fn swapped_neighbours_count_as_one_edit_and_an_accent_with_its_letter_as_one() {
        assert_eq!(edits("tarik", "tairk"), 1);
        assert_eq!(edits("jose\u{301}", "jose"), 1);
        assert_eq!(distance("", ""), 0.0);
        assert_eq!(distance("abcd", "abce"), 0.25);
    }
}
