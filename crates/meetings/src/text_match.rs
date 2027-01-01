//! Unicode-aware case folding, whitespace splitting, rounding, matching, and SequenceMatcher blocks.

use std::collections::HashMap;

/// Text with every difference of case removed, for comparing.
pub(crate) fn fold(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    let mut folded = String::with_capacity(text.len());
    for c in text.chars() {
        push_folded_char(&mut folded, c);
    }
    folded
}

pub(crate) fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

pub(crate) fn split_words(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_space).filter(|word| !word.is_empty())
}

/// `value` with `places` decimals, ties rounded to the even digit.
pub(crate) fn rounded(value: f64, places: usize) -> f64 {
    format!("{value:.places$}").parse().unwrap_or(value)
}

/// Whether `c` matches Python's `\w` word character class.
pub(crate) fn is_word_char(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    c.is_alphanumeric() || c == '_'
}

/// Whether `c` matches Python's `\s` whitespace class.
pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// Non-overlapping case-insensitive byte spans `(start, end)` of `needle` inside `haystack`.
pub(crate) fn find_ci_matches(haystack: &str, needle: &str, whole_word: bool) -> Vec<(usize, usize)> {
    if needle.is_empty() || haystack.is_empty() {
        return Vec::new();
    }
    let folded_needle = fold(needle);
    if folded_needle.is_empty() {
        return Vec::new();
    }
    let mut folded = String::with_capacity(haystack.len());
    let mut orig_starts: Vec<usize> = Vec::with_capacity(haystack.len());
    let mut orig_ends: Vec<usize> = Vec::with_capacity(haystack.len());
    let mut is_unit_start: Vec<bool> = Vec::with_capacity(haystack.len());
    let mut is_unit_end: Vec<bool> = Vec::with_capacity(haystack.len());

    for (byte_start, ch) in haystack.char_indices() {
        let byte_end = byte_start + ch.len_utf8();
        let f_start = folded.len();
        push_folded_char(&mut folded, ch);
        let f_end = folded.len();
        for pos in f_start..f_end {
            orig_starts.push(byte_start);
            orig_ends.push(byte_end);
            is_unit_start.push(pos == f_start);
            is_unit_end.push(pos + 1 == f_end);
        }
    }

    let mut matches = Vec::new();
    let mut pos = 0;
    while pos <= folded.len() {
        let Some(rel) = folded[pos..].find(&folded_needle) else {
            break;
        };
        let start = pos + rel;
        let end = start + folded_needle.len();
        if is_unit_start[start] && is_unit_end[end - 1] {
            let orig_start = orig_starts[start];
            let orig_end = orig_ends[end - 1];
            if !whole_word || is_whole_word_boundary(haystack, orig_start, orig_end) {
                matches.push((orig_start, orig_end));
                pos = end;
                continue;
            }
        }
        let step = folded[start..].chars().next().map_or(1, char::len_utf8);
        pos = start + step;
    }
    matches
}

fn push_folded_char(out: &mut String, c: char) {
    match c {
        'ı' => out.push(c),
        'ẞ' => out.push_str("ss"),
        _ if c.is_ascii() => out.push(c.to_ascii_lowercase()),
        _ => out.extend(c.to_uppercase().flat_map(char::to_lowercase)),
    }
}

fn is_whole_word_boundary(haystack: &str, start: usize, end: usize) -> bool {
    let before_ok = haystack[..start].chars().next_back().is_none_or(|c| !is_word_char(c));
    let after_ok = haystack[end..].chars().next().is_none_or(|c| !is_word_char(c));
    before_ok && after_ok
}

/// Total length of matching blocks as computed by Python's `difflib.SequenceMatcher(..., autojunk=False)`.
pub(crate) fn matching_block_total(a: &[String], b: &[String]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let mut b2j: HashMap<&str, Vec<usize>> = HashMap::new();
    for (j, word) in b.iter().enumerate() {
        b2j.entry(word.as_str()).or_default().push(j);
    }
    let mut queue = vec![(0usize, a.len(), 0usize, b.len())];
    let mut total = 0usize;
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = find_longest_match(a, &b2j, alo, ahi, blo, bhi);
        if k > 0 {
            total += k;
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    total
}

fn find_longest_match(
    a: &[String],
    b2j: &HashMap<&str, Vec<usize>>,
    alo: usize,
    ahi: usize,
    blo: usize,
    bhi: usize,
) -> (usize, usize, usize) {
    let (mut best_i, mut best_j, mut best_size) = (alo, blo, 0usize);
    let mut j2len: HashMap<usize, usize> = HashMap::new();
    for (offset, word) in a[alo..ahi].iter().enumerate() {
        let i = alo + offset;
        let mut new_j2len: HashMap<usize, usize> = HashMap::new();
        if let Some(positions) = b2j.get(word.as_str()) {
            for &j in positions {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                let k = j.checked_sub(1).and_then(|prev| j2len.get(&prev).copied()).unwrap_or(0) + 1;
                new_j2len.insert(j, k);
                if k > best_size {
                    best_i = i + 1 - k;
                    best_j = j + 1 - k;
                    best_size = k;
                }
            }
        }
        j2len = new_j2len;
    }
    (best_i, best_j, best_size)
}
