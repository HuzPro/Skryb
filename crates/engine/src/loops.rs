//! Token budgets and repetition-loop detection and folding for generative ASR models.

const TOKENS_PER_SECOND: usize = 16;
const MIN_NEW_TOKENS: usize = 64;
const REPEATS_PER_SECOND: usize = 6;
const FEWEST_REPEATS: usize = 24;
const LONGEST_REPEATED: usize = 4;
const MAX_LOOP_UNIT_CHARS: usize = 20;
const FOLD_THRESHOLD: usize = 20;

/// Maximum tokens to generate for a clip of `seconds` length.
pub fn new_token_budget(seconds: f64) -> usize {
    MIN_NEW_TOKENS + (seconds.max(0.0) * TOKENS_PER_SECOND as f64) as usize
}

/// Whether `tokens` end in the same 1 to 4 tokens repeated more often than anyone could speak them.
pub fn is_looping(tokens: &[i32], budget: usize) -> bool {
    let times = FEWEST_REPEATS.max(budget.saturating_sub(MIN_NEW_TOKENS) * REPEATS_PER_SECOND / TOKENS_PER_SECOND);
    for size in 1..=LONGEST_REPEATED {
        let length = size * (times + 1) - 1;
        if tokens.len() >= length {
            let start = tokens.len() - length;
            if tokens[start + size..] == tokens[start..tokens.len() - size] {
                return true;
            }
        }
    }
    false
}

/// Replaces any 1..=20-char substring repeated 20 or more times in a row with a single copy.
/// Matches Python's `re.compile(r"(.{1,20}?)\1{19,}", re.DOTALL).sub(r"\1", text)` left-to-right, shortest unit first.
pub fn fold_loops(text: &str) -> String {
    if text.len() < FOLD_THRESHOLD {
        return text.to_owned();
    }
    let offsets: Vec<usize> = text.char_indices().map(|(i, _)| i).chain(std::iter::once(text.len())).collect();
    let char_count = offsets.len() - 1;
    let mut out = String::with_capacity(text.len());
    let mut pos = 0;
    while pos < char_count {
        let mut matched: Option<(usize, usize)> = None;
        let max_unit = MAX_LOOP_UNIT_CHARS.min((char_count - pos) / FOLD_THRESHOLD);
        for unit in 1..=max_unit {
            let first = &text[offsets[pos]..offsets[pos + unit]];
            let mut copies = 1;
            while pos + (copies + 1) * unit <= char_count
                && &text[offsets[pos + copies * unit]..offsets[pos + (copies + 1) * unit]] == first
            {
                copies += 1;
            }
            if copies >= FOLD_THRESHOLD {
                matched = Some((unit, copies));
                break;
            }
        }
        if let Some((unit, copies)) = matched {
            out.push_str(&text[offsets[pos]..offsets[pos + unit]]);
            pos += copies * unit;
        } else {
            out.push_str(&text[offsets[pos]..offsets[pos + 1]]);
            pos += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_budget_never_starves_short_clips_and_scales_for_long_hindi() {
        assert!(new_token_budget(0.2) >= 64);
        assert!(new_token_budget(120.0) > 5 * 120);
        assert!(new_token_budget(30.0) < new_token_budget(31.0));
        assert!(new_token_budget(45.0) >= 45 * 17);
    }

    #[test]
    fn fold_loops_collapses_stuck_repetitions_and_keeps_normal_speech() {
        let cases = [
            (format!("Oh,{}", " oh,".repeat(95)), "Oh, oh,".to_owned()),
            (format!("Tick.{} Ti", " Tick.".repeat(47)), "Tick. Ti".to_owned()),
            (
                format!("We met at nine. {}and then we left.", "ha ".repeat(300)),
                "We met at nine. ha and then we left.".to_owned(),
            ),
            ("नहीं, ".repeat(120), "नहीं, ".to_owned()),
            (format!("{}شكرا", "لا ".repeat(40)), "لا شكرا".to_owned()),
            (format!("A{}h!", "a".repeat(500)), "Aah!".to_owned()),
        ];
        for (written, kept) in cases {
            assert_eq!(fold_loops(&written), kept);
        }

        let nineteen = "one two three four five six seven eight nine ten ".repeat(19);
        for said in [
            "",
            " ",
            "No, no, no, no. I said no.",
            nineteen.as_str(),
            "My number is 0000 0000 0000, extension 000.",
            "ha ha ha ha ha ha ha ha",
            "नहीं नहीं नहीं, रुको",
            "Wait... what?!?!?!",
        ] {
            assert_eq!(fold_loops(said), said);
        }
    }

    #[test]
    fn is_looping_stops_stuck_decoding_without_cutting_natural_repeats() {
        for (word, seconds, copies) in [
            (&[11, 12][..], 8.0, 48),
            (&[11][..], 8.0, 48),
            (&[11, 12, 13, 14][..], 1.2, 24),
            (&[11, 12][..], 18.0, 108),
            (&[11][..], 44.9, 269),
            (&[11, 12][..], 0.3, 24),
        ] {
            let budget = new_token_budget(seconds);
            let mut enough = vec![5, 6, 7];
            for _ in 0..copies {
                enough.extend_from_slice(word);
            }
            enough.extend_from_slice(&word[..word.len() - 1]);
            assert!(is_looping(&enough, budget));
            assert!(!is_looping(&enough[..enough.len() - 1], budget));
            let mut broken = enough.clone();
            broken.push(9);
            assert!(!is_looping(&broken, budget));
        }

        for seconds in [1.0, 4.0, 8.0, 18.0, 45.0] {
            for (word, rate) in
                [(&[11, 12][..], 5.0), (&[11][..], 5.0), (&[11, 12, 13][..], 4.7), (&[11, 12, 13, 14, 15, 16][..], 3.0)]
            {
                let mut said = Vec::new();
                for _ in 0..(rate * seconds) as usize {
                    said.extend_from_slice(word);
                }
                let budget = new_token_budget(seconds);
                for n in 1..=said.len() {
                    assert!(!is_looping(&said[..n], budget));
                }
            }
        }
    }

    #[test]
    fn loop_stop_ends_on_a_whole_word_and_never_triggers_on_counting() {
        for word in [&["Oh", ","][..], &["Ha"][..], &["C", "ough", "."][..], &["St", "op", " it", "!"][..]] {
            let mut vocab: Vec<String> = word.iter().map(|s| (*s).to_owned()).collect();
            let mut again = vec![format!(" {}", word[0].to_lowercase())];
            again.extend(word[1..].iter().map(|s| (*s).to_owned()));
            for piece in &again {
                if !vocab.contains(piece) {
                    vocab.push(piece.clone());
                }
            }
            let mut pieces: Vec<String> = word.iter().map(|s| (*s).to_owned()).collect();
            for _ in 0..200 {
                pieces.extend(again.iter().cloned());
            }
            let tokens: Vec<i32> = pieces.iter().map(|p| vocab.iter().position(|v| v == p).unwrap() as i32).collect();
            let budget = new_token_budget(8.0);
            let ended = (1..=tokens.len()).find(|&n| is_looping(&tokens[..n], budget)).unwrap();
            assert!(pieces[ended - 1] == word[word.len() - 1] || word.len() == 1);
        }

        let counted: Vec<i32> = (0..100).flat_map(|n| [1000 + n, 11]).collect();
        let budget = new_token_budget(4.0);
        for n in 1..=counted.len() {
            assert!(!is_looping(&counted[..n], budget));
        }
    }
}
