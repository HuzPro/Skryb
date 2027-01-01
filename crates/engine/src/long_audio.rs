//! A recording too long for one go is read in parts, cut where the speaker pauses, and the texts are joined so that the
//! cut leaves no full stop or capital of its own.

use crate::SAMPLE_RATE;

const LONGEST_WHOLE: usize = 45 * SAMPLE_RATE;
const PIECE: usize = 30 * SAMPLE_RATE;
const SEARCH: usize = 5 * SAMPLE_RATE;
const WINDOW: usize = SAMPLE_RATE / 10;
const AROUND: usize = 5 * SAMPLE_RATE;
const WORDS_AROUND: usize = 4;
const FEWEST_ALIKE: usize = 4;

pub fn pieces(samples: &[f32]) -> Vec<&[f32]> {
    if samples.len() <= LONGEST_WHOLE {
        return vec![samples];
    }
    split_at_pauses(samples, PIECE)
}

/// Pieces of at most `longest`, each cut at the quietest 100 ms of the five seconds before that.
fn split_at_pauses(mut samples: &[f32], longest: usize) -> Vec<&[f32]> {
    let mut pieces = Vec::new();
    while samples.len() > longest {
        let from = longest - SEARCH;
        let loudness = |window: &[f32]| window.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>();
        let quietest = samples[from..longest]
            .chunks_exact(WINDOW)
            .map(loudness)
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |(at, _)| at);
        let (piece, rest) = samples.split_at(from + (quietest + 1) * WINDOW);
        pieces.push(piece);
        samples = rest;
    }
    if !samples.is_empty() {
        pieces.push(samples);
    }
    pieces
}

/// The sound around the cut after part `at`, for [`mend`].
pub fn around(parts: &[&[f32]], at: usize) -> Vec<f32> {
    let (one, other) = (parts[at], parts[at + 1]);
    [&one[one.len().saturating_sub(AROUND)..], &other[..other.len().min(AROUND)]].concat()
}

/// Whether there are words to look for around the cut. A language written without spaces has none.
pub fn can_mend(before: &str, after: &str) -> bool {
    before.contains(' ') && !after.is_empty()
}

/// Where the texts `at` and after it meet, the mark and the capital `heard` in the sound around the cut. No word changes.
pub fn mend(texts: &mut [String], at: usize, heard: &str) {
    if let Some((before, after)) = met(&texts[at], &texts[at + 1], heard) {
        texts[at] = before;
        texts[at + 1] = after;
    }
}

fn met(before: &str, after: &str, heard: &str) -> Option<(String, String)> {
    let ours: Vec<&str> = before.split_whitespace().collect();
    let others: Vec<&str> = after.split_whitespace().collect();
    let words: Vec<&str> = heard.split_whitespace().collect();
    let back: Vec<String> = ours.iter().rev().take(WORDS_AROUND).map(|w| bare(w)).collect();
    let on: Vec<String> = others.iter().take(WORDS_AROUND).map(|w| bare(w)).collect();
    let bare: Vec<String> = words.iter().map(|w| bare(w)).collect();
    let alike = |at: usize| {
        let backwards = bare[..at].iter().rev().zip(&back).filter(|(a, b)| a == b);
        let onwards = bare[at..].iter().zip(&on).filter(|(a, b)| a == b);
        backwards.count() + onwards.count()
    };
    let (last, first) = (back.first()?, on.first()?);
    let mut meet = None;
    for at in (1..bare.len()).filter(|&at| bare[at - 1] == *last && bare[at] == *first) {
        if meet.is_none_or(|(_, best)| alike(at) > best) {
            meet = Some((at, alike(at)));
        }
    }
    let (meet, _) = meet.filter(|(_, alike)| *alike >= FEWEST_ALIKE)?;
    let head = [&ours[..ours.len() - 1], &words[meet - 1..meet]].concat();
    let tail = [&words[meet..=meet], &others[1..]].concat();
    Some((head.join(" "), tail.join(" ")))
}

fn bare(word: &str) -> String {
    let kept = |c: &char| crate::marks::is_word(*c) || *c == '\'';
    word.to_lowercase().chars().filter(kept).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recording_of_45_seconds_is_read_whole_and_a_longer_one_is_cut_in_its_pause() {
        let mut samples = vec![0.3_f32; 46 * SAMPLE_RATE];
        assert_eq!(pieces(&samples[..LONGEST_WHOLE]).len(), 1);
        let pause = 27 * SAMPLE_RATE;
        samples[pause..pause + WINDOW].fill(0.0);
        let cut = pieces(&samples);
        assert_eq!(cut.len(), 2);
        assert_eq!(cut[0].len(), pause + WINDOW);
        assert_eq!(cut.iter().map(|p| p.len()).sum::<usize>(), samples.len());
    }

    fn mended(one: &str, other: &str, heard: &str) -> (String, String) {
        let mut texts = [one.to_owned(), other.to_owned()];
        mend(&mut texts, 0, heard);
        let [one, other] = texts;
        (one, other)
    }

    #[test]
    fn a_sentence_that_went_on_across_the_cut_loses_the_full_stop_and_the_capital() {
        assert_eq!(
            mended("We walked down to the river.", "And then we swam across.", "down to the river and then we swam"),
            ("We walked down to the river".into(), "and then we swam across.".into())
        );
    }

    #[test]
    fn words_that_were_not_heard_again_stay_as_they_are() {
        let kept = ("The first part ends.".to_owned(), "The next begins.".to_owned());
        assert_eq!(mended(&kept.0, &kept.1, "something else entirely was said here"), kept);
        assert_eq!(mended(&kept.0, &kept.1, ""), kept);
    }

    #[test]
    fn what_is_read_again_is_five_seconds_on_each_side_of_the_cut() {
        let (one, other) = (vec![0.1_f32; 8 * SAMPLE_RATE], vec![0.2_f32; 3 * SAMPLE_RATE]);
        let around = around(&[&one, &other], 0);
        assert_eq!(around.len(), 8 * SAMPLE_RATE);
        assert_eq!((around[AROUND - 1], around[AROUND]), (0.1, 0.2));
        assert!(can_mend("two words", "more"));
        assert!(!can_mend("你好世界", "再见") && !can_mend("two words", ""));
    }
}
