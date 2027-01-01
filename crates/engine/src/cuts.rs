//! Mends sentence boundaries across pause-split pieces using a 5 s + 5 s window around each cut.

use crate::{SAMPLE_RATE, long_audio};

/// Samples kept on each side of a cut when reading across it.
pub const AROUND_SAMPLES: usize = 5 * SAMPLE_RATE;

/// Mends `texts` of `parts` at every cut where words can be matched, reading each seam via `read`.
/// `read` receives the audio around the cut and its negative index (`-1 - at`).
pub fn mended<F>(texts: &[String], parts: &[&[f32]], mut read: F) -> Vec<String>
where
    F: FnMut(&[f32], i64) -> String,
{
    mended_batched(texts, parts, |around, at| read(around, at), None::<fn(&[(Vec<f32>, i64)]) -> Vec<String>>)
}

/// Like [`mended`], but when two or more cuts need reading and `read_all` is provided, reads all cuts in one batch.
pub fn mended_batched<F, B>(texts: &[String], parts: &[&[f32]], mut read: F, read_all: Option<B>) -> Vec<String>
where
    F: FnMut(&[f32], i64) -> String,
    B: FnOnce(&[(Vec<f32>, i64)]) -> Vec<String>,
{
    let mut out = texts.to_vec();
    let count = out.len().min(parts.len());
    let mut cuts: Vec<(usize, Vec<f32>)> = Vec::new();
    for at in 0..count.saturating_sub(1) {
        if long_audio::can_mend(&out[at], &out[at + 1]) {
            cuts.push((at, long_audio::around(parts, at)));
        }
    }
    if let Some(batch) = read_all
        && cuts.len() >= 2
    {
        let batch_input: Vec<(Vec<f32>, i64)> =
            cuts.iter().map(|(at, around)| (around.clone(), -1 - *at as i64)).collect();
        let heards = batch(&batch_input);
        for ((at, _), heard) in cuts.iter().zip(heards) {
            long_audio::mend(&mut out, *at, &heard);
        }
        return out;
    }
    for (at, around) in cuts {
        let heard = read(&around, -1 - at as i64);
        long_audio::mend(&mut out, at, &heard);
    }
    out
}

/// Splits `samples` into pieces of at most `longest` samples, cutting at the quietest 100 ms of the trailing 5 s.
pub fn split_at_pauses(mut samples: &[f32], longest: usize) -> Vec<&[f32]> {
    if samples.is_empty() {
        return Vec::new();
    }
    let search = (5 * SAMPLE_RATE).min(longest);
    let window = SAMPLE_RATE / 10;
    let mut pieces = Vec::new();
    while samples.len() > longest {
        let from = longest.saturating_sub(search);
        let loudness = |chunk: &[f32]| chunk.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>();
        let quietest = samples[from..longest]
            .chunks_exact(window)
            .map(loudness)
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |(at, _)| at);
        let cut = (from + (quietest + 1) * window).min(samples.len());
        let (piece, rest) = samples.split_at(cut);
        pieces.push(piece);
        samples = rest;
    }
    if !samples.is_empty() {
        pieces.push(samples);
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meeting(before: &str, after: &str, heard: &str) -> (String, String) {
        let sound = vec![0.0_f32; 30 * SAMPLE_RATE];
        let res = mended(&[before.to_owned(), after.to_owned()], &[&sound, &sound], |_, _| heard.to_owned());
        (res[0].clone(), res[1].clone())
    }

    #[test]
    fn what_is_heard_across_the_cut_decides_how_texts_meet() {
        let cases = [
            ("We met at the old station.", "And then we left.", "at the old station and then we", "station and"),
            (
                "We met at the old station.",
                "And then we left.",
                "At the old station, and then we left.",
                "station, and",
            ),
            ("Is that the old station.", "It is closed.", "that the old station? It is", "station? It"),
            (
                "Er wartet vor dem Haus.",
                "Übrigens nicht allein.",
                "wartet vor dem Haus, übrigens nicht",
                "Haus, übrigens",
            ),
            ("We came and we saw and.", "We left again.", "we came and we saw, and we left again", "saw and we left"),
            ("نراجع الأرقام مع الفريق.", "بعد الغداء.", "الأرقام مع الفريق بعد الغداء.", "الفريق بعد"),
        ];
        for (before, after, heard, expected_meet) in cases {
            let (first, second) = meeting(before, after, heard);
            let joined = format!("{first} {second}");
            assert!(joined.contains(expected_meet), "expected {expected_meet:?} in {joined:?}");
        }
    }

    #[test]
    fn cuts_without_matching_words_or_spaces_stay_unchanged() {
        let (before, after) = ("We met at the old station.", "And then we left.");
        for heard in ["Trains are late today.", "a new station and trains", ""] {
            assert_eq!(meeting(before, after, heard), (before.to_owned(), after.to_owned()));
        }

        let sound = vec![0.0_f32; 30 * SAMPLE_RATE];
        for texts in [
            vec!["駅で会いました。".to_owned(), "それから帰りました。".to_owned()],
            vec![before.to_owned(), String::new()],
            vec![String::new(), after.to_owned()],
        ] {
            let out = mended(&texts, &[&sound, &sound], |_, _| panic!("should not read across cut"));
            assert_eq!(out, texts);
        }
    }

    #[test]
    fn mended_batched_uses_batch_callback_when_two_or_more_cuts() {
        let sound = vec![0.0_f32; 10 * SAMPLE_RATE];
        let texts = vec![
            "We walked to the river.".to_owned(),
            "And saw a boat.".to_owned(),
            "Then we crossed over.".to_owned(),
        ];
        let mut batched = Vec::new();
        let out = mended_batched(
            &texts,
            &[&sound, &sound, &sound],
            |_, _| panic!("single read should not be called"),
            Some(|cuts: &[(Vec<f32>, i64)]| {
                batched.extend(cuts.iter().map(|(_, idx)| *idx));
                vec!["walked to the river and saw a boat".to_owned(), "saw a boat then we crossed over".to_owned()]
            }),
        );
        assert_eq!(batched, [-1, -2]);
        assert_eq!(out, ["We walked to the river", "and saw a boat", "then we crossed over."]);
    }
}
