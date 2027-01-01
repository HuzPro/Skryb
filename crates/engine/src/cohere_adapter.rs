//! Shared Cohere Transcribe 2.0 adapter logic over any GPU, CPU, or mock `CohereBackend`.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::Instant;

use crate::cohere_writer::{Asked, CohereWriter, MOST_WRITTEN, Written};
use crate::cpu_pack_file::{LoadError, PackView};
use crate::cuts::{mended_batched, split_at_pauses};
use crate::loops::{fold_loops, new_token_budget};
use crate::qwen::{SoFar, audio_fingerprint};
use crate::{EngineError, Result, SAMPLE_RATE, Transcript};

/// Longest audio piece Cohere encodes in one pass (35 seconds).
pub const LONGEST_SAMPLES: usize = 35 * SAMPLE_RATE;
const ALTERNATIVES_MAX_SAMPLES: usize = 3 * SAMPLE_RATE;
const WITHOUT_SPACES: [&str; 2] = ["ja", "zh"];
const VAD_WINDOW: usize = 512;
const LOUD_TARGET: f32 = 0.5;

/// Optional voice-activity probability detector (one value per 32 ms / 512-sample window).
pub type VoiceDetector = Arc<dyn Fn(&[f32]) -> Vec<f32> + Send + Sync>;

/// Low-level Cohere inference backend (GPU `ct_*`, CPU `ct_cpu_*`, or test double).
pub trait CohereBackend: Send {
    fn vocabulary(&self) -> usize;
    fn pieces(&self) -> std::result::Result<Vec<String>, LoadError>;
    fn listen(&mut self, samples: &[f32], drop: Option<&AtomicI32>) -> Result<usize>;
    fn read(&mut self, tokens: &[i32], start: usize, wanted: usize) -> Result<Vec<f32>>;

    fn supports_lines(&self) -> bool {
        false
    }

    fn listen_at(&mut self, _place: usize, _samples: &[f32], _drop: &AtomicI32) -> Result<Option<usize>> {
        Ok(None)
    }

    fn read_lines(&mut self, _asked: &[(usize, Asked)]) -> Result<Vec<Vec<f32>>> {
        Err(EngineError::new("batched lines not supported by this Cohere backend"))
    }

    fn free_lines(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Reads and validates the `vocab` JSON tensor from a `PKCPU002` Cohere pack file.
pub fn read_cohere_pieces(packed: &Path, expected_vocab: usize) -> std::result::Result<Vec<String>, LoadError> {
    let view = PackView::open(packed)?;
    let raw = view.read_bytes("vocab")?;
    let pieces: Vec<String> = serde_json::from_slice(&raw).map_err(|e| LoadError::Corrupt(e.to_string()))?;
    if pieces.len() != expected_vocab {
        return Err(LoadError::Corrupt(format!("{} word pieces for {expected_vocab} tokens", pieces.len())));
    }
    Ok(pieces)
}

/// Scales `samples` to peak `0.5` and runs `detector` on whole 512-sample (32 ms) windows.
pub fn chances_of_a_voice(samples: &[f32], detector: &VoiceDetector) -> Vec<f32> {
    let usable = samples.len() / VAD_WINDOW * VAD_WINDOW;
    if usable == 0 {
        return vec![0.5];
    }
    let max_abs = samples.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    let scale = LOUD_TARGET / max_abs.max(1e-6);
    let louder: Vec<f32> = samples[..usable].iter().map(|&s| s * scale).collect();
    detector(&louder)
}

/// Default neutral voice probability detector used when no Silero VAD is attached.
pub fn default_voice_detector() -> VoiceDetector {
    Arc::new(|samples: &[f32]| vec![0.5; (samples.len() / VAD_WINDOW).max(1)])
}

/// Core stateful Cohere transcriber shared by CPU and GPU adapters.
pub struct CohereCore<B: CohereBackend> {
    pub backend: B,
    pub writer: CohereWriter,
    pub voice: VoiceDetector,
    pub default_language: Option<String>,
    last_listened: Option<(usize, u64)>,
}

impl<B: CohereBackend> CohereCore<B> {
    pub fn new(
        backend: B,
        default_language: Option<String>,
        voice: VoiceDetector,
    ) -> std::result::Result<Self, LoadError> {
        let pieces = backend.pieces()?;
        let writer = CohereWriter::new(&pieces).map_err(|e| LoadError::Corrupt(e.message))?;
        Ok(Self::with_writer(backend, writer, default_language, voice))
    }

    /// Creates a `CohereCore` reusing an existing [`CohereWriter`] (preserving `spoken_here` across rest/wake).
    pub fn with_writer(
        backend: B,
        writer: CohereWriter,
        default_language: Option<String>,
        voice: VoiceDetector,
    ) -> Self {
        Self { backend, writer, voice, default_language, last_listened: None }
    }

    pub fn set_hotwords(&mut self, words: &[String]) {
        if self.writer.names() != words {
            self.writer.listen_for(words);
        }
    }

    /// Transcribes `samples` (splitting at pauses past 35 s, mending cuts, and caching finished parts on `SoFar`).
    pub fn transcribe(
        &mut self,
        samples: &[f32],
        language_override: Option<&str>,
        clean: bool,
        alternatives: bool,
        so_far: Option<&SoFar>,
    ) -> Result<Transcript> {
        let started = Instant::now();
        let owned = SoFar::default();
        let so_far = so_far.unwrap_or(&owned);

        let parts = split_at_pauses(samples, LONGEST_SAMPLES);
        let initial_lang = language_override.map(str::to_owned).or_else(|| self.default_language.clone());
        let written = self.read_on(&parts, initial_lang.as_deref(), clean, so_far, 0)?;

        let part_texts: Vec<String> = written.iter().map(|w| self.writer.text(&w.tokens)).collect();
        let mended_texts = mended_batched(
            &part_texts,
            &parts,
            |around, neg_at| {
                let cut_idx = (-1 - neg_at) as usize;
                let lang = written.get(cut_idx).and_then(|w| w.language.as_deref());
                match self.read_on(&[around], lang, clean, so_far, neg_at) {
                    Ok(ws) => ws.iter().map(|w| self.writer.text(&w.tokens)).collect::<Vec<_>>().join(""),
                    Err(_) => String::new(),
                }
            },
            None::<fn(&[(Vec<f32>, i64)]) -> Vec<String>>,
        );

        let detected_lang =
            written.iter().find_map(|w| w.language.clone()).or(initial_lang).unwrap_or_else(|| "en".to_owned());
        let between = if WITHOUT_SPACES.contains(&detected_lang.as_str()) { "" } else { " " };
        let joined: Vec<&str> = mended_texts.iter().map(String::as_str).filter(|s| !s.is_empty()).collect();
        let final_text = fold_loops(&joined.join(between));

        let whole = if written.len() == 1 { written[0].clone() } else { Written::default() };
        let alts = if alternatives {
            self.single_word_alternatives_for_parts(&parts, &final_text, &detected_lang, clean, &so_far.drop)?
        } else {
            Vec::new()
        };

        Ok(Transcript {
            text: crate::result::in_known_letters(&final_text),
            question_probability: None,
            seconds: started.elapsed().as_secs_f64(),
            language: Some(detected_lang),
            language_probability: whole.language_chance,
            unsure: whole.unsure,
            log_chance: whole.log_chance,
            pieces: whole.steps,
            single_word_alternatives: alts,
        })
    }

    /// Ranked single-word options for a short clip, reusing the last encoder pass when it matches.
    pub fn alternatives_for(&mut self, samples: &[f32], language: &str, clean: bool) -> Result<Vec<String>> {
        let parts = split_at_pauses(samples, LONGEST_SAMPLES);
        if parts.len() != 1 || parts[0].len() > ALTERNATIVES_MAX_SAMPLES || language != "en" {
            return Ok(Vec::new());
        }
        let drop = AtomicI32::new(0);
        self.ensure_listened(parts[0], &drop)?;
        let prompt = self.writer.prompt(Some(language), clean);
        let backend_err: std::cell::RefCell<Option<EngineError>> = std::cell::RefCell::new(None);
        let alts = self.writer.default_single_word_alternatives(
            |toks, start, wanted| match self.backend.read(toks, start, wanted) {
                Ok(scores) => scores,
                Err(e) => {
                    *backend_err.borrow_mut() = Some(e);
                    vec![0.0_f32; wanted * self.backend.vocabulary()]
                }
            },
            &prompt,
            8,
            || backend_err.borrow().is_some(),
        );
        if let Some(e) = backend_err.into_inner() {
            return Err(e);
        }
        Ok(alts)
    }

    pub(crate) fn single_word_alternatives_for_parts(
        &mut self,
        parts: &[&[f32]],
        text: &str,
        language: &str,
        clean: bool,
        drop: &AtomicI32,
    ) -> Result<Vec<String>> {
        if language != "en"
            || parts.len() != 1
            || parts[0].len() > ALTERNATIVES_MAX_SAMPLES
            || !is_short_single_word(text)
            || drop.load(Ordering::Acquire) != 0
        {
            return Ok(Vec::new());
        }
        if !self.ensure_listened(parts[0], drop)? {
            return Ok(Vec::new());
        }
        let prompt = self.writer.prompt(Some(language), clean);
        let backend_err: std::cell::RefCell<Option<EngineError>> = std::cell::RefCell::new(None);
        let alts = self.writer.default_single_word_alternatives(
            |toks, start, wanted| match self.backend.read(toks, start, wanted) {
                Ok(scores) => scores,
                Err(e) => {
                    *backend_err.borrow_mut() = Some(e);
                    vec![0.0_f32; wanted * self.backend.vocabulary()]
                }
            },
            &prompt,
            8,
            || backend_err.borrow().is_some() || drop.load(Ordering::Acquire) != 0,
        );
        if let Some(e) = backend_err.into_inner() {
            return Err(e);
        }
        Ok(alts)
    }

    fn ensure_listened(&mut self, samples: &[f32], drop: &AtomicI32) -> Result<bool> {
        let key = (samples.len(), audio_fingerprint(samples, &0u8));
        if self.last_listened != Some(key) {
            let heard = self.backend.listen(samples, Some(drop))?;
            if heard == 0 {
                return Ok(false);
            }
            self.last_listened = Some(key);
        }
        Ok(true)
    }

    fn read_on(
        &mut self,
        parts: &[&[f32]],
        initial_language: Option<&str>,
        clean: bool,
        so_far: &SoFar,
        first_idx: i64,
    ) -> Result<Vec<Written>> {
        let mut language = initial_language.map(str::to_owned);
        let mut out = Vec::with_capacity(parts.len());
        let names_key = self.writer.names().to_vec();

        for (offset, &part) in parts.iter().enumerate() {
            if so_far.is_dropped() {
                break;
            }
            let at = first_idx + offset as i64;
            let key = (at, part.len(), audio_fingerprint(part, &(language.as_deref(), &names_key, clean)));
            let written = if let Some(cached) = so_far.get_cohere_finished(key) {
                cached
            } else {
                so_far.note_miss();
                let draft = so_far.get_guess(at);
                let w = self.decode_one(part, language.as_deref(), clean, &draft, &so_far.drop)?;
                if !w.draft.is_empty() {
                    so_far.set_guess(at, w.draft.clone());
                }
                if so_far.is_dropped() {
                    out.push(w);
                    break;
                }
                so_far.put_cohere_finished(key, w.clone());
                w
            };
            if let Some(ref detected) = written.language {
                language = Some(detected.clone());
            }
            out.push(written);
        }
        Ok(out)
    }

    pub fn decode_one(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        clean: bool,
        draft: &[i32],
        drop: &AtomicI32,
    ) -> Result<Written> {
        self.last_listened = None;
        if self.backend.listen(samples, Some(drop))? == 0 {
            return Ok(Written::default());
        }
        self.last_listened = Some((samples.len(), audio_fingerprint(samples, &0u8)));
        let prompt = self.writer.prompt(language, clean);
        let budget = new_token_budget(samples.len() as f64 / SAMPLE_RATE as f64).min(MOST_WRITTEN);
        let voice_det = Arc::clone(&self.voice);

        let mut backend_err: Option<EngineError> = None;
        let written = self.writer.write(
            |toks, start, wanted| match self.backend.read(toks, start, wanted) {
                Ok(scores) => scores,
                Err(e) => {
                    backend_err = Some(e);
                    vec![0.0_f32; wanted * self.backend.vocabulary()]
                }
            },
            prompt,
            budget,
            draft,
            || drop.load(Ordering::Acquire) != 0,
            || chances_of_a_voice(samples, &voice_det),
        );
        if let Some(e) = backend_err {
            return Err(e);
        }
        Ok(written)
    }
}

pub(crate) fn is_short_single_word(text: &str) -> bool {
    let edges: &[char] = &[
        ' ', '\t', '\r', '\n', '.', ',', ';', ':', '!', '?', '"', '\'', '(', ')', '[', ']', '{', '}', '-', '。',
        '\u{2026}',
    ];
    let stripped = text.trim_matches(edges);
    !stripped.is_empty() && stripped.len() <= 30 && stripped.split_whitespace().count() == 1 && stripped.is_ascii()
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    struct LangAwareMockBackend {
        pieces: Vec<String>,
        calls: usize,
    }

    impl LangAwareMockBackend {
        fn new() -> Self {
            let mut pieces: Vec<String> = [
                "<unk>",
                "<pad>",
                "<|endoftext|>",
                "<|startoftranscript|>",
                "<|pnc|>",
                "<|startofcontext|>",
                "<|unklang|>",
                "<|en|>",
                "<|fr|>",
                "<|verbatim|>",
                "<|clean|>",
                "\u{2581}",
                "\u{2581}hello",
                "\u{2581}bonjour",
            ]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
            for b in 0..=255u8 {
                pieces.push(format!("<0x{b:02X}>"));
            }
            Self { pieces, calls: 0 }
        }
    }

    impl CohereBackend for LangAwareMockBackend {
        fn vocabulary(&self) -> usize {
            self.pieces.len()
        }
        fn pieces(&self) -> std::result::Result<Vec<String>, LoadError> {
            Ok(self.pieces.clone())
        }
        fn listen(&mut self, _samples: &[f32], _drop: Option<&AtomicI32>) -> Result<usize> {
            self.calls += 1;
            Ok(4)
        }
        fn read(&mut self, tokens: &[i32], start: usize, wanted: usize) -> Result<Vec<f32>> {
            let v = self.pieces.len();
            let mut out = vec![-20.0_f32; wanted * v];
            let en_id = self.pieces.iter().position(|p| p == "<|en|>").unwrap();
            let fr_id = self.pieces.iter().position(|p| p == "<|fr|>").unwrap();
            let hello = self.pieces.iter().position(|p| p == "\u{2581}hello").unwrap();
            let bonjour = self.pieces.iter().position(|p| p == "\u{2581}bonjour").unwrap();
            let eos = self.pieces.iter().position(|p| p == "<|endoftext|>").unwrap();
            let is_fr = tokens.contains(&(fr_id as i32));
            for row in 0..wanted {
                let target = if start == 0 && wanted >= 2 {
                    match row {
                        0 => {
                            if is_fr {
                                fr_id
                            } else {
                                en_id
                            }
                        }
                        1 => {
                            if is_fr {
                                bonjour
                            } else {
                                hello
                            }
                        }
                        _ => eos,
                    }
                } else {
                    eos
                };
                out[row * v + target] = 10.0;
            }
            Ok(out)
        }
    }

    #[test]
    fn part_cache_is_scoped_to_so_far_and_distinguishes_language() {
        let mut core =
            CohereCore::new(LangAwareMockBackend::new(), Some("en".into()), default_voice_detector()).unwrap();
        let clip = vec![0.2_f32; SAMPLE_RATE];

        // Same SoFar + same language hits cache.
        let sf1 = SoFar::default();
        let r1 = core.transcribe(&clip, Some("en"), false, false, Some(&sf1)).unwrap();
        assert_eq!(r1.text, "hello");
        assert_eq!(core.backend.calls, 1);

        let r2 = core.transcribe(&clip, Some("en"), false, false, Some(&sf1)).unwrap();
        assert_eq!(r2.text, "hello");
        assert_eq!(core.backend.calls, 1);
        assert_eq!(sf1.cache_hits(), 1);

        // Changing language on the same SoFar does NOT return the cached English entry.
        let r3 = core.transcribe(&clip, Some("fr"), false, false, Some(&sf1)).unwrap();
        assert_eq!(r3.text, "bonjour");
        assert_eq!(core.backend.calls, 2);

        // Separate dictation (new SoFar) starts fresh without cross-dictation cache pollution.
        let sf2 = SoFar::default();
        let r4 = core.transcribe(&clip, Some("en"), false, false, Some(&sf2)).unwrap();
        assert_eq!(r4.text, "hello");
        assert_eq!(core.backend.calls, 3);
        assert_eq!(sf2.cache_hits(), 0);
    }

    #[test]
    fn voice_detector_normalises_loudness_to_half_full_scale() {
        let mut seen = Vec::new();
        let seen_ref = Arc::new(Mutex::new(Vec::<Vec<f32>>::new()));
        let sink = Arc::clone(&seen_ref);
        let det: VoiceDetector = Arc::new(move |buf: &[f32]| {
            sink.lock().unwrap().push(buf.to_vec());
            vec![0.0; buf.len() / VAD_WINDOW]
        });

        let base: Vec<f32> = (0..1700).map(|i| (i as f32 * std::f32::consts::PI / 8.0).sin()).collect();
        for loudest in [0.0_f32, 0.0002, 0.02, 1.0] {
            let scaled: Vec<f32> = base.iter().map(|&x| x * loudest).collect();
            let out = chances_of_a_voice(&scaled, &det);
            assert_eq!(out.len(), 3);
            let captured = seen_ref.lock().unwrap().pop().unwrap();
            let expected_scale = if loudest == 0.0 { 0.0 } else { 0.5 };
            for (&a, &b) in captured.iter().zip(&base[..1536]) {
                assert!((a - b * expected_scale).abs() < 1e-4);
            }
            seen.push(loudest);
        }
        assert_eq!(seen.len(), 4);
    }

    #[test]
    fn short_single_word_filter_accepts_single_ascii_words_only() {
        assert!(is_short_single_word("Two."));
        assert!(is_short_single_word("  hello!  "));
        assert!(!is_short_single_word("two words"));
        assert!(!is_short_single_word("日本"));
        assert!(!is_short_single_word(""));
    }
}
