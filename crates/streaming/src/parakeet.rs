//! Native buffered Parakeet streaming engine with 0.6s cadence and 30s rolling trim.

use std::sync::Arc;
use std::time::Instant;

use crate::agreement::LocalAgreementPolicy;
use crate::engine::{SAMPLE_RATE, StreamingEngine, StreamingSession, StreamingUpdate, TranscriptionResult};
use crate::error::{Result, StreamingError};

/// Default interval of new audio between window re-decodes.
pub const DEFAULT_CADENCE_SECONDS: f64 = 0.6;
/// Default rolling audio window ceiling before committed audio is trimmed away.
pub const DEFAULT_MAX_WINDOW_SECONDS: f64 = 30.0;
/// Duration of one 8x-subsampled Parakeet encoder frame at 16 kHz (1280 samples).
pub const PARAKEET_FRAME_SECONDS: f64 = 0.08;

/// Stays of the silence before the first word: one that has only just begun isn't heard yet.
const SILENCE_KEPT_SECONDS: f64 = 5.0;
const WARMUP_SECONDS: f64 = 0.6;
const WARMUP_CHUNKS: usize = 3;
const WORD_BOUNDARY: char = '\u{2581}';

/// One decoded word with window-relative start and end timestamps in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct WordSpan {
    pub word: String,
    pub start_seconds: f64,
    pub end_seconds: f64,
}

/// One decoded SentencePiece token with its inclusive start and exclusive end 80 ms encoder frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenFrame {
    pub piece: String,
    pub frame: usize,
    pub end_frame: usize,
}

impl TokenFrame {
    pub fn new(piece: impl Into<String>, start_frame: usize, end_frame: usize) -> Self {
        Self { piece: piece.into(), frame: start_frame, end_frame: end_frame.max(start_frame + 1) }
    }
}

/// Output returned by a `ParakeetFrameDecoder` backend.
#[derive(Debug, Clone, PartialEq)]
pub enum ParakeetDecodeOutput {
    Words(Vec<WordSpan>),
    Tokens { tokens: Vec<TokenFrame>, frame_seconds: f64 },
}

impl ParakeetDecodeOutput {
    /// Wraps per-token frame indices using the standard 80 ms Parakeet frame stride.
    pub fn tokens(tokens: Vec<TokenFrame>) -> Self {
        Self::Tokens { tokens, frame_seconds: PARAKEET_FRAME_SECONDS }
    }

    /// Resolves either representation into window-relative word spans.
    pub fn into_words(self) -> Vec<WordSpan> {
        match self {
            Self::Words(words) => words,
            Self::Tokens { tokens, frame_seconds } => token_frames_to_word_spans(&tokens, frame_seconds),
        }
    }
}

/// Converts SentencePiece token pieces and encoder frame indices into word spans.
pub fn token_frames_to_word_spans(tokens: &[TokenFrame], frame_seconds: f64) -> Vec<WordSpan> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut start_frame = 0usize;
    let mut end_frame = 0usize;

    let flush = |words: &mut Vec<WordSpan>, current: &mut String, start: usize, end: usize| {
        let trimmed = current.trim();
        if !trimmed.is_empty() {
            words.push(WordSpan {
                word: trimmed.to_owned(),
                start_seconds: start as f64 * frame_seconds,
                end_seconds: end.max(start.saturating_add(1)) as f64 * frame_seconds,
            });
        }
        current.clear();
    };

    for tok in tokens {
        if tok.piece.is_empty() {
            continue;
        }
        let tok_end = tok.end_frame.max(tok.frame.saturating_add(1));
        if let Some(stripped) = tok.piece.strip_prefix(WORD_BOUNDARY) {
            if !current.is_empty() {
                flush(&mut words, &mut current, start_frame, end_frame);
            }
            start_frame = tok.frame;
            end_frame = tok_end;
            current.push_str(stripped);
        } else {
            if current.is_empty() {
                start_frame = tok.frame;
            }
            end_frame = end_frame.max(tok_end);
            current.push_str(&tok.piece);
        }
    }
    if !current.is_empty() {
        flush(&mut words, &mut current, start_frame, end_frame);
    }
    words
}

/// Native Parakeet backend seam plugged in by GPU, CPU, or NPU decoders.
pub trait ParakeetFrameDecoder: Send + Sync {
    /// Decodes a window of mono float32 audio and returns word or token timestamps.
    fn decode(&self, audio: &[f32], sample_rate: usize) -> Result<ParakeetDecodeOutput>;
}

/// Execution device tag for `ParakeetStreamingEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParakeetDevice {
    Gpu,
    Cpu,
    Npu,
}

/// Tuning parameters for buffered Parakeet streaming.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParakeetStreamingConfig {
    pub sample_rate: usize,
    pub cadence_seconds: f64,
    pub max_window_seconds: f64,
    pub device: ParakeetDevice,
    pub gpu_only: bool,
}

impl Default for ParakeetStreamingConfig {
    fn default() -> Self {
        Self {
            sample_rate: SAMPLE_RATE,
            cadence_seconds: DEFAULT_CADENCE_SECONDS,
            max_window_seconds: DEFAULT_MAX_WINDOW_SECONDS,
            device: ParakeetDevice::Gpu,
            gpu_only: false,
        }
    }
}

/// Buffered streaming session over any `ParakeetFrameDecoder` implementation.
pub struct ParakeetStreamingSession {
    decoder: Arc<dyn ParakeetFrameDecoder>,
    sample_rate: usize,
    cadence_samples: usize,
    max_window_samples: usize,
    window: Vec<f32>,
    samples_since_decode: usize,
    policy: LocalAgreementPolicy,
    /// Where in the window the last committed word ended when it was last heard.
    committed_until: f64,
    committed_prefix: String,
    tentative: String,
    started_at: Instant,
}

impl ParakeetStreamingSession {
    /// Creates a new session with default 16 kHz, 0.6s cadence, and 30s trim window.
    pub fn new(decoder: Arc<dyn ParakeetFrameDecoder>) -> Self {
        Self::with_config(decoder, ParakeetStreamingConfig::default())
    }

    /// Creates a new session with custom cadence and rolling window settings.
    pub fn with_config(decoder: Arc<dyn ParakeetFrameDecoder>, config: ParakeetStreamingConfig) -> Self {
        let cadence_samples = ((config.cadence_seconds * config.sample_rate as f64) as usize).max(1);
        let max_window_samples = ((config.max_window_seconds * config.sample_rate as f64) as usize).max(1);
        Self {
            decoder,
            sample_rate: config.sample_rate,
            cadence_samples,
            max_window_samples,
            window: Vec::new(),
            samples_since_decode: 0,
            policy: LocalAgreementPolicy::new(),
            committed_until: 0.0,
            committed_prefix: String::new(),
            tentative: String::new(),
            started_at: Instant::now(),
        }
    }

    fn decode_and_commit(&mut self) -> Result<()> {
        let spans = self.decode_window()?;
        let words: Vec<String> = spans.iter().map(|s| s.word.clone()).collect();
        let decision = self.policy.observe(&words);
        self.tentative = decision.tentative.join(" ");
        if let Some(word) = self.policy.committed_words().len().checked_sub(1).and_then(|last| spans.get(last)) {
            self.committed_until = word.end_seconds;
        }
        self.trim_if_window_too_long(&spans);
        Ok(())
    }

    fn decode_window(&self) -> Result<Vec<WordSpan>> {
        let decoded = self.decoder.decode(&self.window, self.sample_rate)?;
        Ok(decoded.into_words())
    }

    fn trim_if_window_too_long(&mut self, spans: &[WordSpan]) {
        if self.window.len() <= self.max_window_samples {
            return;
        }
        let rate = self.sample_rate as f64;
        let committed = self.policy.committed_words().len();
        let silence = match spans.first() {
            Some(word) => word.start_seconds,
            None if committed == 0 => self.window.len() as f64 / rate,
            None => 0.0,
        };
        let spare = (((silence - SILENCE_KEPT_SECONDS).max(0.0) * rate) as usize).min(self.window.len());
        self.window.drain(..spare);
        self.committed_until -= spare as f64 / rate;
        if self.window.len() <= self.max_window_samples || committed == 0 {
            return;
        }
        // Only trust end-times for words the current decode actually produced.
        let end_sec = match committed.min(spans.len()) {
            0 => self.committed_until,
            trimmable => spans[trimmable - 1].end_seconds - spare as f64 / rate,
        };
        if !end_sec.is_finite() || end_sec <= 0.0 {
            return;
        }
        let trim_samples = (end_sec * rate) as usize;
        if trim_samples == 0 {
            return;
        }
        let committed_tail = self.policy.committed_words().join(" ");
        self.committed_prefix = join_space(&self.committed_prefix, &committed_tail);
        let cut = trim_samples.min(self.window.len());
        self.window.drain(..cut);
        self.policy.reset();
        self.tentative.clear();
    }

    fn full_committed(&self) -> String {
        join_space(&self.committed_prefix, &self.policy.committed_words().join(" "))
    }

    fn snapshot(&self, is_final: bool) -> StreamingUpdate {
        StreamingUpdate::new(self.full_committed(), &self.tentative, is_final)
    }
}

impl StreamingSession for ParakeetStreamingSession {
    fn feed(&mut self, chunk: &[f32]) -> Result<StreamingUpdate> {
        self.window.extend_from_slice(chunk);
        self.samples_since_decode += chunk.len();
        if self.samples_since_decode >= self.cadence_samples {
            self.samples_since_decode = 0;
            self.decode_and_commit()?;
        }
        Ok(self.snapshot(false))
    }

    fn finalize(&mut self) -> Result<TranscriptionResult> {
        if !self.window.is_empty() {
            let spans = self.decode_window()?;
            let words: Vec<String> = spans.iter().map(|s| s.word.clone()).collect();
            self.policy.flush(&words);
        }
        Ok(TranscriptionResult::new(self.full_committed(), "en", 0.0, self.started_at.elapsed().as_secs_f64()))
    }
}

type DecoderFactory = Box<dyn Fn(ParakeetDevice) -> Result<Arc<dyn ParakeetFrameDecoder>> + Send + Sync>;

/// Streaming engine factory wrapping a native Parakeet backend decoder.
pub struct ParakeetStreamingEngine {
    config: ParakeetStreamingConfig,
    factory: DecoderFactory,
    decoder: Option<Arc<dyn ParakeetFrameDecoder>>,
}

impl ParakeetStreamingEngine {
    /// Creates an unloaded engine that builds its decoder via `factory` on `load_model`.
    pub fn new<F>(config: ParakeetStreamingConfig, factory: F) -> Self
    where
        F: Fn(ParakeetDevice) -> Result<Arc<dyn ParakeetFrameDecoder>> + Send + Sync + 'static,
    {
        Self { config, factory: Box::new(factory), decoder: None }
    }

    /// Creates an already-loaded engine backed by an existing decoder instance.
    pub fn from_loaded(decoder: Arc<dyn ParakeetFrameDecoder>, config: ParakeetStreamingConfig) -> Self {
        let loaded = Arc::clone(&decoder);
        Self { config, factory: Box::new(move |_| Ok(Arc::clone(&loaded))), decoder: Some(decoder) }
    }

    /// Runs one silent streaming pass to warm up backend kernels.
    pub fn warmup(&self) -> Result<()> {
        if !self.is_model_loaded() {
            return Ok(());
        }
        let mut session = self.start_session()?;
        let silence = vec![0.0f32; (WARMUP_SECONDS * self.config.sample_rate as f64) as usize];
        for _ in 0..WARMUP_CHUNKS {
            session.feed(&silence)?;
        }
        session.finalize()?;
        Ok(())
    }
}

impl StreamingEngine for ParakeetStreamingEngine {
    fn load_model(&mut self) -> Result<()> {
        if self.config.gpu_only && self.config.device != ParakeetDevice::Gpu {
            return Err(StreamingError::UnsupportedDevice(format!(
                "Streaming is GPU-only; got device={:?}",
                self.config.device
            )));
        }
        self.decoder = Some((self.factory)(self.config.device)?);
        Ok(())
    }

    fn is_model_loaded(&self) -> bool {
        self.decoder.is_some()
    }

    fn start_session(&self) -> Result<Box<dyn StreamingSession>> {
        let Some(decoder) = &self.decoder else {
            return Err(StreamingError::NotLoaded("The model isn't loaded. Pick one on the Model page.".to_owned()));
        };
        Ok(Box::new(ParakeetStreamingSession::with_config(Arc::clone(decoder), self.config)))
    }

    fn dispose(&mut self) {
        self.decoder = None;
    }
}

fn join_space(prefix: &str, suffix: &str) -> String {
    match (prefix.is_empty(), suffix.is_empty()) {
        (true, true) => String::new(),
        (false, true) => prefix.to_owned(),
        (true, false) => suffix.to_owned(),
        (false, false) => format!("{prefix} {suffix}"),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    struct RampFakeDecoder {
        sample_rate: usize,
        seen_window_samples: Mutex<Vec<usize>>,
    }

    impl RampFakeDecoder {
        fn new() -> Self {
            Self { sample_rate: SAMPLE_RATE, seen_window_samples: Mutex::new(Vec::new()) }
        }

        fn max_window(&self) -> usize {
            self.seen_window_samples.lock().unwrap().iter().copied().max().unwrap_or(0)
        }
    }

    impl ParakeetFrameDecoder for RampFakeDecoder {
        fn decode(&self, audio: &[f32], _sample_rate: usize) -> Result<ParakeetDecodeOutput> {
            self.seen_window_samples.lock().unwrap().push(audio.len());
            let abs_start = audio[0].round() as i64;
            let start_sec = abs_start as f64 / self.sample_rate as f64;
            let end_sec = (abs_start + audio.len() as i64) as f64 / self.sample_rate as f64;
            let mut words = Vec::new();
            let mut k = (start_sec - 1e-9).ceil() as i64;
            while (k + 1) as f64 <= end_sec + 1e-9 {
                words.push(WordSpan {
                    word: format!("w{k}"),
                    start_seconds: k as f64 - start_sec,
                    end_seconds: (k + 1) as f64 - start_sec,
                });
                k += 1;
            }
            Ok(ParakeetDecodeOutput::Words(words))
        }
    }

    struct ScriptedDecoder {
        scripts: Vec<Vec<&'static str>>,
        index: Mutex<usize>,
    }

    impl ParakeetFrameDecoder for ScriptedDecoder {
        fn decode(&self, _audio: &[f32], _sample_rate: usize) -> Result<ParakeetDecodeOutput> {
            let mut idx = self.index.lock().unwrap();
            let words = &self.scripts[(*idx).min(self.scripts.len() - 1)];
            *idx += 1;
            let spans = words
                .iter()
                .enumerate()
                .map(|(j, &w)| WordSpan { word: w.to_owned(), start_seconds: j as f64, end_seconds: (j + 1) as f64 })
                .collect();
            Ok(ParakeetDecodeOutput::Words(spans))
        }
    }

    fn ramp_chunks(seconds: f64, chunk_seconds: f64) -> Vec<Vec<f32>> {
        let total = (seconds * SAMPLE_RATE as f64) as usize;
        let step = (chunk_seconds * SAMPLE_RATE as f64) as usize;
        let data: Vec<f32> = (0..total).map(|i| i as f32).collect();
        data.chunks(step).map(<[f32]>::to_vec).collect()
    }

    #[test]
    fn grows_committed_text_monotonically() {
        let mut session = ParakeetStreamingSession::new(Arc::new(RampFakeDecoder::new()));
        let mut previous = String::new();
        for chunk in ramp_chunks(3.0, 0.1) {
            let update = session.feed(&chunk).unwrap();
            assert!(update.committed_text.starts_with(&previous));
            previous = update.committed_text;
        }
    }

    #[test]
    fn finalizes_with_the_full_transcript() {
        let mut session = ParakeetStreamingSession::new(Arc::new(RampFakeDecoder::new()));
        for chunk in ramp_chunks(3.0, 0.1) {
            session.feed(&chunk).unwrap();
        }
        let result = session.finalize().unwrap();
        let words: Vec<&str> = result.text.split_whitespace().collect();
        assert_eq!(words, vec!["w0", "w1", "w2"]);
    }

    #[test]
    fn handles_shrinking_hypothesis_after_commit_without_panicking() {
        let decoder = Arc::new(ScriptedDecoder {
            scripts: vec![vec!["a", "b"], vec!["a", "b"], vec!["a"], vec!["a"]],
            index: Mutex::new(0),
        });
        let config = ParakeetStreamingConfig { cadence_seconds: 0.5, max_window_seconds: 1.0, ..Default::default() };
        let mut session = ParakeetStreamingSession::with_config(decoder, config);
        for chunk in ramp_chunks(2.0, 0.1) {
            session.feed(&chunk).unwrap();
        }
        let result = session.finalize().unwrap();
        assert!(result.text.split_whitespace().any(|w| w == "a"));
    }

    #[test]
    fn bounds_window_by_trimming_long_audio_without_drops_or_dupes() {
        let decoder = Arc::new(RampFakeDecoder::new());
        let config = ParakeetStreamingConfig { max_window_seconds: 2.0, ..Default::default() };
        let mut session = ParakeetStreamingSession::with_config(decoder.clone(), config);
        for chunk in ramp_chunks(6.0, 0.1) {
            session.feed(&chunk).unwrap();
        }
        let result = session.finalize().unwrap();
        assert!(decoder.max_window() < 3 * SAMPLE_RATE);
        let words: Vec<&str> = result.text.split_whitespace().collect();
        assert_eq!(words, vec!["w0", "w1", "w2", "w3", "w4", "w5"]);
    }

    /// Hears the words of a recording whose samples carry their place in it. One that the window cuts reads as another.
    struct Hears {
        words: Vec<(f64, f64, String)>,
        /// What was said before more silence than this is no longer heard.
        forgets_after: f64,
        /// From where to where.
        windows: Mutex<Vec<(f64, f64)>>,
    }

    impl ParakeetFrameDecoder for Hears {
        fn decode(&self, audio: &[f32], sample_rate: usize) -> Result<ParakeetDecodeOutput> {
            let from = f64::from(audio[0]) / sample_rate as f64;
            let to = from + audio.len() as f64 / sample_rate as f64;
            self.windows.lock().unwrap().push((from, to));
            let mut heard = Vec::new();
            let mut next = to;
            for (start, end, word) in self.words.iter().rev() {
                if *end < from + 0.05 || next - end > self.forgets_after {
                    break;
                }
                if start + 0.2 < to {
                    let is_whole = *start >= from && *end <= to;
                    heard.push(WordSpan {
                        word: if is_whole { word.clone() } else { "cut".to_owned() },
                        start_seconds: (start - from).max(0.0),
                        end_seconds: end.min(to) - from,
                    });
                    next = *start;
                }
            }
            heard.reverse();
            Ok(ParakeetDecodeOutput::Words(heard))
        }
    }

    struct Live {
        text: String,
        longest_window: f64,
        read_seconds: f64,
        /// From the end of the recording to its last word.
        after_stop: f64,
        /// Where the last window began.
        read_from: f64,
    }

    /// A recording as a microphone sends it, to a model that reads 30 seconds of sound in one.
    fn live(seconds: f64, words: &[(f64, f64, String)], forgets_after: f64) -> Live {
        let decoder = Arc::new(Hears { words: words.to_vec(), forgets_after, windows: Mutex::default() });
        let mut session = ParakeetStreamingSession::new(decoder.clone());
        let (mut done_at, mut read_seconds, mut longest_window, mut read_from) = (0.0_f64, 0.0, 0.0_f64, 0.0);
        let mut take_time = |came_at: f64| {
            let windows = std::mem::take(&mut *decoder.windows.lock().unwrap());
            let read: f64 = windows.iter().map(|(from, to)| to - from).sum();
            read_seconds += read;
            for (from, to) in windows {
                (longest_window, read_from) = (longest_window.max(to - from), from);
            }
            done_at = done_at.max(came_at) + read / 30.0;
            done_at - came_at
        };
        let mut typed = String::new();
        for (number, block) in ramp_chunks(seconds, 0.032).iter().enumerate() {
            let update = session.feed(block).unwrap();
            assert!(update.committed_text.starts_with(&typed), "{typed:?} became {:?}", update.committed_text);
            typed = update.committed_text;
            take_time((number + 1) as f64 * 0.032);
        }
        let text = session.finalize().unwrap().text;
        assert!(text.starts_with(&typed), "{typed:?} became {text:?}");
        let after_stop = take_time(seconds);
        Live { text, longest_window, read_seconds, after_stop, read_from }
    }

    fn said(from: f64, count: usize) -> Vec<(f64, f64, String)> {
        (0..count).map(|n| (from + n as f64 * 0.5, from + n as f64 * 0.5 + 0.4, format!("w{from:.1}-{n}"))).collect()
    }

    fn text_of(words: &[(f64, f64, String)]) -> String {
        words.iter().map(|(_, _, word)| word.as_str()).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn a_long_silence_costs_no_more_than_speech_and_leaves_no_work_for_stop() {
        let silence = live(300.0, &[], f64::MAX);
        println!(
            "5 minutes of silence: {:.0} s read, at most {:.1} s at once, {:.1} s from Stop to the end",
            silence.read_seconds, silence.longest_window, silence.after_stop
        );
        assert_eq!(silence.text, "");
        assert!(silence.longest_window < 31.0, "{:.1} s at once", silence.longest_window);
        assert!(silence.after_stop < 3.0, "{:.1} s after Stop", silence.after_stop);

        let speech = said(0.0, 600);
        let spoken = live(300.0, &speech, f64::MAX);
        assert_eq!(spoken.text, text_of(&speech));
        assert!(silence.read_seconds < spoken.read_seconds * 1.3);
    }

    #[test]
    fn what_follows_a_long_silence_is_typed_whole_wherever_the_silence_was_cut() {
        for tenth in 0..70 {
            let words = said(29.0 + f64::from(tenth) * 0.1, 6);
            assert_eq!(live(45.0, &words, f64::MAX).text, text_of(&words));
        }
        let words = [said(1.0, 4), said(50.0, 70), said(130.0, 1), said(230.0, 5)].concat();
        let live = live(300.0, &words, f64::MAX);
        assert_eq!(live.text, text_of(&words));
        assert!(live.longest_window < 31.0);
    }

    /// Words at a cut are often read twice or not at all.
    #[test]
    fn a_long_silence_goes_before_any_of_the_speech_after_it_does() {
        for tenth in 0..70 {
            let begins = 33.0 + f64::from(tenth) * 0.7;
            let words = said(begins, 44);
            let live = live(begins + 23.0, &words, f64::MAX);
            assert_eq!(live.text, text_of(&words));
            assert!(live.read_from < begins, "speech from {begins:.1} s on was read from {:.1} s on", live.read_from);
        }
    }

    #[test]
    fn a_word_no_longer_heard_after_a_long_silence_costs_neither_time_nor_the_next_words() {
        let words = [said(1.0, 3), said(60.0, 5)].concat();
        let live = live(70.0, &words, 20.0);
        assert_eq!(live.text, text_of(&words));
        assert!(live.longest_window < 31.0, "{:.1} s at once", live.longest_window);
    }

    #[test]
    fn rejects_cpu_when_gpu_only_and_rejects_session_before_load() {
        let mut gpu_only_cpu = ParakeetStreamingEngine::new(
            ParakeetStreamingConfig { device: ParakeetDevice::Cpu, gpu_only: true, ..Default::default() },
            |_| Ok(Arc::new(RampFakeDecoder::new())),
        );
        let err = gpu_only_cpu.load_model().unwrap_err();
        assert!(err.to_string().contains("GPU-only"));

        let mut engine =
            ParakeetStreamingEngine::new(ParakeetStreamingConfig::default(), |_| Ok(Arc::new(RampFakeDecoder::new())));
        let err = engine.start_session().err().expect("unloaded engine must error");
        assert!(err.to_string().contains("isn't loaded"));

        engine.load_model().unwrap();
        assert!(engine.is_model_loaded());
        engine.warmup().unwrap();
        let _session = engine.start_session().unwrap();
        engine.dispose();
        assert!(!engine.is_model_loaded());
    }

    #[test]
    fn converts_sentencepiece_token_frames_into_word_spans() {
        let tokens = vec![
            TokenFrame::new("\u{2581}hello", 2, 4),
            TokenFrame::new("\u{2581}iss", 5, 7),
            TokenFrame::new("ue", 7, 9),
        ];
        let words = token_frames_to_word_spans(&tokens, PARAKEET_FRAME_SECONDS);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].word, "hello");
        assert!((words[0].start_seconds - 0.16).abs() < 1e-6);
        assert!((words[0].end_seconds - 0.32).abs() < 1e-6);
        assert_eq!(words[1].word, "issue");
        assert!((words[1].start_seconds - 0.40).abs() < 1e-6);
        assert!((words[1].end_seconds - 0.72).abs() < 1e-6);
    }
}
