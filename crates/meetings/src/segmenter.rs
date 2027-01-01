//! Turns per-frame speaker activity into utterances to transcribe, plus a sliceable audio ring buffer.

use std::collections::VecDeque;
use std::sync::Mutex;

pub const SILENCE: i32 = -1;
pub const SAMPLE_RATE: usize = 16_000;
const PAUSE_SEARCH_SECONDS: usize = 5;

/// One utterance span spoken by a single speaker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub speaker: u32,
}

impl Segment {
    pub fn new(start: f64, end: f64, speaker: u32) -> Self {
        Self { start, end, speaker }
    }
}

/// Thresholds controlling utterance segmentation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmenterConfig {
    pub min_silence: f64,
    pub min_turn: f64,
    pub max_length: f64,
    pub min_length: f64,
    pub soft_length: f64,
    pub soft_silence: f64,
}

impl SegmenterConfig {
    /// Defaults for live meeting recording.
    pub const LIVE: Self = Self {
        min_silence: 0.85,
        min_turn: 0.3,
        max_length: 18.0,
        min_length: 0.3,
        soft_length: 12.0,
        soft_silence: 0.2,
    };

    /// Overrides for transcribing an already-recorded audio or video file.
    pub const FILE: Self = Self {
        min_silence: 2.0,
        min_turn: 0.3,
        max_length: 27.0,
        min_length: 0.3,
        soft_length: 20.0,
        soft_silence: 0.2,
    };
}

impl Default for SegmenterConfig {
    fn default() -> Self {
        Self::LIVE
    }
}

/// Feeds on one label per frame (speaker index or `SILENCE`) and emits closed utterances.
pub struct Segmenter<F = fn(f64, f64) -> f64> {
    frame: f64,
    min_silence: usize,
    min_turn: usize,
    max_length: usize,
    min_length: usize,
    soft_length: usize,
    soft_silence: usize,
    cut_at: F,
    i: usize,
    start: Option<usize>,
    speaker: u32,
    last_speech: usize,
    // (speaker, first frame, frames seen, previous speech end) of a possible turn change
    pending: Option<(u32, usize, usize, usize)>,
}

fn cut_at_end(_start: f64, end: f64) -> f64 {
    end
}

impl Segmenter<fn(f64, f64) -> f64> {
    /// Create a live segmenter with default thresholds and hard cap cuts at `end`.
    pub fn new(frame_seconds: f64) -> Self {
        Self::with_config(frame_seconds, SegmenterConfig::LIVE, cut_at_end)
    }
}

impl<F: FnMut(f64, f64) -> f64> Segmenter<F> {
    /// Create a segmenter with explicit thresholds and a callback choosing where to cut at `max_length`.
    pub fn with_config(frame_seconds: f64, config: SegmenterConfig, cut_at: F) -> Self {
        let frames = |seconds: f64| (seconds / frame_seconds).round_ties_even().max(0.0) as usize;
        Self {
            frame: frame_seconds,
            min_silence: frames(config.min_silence),
            min_turn: frames(config.min_turn),
            max_length: frames(config.max_length),
            min_length: frames(config.min_length),
            soft_length: frames(config.soft_length),
            soft_silence: frames(config.soft_silence),
            cut_at,
            i: 0,
            start: None,
            speaker: 0,
            last_speech: 0,
            pending: None,
        }
    }

    /// Every segment still to come starts at this second or later.
    pub fn needed_since(&self) -> f64 {
        self.start.unwrap_or(self.i) as f64 * self.frame
    }

    /// Consume per-frame labels and return any utterances that closed.
    pub fn push(&mut self, labels: impl IntoIterator<Item = i32>) -> Vec<Segment> {
        let mut done = Vec::new();
        for label in labels {
            self.step(label, &mut done);
            self.i += 1;
        }
        done
    }

    /// Close an open utterance at stream end.
    pub fn flush(&mut self) -> Vec<Segment> {
        let mut done = Vec::new();
        if self.start.is_some() {
            self.close(self.last_speech + 1, &mut done);
        }
        done
    }

    fn step(&mut self, label: i32, done: &mut Vec<Segment>) {
        let i = self.i;
        if label == SILENCE {
            self.pending = None;
            if let Some(start) = self.start {
                let silence_needed = if self.last_speech + 1 - start >= self.soft_length {
                    self.min_silence.min(self.soft_silence)
                } else {
                    self.min_silence
                };
                if i - self.last_speech >= silence_needed {
                    self.close(self.last_speech + 1, done);
                }
            }
            return;
        }
        let speaker = label.max(0) as u32;
        if self.start.is_none() {
            self.start = Some(i);
            self.speaker = speaker;
            self.last_speech = i;
            return;
        }
        let prev_end = self.last_speech + 1;
        self.last_speech = i;
        if speaker == self.speaker {
            self.pending = None;
        } else if let Some((pending_speaker, first, seen, close_at)) = self.pending
            && pending_speaker == speaker
        {
            self.pending = Some((pending_speaker, first, seen + 1, close_at));
            if seen + 1 >= self.min_turn {
                self.close(close_at, done);
                self.start = Some(first);
                self.speaker = pending_speaker;
            }
        } else {
            self.pending = Some((speaker, i, 1, prev_end));
        }
        if let Some(start) = self.start
            && i + 1 - start >= self.max_length
        {
            let cut_seconds = (self.cut_at)(start as f64 * self.frame, (i + 1) as f64 * self.frame);
            let cut = (cut_seconds / self.frame).round_ties_even().max(0.0) as usize;
            self.close(cut, done);
            if cut <= i {
                self.start = Some(cut);
            }
        }
    }

    fn close(&mut self, end: usize, done: &mut Vec<Segment>) {
        if let Some(start) = self.start
            && end >= start
            && end - start >= self.min_length
        {
            done.push(Segment {
                start: start as f64 * self.frame,
                end: end as f64 * self.frame,
                speaker: self.speaker,
            });
        }
        self.start = None;
        self.pending = None;
    }
}

/// Thread-safe audio buffer for one track, sliceable by time and pruned past `needed_since`.
pub struct AudioBuffer {
    sample_rate: usize,
    inner: Mutex<AudioBufferInner>,
}

struct AudioBufferInner {
    pieces: VecDeque<(usize, Vec<f32>)>,
    length: usize,
    keeps: bool,
}

impl AudioBuffer {
    /// Create a buffer at the standard 16 kHz meeting sample rate.
    pub fn new() -> Self {
        Self::with_sample_rate(SAMPLE_RATE)
    }

    /// Create a buffer at a custom sample rate.
    pub fn with_sample_rate(sample_rate: usize) -> Self {
        Self {
            sample_rate: sample_rate.max(1),
            inner: Mutex::new(AudioBufferInner { pieces: VecDeque::new(), length: 0, keeps: true }),
        }
    }

    /// Append a chunk of mono float32 samples.
    pub fn append(&self, audio: Vec<f32>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let len = audio.len();
        let start = inner.length;
        if inner.keeps {
            inner.pieces.push_back((start, audio));
        }
        inner.length += len;
    }

    /// Lets go of all sound, and of what is still to come, when nobody will cut lines out of it. The duration goes on.
    pub fn stop_keeping(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.keeps = false;
        inner.pieces = VecDeque::new();
    }

    /// Total duration appended so far, in seconds.
    pub fn seconds(&self) -> f64 {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.length as f64 / self.sample_rate as f64
    }

    /// Extract each segment's audio and discard samples strictly before `needed_since`.
    pub fn cut(&self, segments: &[Segment], needed_since: f64) -> Vec<Vec<f32>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let rate = self.sample_rate as f64;
        let cuts = segments
            .iter()
            .map(|s| inner.between((s.start.max(0.0) * rate) as usize, (s.end.max(0.0) * rate) as usize))
            .collect();
        let drop_before = (needed_since.max(0.0) * rate) as usize;
        while let Some((at, piece)) = inner.pieces.front() {
            if at + piece.len() <= drop_before {
                inner.pieces.pop_front();
            } else {
                break;
            }
        }
        cuts
    }

    /// Lowest-energy 100 ms window end within the last five seconds before `end`.
    pub fn quietest(&self, start: f64, end: f64) -> f64 {
        let rate = self.sample_rate;
        let sound = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.between((start.max(0.0) * rate as f64) as usize, (end.max(0.0) * rate as f64) as usize)
        };
        let longest = sound.len().saturating_sub(1);
        let window = (rate / 10).max(1);
        let search = PAUSE_SEARCH_SECONDS * rate;
        let from = longest.saturating_sub(search);
        if longest < from + window {
            return start + sound.len() as f64 / rate as f64;
        }
        let quietest = sound[from..longest]
            .chunks_exact(window)
            .map(|chunk| chunk.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>())
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |(at, _)| at);
        let cut = from + (quietest + 1) * window;
        start + cut as f64 / rate as f64
    }
}

impl Default for AudioBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioBufferInner {
    fn between(&self, first: usize, last: usize) -> Vec<f32> {
        if last <= first {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (at, piece) in &self.pieces {
            if *at < last && *at + piece.len() > first {
                let lo = first.saturating_sub(*at);
                let hi = (last - *at).min(piece.len());
                out.extend_from_slice(&piece[lo..hi]);
            }
        }
        out
    }
}
