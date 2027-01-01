//! Works out a dictation's text while it is still being spoken.
//!
//! The recording so far is read at every pause. If the speaker goes on, that text is only a guess the next run checks. If
//! the stop key comes next, it is the answer: a recording always ends a fixed silence after its last sound, so the run
//! made at that pause read exactly the audio that is kept.
//!
//! At the stop key that silence has often only begun. What is there of it then stands in for the rest, so the text is
//! worked out while Skryb still listens. A word that follows after all makes it a guess like any other.
//!
//! In a room whose noise is no quieter than a soft last word, loudness never tells the silence. A voice detector does: it
//! only ends the wait, and everything heard until then is read and kept.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::qwen::SoFar;
use crate::{Result, SAMPLE_RATE, Transcript, speech_level};

const LONGEST: usize = SAMPLE_RATE * 3 / 2;
const PAUSE: usize = 2048;
/// What the microphone hands over at once.
const BLOCK: usize = 512;
const TAIL: Duration = Duration::from_millis(150);
/// A block is silent below twice the room noise (the level a tenth of the blocks stay under), but never above 15% or
/// below 3% of the talking level (four fifths stay under it).
const ROOM_SHARE: f64 = 0.1;
const TALKING_SHARE: f64 = 0.8;
const ABOVE_ROOM: f64 = 2.0;
const LEAST: f64 = 0.03;
const MOST: f64 = 0.15;
/// Below these odds of speech a block holds no voice. Of 520 recordings that loudness found no silence in, 331 had none for
/// `PAUSE` before the stop key, and none of those lost a word by ending one block after it.
const NO_VOICE: f32 = 0.2;

pub type Read = dyn Fn(&[f32], &SoFar) -> Result<Transcript> + Send + Sync;
pub type MayRead = dyn Fn() -> bool + Send + Sync;
/// The odds that a block holds speech. Hears every block once, in order.
pub type Voice = dyn FnMut(&[f32]) -> f32 + Send;

#[derive(Default)]
struct Recording {
    samples: Vec<f32>,
    /// Of every block, sorted.
    levels: Vec<f32>,
    /// Up to the end of the last sound.
    sound: usize,
    /// How much at the end holds no voice; stays 0 without a voice detector.
    voiceless: usize,
    /// Where the recording ends if the voice had already stopped before the stop key.
    ends_at: Option<usize>,
    /// How much the latest run was given, and its text once it is there.
    read: usize,
    result: Option<Transcript>,
    /// The stop key has come.
    is_ending: bool,
    /// How much is kept, known a moment after the stop key.
    end: Option<usize>,
    paused: bool,
}

impl Recording {
    fn is_quiet(&self) -> bool {
        self.paused || self.samples.len() >= self.sound + PAUSE
    }

    fn quiet_end(&self) -> usize {
        self.samples.len().min(self.sound + PAUSE)
    }

    /// Where the recording ends if nothing more is said. That can lie ahead.
    fn likely_end(&self) -> usize {
        match self.ends_at {
            _ if self.paused => self.quiet_end(),
            Some(end) => end,
            None => self.sound + PAUSE,
        }
    }

    /// From where on there is nothing but silence.
    fn silence_from(&self) -> usize {
        if self.ends_at.is_some() { self.samples.len() - PAUSE } else { self.sound }
    }

    fn is_due(&self, only_at_pauses: bool) -> bool {
        if self.is_ending {
            return self.samples.len() > self.silence_from() && self.read != self.likely_end();
        }
        if self.is_quiet() {
            self.read != self.quiet_end()
        } else {
            !only_at_pauses && self.samples.len() - self.read >= LONGEST
        }
    }

    fn level(&self, share: f64) -> f64 {
        f64::from(self.levels[(share * (self.levels.len() - 1) as f64) as usize])
    }

    fn note(&mut self, block: &[f32], voice: Option<f32>) {
        if voice.is_some_and(|odds| odds < NO_VOICE) {
            self.voiceless += block.len();
        } else {
            self.voiceless = 0;
            self.ends_at = None;
        }
        let level = speech_level::peak(block);
        self.samples.extend_from_slice(block);
        let at = self.levels.partition_point(|known| *known <= level);
        self.levels.insert(at, level);
        let (room, talking) = (self.level(ROOM_SHARE), self.level(TALKING_SHARE));
        if f64::from(level) >= (MOST * talking).min((ABOVE_ROOM * room).max(LEAST * talking)) {
            self.sound = self.samples.len();
        }
    }

    fn loudest(&self) -> f32 {
        self.levels.last().copied().unwrap_or(0.0)
    }
}

/// The recording as the engine hears it: made louder by one factor, which its loudest moment decides.
#[derive(Default)]
struct Heard {
    samples: Vec<f32>,
    gain: Option<f32>,
    /// How many samples at the end stand in for silence that hasn't come yet.
    made_up: usize,
    resets: usize,
}

impl Heard {
    fn catch_up(&mut self, recording: &Recording, boost: bool) {
        self.samples.truncate(self.samples.len() - self.made_up);
        self.made_up = 0;
        let gain = if boost { speech_level::gain_for(recording.loudest()) } else { None };
        if gain != self.gain {
            self.resets += usize::from(!self.samples.is_empty());
            self.samples.clear();
            self.gain = gain;
        }
        let new = &recording.samples[self.samples.len()..];
        match gain {
            Some(gain) => self.samples.extend(new.iter().map(|s| s * gain)),
            None => self.samples.extend_from_slice(new),
        }
    }

    /// Goes on up to `end` with the silence from `silence` on.
    fn make_up(&mut self, silence: usize, end: usize) {
        let there = self.samples.len();
        self.made_up = end.saturating_sub(there);
        for at in 0..self.made_up {
            self.samples.push(self.samples[silence + at % (there - silence)]);
        }
    }
}

/// What working ahead did for one recording, for the timing data.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub runs: usize,
    pub dropped_runs: usize,
    pub total_run_ms: f64,
    pub max_run_ms: f64,
    /// How often a louder moment made all of it be prepared anew.
    pub peak_resets: usize,
    pub cache_hits: usize,
    pub cache_misses: usize,
    /// The text was there at the stop key.
    pub reused_final: bool,
    pub join_ms: f64,
    pub final_transcribe_ms: f64,
}

struct Shared {
    recording: Mutex<Recording>,
    changed: Condvar,
    so_far: SoFar,
    stats: Mutex<Stats>,
    boost: bool,
    only_at_pauses: bool,
    read: Arc<Read>,
    may_read: Box<MayRead>,
    voice: Mutex<Option<Box<Voice>>>,
}

/// Reads one recording whenever the speaker pauses, and at least every second and a half.
pub struct WorkAhead {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<Heard>>>,
}

impl WorkAhead {
    /// `boost` raises quiet speech for the engine only. Nothing is read until `may_read`, while an older dictation
    /// needs the engine.
    pub fn start(read: Arc<Read>, boost: bool, may_read: Box<MayRead>) -> std::io::Result<WorkAhead> {
        Self::start_with_mode(read, boost, false, may_read, None)
    }

    /// Starts work-ahead with `only_at_pauses` for engines that gain nothing from mid-speech guesses
    /// (such as CPU Parakeet): skips mid-speech runs and drops an in-flight pause run when speech resumes.
    pub fn start_with_mode(
        read: Arc<Read>,
        boost: bool,
        only_at_pauses: bool,
        may_read: Box<MayRead>,
        voice: Option<Box<Voice>>,
    ) -> std::io::Result<WorkAhead> {
        let shared = Arc::new(Shared {
            recording: Mutex::default(),
            changed: Condvar::new(),
            so_far: SoFar::default(),
            stats: Mutex::default(),
            boost,
            only_at_pauses,
            read,
            may_read,
            voice: Mutex::new(voice),
        });
        let working = Arc::clone(&shared);
        let worker = std::thread::Builder::new().name("work-ahead".into()).spawn(move || working.work())?;
        Ok(WorkAhead { shared, worker: Mutex::new(Some(worker)) })
    }

    /// One block from the microphone, on its thread.
    pub fn feed(&self, block: &[f32]) {
        let voice = self.shared.voice.lock().unwrap_or_else(PoisonError::into_inner).as_mut().map(|voice| voice(block));
        let mut recording = self.shared.lock();
        // What comes after the stop key isn't kept, so it must not decide how loud the rest is made.
        if recording.end.is_none() && !block.is_empty() {
            let prev_sound = recording.sound;
            recording.note(block, voice);
            if self.shared.only_at_pauses && recording.sound > prev_sound {
                self.shared.drop_run(&mut recording);
            }
            if recording.is_ending && recording.read != recording.likely_end() {
                self.shared.drop_run(&mut recording); // the silence it counted on isn't there
            }
            drop(recording);
            self.shared.changed.notify_all();
        }
    }

    /// No blocks arrive while the recording is paused, so a pause counts as silence straight away.
    pub fn set_paused(&self, paused: bool) {
        self.shared.lock().paused = paused;
        self.shared.changed.notify_all();
    }

    /// The stop key came: listen until the last word has rung out, for the tail at most, and settle where to end.
    /// The block being filled at the key holds what was said just before it, so that one is always waited for.
    pub fn finish(&self) {
        let mut recording = self.shared.lock();
        if recording.end.is_some() {
            return;
        }
        recording.is_ending = true;
        let at_the_key = recording.samples.len();
        if !recording.is_quiet() && recording.voiceless >= PAUSE {
            recording.ends_at = Some(at_the_key + BLOCK);
        }
        if recording.read != recording.likely_end() {
            self.shared.drop_run(&mut recording);
        }
        self.shared.changed.notify_all();
        let is_over = |r: &Recording| r.samples.len() > at_the_key && (r.is_quiet() || r.ends_at.is_some());
        let ringing = |r: &mut Recording| !(r.paused || is_over(r));
        let (mut recording, _) =
            self.shared.changed.wait_timeout_while(recording, TAIL, ringing).unwrap_or_else(PoisonError::into_inner);
        let end = recording.quiet_end();
        if recording.read == recording.likely_end() {
            recording.read = end; // it heard all there was to hear
        }
        self.shared.stop_at(&mut recording, end);
    }

    /// How many samples of the recording are read and kept, once it is finished.
    pub fn kept(&self) -> usize {
        let recording = self.shared.lock();
        recording.end.unwrap_or(recording.samples.len())
    }

    /// The text of what is kept: from the run that read exactly that, else from a run made now.
    pub fn text(&self) -> Result<Transcript> {
        let joining = Instant::now();
        let mut heard = self.join().unwrap_or_default();
        self.shared.stats().join_ms = ms_since(joining);
        let mut recording = self.shared.lock();
        let end = recording.end.unwrap_or(recording.samples.len());
        if recording.read == end
            && let Some(result) = recording.result.take()
        {
            self.shared.stats().reused_final = true;
            return Ok(result);
        }
        heard.catch_up(&recording, self.shared.boost);
        drop(recording);
        self.shared.so_far.set_dropped(false);
        let started = Instant::now();
        let text = (self.shared.read)(&heard.samples[..end], &self.shared.so_far);
        self.shared.stats().final_transcribe_ms = ms_since(started);
        text
    }

    pub fn stats(&self) -> Stats {
        let so_far = &self.shared.so_far;
        Stats { cache_hits: so_far.cache_hits(), cache_misses: so_far.cache_misses(), ..*self.shared.stats() }
    }

    /// The text is not needed. The run under way ends at its next step.
    pub fn cancel(&self) {
        let mut recording = self.shared.lock();
        self.shared.stop_at(&mut recording, 0);
    }

    fn join(&self) -> Option<Heard> {
        let worker = self.worker.lock().unwrap_or_else(PoisonError::into_inner).take()?;
        worker.join().ok()
    }
}

impl Drop for WorkAhead {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Recording> {
        self.recording.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn stats(&self) -> MutexGuard<'_, Stats> {
        self.stats.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Ends the latest run. Its text may be cut short, so it must not count even if the recording ends just there.
    fn drop_run(&self, recording: &mut Recording) {
        recording.read = 0;
        self.so_far.set_dropped(true);
    }

    fn stop_at(&self, recording: &mut Recording, end: usize) {
        recording.end = Some(end);
        if recording.read != end {
            self.drop_run(recording);
        }
        self.changed.notify_all();
    }

    fn work(&self) -> Heard {
        let mut heard = Heard::default();
        while let Some(end) = self.next_to_read(&mut heard) {
            let started = Instant::now();
            self.stats().runs += 1;
            match (self.read)(&heard.samples[..end], &self.so_far) {
                Ok(text) => self.lock().result = Some(text),
                Err(error) => {
                    log::warn!("Working ahead failed; the text is worked out after the stop key. {error}");
                    break;
                }
            }
            self.note_run(ms_since(started));
            self.rest(started.elapsed());
        }
        self.stats().peak_resets = heard.resets;
        heard
    }

    fn note_run(&self, took_ms: f64) {
        let mut stats = self.stats();
        stats.total_run_ms += took_ms;
        stats.max_run_ms = stats.max_run_ms.max(took_ms);
        stats.dropped_runs += usize::from(self.so_far.is_dropped());
    }

    /// As long as the run took, so even a slow card is free half the time. The stop key ends it.
    fn rest(&self, time: Duration) {
        let _ = self.changed.wait_timeout_while(self.lock(), time, |r| !r.is_ending && r.end.is_none());
    }

    /// Where to end, as soon as there is a reason to read; `None` once the recording is over.
    fn next_to_read(&self, heard: &mut Heard) -> Option<usize> {
        let idle = |r: &mut Recording| r.end.is_none() && !(r.is_due(self.only_at_pauses) && (self.may_read)());
        let mut recording = self.changed.wait_while(self.lock(), idle).unwrap_or_else(PoisonError::into_inner);
        if recording.end.is_some() {
            return None;
        }
        self.so_far.set_dropped(false);
        recording.read = if recording.is_ending { recording.likely_end() } else { recording.quiet_end() };
        recording.result = None;
        heard.catch_up(&recording, self.boost);
        heard.make_up(recording.silence_from(), recording.read);
        Some(recording.read)
    }
}

fn ms_since(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    const BLOCK: usize = 1024;

    fn blocks(count: usize, level: f32) -> Vec<Vec<f32>> {
        (0..count).map(|_| (0..BLOCK).map(|n| level * (n as f32 * 0.3).sin()).collect()).collect()
    }

    /// Tells how many samples each run was given, as its text.
    fn counting(runs: &Arc<AtomicUsize>) -> Arc<Read> {
        let runs = Arc::clone(runs);
        Arc::new(move |samples, _| {
            runs.fetch_add(1, Ordering::SeqCst);
            Ok(Transcript { text: samples.len().to_string(), ..Transcript::default() })
        })
    }

    fn until(mut done: impl FnMut() -> bool) {
        let started = Instant::now();
        while !done() {
            assert!(started.elapsed() < Duration::from_secs(5), "it never happened");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn the_run_made_at_the_last_pause_is_the_answer_when_the_stop_key_comes() {
        let runs = Arc::new(AtomicUsize::new(0));
        let ahead = WorkAhead::start(counting(&runs), true, Box::new(|| true)).unwrap();
        blocks(10, 0.4).iter().chain(&blocks(2, 0.0)).for_each(|b| ahead.feed(b));
        until(|| runs.load(Ordering::SeqCst) == 1);
        ahead.set_paused(true);
        ahead.finish();
        assert_eq!(ahead.kept(), 12 * BLOCK);
        assert_eq!(ahead.text().unwrap().text, (12 * BLOCK).to_string());
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        let stats = ahead.stats();
        assert_eq!((stats.runs, stats.dropped_runs, stats.reused_final), (1, 0, true));
        assert_eq!(stats.final_transcribe_ms, 0.0);
    }

    /// Presses the stop key right after a word, and says how long the text took and what it was.
    fn stopped_after(word: usize, then: &[Vec<f32>]) -> (usize, String, usize) {
        let runs = Arc::new(AtomicUsize::new(0));
        let ahead = WorkAhead::start(counting(&runs), true, Box::new(|| true)).unwrap();
        blocks(word, 0.4).iter().chain(&blocks(1, 0.001)).for_each(|b| ahead.feed(b));
        std::thread::scope(|threads| {
            threads.spawn(|| ahead.finish());
            until(|| ahead.shared.lock().result.is_some());
            then.iter().for_each(|b| ahead.feed(b));
        });
        (ahead.kept(), ahead.text().unwrap().text, runs.load(Ordering::SeqCst))
    }

    #[test]
    fn the_text_is_there_before_the_silence_after_the_last_word_is_over() {
        let whole = 5 * BLOCK + PAUSE;
        assert_eq!(stopped_after(5, &blocks(2, 0.001)), (whole, whole.to_string(), 1));
        // The tail is over before all of the silence has come.
        assert_eq!(stopped_after(5, &[]), (6 * BLOCK, whole.to_string(), 1));
    }

    #[test]
    fn a_word_right_after_the_stop_key_is_read_too() {
        let (kept, text, runs) = stopped_after(5, &blocks(1, 0.4));
        assert_eq!((kept, text), (7 * BLOCK, (7 * BLOCK).to_string()));
        assert_eq!(runs, 2);
    }

    /// Loudness finds no silence here: the room is nearly as loud as the voice. `odds` are those of the last blocks, the
    /// newest of which come after the stop key.
    fn stopped_in_a_loud_room(before: &[f32], after: &[f32]) -> (usize, String, bool) {
        let odds: Vec<f32> = [0.9; 8].iter().chain(before).chain(after).copied().collect();
        let mut odds = odds.into_iter();
        let voice: Box<Voice> = Box::new(move |_| odds.next().unwrap());
        let runs = Arc::new(AtomicUsize::new(0));
        let ahead = WorkAhead::start_with_mode(counting(&runs), true, false, Box::new(|| true), Some(voice)).unwrap();
        let block: Vec<f32> = (0..super::BLOCK).map(|n| 0.1 * (n as f32 * 0.3).sin()).collect();
        (0..8 + before.len()).for_each(|_| ahead.feed(&block));
        let started = Instant::now();
        std::thread::scope(|threads| {
            threads.spawn(|| ahead.finish());
            until(|| ahead.shared.lock().is_ending);
            after.iter().for_each(|_| ahead.feed(&block));
        });
        let waited_all = started.elapsed() >= TAIL;
        (ahead.kept() / super::BLOCK, ahead.text().unwrap().text, waited_all)
    }

    #[test]
    fn a_voice_that_had_stopped_before_the_stop_key_ends_the_wait_in_a_loud_room() {
        let text = |blocks: usize| (blocks * super::BLOCK).to_string();
        assert_eq!(stopped_in_a_loud_room(&[0.1; 4], &[0.1]), (13, text(13), false));
        // It had only just stopped, so the end of the word may still ring out.
        assert_eq!(stopped_in_a_loud_room(&[0.1; 3], &[0.1]), (12, text(12), true));
    }

    #[test]
    fn a_voice_right_after_the_stop_key_is_waited_for_in_a_loud_room() {
        let text = (14 * super::BLOCK).to_string();
        assert_eq!(stopped_in_a_loud_room(&[0.1; 4], &[0.7, 0.9]), (14, text, true));
    }

    #[test]
    fn a_run_cut_short_by_the_stop_key_is_not_the_answer_when_no_more_sound_comes() {
        let read: Arc<Read> = Arc::new(|samples, so_far| {
            let started = Instant::now();
            while !so_far.is_dropped() && started.elapsed() < Duration::from_millis(100) {
                std::thread::sleep(Duration::from_millis(1));
            }
            let text = if so_far.is_dropped() { "cut short".into() } else { samples.len().to_string() };
            Ok(Transcript { text, ..Transcript::default() })
        });
        let ahead = WorkAhead::start(read, true, Box::new(|| true)).unwrap();
        blocks(24, 0.4).iter().for_each(|b| ahead.feed(b));
        until(|| ahead.shared.lock().read == 24 * BLOCK);
        ahead.finish();
        assert_eq!(ahead.text().unwrap().text, (24 * BLOCK).to_string());
    }

    #[test]
    fn silence_that_is_still_to_come_sounds_like_the_silence_there_is() {
        let mut recording = Recording {
            samples: vec![0.4, -0.4, 0.001, 0.002],
            levels: vec![0.002, 0.4],
            sound: 2,
            ..Default::default()
        };
        let mut heard = Heard::default();
        heard.catch_up(&recording, false);
        heard.make_up(recording.sound, 7);
        assert_eq!(heard.samples, [0.4, -0.4, 0.001, 0.002, 0.001, 0.002, 0.001]);
        recording.note(&[0.003, 0.0], None);
        heard.catch_up(&recording, false);
        assert_eq!(heard.samples, recording.samples);
    }

    #[test]
    fn what_is_said_after_the_last_run_is_read_after_the_stop_key() {
        let runs = Arc::new(AtomicUsize::new(0));
        let ahead = WorkAhead::start(counting(&runs), true, Box::new(|| false)).unwrap();
        blocks(5, 0.4).iter().for_each(|b| ahead.feed(b));
        ahead.finish();
        assert_eq!(ahead.text().unwrap().text, (5 * BLOCK).to_string());
        assert_eq!(runs.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_long_silence_at_the_end_is_not_kept() {
        let ahead = WorkAhead::start(counting(&Arc::default()), true, Box::new(|| true)).unwrap();
        blocks(40, 0.4).iter().chain(&blocks(8, 0.004)).for_each(|b| ahead.feed(b));
        ahead.set_paused(true);
        ahead.finish();
        assert_eq!(ahead.kept(), 40 * BLOCK + PAUSE);
    }

    #[test]
    fn a_louder_moment_makes_all_of_the_recording_that_much_less_loud() {
        let mut recording = Recording::default();
        recording.note(&[0.1, -0.05], None);
        let mut heard = Heard::default();
        heard.catch_up(&recording, true);
        assert_eq!(heard.samples, [0.5, -0.25]);
        recording.note(&[0.25, 0.0], None);
        heard.catch_up(&recording, true);
        assert_eq!(heard.samples, [0.2, -0.1, 0.5, 0.0]);
    }

    #[test]
    fn a_failed_run_is_made_again_after_the_stop_key() {
        let runs = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&runs);
        let read: Arc<Read> = Arc::new(move |samples, _| match counted.fetch_add(1, Ordering::SeqCst) {
            0 => Err(crate::EngineError::new("the card hiccuped")),
            _ => Ok(Transcript { text: samples.len().to_string(), ..Transcript::default() }),
        });
        let ahead = WorkAhead::start(read, false, Box::new(|| true)).unwrap();
        blocks(3, 0.4).iter().chain(&blocks(3, 0.0)).for_each(|b| ahead.feed(b));
        until(|| runs.load(Ordering::SeqCst) == 1);
        ahead.set_paused(true);
        ahead.finish();
        assert_eq!(ahead.text().unwrap().text, (3 * BLOCK + PAUSE).to_string());
    }

    #[test]
    fn a_cancelled_recording_drops_the_run_under_way() {
        let read: Arc<Read> = Arc::new(|_, so_far| {
            until(|| so_far.is_dropped());
            Ok(Transcript::default())
        });
        let ahead = WorkAhead::start(read, false, Box::new(|| true)).unwrap();
        blocks(3, 0.4).iter().chain(&blocks(3, 0.0)).for_each(|b| ahead.feed(b));
        until(|| ahead.shared.lock().read > 0);
        ahead.cancel();
        assert!(ahead.join().is_some());
    }

    #[test]
    fn only_at_pauses_skips_mid_speech_runs_and_reads_on_pause() {
        let runs = Arc::new(AtomicUsize::new(0));
        let ahead = WorkAhead::start_with_mode(counting(&runs), false, true, Box::new(|| true), None).unwrap();
        // 30 loud blocks (~1.9s > LONGEST 1.5s) with no pause -> should NOT trigger any run.
        blocks(30, 0.4).iter().for_each(|b| ahead.feed(b));
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(runs.load(Ordering::SeqCst), 0);

        // Two quiet blocks trigger the pause run.
        blocks(2, 0.0).iter().for_each(|b| ahead.feed(b));
        until(|| runs.load(Ordering::SeqCst) == 1);
        ahead.set_paused(true);
        ahead.finish();
        assert_eq!(ahead.text().unwrap().text, (30 * BLOCK + PAUSE).to_string());
    }
}
