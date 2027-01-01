//! Notices a microphone that records nothing but digital silence, or nothing at all.
//!
//! A muted or dead microphone still opens and still delivers sound, only every sample of it is zero,
//! so a whole dictation can be lost before the empty transcript gives it away. One that was unplugged
//! or lost its Bluetooth link delivers nothing, and its last loudness stays where it was.

use std::time::{Duration, Instant};

/// Real room noise sits orders of magnitude above this; only a microphone that sends exact or
/// near-exact zeros stays under it.
const SILENCE_FLOOR: f32 = 1e-5;
pub(crate) const SAMPLE_EVERY: Duration = Duration::from_millis(250);
/// A microphone that never sent anything is suspect sooner than one that has gone quiet
/// mid-sentence, which may just be someone thinking.
const SILENT_FROM_START: Duration = Duration::from_secs(4);
const SILENT_AFTER_AUDIO: Duration = Duration::from_secs(6);
/// Bluetooth headsets and a busy PC leave gaps, but not of a whole second.
const SAMPLES_TO_A_STOP: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Trouble {
    /// Nothing but digital silence for this long; told once per silent stretch.
    Silent(Duration),
    /// The sound is back after [`Trouble::Silent`].
    SoundIsBack,
    /// The microphone sends nothing any more, not even silence; told once.
    Stopped,
}

/// Looks at one recording every [`SAMPLE_EVERY`].
#[derive(Debug)]
pub(crate) struct Watchdog {
    warns_of_silence: bool,
    paused: bool,
    heard_audio: bool,
    silent_for: Duration,
    last_sample: Instant,
    warned: bool,
    last_blocks: u64,
    samples_without_a_block: u32,
}

impl Watchdog {
    pub(crate) fn new(warns_of_silence: bool, now: Instant, blocks: u64) -> Self {
        Self {
            warns_of_silence,
            paused: false,
            heard_audio: false,
            silent_for: Duration::ZERO,
            last_sample: now,
            warned: false,
            last_blocks: blocks,
            samples_without_a_block: 0,
        }
    }

    pub(crate) fn next_sample(&self) -> Instant {
        self.last_sample + SAMPLE_EVERY
    }

    /// Paused time does not count: a paused recorder reports silence on purpose.
    pub(crate) fn set_paused(&mut self, paused: bool, now: Instant) {
        self.paused = paused;
        if !paused {
            self.last_sample = now;
            self.samples_without_a_block = 0;
        }
    }

    pub(crate) fn sample(&mut self, now: Instant, level: f32, blocks: u64) -> Option<Trouble> {
        let stopped = self.just_stopped(blocks);
        let silence = self.silence(now, level);
        if stopped { Some(Trouble::Stopped) } else { silence }
    }

    /// Counted in samples, not by the clock: a PC that slept or froze held the blocks up as well.
    fn just_stopped(&mut self, blocks: u64) -> bool {
        if self.paused {
            return false;
        }
        self.samples_without_a_block =
            if blocks == self.last_blocks { self.samples_without_a_block.saturating_add(1) } else { 0 };
        self.last_blocks = blocks;
        self.samples_without_a_block == SAMPLES_TO_A_STOP
    }

    fn silence(&mut self, now: Instant, level: f32) -> Option<Trouble> {
        let elapsed = now.saturating_duration_since(self.last_sample);
        self.last_sample = now;
        if self.paused || !self.warns_of_silence {
            return None;
        }
        if level >= SILENCE_FLOOR {
            self.heard_audio = true;
            self.silent_for = Duration::ZERO;
            return std::mem::take(&mut self.warned).then_some(Trouble::SoundIsBack);
        }
        self.silent_for += elapsed;
        let limit = if self.heard_audio { SILENT_AFTER_AUDIO } else { SILENT_FROM_START };
        if self.warned || self.silent_for < limit {
            return None;
        }
        self.warned = true;
        Some(Trouble::Silent(self.silent_for))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEECH: f32 = 0.02;
    const ROOM_NOISE: f32 = 0.0004;

    struct Desk {
        dog: Watchdog,
        now: Instant,
        blocks: u64,
        level: f32,
        told: Vec<Trouble>,
    }

    impl Desk {
        fn new(warns_of_silence: bool) -> Self {
            let now = Instant::now();
            Self { dog: Watchdog::new(warns_of_silence, now, 0), now, blocks: 0, level: 0.0, told: Vec::new() }
        }

        fn hear(&mut self, level: f32, seconds: f64) {
            self.level = level;
            self.pass(seconds, 4);
        }

        fn send_nothing(&mut self, seconds: f64) {
            self.pass(seconds, 0);
        }

        fn pass(&mut self, seconds: f64, blocks: u64) {
            for _ in 0..(seconds * 4.0).round() as usize {
                self.blocks += blocks;
                self.now += SAMPLE_EVERY;
                self.told.extend(self.dog.sample(self.now, self.level, self.blocks));
            }
        }
    }

    const fn silent(seconds: u64) -> Trouble {
        Trouble::Silent(Duration::from_secs(seconds))
    }

    #[test]
    fn four_seconds_of_digital_silence_from_the_start_raise_one_warning() {
        let mut desk = Desk::new(true);
        desk.hear(0.0, 3.75);
        assert_eq!(desk.told, []);
        desk.hear(9e-6, 60.0);
        assert_eq!(desk.told, [silent(4)]);
    }

    #[test]
    fn a_minute_of_speech_room_noise_and_short_pauses_raises_no_warning() {
        let mut desk = Desk::new(true);
        for _ in 0..10 {
            desk.hear(SPEECH, 1.0);
            desk.hear(ROOM_NOISE, 1.0);
            desk.hear(0.0, 5.5);
        }
        assert_eq!(desk.told, []);
    }

    #[test]
    fn six_seconds_of_silence_mid_recording_warn_then_say_it_is_back_each_time() {
        let mut desk = Desk::new(true);
        for _ in 0..2 {
            desk.hear(SPEECH, 1.0);
            desk.hear(0.0, 7.0);
        }
        desk.hear(SPEECH, 1.0);
        assert_eq!(desk.told, [silent(6), Trouble::SoundIsBack, silent(6), Trouble::SoundIsBack]);
    }

    #[test]
    fn a_second_without_any_sound_is_reported_once_with_the_silence_warning_off_too() {
        for warns in [true, false] {
            let mut desk = Desk::new(warns);
            desk.hear(SPEECH, 5.0);
            desk.send_nothing(0.75);
            assert_eq!(desk.told, []);
            desk.send_nothing(30.0);
            assert_eq!(desk.told, [Trouble::Stopped]);
        }
    }

    #[test]
    fn the_short_gaps_of_a_bluetooth_headset_or_a_busy_pc_are_not_a_stop() {
        let mut desk = Desk::new(true);
        for _ in 0..200 {
            desk.hear(SPEECH, 0.25);
            desk.send_nothing(0.75);
        }
        assert_eq!(desk.told, []);
    }

    #[test]
    fn a_headset_that_falls_asleep_in_a_pause_gets_a_second_to_wake_up() {
        let mut desk = Desk::new(true);
        desk.hear(SPEECH, 2.0);
        desk.dog.set_paused(true, desk.now);
        desk.send_nothing(300.0);
        desk.dog.set_paused(false, desk.now);
        desk.send_nothing(0.75);
        desk.hear(SPEECH, 5.0);
        assert_eq!(desk.told, []);
    }

    #[test]
    fn after_the_pc_slept_the_microphone_gets_a_second_to_come_back() {
        let mut desk = Desk::new(true);
        desk.hear(SPEECH, 2.0);
        desk.now += Duration::from_secs(8 * 3600);
        desk.send_nothing(0.75);
        assert_eq!(desk.told, []);
        desk.send_nothing(0.25);
        assert_eq!(desk.told, [Trouble::Stopped]);
    }

    #[test]
    fn paused_time_does_not_count_towards_the_silence() {
        let mut desk = Desk::new(true);
        desk.hear(0.0, 3.0);
        desk.dog.set_paused(true, desk.now);
        desk.hear(0.0, 120.0);
        desk.now += Duration::from_secs(40);
        desk.dog.set_paused(false, desk.now);
        desk.hear(0.0, 0.75);
        assert_eq!(desk.told, []);
        desk.hear(0.0, 0.25);
        assert_eq!(desk.told, [silent(4)]);
    }

    #[test]
    fn turned_off_it_never_warns_about_silence() {
        let mut desk = Desk::new(false);
        desk.hear(0.0, 60.0);
        assert_eq!(desk.told, []);
    }
}
