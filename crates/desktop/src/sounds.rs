//! The short sounds around a recording, and playing back a recording that was kept.

use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::thread;
use std::time::Duration;

use log::debug;
use windows::Win32::Media::Audio::{
    AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
    IAudioClient, IAudioRenderClient, IMMDeviceEnumerator, eConsole, eRender,
};
use windows::Win32::System::Com::CLSCTX_ALL;
use windows::core::Result;

use crate::microphone::devices::enumerator;
use crate::microphone::float_mono;
use crate::microphone::resample::SAMPLE_RATE;

/// The volume at which a cue plays exactly as it is drawn.
pub const DEFAULT_VOLUME: f64 = 0.6;

const TONE_SECONDS: f64 = 0.09;
const FADE_SECONDS: f64 = 0.005;
const AMPLITUDE: f32 = 0.2;
const START_HERTZ: f64 = 880.0;
const STOP_HERTZ: f64 = 587.33;
const READY_LOW_HERTZ: f64 = 659.25;
const READY_HIGH_HERTZ: f64 = 987.77;
const WARNING_HERTZ: f64 = 523.25;
const WARNING_TAP_SECONDS: f64 = 0.06;
const WARNING_GAP_SECONDS: f64 = 0.07;
const WARNING_AMPLITUDE: f32 = 0.1;

/// Silence the device holds beyond a cue, so all of the cue is with it before it starts.
const HEADROOM_SAMPLES: usize = SAMPLE_RATE as usize / 10;
const LONGEST_BUFFER_SAMPLES: usize = SAMPLE_RATE as usize * 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cue {
    /// A rising "boop".
    Start,
    /// A lower one.
    Stop,
    /// Two notes going up: dictation is ready.
    Ready,
    /// Two soft, low taps: the length limit is near.
    Warning,
}

impl Cue {
    pub fn samples(self) -> Vec<f32> {
        match self {
            Self::Start => tone(START_HERTZ, TONE_SECONDS, AMPLITUDE),
            Self::Stop => tone(STOP_HERTZ, TONE_SECONDS, AMPLITUDE),
            Self::Ready => {
                [READY_LOW_HERTZ, READY_HIGH_HERTZ].map(|hertz| tone(hertz, TONE_SECONDS, AMPLITUDE)).concat()
            }
            Self::Warning => {
                let tap = tone(WARNING_HERTZ, WARNING_TAP_SECONDS, WARNING_AMPLITUDE);
                let gap = vec![0.0; samples_in(WARNING_GAP_SECONDS)];
                [&tap[..], &gap, &tap].concat()
            }
        }
    }

    /// The cue at `volume`, from 0 to 1; nothing when that is silence.
    fn at_volume(self, volume: f64) -> Option<Vec<f32>> {
        let gain = volume.clamp(0.0, 1.0) / DEFAULT_VOLUME;
        if !gain.is_finite() || gain <= 0.0 {
            return None;
        }
        let mut samples = self.samples();
        for sample in &mut samples {
            *sample *= gain as f32;
        }
        Some(samples)
    }
}

fn samples_in(seconds: f64) -> usize {
    (seconds * f64::from(SAMPLE_RATE)) as usize
}

/// A sine that fades in and out, so it doesn't click at the edges.
fn tone(hertz: f64, seconds: f64, amplitude: f32) -> Vec<f32> {
    let count = samples_in(seconds);
    let fade = (count / 2).min(samples_in(FADE_SECONDS));
    let turn = (2.0 * std::f64::consts::PI * hertz) as f32;
    (0..count)
        .map(|index| {
            let from_edge = index.min(count - 1 - index);
            let envelope =
                if from_edge + 1 < fade { (from_edge as f64 * (1.0 / (fade - 1) as f64)) as f32 } else { 1.0 };
            amplitude * sine(turn * (index as f32 / SAMPLE_RATE as f32)) * envelope
        })
        .collect()
}

/// The single-precision sine the cues were first drawn with; the standard one differs in the last bit.
fn sine(x: f32) -> f32 {
    const ROUNDER: f32 = 12_582_912.0;
    let quadrant = x.mul_add(f32::from_bits(0x3f22_f983), ROUNDER) - ROUNDER;
    let mut near = quadrant.mul_add(f32::from_bits(0xbfc9_0fd8), x);
    near = quadrant.mul_add(f32::from_bits(0xb4a8_885a), near);
    near = quadrant.mul_add(f32::from_bits(0xa7c2_34c4), near);
    let square = near * near;
    let polynomial = |terms: &[u32]| {
        terms.iter().map(|&bits| f32::from_bits(bits)).reduce(|sum, term| sum.mul_add(square, term)).unwrap_or_default()
    };
    let turn = quadrant as i32;
    let value = if turn & 1 == 0 {
        polynomial(&[0x363e_9dde, 0xb950_35dd, 0x3c08_88cd, 0xbe2a_aaab, 0]).mul_add(near, near)
    } else {
        polynomial(&[0x37cc_730b, 0xbab6_036e, 0x3d2a_aa9e, 0xbf00_0000, 0x3f80_0000])
    };
    if turn & 2 == 0 { value } else { -value }
}

enum Command {
    Cue(Cue, f64),
    Recording(Vec<f32>, Sender<std::result::Result<(), String>>),
    StopRecording,
}

/// Plays on Windows' default speakers, from a thread that sleeps in between.
///
/// A missing or busy device for cues only costs the sound; playing back a kept recording returns whether
/// speakers could start so the window can tell the user.
#[derive(Clone)]
pub struct Sounds(Sender<Command>);

impl Sounds {
    pub fn new() -> std::io::Result<Self> {
        let (commands, received) = channel();
        thread::Builder::new().name("cue-audio".into()).spawn(move || serve(&received))?;
        Ok(Self(commands))
    }

    /// One that never plays anything, for tests: they run on a PC that somebody is using.
    pub fn silent() -> Self {
        Self(channel().0)
    }

    /// Plays `cue` at `volume`, from 0 to 1, cutting off the one still playing.
    pub fn play(&self, cue: Cue, volume: f64) {
        let _ = self.0.send(Command::Cue(cue, volume));
    }

    /// Plays 16 kHz sound from the start, in place of the recording still playing.
    pub fn play_recording(&self, samples: Vec<f32>) -> std::result::Result<(), String> {
        let (reply_tx, reply_rx) = channel();
        self.0
            .send(Command::Recording(samples, reply_tx))
            .map_err(|_| "The sound player is not running.".to_owned())?;
        match reply_rx.recv_timeout(Duration::from_secs(5)) {
            Ok(result) => result,
            Err(_) => Err("Couldn't start playback on the speakers.".to_owned()),
        }
    }

    pub fn stop_recording(&self) {
        let _ = self.0.send(Command::StopRecording);
    }
}

trait Player {
    fn feed(&mut self) -> Option<Duration>;
}

impl Player for Playing {
    fn feed(&mut self) -> Option<Duration> {
        Playing::feed(self).unwrap_or_else(|error| {
            debug!("Playing a sound failed: {error}");
            None
        })
    }
}

fn serve(commands: &Receiver<Command>) {
    let mut enumerator = enumerator().ok();
    serve_with(commands, |samples| play_result(&mut enumerator, samples));
}

fn serve_with<P: Player>(
    commands: &Receiver<Command>,
    mut start_sound: impl FnMut(Vec<f32>) -> std::result::Result<P, String>,
) {
    let (mut cue, mut recording) = (None::<P>, None::<P>);
    loop {
        let wake_in = [&mut cue, &mut recording].into_iter().filter_map(feed).min();
        let first = match wake_in {
            Some(wake_in) => commands.recv_timeout(wake_in),
            None => commands.recv().map_err(|_| RecvTimeoutError::Disconnected),
        };
        let mut newest_cue = None;
        match first {
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => return,
            Ok(first) => {
                for command in std::iter::once(first).chain(commands.try_iter()) {
                    match command {
                        Command::Cue(which, volume) => newest_cue = which.at_volume(volume),
                        Command::Recording(samples, reply) => {
                            drop(recording.take());
                            let started =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| start_sound(samples)))
                                    .unwrap_or_else(|_| Err("Audio playback panicked.".to_owned()));
                            match started {
                                Ok(player) => {
                                    recording = Some(player);
                                    let _ = reply.send(Ok(()));
                                }
                                Err(err) => {
                                    debug!("Playing a recording failed: {err}");
                                    let _ = reply.send(Err(err));
                                }
                            }
                        }
                        Command::StopRecording => recording = None,
                    }
                }
            }
        }
        if let Some(samples) = newest_cue {
            drop(cue.take());
            let started = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| start_sound(samples)))
                .unwrap_or_else(|_| Err("Cue audio panicked.".to_owned()));
            cue = started.inspect_err(|error| debug!("Playing a sound failed: {error}")).ok();
        }
    }
}

fn play_result(windows: &mut Option<IMMDeviceEnumerator>, samples: Vec<f32>) -> std::result::Result<Playing, String> {
    let started = match windows {
        Some(windows) => Playing::start(windows, samples),
        None => enumerator().and_then(|found| Playing::start(windows.insert(found), samples)),
    };
    started.map_err(|error| error.to_string())
}

/// Keeps a sound going; how long until it needs that again, or nothing once it is over.
fn feed<P: Player>(slot: &mut Option<P>) -> Option<Duration> {
    let wake_in = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| slot.as_mut()?.feed())).unwrap_or(None);
    if wake_in.is_none() {
        *slot = None;
    }
    wake_in
}

struct Playing {
    client: IAudioClient,
    render: IAudioRenderClient,
    buffer: usize,
    samples: Vec<f32>,
    at: usize,
}

impl Playing {
    fn start(windows: &IMMDeviceEnumerator, samples: Vec<f32>) -> Result<Self> {
        let format = float_mono();
        let wanted = (samples.len() + HEADROOM_SAMPLES).min(LONGEST_BUFFER_SAMPLES);
        let duration = wanted as i64 * 10_000_000 / i64::from(SAMPLE_RATE);
        // SAFETY: plain COM calls; `format` outlives Initialize.
        unsafe {
            let device = windows.GetDefaultAudioEndpoint(eRender, eConsole)?;
            let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
            client.Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                duration,
                0,
                &format,
                None,
            )?;
            let mut playing =
                Self { render: client.GetService()?, buffer: client.GetBufferSize()? as usize, client, samples, at: 0 };
            playing.feed()?;
            playing.client.Start()?;
            Ok(playing)
        }
    }

    fn feed(&mut self) -> Result<Option<Duration>> {
        // SAFETY: Windows lends room for exactly `count` mono floats until ReleaseBuffer.
        unsafe {
            let waiting = self.client.GetCurrentPadding()? as usize;
            let left = &self.samples[self.at..];
            if left.is_empty() && waiting == 0 {
                return Ok(None);
            }
            let count = left.len().min(self.buffer - waiting);
            if count > 0 {
                let room = self.render.GetBuffer(count as u32)?.cast::<f32>();
                room.copy_from_nonoverlapping(left.as_ptr(), count);
                self.render.ReleaseBuffer(count as u32, 0)?;
                self.at += count;
            }
            let ahead = waiting + count;
            let until = if self.at < self.samples.len() { ahead / 2 } else { ahead };
            Ok(Some(Duration::from_secs_f64(until as f64 / f64::from(SAMPLE_RATE) + 0.005)))
        }
    }
}

impl Drop for Playing {
    fn drop(&mut self) {
        // SAFETY: stopping an audio client is always allowed.
        let _ = unsafe { self.client.Stop() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fingerprint(samples: &[f32]) -> u64 {
        samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3))
    }

    /// Length and fingerprint of each cue's samples, taken from the Python app at these volumes.
    const EXPECTED: [(f64, [(usize, u64); 4]); 3] = [
        (
            0.6,
            [
                (1440, 0xdcdfc72e244f77e3),
                (1440, 0xfd1ece76a73bffb4),
                (2880, 0x4efe653e2ea9e7af),
                (3040, 0x81af4ecea3393619),
            ],
        ),
        (
            1.0,
            [
                (1440, 0x1dd57fc3378b2d9f),
                (1440, 0xf269492fe30138a8),
                (2880, 0xd1921a677572000),
                (3040, 0x3053c4923d7ba031),
            ],
        ),
        (
            0.25,
            [
                (1440, 0xe9fcb8c85437f78d),
                (1440, 0x27d470c86e38d190),
                (2880, 0x1addb2d2540695e8),
                (3040, 0x50b87bfad8a2651),
            ],
        ),
    ];

    const CUES: [Cue; 4] = [Cue::Start, Cue::Stop, Cue::Ready, Cue::Warning];

    #[test]
    fn every_cue_is_the_original_one_bit_for_bit_at_every_volume() {
        for (volume, expected) in EXPECTED {
            for (cue, (length, wanted)) in CUES.into_iter().zip(expected) {
                let samples = cue.at_volume(volume).expect("audible");
                assert_eq!(samples.len(), length, "{cue:?}");
                assert_eq!(fingerprint(&samples), wanted, "{cue:?} at {volume}");
            }
        }
    }

    #[test]
    fn a_volume_of_nothing_or_nonsense_plays_nothing() {
        for volume in [0.0, -1.0, f64::NAN, f64::NEG_INFINITY] {
            assert_eq!(Cue::Start.at_volume(volume), None);
        }
        assert_eq!(Cue::Start.at_volume(7.0), Cue::Start.at_volume(1.0));
    }

    #[test]
    fn the_warning_is_softer_than_the_start_and_stop_cues() {
        let peak = |cue: Cue| cue.samples().into_iter().fold(0.0, f32::max);
        assert!(peak(Cue::Warning) < 0.6 * peak(Cue::Start));
        assert!(peak(Cue::Warning) < 0.6 * peak(Cue::Stop));
    }

    #[test]
    fn play_recording_reports_error_when_no_speakers_can_start() {
        struct StubPlayer;
        impl Player for StubPlayer {
            fn feed(&mut self) -> Option<Duration> {
                None
            }
        }

        // 1. Starter fails (no speakers): play_recording must return Err.
        let (tx, rx) = channel::<Command>();
        let worker = thread::spawn(move || {
            serve_with(&rx, |_| -> std::result::Result<StubPlayer, String> { Err("no default render device".into()) });
        });
        let sounds = Sounds(tx);
        let res = sounds.play_recording(vec![0.1; 1600]);
        drop(sounds);
        worker.join().unwrap();
        assert!(res.is_err(), "missing speakers must return Err from play_recording");

        // 2. Starter succeeds: play_recording returns Ok(()).
        let (tx2, rx2) = channel::<Command>();
        let worker2 = thread::spawn(move || {
            serve_with(&rx2, |_| -> std::result::Result<StubPlayer, String> { Ok(StubPlayer) });
        });
        let sounds2 = Sounds(tx2);
        let res2 = sounds2.play_recording(vec![0.1; 1600]);
        drop(sounds2);
        worker2.join().unwrap();
        assert!(res2.is_ok(), "working speakers must return Ok(())");
    }
}
