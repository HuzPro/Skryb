//! Records the chosen microphone at 16 kHz.
//!
//! One thread owns the audio stream. It sleeps between recordings and between packets of sound, and
//! keeps the last microphone open but still, so a recording starts without loading anything first.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use log::{debug, warn};
use windows::Win32::Foundation::E_FAIL;
use windows::Win32::Media::Audio::WAVEFORMATEX;
use windows::Win32::Media::Multimedia::WAVE_FORMAT_IEEE_FLOAT;
use windows::Win32::System::Threading::{INFINITE, WaitForMultipleObjects};
use windows::core::Result as WindowsResult;

use super::devices::{InputDevice, SYSTEM_DEFAULT, is_on_bluetooth, preferred_microphone};
use super::known::KnownDevices;
use super::resample::{Resampler, SAMPLE_RATE};
use super::stream::{Device, Stream};
use super::trouble::{MicrophoneError, microphone_error};
use super::watchdog::{Trouble, Watchdog};
use crate::win::Event;

/// How much sound a listener gets at a time, and how much [`Microphone::level`] is measured over.
pub const BLOCK_SAMPLES: usize = 512;
/// Kept after the stop key, for the end of the last word.
const TAIL: Duration = Duration::from_millis(150);
/// Room for a minute, so that most recordings never move in memory.
const ROOM_FOR: usize = 60 * SAMPLE_RATE as usize;

/// Hears one recording, on the microphone's thread.
pub struct Listener {
    /// Told once, as soon as there is any sound, however little.
    pub on_sound: OnSound,
    /// Gets each whole block.
    pub on_frame: OnFrame,
}

type OnSound = Box<dyn FnOnce() + Send>;
type OnFrame = Box<dyn FnMut(&[f32]) + Send>;
pub type OnTrouble = Box<dyn FnMut(Trouble) + Send>;

/// What a recording opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opened {
    /// [`SYSTEM_DEFAULT`] for Windows' default.
    pub name: String,
    /// The wanted microphone when it is gone or won't open and Windows' default took its place;
    /// told once, not once per recording.
    pub missing: Option<String>,
}

enum Command {
    Start {
        preferred: Vec<String>,
        chosen: String,
        listener: Option<Listener>,
        reply: Sender<Result<Opened, MicrophoneError>>,
    },
    GetReady {
        preferred: Vec<String>,
        chosen: String,
    },
    Watch(bool, OnTrouble),
    Paused(bool),
    Stop(Sender<Vec<f32>>),
}

struct Shared {
    wake: Event,
    recording: AtomicBool,
    paused: AtomicBool,
    level: AtomicU32,
    heard: Mutex<bool>,
    heard_changed: Condvar,
}

impl Shared {
    fn new() -> Result<Self, MicrophoneError> {
        Ok(Self {
            wake: Event::new().map_err(|error| microphone_error(&error))?,
            recording: AtomicBool::new(false),
            paused: AtomicBool::new(false),
            level: AtomicU32::new(0),
            heard: Mutex::new(false),
            heard_changed: Condvar::new(),
        })
    }

    fn set_heard(&self, heard: bool) {
        *self.heard.lock().unwrap_or_else(PoisonError::into_inner) = heard;
        if heard {
            self.heard_changed.notify_all();
        }
    }

    fn set_level(&self, level: f32) {
        self.level.store(level.to_bits(), Ordering::Relaxed);
    }

    fn level(&self) -> f32 {
        f32::from_bits(self.level.load(Ordering::Relaxed))
    }
}

/// What a [`Microphone`] is for.
#[derive(Clone, Copy)]
pub(super) struct Purpose {
    /// How many samples a listener gets at a time.
    pub block: usize,
    /// Whether all of a recording is wanted when it ends, or only what its listener gets.
    pub keeps_sound: bool,
    /// Whether another microphone will do when the wanted one is gone or won't open.
    pub takes_another: bool,
}

/// Records from the chosen microphone, or the Windows default without it.
pub struct Microphone {
    shared: Arc<Shared>,
    commands: Option<Sender<Command>>,
    thread: Option<JoinHandle<()>>,
}

impl Microphone {
    pub fn new() -> Result<Self, MicrophoneError> {
        Self::made_for(Purpose { block: BLOCK_SAMPLES, keeps_sound: true, takes_another: true })
    }

    /// One that never opens, for tests: they run on a PC that somebody is using.
    pub fn unplugged() -> Result<Self, MicrophoneError> {
        Ok(Self { shared: Arc::new(Shared::new()?), commands: None, thread: None })
    }

    pub(super) fn made_for(purpose: Purpose) -> Result<Self, MicrophoneError> {
        let shared = Arc::new(Shared::new()?);
        let (commands, received) = channel();
        let its = Arc::clone(&shared);
        let thread = thread::Builder::new()
            .name("microphone".into())
            .spawn(move || Recorder::new(&its, purpose).run(&received))
            .map_err(|error| microphone_error(&error.into()))?;
        Ok(Self { shared, commands: Some(commands), thread: Some(thread) })
    }

    /// Opens the first connected microphone in `preferred`, else the one called `chosen`, else
    /// Windows' default. Returns once Windows has accepted it; the first sound comes a moment later.
    pub fn start(
        &self,
        preferred: &[String],
        chosen: &str,
        listener: Option<Listener>,
    ) -> Result<Opened, MicrophoneError> {
        let (reply, answer) = channel();
        self.send(Command::Start { preferred: preferred.to_vec(), chosen: chosen.into(), listener, reply });
        answer.recv().unwrap_or(Err(MicrophoneError::new("Couldn't open the microphone.")))
    }

    /// Opens the microphone `start` would, without listening to it, so that the first recording begins sooner.
    pub fn get_ready(&self, preferred: &[String], chosen: &str) {
        self.send(Command::GetReady { preferred: preferred.to_vec(), chosen: chosen.into() });
    }

    /// Reports what is wrong with the recording under way, from now until it ends.
    pub fn watch(&self, warns_of_silence: bool, on_trouble: OnTrouble) {
        self.send(Command::Watch(warns_of_silence, on_trouble));
    }

    /// Ends the recording and returns all of it, or nothing when there was no sound. With `tail` it
    /// listens a moment longer first, for the end of the last word.
    pub fn stop(&self, tail: bool) -> Option<Vec<f32>> {
        if !self.is_recording() {
            return None;
        }
        if tail && !self.shared.paused.load(Ordering::Relaxed) {
            thread::sleep(TAIL);
        }
        let (reply, answer) = channel();
        self.send(Command::Stop(reply));
        answer.recv().ok().filter(|samples| !samples.is_empty())
    }

    pub fn is_recording(&self) -> bool {
        self.shared.recording.load(Ordering::Acquire)
    }

    /// Whether this recording's first sound is here, waiting up to `limit` for it.
    ///
    /// Windows accepts a stream at once; a Bluetooth headset can take seconds to send anything.
    pub fn wait_for_sound(&self, limit: Duration) -> bool {
        let heard = self.shared.heard.lock().unwrap_or_else(PoisonError::into_inner);
        *self
            .shared
            .heard_changed
            .wait_timeout_while(heard, limit, |heard| !*heard)
            .unwrap_or_else(PoisonError::into_inner)
            .0
    }

    /// Drops incoming sound while paused, keeping the microphone open.
    pub fn set_paused(&self, paused: bool) {
        self.shared.paused.store(paused, Ordering::Relaxed);
        if paused {
            self.shared.set_level(0.0);
        }
        self.send(Command::Paused(paused));
    }

    /// How loud the last block was, as a root mean square; 0 while nothing records.
    pub fn level(&self) -> f32 {
        self.shared.level()
    }

    fn send(&self, command: Command) {
        if let Some(commands) = &self.commands {
            let _ = commands.send(command);
            self.shared.wake.set();
        }
    }
}

impl Drop for Microphone {
    fn drop(&mut self) {
        self.commands = None;
        self.shared.wake.set();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct Recorder<'a> {
    shared: &'a Shared,
    purpose: Purpose,
    devices: Option<KnownDevices>,
    reported_missing: Option<String>,
    take: Option<Take>,
    /// The microphone to use next, most likely: open, and not listening.
    ready: Option<Source>,
}

impl<'a> Recorder<'a> {
    fn new(shared: &'a Shared, purpose: Purpose) -> Self {
        Self { shared, purpose, devices: None, reported_missing: None, take: None, ready: None }
    }

    fn run(mut self, commands: &Receiver<Command>) {
        // Loads Windows' audio libraries now, which the first recording would otherwise wait for.
        let _ = self.devices().and_then(|devices| Device::find(devices.enumerator(), None));
        loop {
            self.wait();
            loop {
                match commands.try_recv() {
                    Ok(command) => self.obey(command),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                }
            }
            if let Some(take) = &mut self.take {
                take.read(self.shared);
                take.look(self.shared);
            }
        }
    }

    fn wait(&self) {
        let mut handles = [self.shared.wake.handle(); 2];
        let mut count = 1;
        let mut limit = INFINITE;
        if let Some(take) = &self.take {
            if let Some(source) = &take.source {
                handles[1] = source.stream.ready.handle();
                count = 2;
            }
            if let Some((dog, _)) = &take.watching {
                let left = dog.next_sample().saturating_duration_since(Instant::now());
                limit = left.as_millis() as u32 + 1;
            }
        }
        // SAFETY: both events outlive the wait.
        unsafe { WaitForMultipleObjects(&handles[..count], false, limit) };
    }

    fn obey(&mut self, command: Command) {
        match command {
            Command::Start { preferred, chosen, listener, reply } => {
                let _ = reply.send(self.start(&preferred, &chosen, listener));
            }
            Command::GetReady { preferred, chosen } => {
                if self.take.is_none() && self.ready.is_none() {
                    self.ready = self
                        .open_ahead(&preferred, &chosen)
                        .inspect_err(|error| debug!("The microphone isn't opened ahead: {error}"))
                        .unwrap_or_default();
                }
            }
            Command::Watch(warns_of_silence, on_trouble) => {
                if let Some(take) = &mut self.take {
                    let dog = Watchdog::new(warns_of_silence, Instant::now(), take.packets);
                    take.watching = Some((dog, on_trouble));
                }
            }
            Command::Paused(paused) => {
                if let Some((dog, _)) = self.take.as_mut().and_then(|take| take.watching.as_mut()) {
                    dog.set_paused(paused, Instant::now());
                }
            }
            Command::Stop(reply) => {
                let Some(mut take) = self.take.take() else {
                    return;
                };
                let samples = take.end(self.shared);
                self.shared.recording.store(false, Ordering::Release);
                self.shared.set_level(0.0);
                let _ = reply.send(samples);
                self.ready = take.into_ready();
            }
        }
    }

    fn start(
        &mut self,
        preferred: &[String],
        chosen: &str,
        listener: Option<Listener>,
    ) -> Result<Opened, MicrophoneError> {
        if self.take.is_some() {
            return Err(MicrophoneError::new("already recording"));
        }
        self.shared.paused.store(false, Ordering::Relaxed);
        self.shared.set_level(0.0);
        self.shared.set_heard(false);
        let devices = self.devices_for(preferred, chosen);
        let name = wanted(preferred, chosen, &devices);
        let mut reported = self.reported_missing.take();
        let opened = open_for(self.purpose, name, &devices, &mut reported, |endpoint| self.listen_to(endpoint));
        self.reported_missing = reported;
        if opened.as_ref().map_or(true, |(_, opened)| opened.missing.is_some()) {
            self.devices.iter_mut().for_each(KnownDevices::forget);
        }
        let (source, opened) = opened?;
        self.take = Some(Take::new(source, self.purpose, listener));
        self.shared.recording.store(true, Ordering::Release);
        Ok(opened)
    }

    /// Starts the microphone with that id, or Windows' default. The one that is open is used if it is that one.
    fn listen_to(&mut self, endpoint: Option<&str>) -> WindowsResult<Source> {
        let device = Device::find(self.devices()?.enumerator(), endpoint)?;
        if let Some(mut ready) = self.ready.take().filter(|ready| ready.endpoint == device.endpoint) {
            // Windows takes an open one back when its settings change, among other things.
            match ready.stream.start() {
                Ok(()) => return Ok(ready),
                Err(error) => debug!("The microphone has to be opened again: {error}"),
            }
        }
        let mut stream = Stream::open(&device)?;
        stream.start()?;
        Ok(Source { stream, endpoint: device.endpoint })
    }

    fn open_ahead(&mut self, preferred: &[String], chosen: &str) -> WindowsResult<Option<Source>> {
        let devices = self.devices_for(preferred, chosen);
        let name = wanted(preferred, chosen, &devices);
        let listed = devices.iter().find(|device| name != SYSTEM_DEFAULT && device.name == name);
        let device = Device::find(self.devices()?.enumerator(), listed.map(|device| device.endpoint.as_str()))?;
        if is_on_bluetooth(&device.endpoint) {
            return Ok(None);
        }
        Ok(Some(Source { stream: Stream::open(&device)?, endpoint: device.endpoint }))
    }

    fn devices(&mut self) -> WindowsResult<&mut KnownDevices> {
        if self.devices.is_none() {
            self.devices = Some(KnownDevices::new()?);
        }
        self.devices.as_mut().ok_or_else(|| E_FAIL.into())
    }

    /// The microphones to look for a wanted one among. Windows' default needs none.
    fn devices_for(&mut self, preferred: &[String], chosen: &str) -> Arc<[InputDevice]> {
        if preferred.is_empty() && chosen == SYSTEM_DEFAULT {
            return Arc::default();
        }
        self.devices().map(KnownDevices::connected).unwrap_or_default()
    }
}

fn wanted<'a>(preferred: &[String], chosen: &'a str, devices: &'a [InputDevice]) -> &'a str {
    preferred_microphone(preferred, devices).map_or(chosen, |device| device.name.as_str())
}

/// The microphone called `name`, or Windows' default when that one is gone or refuses.
fn open_wanted<S>(
    name: &str,
    devices: &[InputDevice],
    reported: &mut Option<String>,
    mut open: impl FnMut(Option<&str>) -> WindowsResult<S>,
) -> WindowsResult<(S, Opened)> {
    let device = devices.iter().find(|device| name != SYSTEM_DEFAULT && device.name == name);
    if let Some(device) = device {
        match open(Some(&device.endpoint)) {
            Ok(stream) => {
                *reported = None;
                let name = name.to_owned();
                return Ok((stream, Opened { name, missing: None }));
            }
            Err(error) => warn!("Opening microphone {name:?} failed: {error}"),
        }
    }
    let stream = open(None).or_else(|error| {
        warn!("Opening the default microphone failed, so trying once more: {error}");
        open(None)
    })?;
    let is_news = name != SYSTEM_DEFAULT && reported.as_deref() != Some(name);
    let missing = is_news.then(|| name.to_owned());
    if is_news {
        reported.clone_from(&missing);
    }
    let name = SYSTEM_DEFAULT.to_owned();
    Ok((stream, Opened { name, missing }))
}

/// The microphone called `name`, and unless another will do no other: then what is wrong with that one is the answer.
fn open_for<S>(
    purpose: Purpose,
    name: &str,
    devices: &[InputDevice],
    reported: &mut Option<String>,
    mut open: impl FnMut(Option<&str>) -> WindowsResult<S>,
) -> Result<(S, Opened), MicrophoneError> {
    if purpose.takes_another || name == SYSTEM_DEFAULT {
        return open_wanted(name, devices, reported, open).map_err(|error| microphone_error(&error));
    }
    let device = devices.iter().find(|device| device.name == name);
    let device = device.ok_or(MicrophoneError::new("This microphone isn't connected."))?;
    let stream = open(Some(&device.endpoint)).map_err(|error| microphone_error(&error))?;
    Ok((stream, Opened { name: name.to_owned(), missing: None }))
}

/// An open microphone.
struct Source {
    stream: Stream,
    /// Windows' own id for it.
    endpoint: String,
}

/// One recording.
struct Take {
    source: Option<Source>,
    sound: Sound,
    on_sound: Option<OnSound>,
    /// Every packet the driver ever handed over, silent and paused ones too.
    packets: u64,
    watching: Option<(Watchdog, OnTrouble)>,
}

impl Take {
    fn new(source: Source, purpose: Purpose, listener: Option<Listener>) -> Self {
        let (on_sound, on_frame) = listener.map(|listener| (listener.on_sound, listener.on_frame)).unzip();
        let sound = Sound::new(source.stream.rate, purpose, on_frame);
        Self { source: Some(source), sound, on_sound, packets: 0, watching: None }
    }

    fn read(&mut self, shared: &Shared) {
        let Some(source) = &mut self.source else {
            return;
        };
        let (sound, packets, on_sound) = (&mut self.sound, &mut self.packets, &mut self.on_sound);
        let read = source.stream.read(|mono| {
            if *packets == 0 {
                shared.set_heard(true);
                if let Some(on_sound) = on_sound.take() {
                    on_sound();
                }
            }
            *packets += 1;
            if !shared.paused.load(Ordering::Relaxed)
                && let Some(level) = sound.hear(mono)
            {
                shared.set_level(level);
            }
        });
        if let Err(error) = read {
            // An unplugged microphone; what it recorded is kept until the recording ends.
            warn!("The microphone stopped: {error}");
            self.source = None;
        }
    }

    /// The microphone for the next recording. One that sent nothing is better opened anew, and an open Bluetooth headset
    /// could keep music sounding like a phone call.
    fn into_ready(self) -> Option<Source> {
        let mut source = self.source.filter(|source| self.packets > 0 && !is_on_bluetooth(&source.endpoint))?;
        source.stream.pause().ok()?;
        Some(source)
    }

    fn look(&mut self, shared: &Shared) {
        let Some((dog, on_trouble)) = &mut self.watching else {
            return;
        };
        let now = Instant::now();
        if now >= dog.next_sample()
            && let Some(trouble) = dog.sample(now, shared.level(), self.packets)
        {
            on_trouble(trouble);
        }
    }

    fn end(&mut self, shared: &Shared) -> Vec<f32> {
        self.sound.on_frame = None;
        self.read(shared);
        self.sound.end()
    }
}

/// What a recording has heard so far, at 16 kHz, or the end of it where nobody wants the rest.
struct Sound {
    resampler: Resampler,
    samples: Vec<f32>,
    purpose: Purpose,
    handed_over: usize,
    measured: usize,
    on_frame: Option<OnFrame>,
}

impl Sound {
    fn new(rate: u32, purpose: Purpose, on_frame: Option<OnFrame>) -> Self {
        Self {
            resampler: Resampler::new(rate),
            samples: Vec::with_capacity(if purpose.keeps_sound { ROOM_FOR } else { 0 }),
            purpose,
            handed_over: 0,
            measured: 0,
            on_frame,
        }
    }

    /// Adds a packet; the loudness of the newest whole block, when this finished one.
    fn hear(&mut self, mono: &[f32]) -> Option<f32> {
        self.resampler.push(mono, &mut self.samples);
        let mut level = None;
        while let Some(block) = self.samples.get(self.measured..self.measured + BLOCK_SAMPLES) {
            level = Some(loudness(block));
            self.measured += BLOCK_SAMPLES;
        }
        while let Some(block) = self.samples.get(self.handed_over..self.handed_over + self.purpose.block) {
            if let Some(on_frame) = &mut self.on_frame {
                on_frame(block);
            }
            self.handed_over += self.purpose.block;
        }
        if !self.purpose.keeps_sound {
            let done = self.measured.min(self.handed_over);
            self.samples.drain(..done);
            self.measured -= done;
            self.handed_over -= done;
        }
        level
    }

    fn end(&mut self) -> Vec<f32> {
        self.resampler.finish(&mut self.samples);
        std::mem::take(&mut self.samples)
    }
}

/// The root mean square of a block.
pub(crate) fn loudness(block: &[f32]) -> f32 {
    let energy: f32 = block.iter().map(|sample| sample * sample).sum();
    (energy / block.len() as f32).sqrt()
}

/// 16 kHz mono in 32-bit floats.
pub(crate) fn float_mono() -> WAVEFORMATEX {
    WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_IEEE_FLOAT as u16,
        nChannels: 1,
        nSamplesPerSec: SAMPLE_RATE,
        nAvgBytesPerSec: SAMPLE_RATE * 4,
        nBlockAlign: 4,
        wBitsPerSample: 32,
        cbSize: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Media::Audio::{AUDCLNT_E_DEVICE_IN_USE, AUDCLNT_E_UNSUPPORTED_FORMAT};
    use windows::core::Error;

    const HEADSET: &str = "Headset (Gerät für Café ✓)";
    const YETI: &str = "Blue Yeti";

    fn devices(names: &[&str]) -> Vec<InputDevice> {
        names
            .iter()
            .map(|&name| InputDevice { name: name.into(), label: name.into(), endpoint: format!("id of {name}") })
            .collect()
    }

    fn refused() -> Error {
        E_FAIL.into()
    }

    #[test]
    fn a_connected_microphone_is_opened_by_its_own_id() {
        let mut asked = Vec::new();
        let (_, opened) = open_wanted(YETI, &devices(&[HEADSET, YETI]), &mut None, |endpoint| {
            asked.push(endpoint.map(str::to_owned));
            Ok(())
        })
        .expect("opens");
        assert_eq!(asked, [Some("id of Blue Yeti".to_owned())]);
        assert_eq!((opened.name.as_str(), opened.missing), (YETI, None));
    }

    #[test]
    fn a_missing_microphone_gives_way_to_the_default_and_is_told_once_until_it_returns() {
        let mut reported = None;
        let mut told = Vec::new();
        for connected in [&[HEADSET][..], &[HEADSET], &[HEADSET, YETI], &[HEADSET]] {
            let (_, opened) = open_wanted(YETI, &devices(connected), &mut reported, |_| Ok(())).expect("opens");
            told.push((opened.name, opened.missing.is_some()));
        }
        let (default, yeti) = (String::new(), YETI.to_owned());
        assert_eq!(told, [(default.clone(), true), (default.clone(), false), (yeti, false), (default, true)]);
    }

    #[test]
    fn one_that_refuses_to_open_counts_as_missing() {
        let (_, opened) =
            open_wanted(YETI, &devices(&[YETI]), &mut None, |endpoint| endpoint.map_or(Ok(()), |_| Err(refused())))
                .expect("the default opens");
        assert_eq!(opened.name, SYSTEM_DEFAULT);
        assert_eq!(opened.missing.as_deref(), Some(YETI));
    }

    #[test]
    fn the_default_gets_a_second_try_and_nobody_is_told_it_is_in_use_when_it_fails_too() {
        let mut tries = 0;
        let opened = open_wanted(SYSTEM_DEFAULT, &[], &mut None, |_| {
            tries += 1;
            if tries == 2 { Ok(()) } else { Err(refused()) }
        });
        assert!(opened.is_ok_and(|(_, opened)| opened.missing.is_none()));

        let mut reported = None;
        let mut tries = 0;
        let failed = open_wanted(YETI, &[], &mut reported, |_| {
            tries += 1;
            Err::<(), _>(refused())
        });
        assert!(failed.is_err());
        assert_eq!((tries, reported), (2, None));
    }

    #[test]
    fn the_first_connected_preference_beats_the_chosen_one() {
        let connected = devices(&[HEADSET, YETI]);
        let preferred = ["Unplugged USB Mic".to_owned(), HEADSET.to_owned()];
        assert_eq!(wanted(&preferred, YETI, &connected), HEADSET);
        assert_eq!(wanted(&preferred[..1], YETI, &connected), YETI);
        assert_eq!(wanted(&[], SYSTEM_DEFAULT, &connected), SYSTEM_DEFAULT);
    }

    #[test]
    fn a_listener_gets_whole_blocks_and_the_recording_keeps_everything() {
        let (tell, told) = channel();
        let on_frame: OnFrame = Box::new(move |block| {
            let _ = tell.send(block.to_vec());
        });
        let purpose = Purpose { block: BLOCK_SAMPLES, keeps_sound: true, takes_another: true };
        let mut sound = Sound::new(SAMPLE_RATE, purpose, Some(on_frame));
        let input: Vec<f32> = (0..5000).map(|index| (index % 97) as f32 / 97.0).collect();
        let levels: Vec<f32> = input.chunks(160).filter_map(|packet| sound.hear(packet)).collect();
        let blocks: Vec<Vec<f32>> = told.try_iter().collect();
        assert_eq!(blocks.concat(), input[..4608]);
        assert!(blocks.iter().all(|block| block.len() == BLOCK_SAMPLES));
        assert_eq!(levels, blocks.iter().map(|block| loudness(block)).collect::<Vec<_>>());
        assert_eq!(sound.end(), input);
    }

    #[test]
    fn a_test_hears_the_same_and_keeps_none_of_it() {
        let input: Vec<f32> = (0..60 * SAMPLE_RATE).map(|index| (index % 97) as f32 / 97.0).collect();
        let heard = |keeps_sound: bool| {
            let (tell, told) = channel();
            let on_frame: OnFrame = Box::new(move |block| drop(tell.send(block.to_vec())));
            let purpose = Purpose { block: 372, keeps_sound, takes_another: false };
            let mut sound = Sound::new(SAMPLE_RATE, purpose, Some(on_frame));
            let levels: Vec<f32> = input.chunks(480).filter_map(|packet| sound.hear(packet)).collect();
            (told.try_iter().flatten().collect::<Vec<f32>>(), levels, sound.samples.capacity(), sound.end().len())
        };
        let (kept, levels, _, length) = heard(true);
        assert_eq!(length, input.len());
        let (blocks, same_levels, room, left) = heard(false);
        assert!(blocks == kept && same_levels == levels, "it hears something else");
        assert!(room < 4096 && left < BLOCK_SAMPLES, "room for {room} samples, {left} left");
    }

    #[test]
    fn a_test_opens_the_named_microphone_only_and_says_what_is_wrong_with_that_one() {
        let connected = devices(&[HEADSET, YETI]);
        let purpose = Purpose { block: 372, keeps_sound: false, takes_another: false };
        // Windows' default would open.
        let open = |name: &str, answer: WindowsResult<()>| {
            open_for(purpose, name, &connected, &mut None, |endpoint| endpoint.map_or(Ok(()), |_| answer.clone()))
                .map(|(_, opened)| opened)
        };
        assert_eq!(open(YETI, Ok(())), Ok(Opened { name: YETI.to_owned(), missing: None }));
        for error in [AUDCLNT_E_DEVICE_IN_USE, AUDCLNT_E_UNSUPPORTED_FORMAT, E_FAIL] {
            assert_eq!(open(YETI, Err(error.into())), Err(microphone_error(&error.into())));
        }
        let gone = open("Unplugged USB Mic", Ok(())).expect_err("no other one will do");
        assert_eq!(gone.message, "This microphone isn't connected.");
        assert!(open(SYSTEM_DEFAULT, Ok(())).is_ok());
    }
}
