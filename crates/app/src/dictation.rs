//! One dictation after another: from the shortcut to the text in the box.
//!
//! A thread of its own takes what the user and the microphone do, one thing at a time, and so nothing of it needs a lock.
//! A second one works the texts out and types them in the order they were spoken, while the next recording may be on.
//! In live streaming mode, shortcuts route through `LiveStreamingController`.

use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use serde_json::{Map, json};
use skryb_core::audio::{self, Sound};
use skryb_core::events::{Event, SessionChange};
use skryb_core::session::{self, DictationExtras, Heard};
use skryb_core::settings::{OutputMode, Recording, TranscriptionMode, paste_method_overrides};
use skryb_core::state::AppState;
use skryb_core::time::Stamp;
use skryb_core::unfinished::UnfinishedRecording;
use skryb_core::{Core, in_words, rounded};
use skryb_desktop::caret::{Caret, CaretReader, LastTextBox};
use skryb_desktop::edit_capture::Win32EditObserver;
use skryb_desktop::foreground::{foreground_process, foreground_window};
use skryb_desktop::hotkeys::OnKeySeen;
use skryb_desktop::keyboard::window_in_front_refuses_keys;
use skryb_desktop::microphone::devices::label_of;
use skryb_desktop::microphone::resample::{Resampler, SAMPLE_RATE};
use skryb_desktop::microphone::{Listener, Microphone, MicrophoneError, Opened, Trouble};
use skryb_desktop::paste::{Delivered, Delivery, Dictation, PasteMemory, paste_rule_for};
use skryb_engine::lost_card::LostCard;
use skryb_engine::work_ahead::{Stats as AheadStats, WorkAhead};
use skryb_engine::{EngineError, Transcript, speech_level};
use skryb_pill::Overlay;
use skryb_streaming::{
    AudioRecorder as StreamingAudioRecorder, AudioSegment as StreamingAudioSegment, LiveStreamingController,
    StreamCompletion, StreamingError, TextOutputHandler,
};
use skryb_text::{CaretContext, ProcessOptions, RepickMemory, hears_arabic};

use crate::engines::Engines;
use crate::words::Words;
use crate::{in_background, unpoisoned};

const MIN_SECONDS: f64 = 0.1;
/// A shorter recording without words is somebody brushing the shortcut, and needs no message.
const BRUSH_SECONDS: f64 = 0.5;
/// From here on one without words is kept, to be played or tried again.
const KEEP_SECONDS: f64 = 5.0;
/// This long, it is always tried, however quiet.
const ALWAYS_TRY_SECONDS: f64 = 30.0;
/// How long an open microphone may send nothing before Skryb says so, and before it gives up. Bluetooth headsets have
/// taken three seconds.
const LATE_SOUND: Duration = Duration::from_secs(1);
const NO_SOUND: Duration = Duration::from_secs(10);
/// What closing Skryb in the middle of a dictation waits for the disk to have the last of it.
const LAST_PIECE: Duration = Duration::from_secs(1);
/// A text on its way as Skryb quits has this long. The three seconds for all of the goodbye have to do for the rest too.
pub const LONGEST_LAST_TEXT: Duration = Duration::from_millis(1500);
/// How long looking for a password box can take at most, with a program in front that answers nothing.
const LONGEST_LOOK: Duration = Duration::from_secs(2);
/// Maximum audio duration eligible for single-word alternatives when replacing a selected word.
const ALTERNATIVES_MAX_SECONDS: f64 = 3.0;
/// Rolling window and threshold for reporting an often-unsure model.
const UNSURE_WINDOW: usize = 10;
const OFTEN_UNSURE_COUNT: usize = 2;

const NOTHING_CAME: &str = "No sound came from the microphone, so nothing was recorded.";
const IT_STOPPED: &str = "The microphone stopped working, so the recording ended there.";

type Samples = Arc<Vec<f32>>;

const SYNCED_FOLDER_MARKERS: [&str; 4] = ["onedrive", "dropbox", "google drive", "googledrive"];

/// "Record my corrections", shared between the keyboard hook, the paste delivery and the settings.
///
/// It records what somebody types, so it starts only with Skryb, as the window says, and ends as soon as it is switched off.
pub struct EditCaptureSlot {
    core: Arc<Core>,
    observer: Mutex<Option<Win32EditObserver>>,
    key_hook: Arc<Mutex<Option<OnKeySeen>>>,
}

impl EditCaptureSlot {
    pub fn new(core: Arc<Core>) -> Arc<Self> {
        let slot = Arc::new(Self { core, observer: Mutex::new(None), key_hook: Arc::new(Mutex::new(None)) });
        slot.start_if_wanted();
        slot
    }

    fn enabled(&self) -> bool {
        self.core
            .config
            .read(|data| skryb_core::settings::saves_dictations(data) && data.is_on("diagnostics.capture_edits"))
    }

    fn start_if_wanted(&self) {
        let mut guard = unpoisoned(&self.observer);
        if self.enabled() {
            let dir = self.core.session.folder();
            let lowered = dir.to_string_lossy().to_ascii_lowercase();
            if SYNCED_FOLDER_MARKERS.iter().any(|marker| lowered.contains(marker)) {
                log::warn!(
                    "Edit capture is saving keystrokes to '{}', which looks like a synced folder. Move diagnostics.directory somewhere local.",
                    dir.display()
                );
            }
            let core_gate = Arc::clone(&self.core);
            let mut observer = Win32EditObserver::to_jsonl(dir.join("edits.jsonl"), move || {
                core_gate.config.read(|data| {
                    skryb_core::settings::saves_dictations(data) && data.is_on("diagnostics.capture_edits")
                })
            });
            observer.start();
            let hook = observer.key_observer();
            *unpoisoned(&self.key_hook) = Some(hook);
            *guard = Some(observer);
            log::info!("Edit capture is on; saving to {}", dir.display());
        }
    }

    pub fn stop_unless_wanted(&self) {
        if !self.enabled() {
            self.stop();
        }
    }

    /// Non-blocking hook callback suitable for the shared keyboard hook; forwards keys while capture is active.
    pub fn key_observer(&self) -> OnKeySeen {
        let hook = Arc::clone(&self.key_hook);
        Box::new(move |key| {
            if let Ok(mut guard) = hook.try_lock()
                && let Some(observer) = guard.as_mut()
            {
                observer(key);
            }
        })
    }

    /// `text` is about to be pasted, so the next paste seen is it.
    pub fn observe_delivery(&self, text: &str) {
        if let Some(observer) = unpoisoned(&self.observer).as_ref() {
            let (is_live, output) = self.core.config.read(|data| {
                (data.text("transcription.mode") == Some("streaming"), OutputMode::from_saved(data.text("output.mode")))
            });
            observer.observe_delivery(text, if is_live { "streaming" } else { "batch" }, output.name());
        }
    }

    /// The next paste goes into a password box.
    pub fn look_away(&self) {
        if let Some(observer) = unpoisoned(&self.observer).as_ref() {
            observer.look_away();
        }
    }

    /// Stops and flushes the background edit-capture worker cleanly before process exit.
    pub fn stop(&self) {
        *unpoisoned(&self.key_hook) = None;
        if let Some(mut observer) = unpoisoned(&self.observer).take() {
            observer.stop();
            log::info!("Edit capture is off.");
        }
    }
}

/// What dictating works with.
pub struct Parts {
    pub core: Arc<Core>,
    pub engines: Arc<Engines>,
    pub words: Arc<Words>,
    pub microphone: Arc<Microphone>,
    pub caret: Arc<CaretReader>,
    pub last_text_box: Arc<LastTextBox>,
    pub repick_memory: Arc<RepickMemory>,
    pub memory: Arc<PasteMemory>,
    pub delivery: Arc<Delivery>,
    pub overlay: Arc<Overlay>,
    pub edit_capture: Arc<EditCaptureSlot>,
    pub streaming: Arc<LiveStreamingController>,
    pub lost_card: OnceLock<Arc<LostCard>>,
    pub on_often_unsure: OnceLock<Arc<dyn Fn() + Send + Sync>>,
}

pub enum Ask {
    /// The shortcut: start, or end the one going on.
    Press,
    /// The end of a hold, the pill's button, or a PC that locks: end the one going on.
    End,
    Cancel,
    TogglePause,
    /// A streaming engine finished loading; starts any queued streaming press.
    StreamingReady,
    /// The live streaming session of that number completed (or failed).
    StreamFinished(u64, StreamCompletion),
    /// The microphone's first sound in the recording of that number.
    SoundCame(u64),
    MicrophoneStopped(u64),
    /// Work out the kept recording after all.
    Retry,
    Again(Samples),
    Written(Written),
    Quit(Sender<()>),
}

/// A recording that was cancelled or came to nothing, for "Transcribe anyway".
struct Kept {
    samples: Samples,
    on_disk: Option<Arc<UnfinishedRecording>>,
    secret: Arc<Secret>,
}

/// Whether a recording went into a password box. Finding out can take a moment, so nobody is kept waiting for it.
struct Secret {
    found: Mutex<Option<bool>>,
    changed: Condvar,
}

impl Secret {
    fn known(is_secret: bool) -> Arc<Self> {
        Arc::new(Self { found: Mutex::new(Some(is_secret)), changed: Condvar::new() })
    }

    fn to_be_found() -> Arc<Self> {
        Arc::new(Self { found: Mutex::new(None), changed: Condvar::new() })
    }

    fn found(&self, is_secret: bool) {
        *unpoisoned(&self.found) = Some(is_secret);
        self.changed.notify_all();
    }

    /// No answer counts as yes: what may be a password never gets into history.
    fn is_secret(&self) -> bool {
        let found = unpoisoned(&self.found);
        let waited = self.changed.wait_timeout_while(found, LONGEST_LOOK, |found| found.is_none());
        waited.unwrap_or_else(PoisonError::into_inner).0.unwrap_or(true)
    }
}

/// What everybody may know of the dictations.
pub struct Shared {
    /// From the moment the microphone opens.
    pub is_recording: Arc<AtomicBool>,
    unwritten: AtomicUsize,
    /// The last recording that was cancelled or came to nothing.
    kept: Mutex<Option<Kept>>,
    /// The microphone of the last recording.
    microphone: Mutex<String>,
    /// The number of the last recording that types while it goes on.
    live_number: AtomicU64,
    /// Such a one is over, and its last words are still to come.
    is_live_ending: AtomicBool,
    /// Why that one's microphone didn't open.
    live_refusal: Mutex<Option<MicrophoneError>>,
    /// Held while a recording begins or another model takes over, so that neither happens in the middle of the other.
    starts: Mutex<()>,
    writer_ended: Mutex<Option<Receiver<()>>>,
}

impl Default for Shared {
    fn default() -> Self {
        Self {
            is_recording: Arc::default(),
            unwritten: AtomicUsize::new(0),
            kept: Mutex::default(),
            microphone: Mutex::default(),
            live_number: AtomicU64::new(0),
            is_live_ending: AtomicBool::new(false),
            live_refusal: Mutex::default(),
            starts: Mutex::default(),
            writer_ended: Mutex::default(),
        }
    }
}

impl Shared {
    pub fn is_recording(&self) -> bool {
        self.is_recording.load(Ordering::Acquire)
    }

    /// Whether somebody records or a text is still to come.
    pub fn is_dictating(&self) -> bool {
        self.is_recording() || self.unwritten() > 0 || self.is_live_ending.load(Ordering::Acquire)
    }

    /// No recording begins until this is let go.
    pub fn hold_starts(&self) -> MutexGuard<'_, ()> {
        unpoisoned(&self.starts)
    }

    /// Whether another text follows the one that is being typed right now.
    pub fn has_more_to_write(&self) -> bool {
        self.is_recording() || self.unwritten() > 1
    }

    pub fn kept(&self) -> Option<Samples> {
        unpoisoned(&self.kept).as_ref().map(|kept| Arc::clone(&kept.samples))
    }

    pub fn microphone(&self) -> String {
        unpoisoned(&self.microphone).clone()
    }

    fn unwritten(&self) -> usize {
        self.unwritten.load(Ordering::Acquire)
    }
}

/// Asks for things from any thread, and never waits for them.
#[derive(Clone)]
pub struct Dictations {
    asks: Sender<Ask>,
    pub shared: Arc<Shared>,
}

/// Dictations whose thread hasn't started yet, for those it needs to be known to first.
pub struct NotStarted {
    asked: Receiver<Ask>,
}

impl Dictations {
    pub fn new() -> (Self, NotStarted) {
        let (asks, asked) = channel();
        (Self { asks, shared: Arc::default() }, NotStarted { asked })
    }

    pub fn ask(&self, ask: Ask) {
        let _ = self.asks.send(ask);
    }

    pub fn session_changed(&self, change: SessionChange) {
        if matches!(change, SessionChange::Locked | SessionChange::Asleep) {
            self.ask(Ask::End);
        }
    }

    /// Work out a recording that is in history, and type its text.
    pub fn transcribe(&self, recording: PathBuf, core: Arc<Core>) {
        let asks = self.asks.clone();
        in_background("load-recording", move || match load(&recording) {
            Ok(samples) => drop(asks.send(Ask::Again(Arc::new(samples)))),
            Err(error) => core.bus.publish(&Event::ErrorOccurred { error: in_words(&error) }),
        });
    }

    /// Skryb closes: live text gets its last words, and what is being said stays on disk for the next start.
    pub fn quit(&self) {
        let (done, is_done) = channel();
        self.ask(Ask::Quit(done));
        let _ = is_done.recv();
    }

    /// After [`quit`](Self::quit): returns once every text is written, or after `longest`.
    pub fn wait_for_texts(&self, longest: Duration) {
        if let Some(ended) = unpoisoned(&self.shared.writer_ended).take() {
            let _ = ended.recv_timeout(longest); // nobody ever sends, so this ends with the writer
        }
    }
}

impl NotStarted {
    pub fn start(self, dictations: &Dictations, parts: Arc<Parts>) -> io::Result<()> {
        let (jobs, received) = channel();
        let recorder = Recorder::new(
            Arc::clone(&parts.core),
            Arc::clone(&parts.engines),
            Arc::clone(&parts.words),
            Arc::clone(&parts.streaming),
            Arc::new(LiveRecorderEnv(Arc::clone(&parts))),
            dictations,
            jobs,
        );
        let last_ended_at = Arc::clone(&recorder.last_ended_at);
        let writer = Writer { parts, done: dictations.asks.clone(), last_ended_at };
        let (ends, ended) = channel();
        *unpoisoned(&dictations.shared.writer_ended) = Some(ended);
        std::thread::Builder::new().name("writer".into()).spawn(move || {
            let _ends: Sender<()> = ends;
            writer.run(&received);
        })?;
        std::thread::Builder::new().name("dictation".into()).spawn(move || recorder.run(&self.asked))?;
        Ok(())
    }
}

/// Adapts `skryb_desktop::microphone::Microphone` to `skryb_streaming::AudioRecorder`.
pub struct MicrophoneStreamRecorder {
    core: Arc<Core>,
    microphone: Arc<Microphone>,
    overlay: Arc<Overlay>,
    dictations: Dictations,
}

impl MicrophoneStreamRecorder {
    pub fn new(core: Arc<Core>, microphone: Arc<Microphone>, overlay: Arc<Overlay>, dictations: Dictations) -> Self {
        Self { core, microphone, overlay, dictations }
    }
}

impl StreamingAudioRecorder for MicrophoneStreamRecorder {
    fn start_recording(&self, on_frame: Box<dyn Fn(Vec<f32>) + Send + Sync>) -> skryb_streaming::Result<()> {
        let settings = self.core.config.read(Recording::from_config);
        let chosen = self.core.config.read(|data| data.text("audio.input_device").unwrap_or_default().to_owned());
        let overlay = Arc::clone(&self.overlay);
        let (dictations, shared) = (self.dictations.clone(), &self.dictations.shared);
        let number = shared.live_number.load(Ordering::Acquire);
        let listener = Listener {
            on_sound: Box::new(move || dictations.ask(Ask::SoundCame(number))),
            on_frame: Box::new(move |block: &[f32]| {
                let power: f32 = block.iter().map(|sample| sample * sample).sum();
                overlay.level((power / block.len().max(1) as f32).sqrt());
                on_frame(block.to_vec());
            }),
        };
        let opened = match self.microphone.start(&settings.preferred_devices, &chosen, Some(listener)) {
            Ok(opened) => opened,
            Err(error) => {
                let message = error.message.to_owned();
                *unpoisoned(&shared.live_refusal) = Some(error);
                return Err(StreamingError::Audio(message));
            }
        };
        shared.is_recording.store(true, Ordering::Release);
        *unpoisoned(&shared.microphone) = opened.name;
        if let Some(name) = opened.missing {
            self.core.bus.publish(&Event::MicrophoneMissing { name });
        }
        Ok(())
    }

    fn stop_recording(&self) -> skryb_streaming::Result<Option<StreamingAudioSegment>> {
        struct ClearRecording<'a>(&'a AtomicBool);
        impl Drop for ClearRecording<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _clear = ClearRecording(&self.dictations.shared.is_recording);
        let samples = self.microphone.stop(true);
        Ok(samples.map(|s| StreamingAudioSegment::new(s, SAMPLE_RATE as usize)))
    }
}

/// Adapts `Delivery` to `skryb_streaming::TextOutputHandler`.
pub struct StreamingDeliverySink(pub Arc<Delivery>);

impl TextOutputHandler for StreamingDeliverySink {
    fn output(&self, text: &str) {
        self.output_with_secret(text, false);
    }

    fn output_with_secret(&self, text: &str, secret: bool) {
        if !text.is_empty() {
            self.0.type_on(text.to_owned(), secret);
        }
    }
}

/// A recording in a file as the engine takes it.
pub fn load(recording: &std::path::Path) -> io::Result<Vec<f32>> {
    let (samples, rate) = audio::load(recording)?;
    Ok(at_our_rate(samples, rate))
}

pub fn at_our_rate(samples: Vec<f32>, rate: u32) -> Vec<f32> {
    if rate == SAMPLE_RATE {
        return samples;
    }
    let (mut resampler, mut resampled) = (Resampler::new(rate), Vec::new());
    resampler.push(&samples, &mut resampled);
    resampler.finish(&mut resampled);
    resampled
}

fn sound(samples: &[f32]) -> Sound<'_> {
    Sound { samples, rate: SAMPLE_RATE }
}

/// Tells of each block from the microphone how likely somebody speaks in it. Made on the first block, so that no recording
/// starts later for it.
fn voice_odds() -> Box<skryb_engine::work_ahead::Voice> {
    let mut detector = None;
    Box::new(move |block: &[f32]| {
        let odds = detector.get_or_insert_with(skryb_listen::Silero::new).process(block);
        odds.into_iter().fold(0.0, f32::max)
    })
}

fn is_too_quiet(samples: &[f32]) -> bool {
    speech_level::is_silent_or_accidental_tap(samples)
        && (sound(samples).seconds() < ALWAYS_TRY_SECONDS || speech_level::has_no_sound(samples))
}

fn is_worth_reading(samples: Option<&Samples>) -> bool {
    let Some(samples) = samples else {
        log::info!("Recording stopped: no audio captured.");
        return false;
    };
    let seconds = sound(samples).seconds();
    let why_not = match () {
        () if seconds < MIN_SECONDS => "too short",
        () if is_too_quiet(samples) => "silent or accidental tap",
        () => return true,
    };
    log::info!("Recording stopped: {why_not} ({seconds:.2}s).");
    false
}

/// How long a recording may still go on. A pause records nothing, so it doesn't count.
#[derive(Default)]
struct Limit {
    whole: Duration,
    left: Duration,
    counting_since: Option<Instant>,
    warn_before: Duration,
    has_warned: bool,
}

impl Limit {
    fn new(settings: &Recording) -> Self {
        let time = |seconds: f64| Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX);
        let whole = time(settings.max_duration_seconds);
        Self { whole, left: whole, warn_before: time(settings.warn_before_cap_seconds), ..Self::default() }
    }

    fn count(&mut self, now: Instant) {
        self.counting_since = Some(now);
    }

    fn hold(&mut self, now: Instant) {
        self.left = self.left(now);
        self.counting_since = None;
    }

    fn left(&self, now: Instant) -> Duration {
        self.left.saturating_sub(self.counting_since.map_or(Duration::ZERO, |since| now - since))
    }

    fn is_warning_due(&self, now: Instant) -> bool {
        self.warns() && self.left(now) <= self.warn_before
    }

    fn warns(&self) -> bool {
        !self.has_warned && !self.warn_before.is_zero()
    }

    /// When there is something to do about it next.
    fn next(&self) -> Option<Instant> {
        let until = if self.warns() { self.left.saturating_sub(self.warn_before) } else { self.left };
        self.counting_since?.checked_add(until)
    }
}

/// A microphone Windows has opened that hasn't sent any sound yet.
struct Opening {
    since: Instant,
    is_late: bool,
}

struct UnderWay {
    ahead: Option<Arc<WorkAhead>>,
    on_disk: Arc<UnfinishedRecording>,
    idle_before_seconds: Option<f64>,
    start: StartSpans,
}

trait RecorderEnv: Send + Sync {
    fn mic_start(
        &self,
        preferred: &[String],
        chosen: &str,
        listener: Option<Listener>,
    ) -> Result<Opened, MicrophoneError>;
    fn mic_watch(&self, warns: bool, on_trouble: skryb_desktop::microphone::OnTrouble);
    fn mic_set_paused(&self, paused: bool);
    fn mic_stop(&self, tail: bool) -> Option<Vec<f32>>;
    fn sync_clicks(&self);
    fn caret_read_ahead(&self);
    fn caret_is_in_password_box(&self) -> bool;
    fn look_last_text_box(&self, at_start: bool);
    fn overlay_level(&self, level: f32);
    fn overlay_paused(&self, paused: bool);
    fn overlay_leave(&self);
    fn fire_often_unsure(&self) {}
}

struct LiveRecorderEnv(Arc<Parts>);

impl RecorderEnv for LiveRecorderEnv {
    fn mic_start(
        &self,
        preferred: &[String],
        chosen: &str,
        listener: Option<Listener>,
    ) -> Result<Opened, MicrophoneError> {
        self.0.microphone.start(preferred, chosen, listener)
    }
    fn mic_watch(&self, warns: bool, on_trouble: skryb_desktop::microphone::OnTrouble) {
        self.0.microphone.watch(warns, on_trouble);
    }
    fn mic_set_paused(&self, paused: bool) {
        self.0.microphone.set_paused(paused);
    }
    fn mic_stop(&self, tail: bool) -> Option<Vec<f32>> {
        self.0.microphone.stop(tail)
    }
    fn sync_clicks(&self) {
        self.0.memory.sync_clicks();
    }
    fn caret_read_ahead(&self) {
        self.0.caret.read_ahead();
    }
    fn caret_is_in_password_box(&self) -> bool {
        self.0.caret.is_in_password_box()
    }
    fn look_last_text_box(&self, at_start: bool) {
        self.0.last_text_box.look(at_start);
    }
    fn overlay_level(&self, level: f32) {
        self.0.overlay.level(level);
    }
    fn overlay_paused(&self, paused: bool) {
        self.0.overlay.paused(paused);
    }
    fn overlay_leave(&self) {
        self.0.overlay.leave();
    }
    fn fire_often_unsure(&self) {
        if let Some(cb) = self.0.on_often_unsure.get() {
            cb();
        }
    }
}

struct Recorder {
    core: Arc<Core>,
    engines: Arc<Engines>,
    words: Arc<Words>,
    streaming: Arc<LiveStreamingController>,
    env: Arc<dyn RecorderEnv>,
    shared: Arc<Shared>,
    asks: Sender<Ask>,
    jobs: Sender<Job>,
    /// Of the recording under way or the last one.
    number: u64,
    opening: Option<Opening>,
    under_way: Option<UnderWay>,
    is_paused: bool,
    limit: Limit,
    /// The last recording as it is on disk until its text is there.
    newest: Option<Arc<UnfinishedRecording>>,
    queued_streaming: bool,
    /// The recording under way types while it goes on.
    is_live: bool,
    /// The last such one that ended before any sound, of which nothing is to be told.
    unheard_live: u64,
    live_requested_at: Option<Stamp>,
    ending_samples: Option<Samples>,
    ending_secret: bool,
    /// The recording that is ending counts as unwritten, and no job has taken that over yet.
    is_ending_counted: bool,
    unsure_recent: VecDeque<bool>,
    last_ended_at: Arc<Mutex<Option<Instant>>>,
}

impl Recorder {
    fn new(
        core: Arc<Core>,
        engines: Arc<Engines>,
        words: Arc<Words>,
        streaming: Arc<LiveStreamingController>,
        env: Arc<dyn RecorderEnv>,
        dictations: &Dictations,
        jobs: Sender<Job>,
    ) -> Self {
        Self {
            core,
            engines,
            words,
            streaming,
            env,
            shared: Arc::clone(&dictations.shared),
            asks: dictations.asks.clone(),
            jobs,
            number: 0,
            opening: None,
            under_way: None,
            is_paused: false,
            limit: Limit::default(),
            newest: None,
            queued_streaming: false,
            is_live: false,
            unheard_live: 0,
            live_requested_at: None,
            ending_samples: None,
            ending_secret: false,
            is_ending_counted: false,
            unsure_recent: VecDeque::with_capacity(UNSURE_WINDOW),
            last_ended_at: Arc::default(),
        }
    }

    fn run(mut self, asked: &Receiver<Ask>) {
        loop {
            let ask = match self.next_due() {
                Some(due) => match asked.recv_timeout(due.saturating_duration_since(Instant::now())) {
                    Ok(ask) => ask,
                    Err(RecvTimeoutError::Timeout) => {
                        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.time_is_up())).is_err() {
                            log::error!("Dictation timer step panicked; recovering state.");
                            self.recover_from_panic();
                        }
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => return,
                },
                None => match asked.recv() {
                    Ok(ask) => ask,
                    Err(_) => return,
                },
            };
            if let Ask::Quit(done) = ask {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.quit(asked)));
                let _ = done.send(());
                return;
            }
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.handle_ask(ask))).is_err() {
                log::error!("Dictation controller recovered from an unexpected panic.");
                self.recover_from_panic();
            }
        }
    }

    fn quit(&mut self, asked: &Receiver<Ask>) {
        if self.opening.is_some() {
            self.streaming.cancel();
        } else if self.is_live {
            self.stop_streaming();
        }
        let latest = Instant::now() + LONGEST_LAST_TEXT;
        while self.shared.is_live_ending.load(Ordering::Acquire) {
            match asked.recv_timeout(latest.saturating_duration_since(Instant::now())) {
                Ok(Ask::StreamFinished(number, completion)) => self.streaming_finished(number, completion),
                Ok(_) => {}
                Err(_) => break,
            }
        }
        if let Some(newest) = &self.newest {
            newest.leave(LAST_PIECE);
        }
    }

    /// Restores clean idle state after a caught panic in `handle_ask` or `time_is_up`:
    /// closes the microphone, keeps any public audio heard so far for "Try again", clears pill/state, and tells the user.
    fn recover_from_panic(&mut self) {
        self.opening = None;
        self.limit = Limit::default();
        self.is_paused = false;
        self.queued_streaming = false;
        self.live_requested_at = None;
        let mut started_secret = std::mem::take(&mut self.ending_secret);
        if let Some(under_way) = self.under_way.take() {
            started_secret |=
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| under_way.on_disk.was_secret(false)))
                    .unwrap_or(false);
            if let Some(ahead) = &under_way.ahead {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ahead.cancel()));
            }
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| under_way.on_disk.end()));
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| under_way.on_disk.discard()));
        }
        if std::mem::take(&mut self.is_live) {
            self.unheard_live = self.number;
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.streaming.cancel()));
            self.shared.is_live_ending.store(false, Ordering::Release);
            unpoisoned(&self.shared.live_refusal).take();
        }
        let from_mic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.env.mic_stop(false)))
            .ok()
            .flatten()
            .map(Arc::new);
        let samples = from_mic.or_else(|| self.ending_samples.take());
        self.shared.is_recording.store(false, Ordering::Release);
        self.shared.is_live_ending.store(false, Ordering::Release);
        self.uncount_ending();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.env.overlay_paused(false)));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.env.overlay_level(0.0)));
        if self.shared.unwritten() == 0 {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.env.overlay_leave()));
        }
        let in_pw = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.env.caret_is_in_password_box()))
            .unwrap_or(false);
        let is_secret = in_pw || started_secret;
        let recoverable = keep(&self.shared.kept, samples.as_ref(), None, Secret::known(is_secret));
        let error = skryb_core::text_in_words("dictation panicked");
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.settle(Some(Event::TranscriptionFailed { error, recoverable }), false);
        }));
    }

    fn handle_ask(&mut self, ask: Ask) {
        match ask {
            Ask::Press => {
                let shared = Arc::clone(&self.shared);
                let _start = shared.hold_starts();
                self.press();
            }
            Ask::End => self.end(),
            Ask::Cancel => self.cancel(),
            Ask::TogglePause => self.toggle_pause(),
            Ask::StreamingReady => {
                if self.queued_streaming {
                    self.queued_streaming = false;
                    let shared = Arc::clone(&self.shared);
                    let _start = shared.hold_starts();
                    if self.is_streaming_mode() && self.streaming.has_engine() {
                        self.begin_streaming();
                    }
                }
            }
            Ask::StreamFinished(number, completion) => self.streaming_finished(number, completion),
            Ask::SoundCame(number) if number == self.number => self.announce(),
            Ask::MicrophoneStopped(number) if number == self.number => self.end_with_what_was_heard(),
            Ask::SoundCame(_) | Ask::MicrophoneStopped(_) => {}
            Ask::Retry => {
                let kept = unpoisoned(&self.shared.kept).take();
                if let Some(kept) = kept {
                    self.read_again(kept.samples, kept.on_disk, kept.secret);
                }
            }
            Ask::Again(samples) => self.read_again(samples, None, Secret::known(false)),
            Ask::Written(written) => self.written(written),
            Ask::Quit(_) => unreachable!(),
        }
    }

    fn is_streaming_mode(&self) -> bool {
        self.core.settings().transcription_mode == TranscriptionMode::Streaming
    }

    fn is_in(&self, state: AppState) -> bool {
        self.core.state.state() == state
    }

    fn publish(&self, event: Event) {
        self.core.bus.publish(&event);
    }

    fn become_(&self, state: AppState) {
        if let Err(error) = self.core.state.transition_to(state) {
            log::error!("{error}");
        }
    }

    fn next_due(&self) -> Option<Instant> {
        match &self.opening {
            Some(opening) => Some(opening.since + if opening.is_late { NO_SOUND } else { LATE_SOUND }),
            None => self.limit.next(),
        }
    }

    fn time_is_up(&mut self) {
        let now = Instant::now();
        if self.next_due().is_none_or(|due| now < due) {
            return;
        }
        match &mut self.opening {
            Some(opening) if opening.is_late => self.give_up_on_sound(),
            Some(opening) => {
                log::warn!("No sound from the microphone {} s after it opened.", LATE_SOUND.as_secs());
                opening.is_late = true;
                self.publish(Event::MicrophoneLate);
            }
            None if self.limit.left(now).is_zero() => {
                let max_duration_seconds = self.limit.whole.as_secs_f64();
                log::info!("Recording stopped by itself at its limit of {max_duration_seconds:.0} s.");
                self.publish(Event::RecordingCapped { max_duration_seconds });
                match cap_expiry_action(&mut self.limit, self.is_live) {
                    CapAction::StopStreaming => self.stop_streaming(),
                    CapAction::StopBatch => self.stop(),
                }
            }
            None if self.limit.is_warning_due(now) => {
                self.limit.has_warned = true;
                self.publish(Event::RecordingCapWarning { remaining_seconds: self.limit.left(now).as_secs_f64() });
            }
            None => {}
        }
    }

    fn press(&mut self) {
        self.env.sync_clicks();
        if self.opening.is_some() {
            self.give_up_on_sound();
        } else if self.is_in(AppState::Recording) {
            self.end_capture();
        } else if self.is_in(AppState::Idle) || self.is_in(AppState::Loading) || self.shared.unwritten() > 0 {
            match () {
                () if !self.is_streaming_mode() => self.begin(),
                () if self.streaming.has_engine() => self.begin_streaming(),
                () if self.is_in(AppState::Loading) => self.queued_streaming = true,
                () if self.engines.active().is_some() => self.begin(),
                () => self.publish(Event::TranscriptionFailed {
                    error: "The live streaming model isn't loaded. Pick one on the Model page.".into(),
                    recoverable: false,
                }),
            }
        } // Ignored while live text works out its last words.
    }

    fn end(&mut self) {
        // A press still waiting for the model would start a recording that nobody ends any more.
        self.queued_streaming = false;
        match &self.opening {
            // A tap on the shortcut is over before a slow microphone sends anything, and needs no message.
            Some(opening) if !opening.is_late => self.close_unheard(),
            Some(_) => self.give_up_on_sound(),
            None if self.is_in(AppState::Recording) => self.end_capture(),
            None => {}
        }
    }

    fn end_capture(&mut self) {
        if self.is_live { self.stop_streaming() } else { self.stop() }
    }

    // -- live streaming --

    fn begin_streaming(&mut self) {
        let settings = self.core.config.read(Recording::from_config);
        self.is_paused = false;
        self.limit = Limit::new(&settings);
        self.number += 1;
        self.shared.live_number.store(self.number, Ordering::Release);
        self.streaming.set_pipeline(Some(self.words.streaming_pipeline()));
        let (asks, number) = (self.asks.clone(), self.number);
        let tell = Box::new(move |completion| drop(asks.send(Ask::StreamFinished(number, completion))));
        if let Err(error) = self.streaming.start(tell) {
            log::error!("Live streaming dictation didn't start: {error}");
            self.limit = Limit::default();
            let refusal = unpoisoned(&self.shared.live_refusal).take();
            return self.publish(match refusal {
                Some(refusal) => Event::MicrophoneFailed {
                    message: refusal.message.to_owned(),
                    settings: refusal.settings.unwrap_or_default().to_owned(),
                },
                None => Event::ErrorOccurred { error: format!("The recording didn't start. {}", in_words(&error)) },
            });
        }
        self.is_live = true;
        self.opening = Some(Opening { since: Instant::now(), is_late: false });
    }

    fn stop_streaming(&mut self) {
        self.is_live = false;
        self.limit = Limit::default();
        self.live_requested_at = Some(Stamp::now());
        self.shared.is_live_ending.store(true, Ordering::Release);
        self.publish(Event::RecordingStopping);
        self.become_(AppState::Transcribing);
        let streaming = Arc::clone(&self.streaming);
        in_background("streaming-stop", move || streaming.stop());
        self.publish(Event::RecordingStopped);
    }

    fn streaming_finished(&mut self, number: u64, completion: StreamCompletion) {
        self.shared.is_live_ending.store(false, Ordering::Release);
        if number == self.unheard_live {
            return;
        }
        if number == self.number {
            self.is_live = false; // it can fail before the stop key
            self.opening = None;
            self.limit = Limit::default();
        }
        let requested_at = self.live_requested_at.take().unwrap_or_else(Stamp::now);
        let is_secret = completion.secret;
        let samples = completion.audio.map(|seg| Arc::new(seg.data));

        if let Some(error) = completion.error {
            log::error!("Live streaming failed: {error}");
            self.core.session.finished(&session::Dictation {
                sound: samples.as_deref().map(|s| sound(s)),
                outcome: Err(&error),
                requested_at,
                output_seconds: 0.0,
                typed: None,
                is_secret,
            });
            let recoverable = self.engines.active().is_some()
                && keep(&self.shared.kept, samples.as_ref(), None, Secret::known(is_secret));
            self.settle(Some(Event::TranscriptionFailed { error: in_words(&error), recoverable }), false);
            return;
        }

        if let Some(result) = completion.result {
            let heard = Heard {
                text: &result.text,
                engine_seconds: result.transcription_seconds,
                language_probability: f64::from(result.language_probability),
                question_probability: None,
            };
            self.core.session.finished(&session::Dictation {
                sound: samples.as_deref().map(|s| sound(s)),
                outcome: Ok(heard),
                requested_at,
                output_seconds: 0.0,
                typed: (!result.text.is_empty()).then_some(result.text.as_str()),
                is_secret,
            });
            self.settle(None, false);
            if result.text.trim().is_empty() {
                self.say_no_words(samples.as_ref(), result.transcription_seconds, Secret::known(is_secret));
            }
            self.publish(Event::TranscriptionCompleted {
                text: result.text,
                transcription_seconds: result.transcription_seconds,
            });
        } else {
            self.settle(None, false);
        }
    }

    // -- from the shortcut to the first sound --

    fn begin(&mut self) {
        let dispatched_clock = self.core.profiler.now();
        let (hotkey_at, start_hotkey_late_ms) = self.core.profiler.consume_shortcut_trigger();
        let start_dispatch_ms = if hotkey_at > 0.0 { ((dispatched_clock - hotkey_at) * 1000.0).max(0.0) } else { 0.0 };
        let idle_before_seconds = unpoisoned(&self.last_ended_at).map(|t| t.elapsed().as_secs_f64());
        let settings = self.core.config.read(Recording::from_config);
        self.is_paused = false;
        self.limit = Limit::new(&settings);
        self.number += 1;
        self.engines.recording_begins();
        if self.shared.unwritten() == 0 {
            self.engines.wake_if_idle(); // else an older text wakes it, and mustn't wait for this
        }
        let start = StartSpans {
            hotkey_late_ms: start_hotkey_late_ms,
            hotkey_to_dispatch_ms: start_dispatch_ms,
            ..StartSpans::default()
        };
        let mut under_way = self.prepare(idle_before_seconds, start);
        let chosen = self.core.config.read(|data| data.text("audio.input_device").unwrap_or_default().to_owned());
        let mic_open_started = Instant::now();
        let opened = self.env.mic_start(&settings.preferred_devices, &chosen, Some(self.listener(&under_way)));
        under_way.start.mic_open_ms = mic_open_started.elapsed().as_secs_f64() * 1000.0;
        match opened {
            Ok(opened) => {
                self.opening = Some(Opening { since: Instant::now(), is_late: false });
                self.newest = Some(Arc::clone(&under_way.on_disk));
                self.under_way = Some(under_way);
                self.shared.is_recording.store(true, Ordering::Release);
                *unpoisoned(&self.shared.microphone) = opened.name;
                if let Some(name) = opened.missing {
                    self.publish(Event::MicrophoneMissing { name });
                }
            }
            Err(error) => {
                log::error!("The recording didn't start: {error}");
                under_way.on_disk.discard();
                self.publish(Event::MicrophoneFailed {
                    message: error.message.to_owned(),
                    settings: error.settings.unwrap_or_default().to_owned(),
                });
            }
        }
    }

    fn prepare(&self, idle_before_seconds: Option<f64>, start: StartSpans) -> UnderWay {
        let (env, engines, shared) = (Arc::clone(&self.env), Arc::clone(&self.engines), Arc::clone(&self.shared));
        let boosts = engines.boosts();
        let works_ahead = engines.works_ahead();
        let core = Arc::clone(&self.core);
        let ahead = if let Some(only_at_pauses) = works_ahead {
            let read = Arc::new(move |samples: &[f32], so_far: &_| engines.read(samples, so_far));
            let may_read = Box::new(move || shared.unwritten() == 0 && !core.state.is_loading());
            WorkAhead::start_with_mode(read, boosts, only_at_pauses, may_read, Some(voice_odds()))
                .inspect_err(|error| log::warn!("Nothing is read ahead: {error}"))
                .ok()
                .map(Arc::new)
        } else {
            None
        };
        let on_disk = Arc::new(self.core.unfinished_recording(move || env.caret_is_in_password_box()));
        UnderWay { ahead, on_disk, idle_before_seconds, start }
    }

    fn listener(&self, under_way: &UnderWay) -> Listener {
        let (asks, number) = (self.asks.clone(), self.number);
        let (ahead, on_disk) = (under_way.ahead.clone(), Arc::clone(&under_way.on_disk));
        let env = Arc::clone(&self.env);
        let on_sound = Box::new(move || drop(asks.send(Ask::SoundCame(number))));
        let on_frame = Box::new(move |block: &[f32]| {
            on_disk.feed(block);
            if let Some(ahead) = &ahead {
                ahead.feed(block);
            }
            let power: f32 = block.iter().map(|sample| sample * sample).sum();
            env.overlay_level((power / block.len().max(1) as f32).sqrt());
        });
        Listener { on_sound, on_frame }
    }

    fn announce(&mut self) {
        let Some(opening) = self.opening.take() else { return };
        let waited = opening.since.elapsed().as_secs_f64();
        let announce_started = Instant::now();
        self.become_(AppState::Recording);
        self.env.look_last_text_box(true);
        self.publish(Event::RecordingStarted);
        self.limit.count(Instant::now());
        let announce_ms = announce_started.elapsed().as_secs_f64() * 1000.0;
        if let Some(under_way) = &mut self.under_way {
            let start = &mut under_way.start;
            (start.mic_first_sound_ms, start.announce_ms) = (waited * 1000.0, announce_ms);
            start.total_start_ms =
                start.hotkey_to_dispatch_ms + start.mic_open_ms + start.mic_first_sound_ms + start.announce_ms;
        }
        let warns = self.core.config.read(|data| data.is_not_off("audio.warn_when_silent"));
        self.env.mic_watch(warns, self.troubleshooter());
        let what = if self.is_live { "Streaming" } else { "Recording" };
        log::info!("{what} started. The first sound came {waited:.3}s after the microphone opened.");
    }

    fn troubleshooter(&self) -> Box<dyn FnMut(Trouble) + Send> {
        let (core, asks, number) = (Arc::clone(&self.core), self.asks.clone(), self.number);
        let microphone = self.shared.microphone();
        Box::new(move |trouble| match trouble {
            Trouble::Silent(silent) => core.bus.publish(&Event::MicrophoneSilent {
                device_name: label_of(&microphone),
                seconds_silent: silent.as_secs_f64(),
            }),
            Trouble::SoundIsBack => core.bus.publish(&Event::MicrophoneAudioResumed),
            Trouble::Stopped => {
                let _ = asks.send(Ask::MicrophoneStopped(number));
            }
        })
    }

    fn give_up_on_sound(&mut self) {
        self.close_unheard();
        self.publish(Event::MicrophoneFailed { message: NOTHING_CAME.into(), settings: String::new() });
    }

    fn close_unheard(&mut self) {
        self.opening = None;
        self.limit = Limit::default();
        if std::mem::take(&mut self.is_live) {
            self.unheard_live = self.number;
            self.streaming.cancel();
        } else {
            if let Some(under_way) = self.under_way.take() {
                under_way.drop_all();
            }
            self.env.mic_stop(false);
        }
        self.shared.is_recording.store(false, Ordering::Release);
        log::info!("Recording ended before the microphone sent any sound.");
    }

    // -- while it goes on --

    fn toggle_pause(&mut self) {
        if !self.is_in(AppState::Recording) {
            return;
        }
        self.is_paused = !self.is_paused;
        self.env.mic_set_paused(self.is_paused);
        if let Some(ahead) = self.under_way.as_ref().and_then(|under_way| under_way.ahead.as_ref()) {
            ahead.set_paused(self.is_paused);
        }
        if self.is_paused {
            self.limit.hold(Instant::now());
            self.env.overlay_level(0.0);
            self.publish(Event::RecordingPaused);
            log::info!("Recording paused.");
        } else {
            self.limit.count(Instant::now());
            self.publish(Event::RecordingResumed);
            log::info!("Recording resumed.");
        }
    }

    fn cancel(&mut self) {
        if self.queued_streaming {
            self.queued_streaming = false;
            self.publish(Event::RecordingCancelled { recoverable: false });
            return;
        }
        if self.opening.is_some() {
            self.close_unheard();
            self.publish(Event::RecordingCancelled { recoverable: false });
            return;
        }
        if !self.is_in(AppState::Recording) {
            return;
        }
        if self.is_live {
            // What it heard is typed already; there is nothing left to discard.
            return self.stop_streaming();
        }
        self.limit = Limit::default();
        let under_way = self.under_way.take();
        if let Some(ahead) = under_way.as_ref().and_then(|under_way| under_way.ahead.as_ref()) {
            ahead.cancel();
        }
        let samples = self.env.mic_stop(false).map(Arc::new);
        if let Some(under_way) = &under_way {
            under_way.on_disk.discard();
        }
        self.shared.is_recording.store(false, Ordering::Release);
        if let Some(under_way) = &under_way {
            let audio_seconds = samples.as_ref().map_or(0.0, |samples| sound(samples).seconds());
            self.record_unread("cancelled", audio_seconds, under_way, StopSpans::default());
        }
        self.settle(None, false);
        // The box is looked at below: that can take a while, and the card and the next press must not wait for it.
        let secret = Secret::to_be_found();
        let on_disk = under_way.as_ref().map(|under_way| Arc::clone(&under_way.on_disk));
        let recoverable = keep(&self.shared.kept, samples.as_ref(), on_disk, Arc::clone(&secret));
        self.publish(Event::RecordingCancelled { recoverable });
        log::info!("Recording cancelled.");
        let core = Arc::clone(&self.core);
        let env = Arc::clone(&self.env);
        in_background("cancelled-recording", move || {
            let is_secret = env.caret_is_in_password_box() || under_way.is_some_and(|u| u.on_disk.was_secret(true));
            secret.found(is_secret);
            let samples = samples.filter(|_| !is_secret);
            core.session.cancelled(samples.as_deref().map(|samples| sound(samples)));
        });
    }

    fn end_with_what_was_heard(&mut self) {
        if self.opening.is_some() || !self.is_in(AppState::Recording) {
            return;
        }
        log::warn!("The microphone sends no more sound; ending the recording.");
        self.publish(Event::MicrophoneFailed { message: IT_STOPPED.into(), settings: String::new() });
        self.end_capture();
    }

    // -- from the stop key to the text --

    fn stop(&mut self) {
        let stop_clock = self.core.profiler.now();
        let (stop_hotkey_at, stop_hotkey_late_ms) = self.core.profiler.consume_shortcut_trigger();
        let stop_dispatch_ms =
            if stop_hotkey_at > 0.0 { ((stop_clock - stop_hotkey_at) * 1000.0).max(0.0) } else { 0.0 };
        let requested_at = Stamp::now();
        let stop_at = Instant::now();
        let Some(under_way) = self.under_way.take() else { return };
        self.limit = Limit::default();
        self.publish(Event::RecordingStopping);
        let is_next = self.shared.unwritten() == 0;
        if is_next {
            self.env.caret_read_ahead();
            self.env.look_last_text_box(false);
        }
        let close_mic_started = Instant::now();
        let samples = match &under_way.ahead {
            Some(ahead) => {
                ahead.finish();
                self.env.mic_stop(false)
            }
            None => self.env.mic_stop(true),
        };
        let close_mic_ms = close_mic_started.elapsed().as_secs_f64() * 1000.0;
        let samples = samples.map(Arc::new);
        self.ending_samples = samples.clone();
        self.ending_secret = under_way.on_disk.was_secret(false);
        let is_worth_reading = is_worth_reading(samples.as_ref());
        // Once it has ended, the file stays for as long as the program in front thinks about what box it has.
        if is_worth_reading {
            under_way.on_disk.end()
        } else {
            under_way.on_disk.discard()
        }
        // Counted before the recording is over, so that no other model takes over in between.
        self.shared.unwritten.fetch_add(1, Ordering::AcqRel);
        self.is_ending_counted = true;
        self.shared.is_recording.store(false, Ordering::Release);
        self.become_(AppState::Transcribing);
        self.publish(Event::RecordingStopped);
        if !is_worth_reading {
            let audio_seconds = samples.as_ref().map_or(0.0, |samples| sound(samples).seconds());
            let stop = StopSpans {
                hotkey_late_ms: stop_hotkey_late_ms,
                hotkey_to_dispatch_ms: stop_dispatch_ms,
                close_mic_ms,
                ..StopSpans::default()
            };
            self.record_unread("silent", audio_seconds, &under_way, stop);
            if let Some(ahead) = &under_way.ahead {
                ahead.cancel();
            }
            self.forget_ending();
            self.settle(None, false);
            let secret = Secret::to_be_found();
            self.say_no_words(samples.as_ref(), 0.0, Arc::clone(&secret));
            let env = Arc::clone(&self.env);
            in_background("silent-recording", move || {
                secret.found(env.caret_is_in_password_box() || under_way.on_disk.was_secret(true));
            });
            return;
        }
        let Some(mut samples) = samples else {
            self.forget_ending();
            self.settle(None, false);
            return;
        };
        let UnderWay { ahead, on_disk, idle_before_seconds, start } = under_way;
        if let Some(ahead) = &ahead {
            self.ending_samples = None; // a second holder would make this copy the whole recording
            Arc::make_mut(&mut samples).truncate(ahead.kept());
            self.ending_samples = Some(Arc::clone(&samples));
        }
        let audio_seconds = sound(&samples).seconds();
        log::info!("Recording stopped: {audio_seconds:.1}s of audio. Transcribing...");
        if !self.write(Job {
            samples,
            requested_at,
            stop_at,
            queued_at: Instant::now(),
            idle_before_seconds,
            start_spans: start,
            stop_hotkey_late_ms,
            stop_dispatch_ms,
            close_mic_ms,
            ahead,
            on_disk: Some(on_disk),
            secret: Secret::known(false),
            is_next,
        }) {
            self.forget_ending();
            self.settle(None, false);
            return;
        }
        self.is_ending_counted = false;
        self.forget_ending();
    }

    fn forget_ending(&mut self) {
        self.ending_samples = None;
        self.ending_secret = false;
        self.uncount_ending();
    }

    fn uncount_ending(&mut self) {
        if std::mem::take(&mut self.is_ending_counted) {
            self.shared.unwritten.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// A recording that came to nothing, for the timing data.
    fn record_unread(&self, outcome: &str, audio_seconds: f64, under_way: &UnderWay, stop: StopSpans) {
        let spans = Spans {
            idle_before_seconds: under_way.idle_before_seconds,
            start: under_way.start,
            stop,
            ahead: under_way.ahead.as_ref().map(|ahead| ahead.stats()),
        };
        record_profile_for(&self.core, &self.engines, &self.last_ended_at, outcome, audio_seconds, 0, &spans);
    }

    fn read_again(&self, samples: Samples, on_disk: Option<Arc<UnfinishedRecording>>, secret: Arc<Secret>) {
        self.publish(Event::RetryStarted);
        let is_next = self.shared.unwritten() == 0;
        if is_next {
            self.env.caret_read_ahead();
            self.env.look_last_text_box(false);
        }
        self.shared.unwritten.fetch_add(1, Ordering::AcqRel);
        let now = Instant::now();
        if !self.write(Job {
            samples,
            requested_at: Stamp::now(),
            stop_at: now,
            queued_at: now,
            idle_before_seconds: None,
            start_spans: StartSpans::default(),
            stop_hotkey_late_ms: 0.0,
            stop_dispatch_ms: 0.0,
            close_mic_ms: 0.0,
            ahead: None,
            on_disk,
            secret,
            is_next,
        }) {
            self.shared.unwritten.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn write(&self, job: Job) -> bool {
        if self.jobs.send(job).is_err() {
            log::error!("The thread that types is gone.");
            return false;
        }
        true
    }

    fn written(&mut self, written: Written) {
        self.shared.unwritten.fetch_sub(1, Ordering::AcqRel);
        let is_recording = self.is_in(AppState::Recording);
        match written.outcome {
            WriteOutcome::Done(transcript) => {
                self.settle(None, is_recording);
                if transcript.text.trim().is_empty() {
                    let secret = Secret::known(written.is_secret);
                    self.say_no_words(Some(&written.samples), transcript.seconds, secret);
                }
                self.note_unsure(&transcript);
                self.publish(Event::TranscriptionCompleted {
                    text: transcript.text,
                    transcription_seconds: transcript.seconds,
                });
            }
            WriteOutcome::LeftOnDisk => self.settle(None, is_recording),
            WriteOutcome::Failed(error) => {
                let secret = Secret::known(written.is_secret);
                let recoverable = keep(&self.shared.kept, Some(&written.samples), None, secret);
                self.settle(Some(Event::TranscriptionFailed { error, recoverable }), is_recording);
            }
        }
    }

    fn note_unsure(&mut self, transcript: &Transcript) {
        let lang = transcript.language.as_deref().unwrap_or("");
        let is_unsure = transcript.unsure && !hears_arabic(lang, transcript.language_probability);
        if self.unsure_recent.len() == UNSURE_WINDOW {
            self.unsure_recent.pop_front();
        }
        self.unsure_recent.push_back(is_unsure);
        let count = self.unsure_recent.iter().filter(|&&v| v).count();
        if count >= OFTEN_UNSURE_COUNT && !self.engines.second_reader_available() {
            self.unsure_recent.clear();
            self.env.fire_often_unsure();
        }
    }

    /// A recording or a text is over: tell its `failure`, and show what still goes on. That is a later recording, a text
    /// still to come, or nothing. Only then is Skryb in an error state.
    fn settle(&self, failure: Option<Event>, is_recording: bool) {
        let state = match () {
            () if is_recording => AppState::Recording,
            () if self.shared.unwritten() > 0 => AppState::Transcribing,
            () => AppState::Idle,
        };
        // Only the model itself ends the loading.
        let is_loading = state == AppState::Idle && self.is_in(AppState::Loading);
        if let Some(failure) = failure {
            if state == AppState::Idle && !is_loading {
                self.become_(AppState::Error);
            }
            self.publish(failure);
        }
        if !self.is_in(state) && !is_loading {
            self.become_(state);
        }
    }

    fn say_no_words(&self, samples: Option<&Samples>, transcription_seconds: f64, secret: Arc<Secret>) {
        let Some(samples) = samples else { return };
        let audio_seconds = sound(samples).seconds();
        if audio_seconds < BRUSH_SECONDS {
            return;
        }
        let can_retry = self.engines.active().is_some() || self.is_in(AppState::Loading);
        let may_hold_words = can_retry && audio_seconds >= KEEP_SECONDS && !speech_level::has_no_sound(samples);
        self.publish(Event::TranscriptionEmpty {
            audio_seconds,
            transcription_seconds,
            silent: is_too_quiet(samples),
            recoverable: may_hold_words && keep(&self.shared.kept, Some(samples), None, secret),
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CapAction {
    StopStreaming,
    StopBatch,
}

/// Clears `limit` and chooses whether cap expiration stops live streaming or batch recording.
fn cap_expiry_action(limit: &mut Limit, streaming_active: bool) -> CapAction {
    *limit = Limit::default();
    if streaming_active { CapAction::StopStreaming } else { CapAction::StopBatch }
}

/// Keeps `samples` for "Transcribe anyway", unless somebody only brushed the shortcut. Says whether it did.
fn keep(
    kept: &Mutex<Option<Kept>>,
    samples: Option<&Samples>,
    on_disk: Option<Arc<UnfinishedRecording>>,
    secret: Arc<Secret>,
) -> bool {
    let samples = samples.filter(|samples| sound(samples).seconds() >= MIN_SECONDS).map(Arc::clone);
    let Some(samples) = samples else { return false };
    *unpoisoned(kept) = Some(Kept { samples, on_disk, secret });
    true
}

impl UnderWay {
    fn drop_all(self) {
        if let Some(ahead) = self.ahead {
            ahead.cancel();
        }
        self.on_disk.discard();
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct StartSpans {
    hotkey_late_ms: f64,
    hotkey_to_dispatch_ms: f64,
    mic_open_ms: f64,
    mic_first_sound_ms: f64,
    announce_ms: f64,
    total_start_ms: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct StopSpans {
    hotkey_late_ms: f64,
    hotkey_to_dispatch_ms: f64,
    close_mic_ms: f64,
    queue_wait_ms: f64,
    transcribe_ms: f64,
    engine_ms: f64,
    output_ms: f64,
    wait_typed_ms: f64,
    total_stop_to_typed_ms: f64,
}

/// How long each step of one dictation took.
struct Spans {
    idle_before_seconds: Option<f64>,
    start: StartSpans,
    stop: StopSpans,
    ahead: Option<AheadStats>,
}

struct Job {
    samples: Samples,
    requested_at: Stamp,
    stop_at: Instant,
    queued_at: Instant,
    idle_before_seconds: Option<f64>,
    start_spans: StartSpans,
    stop_hotkey_late_ms: f64,
    stop_dispatch_ms: f64,
    close_mic_ms: f64,
    ahead: Option<Arc<WorkAhead>>,
    on_disk: Option<Arc<UnfinishedRecording>>,
    /// Of a recording that is read again: whether it went into a password box the first time.
    secret: Arc<Secret>,
    /// Nothing is to be typed before it, so the box was read at the stop key.
    is_next: bool,
}

#[cfg(test)]
impl Ask {
    pub(crate) fn test_written_done(samples: Samples, transcript: Transcript) -> Self {
        Ask::Written(Written { samples, outcome: WriteOutcome::Done(transcript), is_secret: false })
    }
}

impl Job {
    /// Whether the caret was in a password box as it was recorded. Waits for the look at its end.
    fn is_secret(&self) -> bool {
        self.secret.is_secret() || self.on_disk.as_ref().is_some_and(|on_disk| on_disk.was_secret(true))
    }

    fn spans(&self, stop: StopSpans) -> Spans {
        Spans {
            idle_before_seconds: self.idle_before_seconds,
            start: self.start_spans,
            stop,
            ahead: self.ahead.as_ref().map(|ahead| ahead.stats()),
        }
    }
}

enum WriteOutcome {
    Done(Transcript),
    /// Skryb goes before the text is there. The next start finds the recording.
    LeftOnDisk,
    Failed(String),
}

pub struct Written {
    samples: Samples,
    outcome: WriteOutcome,
    is_secret: bool,
}

struct Writer {
    parts: Arc<Parts>,
    done: Sender<Ask>,
    last_ended_at: Arc<Mutex<Option<Instant>>>,
}

impl Writer {
    fn run(&self, jobs: &Receiver<Job>) {
        run_writer_jobs(
            jobs,
            &self.done,
            &self.parts.core,
            || self.parts.caret.is_in_password_box(),
            |job| self.write(job),
        );
    }

    fn write(&self, job: &Job) -> (WriteOutcome, bool) {
        let queue_wait_ms = job.queued_at.elapsed().as_secs_f64() * 1000.0;
        if !job.is_next {
            self.parts.caret.read_ahead(); // only now does the text box hold what this one follows
            self.parts.last_text_box.look(false);
        }
        let transcribe_started = Instant::now();
        self.parts.engines.wait_for_the_processor();
        let read = match &job.ahead {
            Some(ahead) => ahead.text(),
            None => self.parts.engines.read_quiet_too(&job.samples),
        };
        let audio_seconds = sound(&job.samples).seconds();

        match read {
            Ok(mut transcript) => {
                if self.wants_word_alternatives(&job.samples, &transcript) {
                    let lang = transcript.language.as_deref().unwrap_or("en");
                    let alts = self.parts.engines.single_word_alternatives(&job.samples, lang);
                    if !alts.is_empty() {
                        transcript.single_word_alternatives = alts;
                    }
                }
                let transcribe_ms = transcribe_started.elapsed().as_secs_f64() * 1000.0;
                let output_started = Instant::now();
                let started_secret =
                    job.secret.is_secret() || job.on_disk.as_ref().is_some_and(|d| d.was_secret(false));
                let mut typed = self.type_out(&transcript, started_secret);
                typed.is_secret |= job.is_secret();
                let output_seconds = output_started.elapsed().as_secs_f64();
                let wait_started = Instant::now();
                let has_gone_out = typed.delivered.is_none_or(Delivered::wait);
                if !has_gone_out
                    && !typed.is_secret
                    && job.on_disk.as_ref().is_some_and(|on_disk| on_disk.leave(LAST_PIECE))
                {
                    log::info!("Skryb quits before the text went out; the next start finds the recording.");
                    return (WriteOutcome::LeftOnDisk, false);
                }
                let wait_typed_ms = wait_started.elapsed().as_secs_f64() * 1000.0;
                let after_engine_ms = output_seconds * 1000.0 + wait_typed_ms;

                let heard = Heard {
                    text: &transcript.text,
                    engine_seconds: transcript.seconds,
                    language_probability: transcript.language_probability,
                    question_probability: transcript.question_probability,
                };
                self.parts.core.session.finished_with_extras(
                    &session::Dictation {
                        sound: Some(sound(&job.samples)),
                        outcome: Ok(heard),
                        requested_at: job.requested_at,
                        output_seconds,
                        typed: typed.text.as_deref().filter(|_| has_gone_out),
                        is_secret: typed.is_secret,
                    },
                    &DictationExtras { unsure: transcript.unsure, after_engine_ms: Some(after_engine_ms) },
                );
                let stop_spans = StopSpans {
                    hotkey_late_ms: job.stop_hotkey_late_ms,
                    hotkey_to_dispatch_ms: job.stop_dispatch_ms,
                    close_mic_ms: job.close_mic_ms,
                    queue_wait_ms,
                    transcribe_ms,
                    engine_ms: transcript.seconds * 1000.0,
                    output_ms: output_seconds * 1000.0,
                    wait_typed_ms,
                    total_stop_to_typed_ms: job.stop_dispatch_ms + job.stop_at.elapsed().as_secs_f64() * 1000.0,
                };
                let outcome = if transcript.is_empty() { "empty" } else { "completed" };
                let words = transcript.text.split_whitespace().count();
                record_profile(&self.parts, &self.last_ended_at, outcome, audio_seconds, words, &job.spans(stop_spans));
                (WriteOutcome::Done(transcript), typed.is_secret)
            }
            Err(error) => {
                log::error!("Transcription failed: {error}");
                let transcribe_ms = transcribe_started.elapsed().as_secs_f64() * 1000.0;
                let stop_spans = StopSpans {
                    hotkey_late_ms: job.stop_hotkey_late_ms,
                    hotkey_to_dispatch_ms: job.stop_dispatch_ms,
                    close_mic_ms: job.close_mic_ms,
                    queue_wait_ms,
                    transcribe_ms,
                    engine_ms: 0.0,
                    output_ms: 0.0,
                    wait_typed_ms: 0.0,
                    total_stop_to_typed_ms: job.stop_dispatch_ms + job.stop_at.elapsed().as_secs_f64() * 1000.0,
                };
                record_profile(&self.parts, &self.last_ended_at, "failed", audio_seconds, 0, &job.spans(stop_spans));

                let lost_card_restart =
                    self.card_is_lost(&error) && self.parts.lost_card.get().is_some_and(|lc| lc.a_restart_helps());
                let is_secret = self.parts.caret.is_in_password_box() || job.is_secret();
                if lost_card_restart {
                    if is_secret && let Some(on_disk) = &job.on_disk {
                        on_disk.discard();
                    }
                    let left_on_disk = job.on_disk.as_ref().is_some_and(|d| d.leave(LAST_PIECE));
                    let saved = !is_secret
                        && (left_on_disk
                            || self
                                .parts
                                .core
                                .session
                                .finished(&session::Dictation {
                                    sound: Some(sound(&job.samples)),
                                    outcome: Err(&error),
                                    requested_at: job.requested_at,
                                    output_seconds: 0.0,
                                    typed: None,
                                    is_secret,
                                })
                                .is_some());
                    if let Some(lc) = self.parts.lost_card.get().cloned() {
                        in_background("lost-card-restart", move || lc.restart_soon(saved));
                    }
                    return (WriteOutcome::LeftOnDisk, is_secret);
                }

                self.parts.core.session.finished(&session::Dictation {
                    sound: Some(sound(&job.samples)),
                    outcome: Err(&error),
                    requested_at: job.requested_at,
                    output_seconds: 0.0,
                    typed: None,
                    is_secret,
                });
                (WriteOutcome::Failed(in_words(&error)), is_secret)
            }
        }
    }

    fn card_is_lost(&self, error: &EngineError) -> bool {
        if self.parts.lost_card.get().is_none() || !error.is_driver_refused() {
            return false;
        }
        match self.parts.engines.warmup_check() {
            Ok(()) => false,
            Err(again) => again.is_driver_refused(),
        }
    }

    fn wants_word_alternatives(&self, samples: &[f32], transcript: &Transcript) -> bool {
        if !transcript.single_word_alternatives.is_empty() || transcript.is_empty() {
            return false;
        }
        if transcript.language.as_deref() != Some("en") || sound(samples).seconds() > ALTERNATIVES_MAX_SECONDS {
            return false;
        }
        if transcript.text.split_whitespace().count() != 1 {
            return false;
        }
        if !self.parts.engines.engine_capabilities().supports_alternatives {
            return false;
        }
        matches!(
            self.parts.caret.peek(Duration::from_millis(50)),
            Some(Caret::Text(t)) if t.selected.split_whitespace().count() == 1
        )
    }

    fn type_out(&self, transcript: &Transcript, started_secret: bool) -> Typed {
        self.parts.memory.sync_clicks();
        if transcript.text.trim().is_empty() {
            let is_secret = started_secret || self.parts.caret.is_in_password_box();
            return Typed { text: None, is_secret, delivered: None };
        }

        // Restore focus to the last focused text box when focus drifted (unless clipboard-only, paste rule, or admin window).
        let (output_mode, paste_overrides) = self
            .parts
            .core
            .config
            .read(|data| (OutputMode::from_saved(data.text("output.mode")), paste_method_overrides(data)));
        let process = foreground_process();
        if output_mode != OutputMode::ClipboardOnly
            && paste_rule_for(&process, &paste_overrides).is_none()
            && !window_in_front_refuses_keys()
            && self.parts.last_text_box.go_back()
        {
            self.parts.caret.forget();
        }

        let caret = self.parts.caret.read();
        let is_secret = started_secret || caret == Caret::PasswordBox;
        let around = match caret {
            Caret::Text(text) => CaretContext { before: text.before, selected: text.selected, after: text.after },
            _ => CaretContext::default(),
        };
        let lang = transcript.language.as_deref();
        let heard = self.parts.words.apply_punctuation(&transcript.text);
        let alt_refs: Vec<&str> = transcript.single_word_alternatives.iter().map(String::as_str).collect();
        let process = foreground_process();
        let processed = self.parts.words.pipeline().process_full(
            &heard,
            &around,
            &process,
            &ProcessOptions {
                language: lang,
                alternatives: &alt_refs,
                hwnd: foreground_window(),
                secret: is_secret,
                repick_memory: Some(&self.parts.repick_memory),
            },
        );
        let delivered = self.parts.delivery.deliver(Dictation {
            text: processed.text.clone(),
            raw: transcript.text.clone(),
            secret: is_secret,
        });
        count_rules(&self.parts.core, processed.rules_fired);
        for (heard, written) in processed.suggestions {
            if let Err(error) = self.parts.core.people.suggest(&heard, &written) {
                log::warn!("A spelling to suggest isn't saved: {error}");
            }
        }
        Typed { text: Some(processed.text), is_secret, delivered: Some(delivered) }
    }
}

/// Counts the dictionary rules that fired, on a thread of its own: no text waits until the disk has that.
pub fn count_rules(core: &Arc<Core>, fired: Vec<String>) {
    if !fired.is_empty() {
        let core = Arc::clone(core);
        in_background("rule-counts", move || core.rule_counts.add(fired));
    }
}

fn record_profile(
    parts: &Parts,
    last_ended_at: &Mutex<Option<Instant>>,
    outcome: &str,
    audio_seconds: f64,
    word_count: usize,
    spans: &Spans,
) {
    record_profile_for(&parts.core, &parts.engines, last_ended_at, outcome, audio_seconds, word_count, spans);
}

fn record_profile_for(
    core: &Core,
    engines: &Engines,
    last_ended_at: &Mutex<Option<Instant>>,
    outcome: &str,
    audio_seconds: f64,
    word_count: usize,
    spans: &Spans,
) {
    *unpoisoned(last_ended_at) = Some(Instant::now());
    if !core.profiler.is_enabled() {
        return;
    }
    let mut record = Map::from_iter([
        ("outcome".into(), json!(outcome)),
        ("model".into(), json!(engines.active_model_name())),
        ("engine".into(), json!(engines.active_engine_name())),
        ("device".into(), json!(engines.device_info().0.unwrap_or_else(|| core.session.running().device))),
        ("audio_seconds".into(), json!(rounded(audio_seconds, 3))),
        ("word_count".into(), json!(word_count)),
    ]);
    record.extend(spans.record());
    core.profiler.record_dictation(record);
}

impl Spans {
    fn record(&self) -> Map<String, serde_json::Value> {
        let ms = |ms: f64| rounded(ms, 1);
        let (start, stop) = (&self.start, &self.stop);
        let mut record = Map::from_iter([
            ("idle_before_seconds".into(), json!(self.idle_before_seconds.map(|seconds| rounded(seconds, 2)))),
            (
                "start".into(),
                json!({
                    "hotkey_late_ms": ms(start.hotkey_late_ms),
                    "hotkey_to_dispatch_ms": ms(start.hotkey_to_dispatch_ms),
                    "mic_open_ms": ms(start.mic_open_ms),
                    "mic_first_sound_ms": ms(start.mic_first_sound_ms),
                    "announce_ms": ms(start.announce_ms),
                    "total_start_ms": ms(start.total_start_ms),
                }),
            ),
            (
                "stop".into(),
                json!({
                    "hotkey_late_ms": ms(stop.hotkey_late_ms),
                    "hotkey_to_dispatch_ms": ms(stop.hotkey_to_dispatch_ms),
                    "close_mic_ms": ms(stop.close_mic_ms),
                    "queue_wait_ms": ms(stop.queue_wait_ms),
                    "transcribe_ms": ms(stop.transcribe_ms),
                    "engine_ms": ms(stop.engine_ms),
                    "output_ms": ms(stop.output_ms),
                    "wait_typed_ms": ms(stop.wait_typed_ms),
                    "total_stop_to_typed_ms": ms(stop.total_stop_to_typed_ms),
                }),
            ),
        ]);
        if let Some(ahead) = &self.ahead {
            record.insert(
                "work_ahead".into(),
                json!({
                    "runs": ahead.runs,
                    "dropped_runs": ahead.dropped_runs,
                    "total_run_ms": ms(ahead.total_run_ms),
                    "max_run_ms": ms(ahead.max_run_ms),
                    "peak_resets": ahead.peak_resets,
                    "cache_hits": ahead.cache_hits,
                    "cache_misses": ahead.cache_misses,
                    "reused_final": ahead.reused_final,
                    "join_ms": ms(ahead.join_ms),
                    "final_transcribe_ms": ms(ahead.final_transcribe_ms),
                }),
            );
        }
        record
    }
}

/// Runs the dictation writer loop until `jobs` closes, guarding each dictation against panics.
fn run_writer_jobs(
    jobs: &Receiver<Job>,
    done: &Sender<Ask>,
    core: &Core,
    is_password_box: impl Fn() -> bool,
    mut write_job: impl FnMut(&Job) -> (WriteOutcome, bool),
) {
    for job in jobs {
        let (outcome, is_secret) = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| write_job(&job))) {
            Ok(res) => res,
            Err(panic) => {
                let detail = panic
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("unknown panic");
                log::error!("Transcription panicked: {detail}");
                let error = EngineError::new(format!("Transcription panicked: {detail}"));
                let in_pw = std::panic::catch_unwind(std::panic::AssertUnwindSafe(&is_password_box)).unwrap_or(false);
                let is_secret = in_pw || job.is_secret();
                core.session.finished(&session::Dictation {
                    sound: Some(sound(&job.samples)),
                    outcome: Err(&error),
                    requested_at: job.requested_at,
                    output_seconds: 0.0,
                    typed: None,
                    is_secret,
                });
                (WriteOutcome::Failed(in_words(&error)), is_secret)
            }
        };
        if !matches!(outcome, WriteOutcome::LeftOnDisk)
            && let Some(on_disk) = &job.on_disk
        {
            on_disk.discard();
        }
        let _ = done.send(Ask::Written(Written { samples: job.samples, outcome, is_secret }));
    }
}

struct Typed {
    /// None where there was nothing to type.
    text: Option<String>,
    is_secret: bool,
    delivered: Option<Delivered>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limit(whole: u64, warn_before: u64) -> Limit {
        let whole = Duration::from_secs(whole);
        Limit { whole, left: whole, warn_before: Duration::from_secs(warn_before), ..Limit::default() }
    }

    #[test]
    fn a_pause_does_not_count_towards_the_limit() {
        let start = Instant::now();
        let after = |seconds| start + Duration::from_secs(seconds);
        let mut limit = limit(600, 30);
        assert_eq!(limit.next(), None);
        limit.count(start);
        assert_eq!(limit.next(), Some(after(570)));
        limit.hold(after(100));
        assert_eq!(limit.next(), None);
        assert_eq!(limit.left(after(5000)), Duration::from_secs(500));
        limit.count(after(1000));
        assert_eq!(limit.next(), Some(after(1470)));
        assert!(!limit.is_warning_due(after(1469)));
        assert!(limit.is_warning_due(after(1470)));
        limit.has_warned = true;
        assert_eq!(limit.next(), Some(after(1500)));
        assert!(limit.left(after(1500)).is_zero());
    }

    #[test]
    fn a_limit_shorter_than_its_warning_warns_at_once_and_no_warning_is_none() {
        let start = Instant::now();
        let mut short = limit(20, 30);
        short.count(start);
        assert_eq!(short.next(), Some(start));
        let mut quiet = limit(20, 0);
        quiet.count(start);
        assert_eq!(quiet.next(), Some(start + Duration::from_secs(20)));
        let endless = Recording {
            max_duration_seconds: f64::MAX,
            ..Recording::from_config(&skryb_core::config::Data::defaults())
        };
        let mut endless = Limit::new(&endless);
        endless.count(start);
        assert_eq!(endless.next(), None);
    }

    #[test]
    fn a_short_quiet_recording_is_no_dictation_but_a_long_one_is_always_tried() {
        let hum = |seconds: usize| Arc::new(vec![0.0005_f32; seconds * SAMPLE_RATE as usize]);
        assert!(!is_worth_reading(None));
        assert!(!is_worth_reading(Some(&Arc::new(vec![0.5; 1000]))));
        assert!(!is_worth_reading(Some(&hum(10))));
        assert!(is_worth_reading(Some(&hum(31))));
        assert!(!is_worth_reading(Some(&Arc::new(vec![0.0; 40 * SAMPLE_RATE as usize]))));
    }

    #[test]
    fn recording_cap_during_streaming_stops_streaming_and_clears_deadline() {
        let start = Instant::now();
        let mut cap = limit(10, 2);
        cap.count(start);
        cap.has_warned = true;
        assert!(cap.left(start + Duration::from_secs(10)).is_zero());
        assert!(cap.next().is_some());

        assert_eq!(cap_expiry_action(&mut cap, true), CapAction::StopStreaming, "streaming cap must stop streaming");
        assert_eq!(cap.next(), None, "deadline must be cleared so Recorder::run cannot busy-loop");

        let mut batch_cap = limit(10, 2);
        batch_cap.count(start);
        assert_eq!(cap_expiry_action(&mut batch_cap, false), CapAction::StopBatch);
        assert_eq!(batch_cap.next(), None);
    }

    /// Every sound and every text that history has under `home`.
    fn in_history(home: &std::path::Path) -> (usize, String) {
        let mut folders = vec![home.to_path_buf()];
        let (mut sounds, mut texts) = (0, String::new());
        while let Some(folder) = folders.pop() {
            for file in std::fs::read_dir(folder).into_iter().flatten().flatten().map(|file| file.path()) {
                match file.extension().and_then(|ending| ending.to_str()) {
                    _ if file.is_dir() => folders.push(file),
                    Some("flac" | "wav" | "pcm") => sounds += 1,
                    Some("jsonl") => texts += &std::fs::read_to_string(file).unwrap_or_default(),
                    _ => {}
                }
            }
        }
        (sounds, texts)
    }

    /// Skryb with `engine` for a model and the history on.
    fn an_app(
        home: &std::path::Path,
        engine: Arc<dyn skryb_engine::speech_engine::SpeechEngine>,
    ) -> Arc<crate::app::App> {
        std::fs::write(home.join("config.json"), r#"{"diagnostics": {"capture_content": true}}"#).unwrap();
        let paths = skryb_core::paths::Paths::at(home);
        let core = Arc::new(Core::open(paths, "test", Stamp::now(), &crate::ENGINES).unwrap());
        core.state.end_loading(false);
        let words = Arc::new(Words::new(&core.paths));
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::clone(&words)));
        engines.install_test_active(crate::engines::ActiveEngine {
            model_name: skryb_core::models::COHERE_NANO.to_owned(),
            engine_id: skryb_core::models::Engine::CpuCohere,
            engine,
            second_reader: None,
            turns: Arc::new(skryb_engine::engine_turns::EngineTurns::new()),
            fell_back: None,
        });
        crate::app::App::new(core, engines, words, crate::setup::Setup::new(false)).unwrap()
    }

    /// Says when it is asked to read, and reads "skribe" once it may.
    struct Reads {
        asked: Sender<()>,
        may_read: Mutex<Receiver<()>>,
    }

    impl skryb_engine::speech_engine::SpeechEngine for Reads {
        fn transcribe(
            &self,
            samples: &[f32],
            _: &skryb_engine::speech_engine::TranscribeOptions<'_>,
        ) -> skryb_engine::Result<Transcript> {
            if samples.len() >= SAMPLE_RATE as usize {
                let _ = self.asked.send(());
                let _ = unpoisoned(&self.may_read).recv_timeout(Duration::from_secs(5));
            }
            Ok(Transcript::new("skribe", Some("en"), 1.0, 0.05))
        }
    }

    #[test]
    fn an_app_in_a_test_opens_no_microphone_and_plays_nothing() {
        let home = crate::testing::home("noticed-by-nobody");
        let app = an_app(&home, Arc::new(Reads { asked: channel().0, may_read: Mutex::new(channel().1) }));
        let (tell, told) = channel();
        app.core.bus.subscribe(move |event| {
            if matches!(event, Event::MicrophoneFailed { .. } | Event::RecordingStarted) {
                let _ = tell.send(event.clone());
            }
        });
        app.dictations.ask(Ask::Press);
        assert!(matches!(told.recv_timeout(Duration::from_secs(5)), Ok(Event::MicrophoneFailed { .. })));
        assert!(app.sounds.play_recording(vec![0.0]).is_err());
        app.say_goodbye();
        let _ = std::fs::remove_dir_all(home);
    }

    #[test]
    fn a_dictation_that_is_still_read_as_skryb_quits_gets_its_text_or_stays_for_the_next_start() {
        for (quits, is_read_soon) in [(true, false), (true, true), (false, true)] {
            let home = crate::testing::home("quit-while-read");
            let (asked, is_asked) = channel();
            let (read, may_read) = channel();
            let app = an_app(&home, Arc::new(Reads { asked, may_read: Mutex::new(may_read) }));
            let audio: Samples = Arc::new(vec![0.25; SAMPLE_RATE as usize]);
            let on_disk = Arc::new(app.core.unfinished_recording(|| false));
            on_disk.feed(&audio);
            on_disk.end();
            let kept = &app.dictations.shared.kept;
            assert!(keep(kept, Some(&audio), Some(Arc::clone(&on_disk)), Secret::known(false)));
            app.dictations.ask(Ask::Retry);
            is_asked.recv_timeout(Duration::from_secs(5)).expect("it is being read");
            std::thread::scope(|scope| {
                if quits {
                    let goodbye = scope.spawn(|| app.say_goodbye());
                    std::thread::sleep(Duration::from_millis(100));
                    assert!(!goodbye.is_finished(), "a text is on its way");
                    if !is_read_soon {
                        goodbye.join().unwrap();
                    }
                }
                unpoisoned(kept).take();
                read.send(()).unwrap();
            });
            let latest = Instant::now() + Duration::from_secs(5);
            while Arc::strong_count(&on_disk) > 1 {
                assert!(Instant::now() < latest, "the writer never ends");
                std::thread::sleep(Duration::from_millis(1));
            }
            app.say_goodbye();
            let (sounds, texts) = in_history(&home);
            let case = format!("quits: {quits}, read soon: {is_read_soon}");
            assert_eq!((sounds, texts.contains("typed_text")), (1, is_read_soon), "{case}: {texts}");

            let next = Core::open(skryb_core::paths::Paths::at(&home), "test", Stamp::now(), &crate::ENGINES).unwrap();
            let brought_back = next.bring_back_unfinished();
            let is_offered = matches!(brought_back, Some(Event::DictationBroughtBack { .. }));
            assert_eq!(is_offered, !is_read_soon, "{case}: only a text that went nowhere: {brought_back:?}");
            let _ = std::fs::remove_dir_all(home);
        }
    }

    #[test]
    fn live_text_gets_its_last_words_and_its_place_in_history_as_skryb_quits() {
        use skryb_streaming::{StreamingEngine, StreamingSession, StreamingUpdate, TranscriptionResult};

        /// Has its last words only at the end.
        struct Live;
        impl StreamingSession for Live {
            fn feed(&mut self, _: &[f32]) -> skryb_streaming::Result<StreamingUpdate> {
                Ok(StreamingUpdate::new("The last", "words", false))
            }
            fn finalize(&mut self) -> skryb_streaming::Result<TranscriptionResult> {
                std::thread::sleep(Duration::from_millis(100));
                Ok(TranscriptionResult::new("The last words", "en", 1.0, 0.1))
            }
        }
        impl StreamingEngine for Live {
            fn load_model(&mut self) -> skryb_streaming::Result<()> {
                Ok(())
            }
            fn is_model_loaded(&self) -> bool {
                true
            }
            fn start_session(&self) -> skryb_streaming::Result<Box<dyn StreamingSession>> {
                Ok(Box::new(Live))
            }
            fn dispose(&mut self) {}
        }
        struct OneSecond;
        impl StreamingAudioRecorder for OneSecond {
            fn start_recording(&self, on_frame: Box<dyn Fn(Vec<f32>) + Send + Sync>) -> skryb_streaming::Result<()> {
                on_frame(vec![0.25; SAMPLE_RATE as usize]);
                Ok(())
            }
            fn stop_recording(&self) -> skryb_streaming::Result<Option<StreamingAudioSegment>> {
                Ok(Some(StreamingAudioSegment::new(vec![0.25; SAMPLE_RATE as usize], SAMPLE_RATE as usize)))
            }
        }
        #[derive(Default)]
        struct Typed(Mutex<String>);
        impl TextOutputHandler for Typed {
            fn output(&self, text: &str) {
                *unpoisoned(&self.0) += text;
            }
        }

        for is_stopped in [true, false] {
            let home = crate::testing::home("quit-in-live-text");
            let app = an_app(&home, Arc::new(Reads { asked: channel().0, may_read: Mutex::new(channel().1) }));
            app.core.config.set("transcription.mode", "streaming");
            let typed = Arc::new(Typed::default());
            let streaming = Arc::new(LiveStreamingController::new(Arc::new(OneSecond), Arc::clone(&typed) as Arc<_>));
            streaming.set_engine(Some(Box::new(Live)));
            let (dictations, not_started) = Dictations::new();
            let env = Arc::new(LiveRecorderEnv(Arc::clone(&app.parts)));
            let (engines, words) = (Arc::clone(&app.engines), Arc::clone(&app.parts.words));
            let core = Arc::clone(&app.core);
            let recorder = Recorder::new(core, engines, words, streaming, env, &dictations, channel().0);
            let thread = std::thread::spawn(move || recorder.run(&not_started.asked));
            let (tell, told) = channel();
            app.core.bus.subscribe(move |event| {
                if matches!(event, Event::RecordingStarted) {
                    let _ = tell.send(());
                }
            });
            dictations.ask(Ask::Press);
            dictations.ask(Ask::SoundCame(1));
            told.recv_timeout(Duration::from_secs(5)).expect("somebody talks");
            if is_stopped {
                dictations.ask(Ask::End);
            }
            dictations.quit();
            thread.join().unwrap();
            assert_eq!(unpoisoned(&typed.0).trim(), "The last words", "stopped before: {is_stopped}");
            app.say_goodbye();
            let (sounds, texts) = in_history(&home);
            assert!(sounds == 1 && texts.contains("The last words"), "stopped before: {is_stopped}: {sounds}, {texts}");
            let _ = std::fs::remove_dir_all(home);
        }
    }

    #[test]
    fn a_text_does_not_wait_until_the_disk_has_the_rule_counts() {
        use std::os::windows::fs::OpenOptionsExt;

        let home = crate::testing::home("rule-counts");
        let rules = r#"{"version": 2, "options": {}, "rules": [{"type": "literal", "spoken": ["skribe"], "replacement": "Skryb"}]}"#;
        std::fs::write(home.join("dictionary.json"), rules).unwrap();
        let counts = home.join("rule_counts.json");
        std::fs::write(&counts, "{}").unwrap();
        let (asked, is_asked) = channel();
        let (read, may_read) = channel();
        let app = an_app(&home, Arc::new(Reads { asked, may_read: Mutex::new(may_read) }));
        let (tell, told) = channel();
        app.core.bus.subscribe(move |event| {
            if matches!(event, Event::TranscriptionCompleted { .. }) {
                let _ = tell.send(());
            }
        });
        // Nobody can save them until the text is there. Trying it ends after a second.
        let held = std::fs::File::options().read(true).share_mode(0).open(&counts).unwrap();
        app.dictations.ask(Ask::Again(Arc::new(vec![0.25; SAMPLE_RATE as usize])));
        is_asked.recv_timeout(Duration::from_secs(5)).unwrap();
        read.send(()).unwrap();
        told.recv_timeout(Duration::from_secs(5)).expect("the text is there");
        drop(held);
        let latest = Instant::now() + Duration::from_secs(5);
        while !std::fs::read_to_string(&counts).unwrap_or_default().contains("skribe") {
            assert!(Instant::now() < latest, "the text waited until nobody tried to save them any more");
            std::thread::sleep(Duration::from_millis(5));
        }
        app.say_goodbye();
        let _ = std::fs::remove_dir_all(home);
    }

    #[test]
    fn a_password_that_is_read_again_and_fails_never_gets_into_history() {
        use skryb_engine::speech_engine::{SpeechEngine, TranscribeOptions};

        struct Fails;
        impl SpeechEngine for Fails {
            fn transcribe(&self, _: &[f32], _: &TranscribeOptions<'_>) -> skryb_engine::Result<Transcript> {
                Err(EngineError::new("The model stopped."))
            }
        }
        for is_secret in [true, false] {
            let home = crate::testing::home(if is_secret { "retry-secret" } else { "retry-public" });
            let app = an_app(&home, Arc::new(Fails));
            let core = Arc::clone(&app.core);
            let (tell, told) = channel();
            core.bus.subscribe(move |event| {
                if matches!(event, Event::TranscriptionFailed { .. }) {
                    let _ = tell.send(());
                }
            });
            // Cancelled, and asked for again before anybody knew what box it was in.
            let secret = Secret::to_be_found();
            let audio: Samples = Arc::new(vec![0.25; SAMPLE_RATE as usize]);
            assert!(keep(&app.dictations.shared.kept, Some(&audio), None, Arc::clone(&secret)));
            app.dictations.ask(Ask::Retry);
            std::thread::sleep(Duration::from_millis(50));
            secret.found(is_secret);
            told.recv_timeout(Duration::from_secs(5)).expect("the second try fails");
            app.say_goodbye();
            let (sounds, texts) = in_history(&home);
            assert_eq!(sounds, usize::from(!is_secret), "{texts}");
            let _ = std::fs::remove_dir_all(home);
        }
    }

    #[test]
    fn a_password_said_as_the_card_stops_answering_does_not_stay_for_the_next_start() {
        struct LosesTheCard;
        impl skryb_engine::speech_engine::SpeechEngine for LosesTheCard {
            fn transcribe(
                &self,
                _: &[f32],
                _: &skryb_engine::speech_engine::TranscribeOptions<'_>,
            ) -> skryb_engine::Result<Transcript> {
                Err(EngineError::gpu("The model stopped. hipStreamSynchronize(s): the launch timed out"))
            }
        }
        for is_secret in [true, false] {
            let home = crate::testing::home(if is_secret { "lost-card-secret" } else { "lost-card-public" });
            let app = an_app(&home, Arc::new(LosesTheCard));
            // Nothing here starts Skryb again.
            let restarted = home.join("restarted.txt");
            let _ = app.parts.lost_card.set(Arc::new(LostCard::new(restarted, || false, || {}, || {}, |_| {}, |_| {})));
            let audio: Samples = Arc::new(vec![0.25; SAMPLE_RATE as usize]);
            // Only the look after the card failed finds the box.
            let on_disk = Arc::new(app.core.unfinished_recording(|| false));
            on_disk.feed(&audio);
            on_disk.end();
            let kept = &app.dictations.shared.kept;
            assert!(keep(kept, Some(&audio), Some(Arc::clone(&on_disk)), Secret::known(is_secret)));
            app.dictations.ask(Ask::Retry);
            let latest = Instant::now() + Duration::from_secs(5);
            while Arc::strong_count(&on_disk) > 1 {
                assert!(Instant::now() < latest, "the writer never ends");
                std::thread::sleep(Duration::from_millis(1));
            }
            app.say_goodbye();
            assert_eq!(in_history(&home).0, usize::from(!is_secret));
            let _ = std::fs::remove_dir_all(home);
        }
    }

    #[test]
    fn a_password_whose_writer_breaks_off_never_gets_into_history() {
        for is_secret in [true, false] {
            let home = crate::testing::home(if is_secret { "panic-secret" } else { "panic-public" });
            std::fs::write(home.join("config.json"), r#"{"diagnostics": {"capture_content": true}}"#).unwrap();
            let paths = skryb_core::paths::Paths::at(&home);
            let core = Core::open(paths, "test", Stamp::now(), &crate::ENGINES).unwrap();
            let (jobs, received) = channel();
            let (done, is_done) = channel();
            jobs.send(Job { secret: Secret::known(is_secret), ..a_job() }).unwrap();
            drop(jobs);
            run_writer_jobs(&received, &done, &core, || false, |_| panic!("the engine broke"));
            assert!(
                matches!(is_done.recv_timeout(Duration::from_secs(5)), Ok(Ask::Written(w)) if w.is_secret == is_secret)
            );
            core.session.end();
            assert_eq!(in_history(&home).0, usize::from(!is_secret));
            let _ = std::fs::remove_dir_all(home);
        }
    }

    fn a_job() -> Job {
        Job {
            samples: Arc::new(vec![0.25_f32; SAMPLE_RATE as usize]),
            requested_at: Stamp::now(),
            stop_at: Instant::now(),
            queued_at: Instant::now(),
            idle_before_seconds: None,
            start_spans: StartSpans::default(),
            stop_hotkey_late_ms: 0.0,
            stop_dispatch_ms: 0.0,
            close_mic_ms: 0.0,
            ahead: None,
            on_disk: None,
            secret: Secret::known(false),
            is_next: true,
        }
    }

    #[test]
    fn profile_record_uses_nested_start_and_stop_spans() {
        let spans = Spans {
            idle_before_seconds: Some(12.345),
            start: StartSpans {
                hotkey_late_ms: 1.24,
                hotkey_to_dispatch_ms: 0.4,
                mic_open_ms: 12.6,
                mic_first_sound_ms: 45.1,
                announce_ms: 3.2,
                total_start_ms: 60.9,
            },
            stop: StopSpans {
                hotkey_late_ms: 0.5,
                hotkey_to_dispatch_ms: 0.2,
                close_mic_ms: 8.3,
                queue_wait_ms: 1.1,
                transcribe_ms: 120.4,
                engine_ms: 118.2,
                output_ms: 15.0,
                wait_typed_ms: 4.5,
                total_stop_to_typed_ms: 149.3,
            },
            ahead: Some(AheadStats { runs: 3, total_run_ms: 40.26, reused_final: true, ..AheadStats::default() }),
        };
        let rec = spans.record();
        assert_eq!(rec["idle_before_seconds"], json!(rounded(12.345, 2)));
        assert_eq!((&rec["work_ahead"]["runs"], &rec["work_ahead"]["reused_final"]), (&json!(3), &json!(true)));
        assert_eq!(rec["work_ahead"]["total_run_ms"], json!(40.3));
        assert_eq!(rec["start"]["mic_open_ms"], json!(12.6));
        assert_eq!(rec["start"]["mic_first_sound_ms"], json!(45.1));
        assert_eq!(rec["stop"]["close_mic_ms"], json!(8.3));
        assert_eq!(rec["stop"]["transcribe_ms"], json!(120.4));
        assert_eq!(rec["stop"]["total_stop_to_typed_ms"], json!(149.3));
    }

    #[test]
    fn writer_recovers_from_panic_keeps_audio_and_processes_next_job() {
        let home = crate::testing::home("writer-panic");
        let core =
            Arc::new(Core::open(skryb_core::paths::Paths::at(&home), "test", Stamp::now(), &crate::ENGINES).unwrap());
        let (job_tx, job_rx) = channel::<Job>();
        let (done_tx, done_rx) = channel::<Ask>();

        job_tx.send(a_job()).unwrap();
        job_tx.send(a_job()).unwrap();
        drop(job_tx);

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cl = Arc::clone(&calls);
        let core_cl = Arc::clone(&core);
        let handle = std::thread::spawn(move || {
            run_writer_jobs(
                &job_rx,
                &done_tx,
                &core_cl,
                || false,
                |_job| {
                    if calls_cl.fetch_add(1, Ordering::SeqCst) == 0 {
                        panic!("simulated writer engine panic");
                    }
                    (WriteOutcome::Done(Transcript::new("second dictation survived", Some("en"), 1.0, 0.05)), false)
                },
            );
        });
        assert!(handle.join().is_ok(), "writer thread must not die on a per-dictation panic");

        let first = done_rx.recv_timeout(Duration::from_secs(2)).expect("first job must report Written");
        match first {
            Ask::Written(Written { samples, outcome: WriteOutcome::Failed(msg), is_secret }) => {
                assert_eq!(samples.len(), SAMPLE_RATE as usize);
                assert!(!msg.is_empty());
                assert!(!is_secret);
            }
            _ => panic!("expected Failed outcome for panicked job"),
        }
        let second = done_rx.recv_timeout(Duration::from_secs(2)).expect("second job must still be processed");
        match second {
            Ask::Written(Written { outcome: WriteOutcome::Done(tr), .. }) => {
                assert_eq!(tr.text, "second dictation survived");
            }
            _ => panic!("expected Done outcome for second job"),
        }
        let _ = std::fs::remove_dir_all(home);
    }

    #[test]
    fn recorder_panic_in_begin_middle_and_end_closes_mic_keeps_audio_tells_user_and_accepts_next_press() {
        struct NoopStreamingRec;
        impl StreamingAudioRecorder for NoopStreamingRec {
            fn start_recording(&self, _: Box<dyn Fn(Vec<f32>) + Send + Sync>) -> skryb_streaming::Result<()> {
                Ok(())
            }
            fn stop_recording(&self) -> skryb_streaming::Result<Option<StreamingAudioSegment>> {
                Ok(None)
            }
        }
        struct NoopStreamingOut;
        impl TextOutputHandler for NoopStreamingOut {
            fn output(&self, _: &str) {}
        }

        struct FakeEnv {
            mic_open: AtomicBool,
            mic_paused: AtomicBool,
            stop_calls: AtomicUsize,
            leave_calls: AtomicUsize,
            audio: Mutex<Vec<f32>>,
            panic_on_start_after_open: AtomicBool,
            panic_on_set_paused: AtomicBool,
            panic_on_stop_before_close: AtomicBool,
            secret: AtomicBool,
        }

        impl FakeEnv {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    mic_open: AtomicBool::new(false),
                    mic_paused: AtomicBool::new(false),
                    stop_calls: AtomicUsize::new(0),
                    leave_calls: AtomicUsize::new(0),
                    audio: Mutex::new(vec![0.25_f32; SAMPLE_RATE as usize]),
                    panic_on_start_after_open: AtomicBool::new(false),
                    panic_on_set_paused: AtomicBool::new(false),
                    panic_on_stop_before_close: AtomicBool::new(false),
                    secret: AtomicBool::new(false),
                })
            }
        }

        impl RecorderEnv for FakeEnv {
            fn mic_start(&self, _: &[String], _: &str, listener: Option<Listener>) -> Result<Opened, MicrophoneError> {
                self.mic_open.store(true, Ordering::Release);
                if self.panic_on_start_after_open.swap(false, Ordering::AcqRel) {
                    panic!("simulated panic in begin after mic opened");
                }
                if let Some(listener) = listener {
                    (listener.on_sound)();
                }
                Ok(Opened { name: "Fake Mic".into(), missing: None })
            }
            fn mic_watch(&self, _: bool, _: skryb_desktop::microphone::OnTrouble) {}
            fn mic_set_paused(&self, paused: bool) {
                self.mic_paused.store(paused, Ordering::Release);
                if self.panic_on_set_paused.swap(false, Ordering::AcqRel) {
                    panic!("simulated panic in middle of recording");
                }
            }
            fn mic_stop(&self, _: bool) -> Option<Vec<f32>> {
                self.stop_calls.fetch_add(1, Ordering::AcqRel);
                if self.panic_on_stop_before_close.swap(false, Ordering::AcqRel) {
                    panic!("simulated panic in stop before closing mic");
                }
                if self.mic_open.swap(false, Ordering::AcqRel) { Some(unpoisoned(&self.audio).clone()) } else { None }
            }
            fn sync_clicks(&self) {}
            fn caret_read_ahead(&self) {}
            fn caret_is_in_password_box(&self) -> bool {
                self.secret.load(Ordering::Acquire)
            }
            fn look_last_text_box(&self, _: bool) {}
            fn overlay_level(&self, _: f32) {}
            fn overlay_paused(&self, _: bool) {}
            fn overlay_leave(&self) {
                self.leave_calls.fetch_add(1, Ordering::AcqRel);
            }
        }

        let home = crate::testing::home("recorder-panic-cleanup");
        let core =
            Arc::new(Core::open(skryb_core::paths::Paths::at(&home), "test", Stamp::now(), &crate::ENGINES).unwrap());
        core.state.end_loading(false);
        let words = Arc::new(Words::with_punctuation_url(&core.paths, None));
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::clone(&words)));
        let streaming = Arc::new(LiveStreamingController::new(Arc::new(NoopStreamingRec), Arc::new(NoopStreamingOut)));
        let env = FakeEnv::new();
        let (dictations, not_started) = Dictations::new();
        let (jobs_tx, jobs_rx) = channel::<Job>();
        let events = Arc::new(Mutex::new(Vec::<Event>::new()));
        let panic_on_recording_stopped = Arc::new(AtomicBool::new(false));
        let panic_on_cap_warning = Arc::new(AtomicBool::new(false));
        let (ev_tx, ev_rx) = channel::<Event>();
        let ev_store = Arc::clone(&events);
        let panic_stopped = Arc::clone(&panic_on_recording_stopped);
        let panic_cap = Arc::clone(&panic_on_cap_warning);
        let between = Arc::new(AtomicUsize::new(0));
        let (gaps, watched) = (Arc::clone(&between), Arc::clone(&dictations.shared));
        core.bus.subscribe(move |ev| {
            unpoisoned(&ev_store).push(ev.clone());
            if matches!(ev, Event::RecordingStopped) && !watched.is_dictating() {
                gaps.fetch_add(1, Ordering::AcqRel);
            }
            let _ = ev_tx.send(ev.clone());
            if matches!(ev, Event::RecordingStopped) && panic_stopped.swap(false, Ordering::AcqRel) {
                panic!("simulated panic at end of stop after mic closed");
            }
            if matches!(ev, Event::RecordingCapWarning { .. }) && panic_cap.swap(false, Ordering::AcqRel) {
                panic!("simulated panic inside time_is_up cap warning");
            }
        });

        let seen = Arc::clone(&env) as Arc<dyn RecorderEnv>;
        let recorder = Recorder::new(Arc::clone(&core), engines, words, streaming, seen, &dictations, jobs_tx);
        let thread = std::thread::spawn(move || recorder.run(&not_started.asked));

        let wait_event = |pred: &dyn Fn(&Event) -> bool, label: &str| {
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                let rem = deadline.saturating_duration_since(Instant::now());
                if let Ok(ev) = ev_rx.recv_timeout(rem.min(Duration::from_millis(200)))
                    && pred(&ev)
                {
                    return ev;
                }
            }
            panic!("timed out waiting for {label}; saw: {:?}", unpoisoned(&events));
        };

        // The failure is told on the way through the error state.
        let settles = |after: &str| {
            let latest = Instant::now() + Duration::from_secs(5);
            while core.state.state() != AppState::Idle {
                assert!(Instant::now() < latest, "never idle after {after}");
                std::thread::sleep(Duration::from_millis(1));
            }
        };

        // 1) Panic in begin() after mic opened: mic must be closed, user told, state Idle.
        env.panic_on_start_after_open.store(true, Ordering::Release);
        dictations.ask(Ask::Press);
        let ev1 = wait_event(&|e| matches!(e, Event::TranscriptionFailed { .. }), "begin panic failure event");
        assert!(matches!(ev1, Event::TranscriptionFailed { .. }));
        assert!(!env.mic_open.load(Ordering::Acquire), "mic must be closed after begin panic");
        assert!(!dictations.shared.is_recording(), "is_recording must be false after begin panic");
        settles("begin panic");

        // 2) Panic in middle (TogglePause while Recording): mic closed, audio kept for Try Again, pill left, state Idle.
        dictations.ask(Ask::Press);
        wait_event(&|e| matches!(e, Event::RecordingStarted), "recording started before middle panic");
        assert!(env.mic_open.load(Ordering::Acquire));
        assert_eq!(core.state.state(), AppState::Recording);
        let leaves_before = env.leave_calls.load(Ordering::Acquire);
        env.panic_on_set_paused.store(true, Ordering::Release);
        dictations.ask(Ask::TogglePause);
        let ev2 = wait_event(&|e| matches!(e, Event::TranscriptionFailed { .. }), "middle panic failure event");
        assert!(
            matches!(ev2, Event::TranscriptionFailed { recoverable: true, .. }),
            "middle panic with audio must be recoverable: {ev2:?}"
        );
        assert!(!env.mic_open.load(Ordering::Acquire), "mic must be closed after middle panic");
        assert!(!dictations.shared.is_recording(), "is_recording must be false after middle panic");
        settles("middle panic");
        assert!(env.leave_calls.load(Ordering::Acquire) > leaves_before, "pill must leave after middle panic");
        assert!(dictations.shared.kept().is_some(), "captured audio must be kept for Try again");

        // "Try again" works with the kept audio.
        dictations.ask(Ask::Retry);
        let retry_job = jobs_rx.recv_timeout(Duration::from_secs(5)).expect("Retry must queue kept audio");
        assert_eq!(retry_job.samples.len(), SAMPLE_RATE as usize);
        dictations.ask(Ask::Written(Written {
            samples: retry_job.samples,
            outcome: WriteOutcome::Done(Transcript::new("retried", Some("en"), 1.0, 0.1)),
            is_secret: false,
        }));
        wait_event(&|e| matches!(e, Event::TranscriptionCompleted { .. }), "retry completed");

        // 3) Panic at end (inside stop() AFTER mic closed): audio still kept, unwritten not leaked, state Idle.
        dictations.ask(Ask::Press);
        wait_event(&|e| matches!(e, Event::RecordingStarted), "recording started before end panic");
        panic_on_recording_stopped.store(true, Ordering::Release);
        dictations.ask(Ask::End);
        let ev3 = wait_event(&|e| matches!(e, Event::TranscriptionFailed { .. }), "end panic failure event");
        assert!(
            matches!(ev3, Event::TranscriptionFailed { recoverable: true, .. }),
            "end panic with audio must be recoverable: {ev3:?}"
        );
        assert!(!env.mic_open.load(Ordering::Acquire), "mic must stay closed after end panic");
        assert!(!dictations.shared.is_recording());
        assert_eq!(dictations.shared.unwritten(), 0, "unwritten must not leak after end panic");
        settles("end panic");
        assert!(dictations.shared.kept().is_some(), "audio drained before end panic must still be kept");

        // 4) Panic inside time_is_up() (cap warning fires immediately when warn_before >= max_duration):
        // also verifies that what went into a password box keeps its mark.
        core.config.set("recording.max_duration_seconds", 0.05);
        core.config.set("recording.warn_before_cap_seconds", 1.0);
        *unpoisoned(&dictations.shared.kept) = None;
        env.secret.store(true, Ordering::Release);
        panic_on_cap_warning.store(true, Ordering::Release);
        dictations.ask(Ask::Press);
        let ev4 = wait_event(&|e| matches!(e, Event::TranscriptionFailed { .. }), "time_is_up panic failure event");
        assert!(
            matches!(ev4, Event::TranscriptionFailed { recoverable: true, .. }),
            "what was said can be read again: {ev4:?}"
        );
        assert!(!env.mic_open.load(Ordering::Acquire), "mic must be closed after time_is_up panic");
        assert!(!dictations.shared.is_recording());
        assert_eq!(core.state.state(), AppState::Idle);
        let kept = unpoisoned(&dictations.shared.kept).take().expect("it can be read again");
        assert!(kept.secret.is_secret(), "and stays out of history then");
        env.secret.store(false, Ordering::Release);
        core.config.set("recording.max_duration_seconds", 600.0);
        core.config.set("recording.warn_before_cap_seconds", 30.0);

        // 5) Ready for the next press cleanly.
        dictations.ask(Ask::Press);
        wait_event(&|e| matches!(e, Event::RecordingStarted), "next press after panics starts cleanly");
        dictations.ask(Ask::End);
        let next_job = jobs_rx.recv_timeout(Duration::from_secs(5)).expect("next dictation completes cleanly");
        assert_eq!(next_job.samples.len(), SAMPLE_RATE as usize);
        assert_eq!(dictations.shared.unwritten(), 1, "the job counts once");
        assert_eq!(between.load(Ordering::Acquire), 0, "another model could take over between recording and writing");

        dictations.quit();
        thread.join().unwrap();
        let _ = std::fs::remove_dir_all(home);
    }

    #[test]
    fn a_cancelled_or_silent_dictation_in_a_password_box_is_offered_at_once_and_keeps_its_mark() {
        let home = crate::testing::home("cancel-secret-retry");
        std::fs::write(home.join("config.json"), r#"{"diagnostics": {"capture_content": true}}"#).unwrap();
        let core =
            Arc::new(Core::open(skryb_core::paths::Paths::at(&home), "test", Stamp::now(), &crate::ENGINES).unwrap());
        core.state.end_loading(false);
        let words = Arc::new(Words::new(&core.paths));
        let engines = Arc::new(Engines::new(Arc::clone(&core), Arc::clone(&words)));

        struct CancelEnv {
            mic_open: AtomicBool,
            is_silent: AtomicBool,
            secret: AtomicBool,
            /// Held while the program in front doesn't answer what box the caret is in.
            hangs: Mutex<()>,
        }
        impl RecorderEnv for CancelEnv {
            fn mic_start(&self, _: &[String], _: &str, listener: Option<Listener>) -> Result<Opened, MicrophoneError> {
                self.mic_open.store(true, Ordering::Release);
                if let Some(mut listener) = listener {
                    (listener.on_frame)(&vec![0.25; SAMPLE_RATE as usize]);
                    (listener.on_sound)();
                }
                Ok(Opened { name: "Fake Mic".into(), missing: None })
            }
            fn mic_watch(&self, _: bool, _: skryb_desktop::microphone::OnTrouble) {}
            fn mic_set_paused(&self, _: bool) {}
            fn mic_stop(&self, _: bool) -> Option<Vec<f32>> {
                let heard = if self.is_silent.load(Ordering::Acquire) { (0.0005, 10) } else { (0.25, 1) };
                self.mic_open.swap(false, Ordering::AcqRel).then(|| vec![heard.0; heard.1 * SAMPLE_RATE as usize])
            }
            fn sync_clicks(&self) {}
            fn caret_read_ahead(&self) {}
            fn caret_is_in_password_box(&self) -> bool {
                let is_secret = self.secret.load(Ordering::Acquire);
                drop(unpoisoned(&self.hangs));
                is_secret
            }
            fn look_last_text_box(&self, _: bool) {}
            fn overlay_level(&self, _: f32) {}
            fn overlay_paused(&self, _: bool) {}
            fn overlay_leave(&self) {}
        }
        struct NoopRec;
        impl StreamingAudioRecorder for NoopRec {
            fn start_recording(&self, _: Box<dyn Fn(Vec<f32>) + Send + Sync>) -> skryb_streaming::Result<()> {
                Ok(())
            }
            fn stop_recording(&self) -> skryb_streaming::Result<Option<skryb_streaming::AudioSegment>> {
                Ok(None)
            }
        }
        struct NoopOut;
        impl skryb_streaming::TextOutputHandler for NoopOut {
            fn output(&self, _: &str) {}
        }

        engines.install_test_active(crate::engines::ActiveEngine {
            model_name: skryb_core::models::COHERE_NANO.to_owned(),
            engine_id: skryb_core::models::Engine::CpuCohere,
            engine: Arc::new(Reads { asked: channel().0, may_read: Mutex::new(channel().1) }),
            second_reader: None,
            turns: Arc::new(skryb_engine::engine_turns::EngineTurns::new()),
            fell_back: None,
        });
        let env = Arc::new(CancelEnv {
            mic_open: AtomicBool::new(false),
            is_silent: AtomicBool::new(false),
            secret: AtomicBool::new(false),
            hangs: Mutex::new(()),
        });
        let (dictations, not_started) = Dictations::new();
        let (jobs_tx, jobs_rx) = channel::<Job>();
        let (ev_tx, ev_rx) = channel::<Event>();
        core.bus.subscribe(move |ev| {
            let _ = ev_tx.send(ev.clone());
        });
        let wait_event = |pred: &dyn Fn(&Event) -> bool, label: &str| -> Event {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let left = deadline.saturating_duration_since(Instant::now());
                let ev = ev_rx.recv_timeout(left).unwrap_or_else(|_| panic!("timed out waiting for {label}"));
                if pred(&ev) {
                    return ev;
                }
            }
        };
        let streaming = Arc::new(LiveStreamingController::new(Arc::new(NoopRec), Arc::new(NoopOut)));
        let seen = Arc::clone(&env) as Arc<dyn RecorderEnv>;
        let recorder = Recorder::new(Arc::clone(&core), engines, words, streaming, seen, &dictations, jobs_tx);
        let thread = std::thread::spawn(move || recorder.run(&not_started.asked));

        for (is_silent, is_secret) in [(false, true), (false, false), (true, true), (true, false)] {
            // The caret gets into the box while somebody talks, and has left it before they want the text after all.
            env.secret.store(false, Ordering::Release);
            env.is_silent.store(is_silent, Ordering::Release);
            dictations.ask(Ask::Press);
            wait_event(&|e| matches!(e, Event::RecordingStarted), "recording started");
            // The first piece of a recording gets on disk after five seconds.
            let on_disk = || std::fs::read_dir(core.history.root().join("unfinished")).map_or(0, Iterator::count);
            let gets_to = |wanted: usize, longest: u64| {
                let latest = Instant::now() + Duration::from_secs(longest);
                while on_disk() != wanted {
                    assert!(Instant::now() < latest, "{wanted} files expected, silent: {is_silent}");
                    std::thread::sleep(Duration::from_millis(5));
                }
            };
            if is_secret {
                gets_to(1, 10);
            }
            env.secret.store(is_secret, Ordering::Release);
            let hanging = unpoisoned(&env.hangs);
            dictations.ask(if is_silent { Ask::End } else { Ask::Cancel });
            // The card comes at once, with the button, while the program in front still says nothing.
            let is_offered = |event: &Event| match event {
                Event::RecordingCancelled { recoverable } => !is_silent && *recoverable,
                Event::TranscriptionEmpty { recoverable, .. } => is_silent && *recoverable,
                _ => false,
            };
            wait_event(&is_offered, "what was recorded is offered");
            gets_to(0, 2); // Skryb can end before the program answers
            dictations.ask(Ask::Retry);
            let job = jobs_rx.recv_timeout(Duration::from_secs(5)).expect("the recording is read again");
            drop(hanging);
            assert_eq!(job.is_secret(), is_secret);
            dictations.shared.unwritten.fetch_sub(1, Ordering::AcqRel); // nobody writes here
        }

        // Live text has looked for itself, and brings the answer along.
        let hanging = unpoisoned(&env.hangs);
        let result = Some(skryb_streaming::TranscriptionResult::new("Typed already.", "en", 1.0, 0.1));
        let completion = StreamCompletion { result, error: None, audio: None, secret: false };
        dictations.ask(Ask::StreamFinished(1000, completion));
        wait_event(&|e| matches!(e, Event::TranscriptionCompleted { .. }), "live text is over");
        drop(hanging);

        dictations.quit();
        thread.join().unwrap();
        let _ = std::fs::remove_dir_all(home);
    }
}
