//! One live recorded meeting: dual capture, streaming FLAC, utterance segmentation, transcription, and crash-safe saves.

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};
use skryb_desktop::system::StayAwake;
use skryb_listen::{Capture, FlacWriter, RATE};
use skryb_meetings::{AudioBuffer, MeetingDateTime, Publish, Segment, Segmenter, SegmenterConfig, Transcript, journal};
use skryb_text::swap_heard_as;

use crate::meetings::asr::{MeetingSpeechError, Models, terms_here};
use crate::unpoisoned;

const READ_INTERVAL: Duration = Duration::from_millis(100);
/// Quitting closes the audio files and keeps every line already saved without waiting for the rest.
const QUIT_WAIT: Duration = Duration::from_secs(1);

/// Audio capture abstraction used by [`Session`] (production [`Capture`] or synthetic test double).
pub trait LiveCapture: Send {
    fn start(&mut self) -> Result<(), String>;
    fn stop(&mut self);
    fn read_them(&mut self) -> Vec<f32>;
    fn read_me(&mut self) -> Vec<f32>;
    fn output_name(&self) -> Option<String>;
    fn take_warning(&mut self) -> Option<String>;
}

/// Production [`LiveCapture`] backed by `skryb_listen::Capture`.
pub struct SystemCapture(pub Capture);

impl LiveCapture for SystemCapture {
    fn start(&mut self) -> Result<(), String> {
        self.0.start().map_err(|e| skryb_core::text_in_words(&e.to_string()))
    }

    fn stop(&mut self) {
        self.0.stop();
    }

    fn read_them(&mut self) -> Vec<f32> {
        self.0.them.read()
    }

    fn read_me(&mut self) -> Vec<f32> {
        self.0.me.read()
    }

    fn output_name(&self) -> Option<String> {
        self.0.output_name()
    }

    fn take_warning(&mut self) -> Option<String> {
        self.0.take_warning()
    }
}

pub(crate) type Job = (&'static str, Segment, Vec<f32>);

/// Writes one line after the other into the transcript, retrying transient reload/out-of-memory failures.
pub struct LineWriter {
    people: PathBuf,
    transcript: Transcript,
    waiting: VecDeque<Job>,
}

impl LineWriter {
    pub fn new(people: PathBuf, transcript: Transcript) -> Self {
        Self { people, transcript, waiting: VecDeque::new() }
    }

    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    pub fn add(&mut self, track: &'static str, segment: Segment, audio: Vec<f32>) {
        if !audio.is_empty() {
            self.waiting.push_back((track, segment, audio));
        }
    }

    /// Queues a line and attempts to flush every waiting line; transient reload/OOM errors leave lines waiting for retry.
    pub fn write(
        &mut self,
        models: &mut dyn Models,
        track: &'static str,
        segment: Segment,
        audio: Vec<f32>,
    ) -> Result<(), MeetingSpeechError> {
        self.add(track, segment, audio);
        match self.finish(models) {
            Ok(()) => Ok(()),
            Err(MeetingSpeechError::Reload(err)) => {
                log::warn!("{} lines wait for the model: {err}", self.waiting());
                Ok(())
            }
            Err(other) => Err(other),
        }
    }

    /// Writes every waiting line, returning an error if the model cannot answer right now.
    pub fn finish(&mut self, models: &mut dyn Models) -> Result<(), MeetingSpeechError> {
        while !self.waiting.is_empty() {
            self.write_next(models, 0)?;
        }
        Ok(())
    }

    /// Writes the oldest waiting line, giving `models` up to `ahead` upcoming lines for batching.
    pub fn write_next(&mut self, models: &mut dyn Models, ahead: usize) -> Result<Segment, MeetingSpeechError> {
        let (track, segment, audio) = self.waiting.front().expect("write_next called with waiting line");
        let upcoming: Vec<Vec<f32>> = self.waiting.iter().skip(1).take(ahead).map(|(_, _, a)| a.clone()).collect();
        models.expect(upcoming);
        let terms = terms_here(&self.people, &self.transcript.names());
        let text = swap_heard_as(&models.transcribe(audio, &terms)?, &terms);
        self.transcript
            .add(track, *segment, &text)
            .map_err(|err| MeetingSpeechError::Fatal(skryb_core::in_words(&err)))?;
        let (_, finished_seg, _) = self.waiting.pop_front().expect("front was present");
        Ok(finished_seg)
    }
}

enum InboxMsg {
    Diarize(Vec<f32>),
    Me(Job),
    Stop,
}

#[derive(Clone, Debug)]
struct SessionMeta {
    status: String,
    device: Option<String>,
    warning: Option<String>,
}

struct Signal {
    lock: Mutex<bool>,
    cv: Condvar,
}

impl Signal {
    fn new() -> Self {
        Self { lock: Mutex::new(false), cv: Condvar::new() }
    }

    fn set(&self) {
        *unpoisoned(&self.lock) = true;
        self.cv.notify_all();
    }

    fn is_set(&self) -> bool {
        *unpoisoned(&self.lock)
    }

    fn wait(&self) {
        let mut guard = unpoisoned(&self.lock);
        while !*guard {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn wait_timeout(&self, timeout: Duration) -> bool {
        let mut guard = unpoisoned(&self.lock);
        if *guard {
            return true;
        }
        let (next, _) = self.cv.wait_timeout(guard, timeout).unwrap_or_else(|e| e.into_inner());
        guard = next;
        *guard
    }
}

struct SharedSession {
    folder: PathBuf,
    id: String,
    transcript: Transcript,
    publish: Publish,
    meta: Mutex<SessionMeta>,
    them_audio: Arc<AudioBuffer>,
    me_audio: Option<Arc<AudioBuffer>>,
    stopping: Signal,
    models_loaded: Signal,
    all_heard: AtomicBool,
    cancel_models: Arc<dyn Fn() + Send + Sync>,
}

impl SharedSession {
    fn recorded_seconds(&self) -> f64 {
        let them = self.them_audio.seconds();
        let me = self.me_audio.as_ref().map_or(0.0, |a| a.seconds());
        them.max(me)
    }

    fn set_status(&self, status: Option<&str>, warning: Option<String>) {
        let snapshot = {
            let mut meta = unpoisoned(&self.meta);
            if let Some(s) = status {
                meta.status = s.to_owned();
            }
            if let Some(w) = warning.filter(|w| !w.is_empty()) {
                meta.warning = Some(w);
            }
            meta.clone()
        };
        (self.publish)(json!({
            "type": "status",
            "id": self.id,
            "status": snapshot.status,
            "folder": self.folder.to_string_lossy(),
            "device": snapshot.device,
            "warning": snapshot.warning,
            "seconds": self.recorded_seconds(),
        }));
    }

    fn set_device(&self, device: Option<String>) {
        let changed = {
            let mut meta = unpoisoned(&self.meta);
            if meta.device != device {
                meta.device = device;
                true
            } else {
                false
            }
        };
        if changed {
            self.set_status(None, None);
        }
    }

    fn state(&self) -> Value {
        let meta = unpoisoned(&self.meta).clone();
        let mut map = match self.transcript.view() {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        map.insert("id".into(), Value::String(self.id.clone()));
        map.insert("status".into(), Value::String(meta.status));
        map.insert("device".into(), meta.device.map_or(Value::Null, Value::String));
        map.insert("warning".into(), meta.warning.map_or(Value::Null, Value::String));
        map.insert("seconds".into(), json!(self.recorded_seconds()));
        Value::Object(map)
    }
}

/// Live meeting recording session. Audio and transcript land on disk continuously so a crash loses at most one line.
pub struct Session {
    shared: Arc<SharedSession>,
    capture: Mutex<Option<Box<dyn LiveCapture>>>,
    models: Mutex<Option<Box<dyn Models>>>,
    people: PathBuf,
    record_microphone: bool,
    threads: Mutex<Vec<JoinHandle<()>>>,
    awake: StayAwake,
}

impl Session {
    pub fn new(
        folder: PathBuf,
        started: MeetingDateTime,
        capture: Box<dyn LiveCapture>,
        models: Box<dyn Models>,
        people: PathBuf,
        publish: Publish,
        record_microphone: bool,
    ) -> Self {
        let id = folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let transcript = Transcript::with_publish(folder.clone(), started, Arc::clone(&publish), true);
        let them_audio = Arc::new(AudioBuffer::new());
        let me_audio = record_microphone.then(|| Arc::new(AudioBuffer::new()));
        let cancel_flag = models.cancel_handle();
        let cancel_models: Arc<dyn Fn() + Send + Sync> = {
            let flag = Arc::clone(&cancel_flag);
            Arc::new(move || flag.store(true, Ordering::Release))
        };
        let shared = Arc::new(SharedSession {
            folder,
            id,
            transcript,
            publish,
            meta: Mutex::new(SessionMeta { status: "Starting".into(), device: None, warning: None }),
            them_audio,
            me_audio,
            stopping: Signal::new(),
            models_loaded: Signal::new(),
            all_heard: AtomicBool::new(false),
            cancel_models,
        });
        Self {
            shared,
            capture: Mutex::new(Some(capture)),
            models: Mutex::new(Some(models)),
            people,
            record_microphone,
            threads: Mutex::new(Vec::new()),
            awake: StayAwake::system_only("Skryb is recording a meeting."),
        }
    }

    pub fn folder(&self) -> &Path {
        &self.shared.folder
    }

    pub fn id(&self) -> &str {
        &self.shared.id
    }

    pub fn transcript(&self) -> &Transcript {
        &self.shared.transcript
    }

    pub fn status(&self) -> String {
        unpoisoned(&self.shared.meta).status.clone()
    }

    #[cfg(test)]
    pub fn warning(&self) -> Option<String> {
        unpoisoned(&self.shared.meta).warning.clone()
    }

    pub fn state(&self) -> Value {
        self.shared.state()
    }

    /// Starts audio capture and opens `them.flac` (and `me.flac`), leaving no empty folder if capture cannot start.
    pub fn start(&self) -> Result<(), String> {
        let mut capture =
            unpoisoned(&self.capture).take().ok_or_else(|| "This meeting has already started.".to_owned())?;
        let models = unpoisoned(&self.models).take().ok_or_else(|| "This meeting has already started.".to_owned())?;

        capture.start()?;
        let (them_file, me_file) = match self.open_files() {
            Ok(files) => files,
            Err(err) => {
                capture.stop();
                return Err(err);
            }
        };
        unpoisoned(&self.shared.meta).device = capture.output_name();
        self.awake.hold(true);

        let (inbox_tx, inbox_rx) = mpsc::channel::<InboxMsg>();
        let voice_detector = models.voice_detector();

        let shared_rec = Arc::clone(&self.shared);
        let record_mic = self.record_microphone;
        let rec_thread = thread::Builder::new()
            .name("meeting-record".into())
            .spawn(move || {
                record_loop(shared_rec, capture, them_file, me_file, voice_detector, record_mic, inbox_tx);
            })
            .map_err(|e| format!("Couldn't start recording this meeting. {}", skryb_core::in_words(&e)))?;

        let shared_asr = Arc::clone(&self.shared);
        let people = self.people.clone();
        let asr_thread = thread::Builder::new()
            .name("meeting-transcribe".into())
            .spawn(move || {
                transcribe_loop(shared_asr, models, people, inbox_rx);
            })
            .map_err(|e| format!("Couldn't start transcribing this meeting. {}", skryb_core::in_words(&e)))?;

        *unpoisoned(&self.threads) = vec![rec_thread, asr_thread];
        self.shared.set_status(Some("Recording"), None);
        Ok(())
    }

    fn open_files(&self) -> Result<(FlacWriter, Option<FlacWriter>), String> {
        fs::create_dir_all(&self.shared.folder).map_err(|e| skryb_core::in_words(&e))?;
        let them = FlacWriter::create(&self.shared.folder.join("them.flac"), RATE).map_err(listen_err_in_words)?;
        let me = if self.record_microphone {
            Some(FlacWriter::create(&self.shared.folder.join("me.flac"), RATE).map_err(listen_err_in_words)?)
        } else {
            None
        };
        Ok((them, me))
    }

    /// Stops recording and drains every already-heard utterance into the saved transcript.
    pub fn stop(&self) {
        self.shared.set_status(Some("Finishing"), None);
        self.shared.stopping.set();
        let threads = std::mem::take(&mut *unpoisoned(&self.threads));
        for handle in threads {
            let _ = handle.join();
        }
        self.awake.hold(false);
        self.shared.transcript.finish(self.shared.recorded_seconds());
        self.shared.set_status(Some("Saved"), None);
    }

    /// Fast shutdown path on app quit: closes FLAC files cleanly without waiting for queued ASR work.
    pub fn close_quickly(&self) {
        self.shared.stopping.set();
        (self.shared.cancel_models)();
        let mut threads = std::mem::take(&mut *unpoisoned(&self.threads));
        if !threads.is_empty() {
            let rec = threads.remove(0);
            let deadline = Instant::now() + QUIT_WAIT;
            while !rec.is_finished() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(20));
            }
            if rec.is_finished() {
                let _ = rec.join();
            }
        }
        self.awake.hold(false);
        self.shared.transcript.finish(self.shared.recorded_seconds());
    }
}

fn record_loop(
    shared: Arc<SharedSession>,
    mut capture: Box<dyn LiveCapture>,
    mut them_file: FlacWriter,
    mut me_file: Option<FlacWriter>,
    mut voice: Box<dyn skryb_listen::Labeller>,
    record_microphone: bool,
    inbox: Sender<InboxMsg>,
) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
        shared.models_loaded.wait();
        let me_audio_cut = shared.me_audio.clone();
        let mut mine = Segmenter::with_config(voice.frame_seconds(), SegmenterConfig::LIVE, move |start, end| {
            me_audio_cut.as_ref().map_or(end, |buf| buf.quietest(start, end))
        });

        loop {
            let stopping = shared.stopping.wait_timeout(READ_INTERVAL);
            if record_microphone && let Some(me_buf) = &shared.me_audio {
                let audio = capture.read_me();
                if !audio.is_empty() {
                    if let Some(writer) = me_file.as_mut() {
                        writer.write_f32(&audio).map_err(listen_err_in_words)?;
                    }
                    me_buf.append(audio.clone());
                    let labels = voice.push(&audio, false).unwrap_or_default();
                    let segments = mine.push(labels);
                    let clips = me_buf.cut(&segments, mine.needed_since()); // lets go of old silence too
                    for (seg, clip) in segments.into_iter().zip(clips) {
                        let _ = inbox.send(InboxMsg::Me(("me", seg, clip)));
                    }
                }
            }

            let them_audio = capture.read_them();
            if !them_audio.is_empty() {
                them_file.write_f32(&them_audio).map_err(listen_err_in_words)?;
                shared.them_audio.append(them_audio.clone());
                let _ = inbox.send(InboxMsg::Diarize(them_audio));
            }

            if let Some(warning) = capture.take_warning() {
                shared.set_status(None, Some(warning));
            }
            shared.set_device(capture.output_name());

            if stopping {
                break;
            }
        }

        if record_microphone && let Some(me_buf) = &shared.me_audio {
            let tail = capture.read_me();
            if !tail.is_empty() {
                if let Some(writer) = me_file.as_mut() {
                    let _ = writer.write_f32(&tail);
                }
                me_buf.append(tail.clone());
                let labels = voice.push(&tail, true).unwrap_or_default();
                let segments = mine.push(labels);
                if !segments.is_empty() {
                    let clips = me_buf.cut(&segments, mine.needed_since());
                    for (seg, clip) in segments.into_iter().zip(clips) {
                        let _ = inbox.send(InboxMsg::Me(("me", seg, clip)));
                    }
                }
            }
            let flushed = mine.flush();
            if !flushed.is_empty() {
                let clips = me_buf.cut(&flushed, mine.needed_since());
                for (seg, clip) in flushed.into_iter().zip(clips) {
                    let _ = inbox.send(InboxMsg::Me(("me", seg, clip)));
                }
            }
        }

        let them_tail = capture.read_them();
        if !them_tail.is_empty() {
            let _ = them_file.write_f32(&them_tail);
            shared.them_audio.append(them_tail.clone());
            let _ = inbox.send(InboxMsg::Diarize(them_tail));
        }

        Ok(())
    }));

    match result {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            log::error!("Meeting recording failed: {err}");
            shared.set_status(None, Some(format!("The recording stopped. {err}")));
        }
        Err(_) => {
            log::error!("Meeting recording thread panicked.");
            shared.set_status(None, Some("The recording stopped unexpectedly.".into()));
        }
    }

    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| capture.stop()));
    if let Ok(Err(err)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| them_file.finish())) {
        log::warn!("Closing them.flac failed: {err}");
    }
    if let Some(writer) = me_file
        && let Ok(Err(err)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| writer.finish()))
    {
        log::warn!("Closing me.flac failed: {err}");
    }
    let _ = inbox.send(InboxMsg::Stop);
}

fn transcribe_loop(shared: Arc<SharedSession>, models: Box<dyn Models>, people: PathBuf, inbox: Receiver<InboxMsg>) {
    struct TranscribeCleanup {
        shared: Arc<SharedSession>,
        models: Option<Box<dyn Models>>,
    }

    impl Drop for TranscribeCleanup {
        fn drop(&mut self) {
            self.shared.models_loaded.set();
            if let Some(mut models) = self.models.take() {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    models.release();
                }));
            }
        }
    }

    let mut cleanup = TranscribeCleanup { shared: Arc::clone(&shared), models: Some(models) };
    let mut lines = LineWriter::new(people, shared.transcript.clone());
    let run_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_models(&shared, cleanup.models.as_deref_mut().expect("models present"), &mut lines, &inbox)
    }));
    let failure_msg = match run_result {
        Ok(Ok(())) => None,
        Ok(Err(err)) => {
            log::error!("Meeting transcription failed: {err}");
            Some(skryb_core::text_in_words(&err.to_string()))
        }
        Err(_) => {
            log::error!("Meeting transcription thread panicked.");
            Some("Something went wrong unexpectedly.".to_owned())
        }
    };
    if let Some(err) = failure_msg {
        if let Some(mut models) = cleanup.models.take() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| models.release()));
        }
        let prefix = if shared.all_heard.load(Ordering::Acquire) || shared.stopping.is_set() {
            "Skryb couldn't write down the end of this meeting."
        } else {
            "Skryb stopped writing this meeting down, but it's still recording the sound."
        };
        shared.set_status(None, Some(format!("{prefix} {err}")));
        shared.models_loaded.set();
        shared.them_audio.stop_keeping();
        // Keep draining until `meeting-record` finishes writing FLAC files and sends Stop.
        while !shared.all_heard.load(Ordering::Acquire) {
            match inbox.recv() {
                Ok(InboxMsg::Stop) | Err(_) => {
                    shared.all_heard.store(true, Ordering::Release);
                    break;
                }
                Ok(_) => {}
            }
        }
    }
}

fn run_models(
    shared: &SharedSession,
    models: &mut dyn Models,
    lines: &mut LineWriter,
    inbox: &Receiver<InboxMsg>,
) -> Result<(), MeetingSpeechError> {
    shared.set_status(Some("Loading models"), None);
    let (mut labeller, warning) = models.speaker_labeller(false)?;
    shared.models_loaded.set();
    let status = if shared.stopping.is_set() { "Finishing" } else { "Recording" };
    shared.set_status(Some(status), warning);

    let them_cut = Arc::clone(&shared.them_audio);
    let mut theirs = Segmenter::with_config(labeller.frame_seconds(), SegmenterConfig::LIVE, move |start, end| {
        them_cut.quietest(start, end)
    });
    let mut jobs: VecDeque<Job> = VecDeque::new();

    while !shared.all_heard.load(Ordering::Acquire) || !jobs.is_empty() {
        let is_all_heard = shared.all_heard.load(Ordering::Acquire);
        for msg in if is_all_heard { Vec::new() } else { drain(inbox, jobs.is_empty()) } {
            match msg {
                InboxMsg::Diarize(audio) => {
                    let labels = labeller
                        .push(&audio, false)
                        .map_err(|e| MeetingSpeechError::Fatal(skryb_core::in_words(&e)))?;
                    let segments = theirs.push(labels);
                    let clips = shared.them_audio.cut(&segments, theirs.needed_since());
                    for (seg, clip) in segments.into_iter().zip(clips) {
                        jobs.push_back(("them", seg, clip));
                    }
                }
                InboxMsg::Me(job) => jobs.push_back(job),
                InboxMsg::Stop => {
                    shared.all_heard.store(true, Ordering::Release);
                    let tail_labels =
                        labeller.push(&[], true).map_err(|e| MeetingSpeechError::Fatal(skryb_core::in_words(&e)))?;
                    let mut segments = theirs.push(tail_labels);
                    segments.extend(theirs.flush());
                    let clips = shared.them_audio.cut(&segments, theirs.needed_since());
                    for (seg, clip) in segments.into_iter().zip(clips) {
                        jobs.push_back(("them", seg, clip));
                    }
                }
            }
        }
        if let Some((track, seg, audio)) = jobs.pop_front() {
            lines.write(models, track, seg, audio)?;
            if let Some(news) = models.take_news() {
                shared.set_status(None, Some(news));
            }
            journal::flush(&shared.folder);
        }
    }

    lines.finish(models)?;
    if let Some(news) = models.take_news() {
        shared.set_status(None, Some(news));
    }
    Ok(())
}

fn listen_err_in_words(err: skryb_listen::ListenError) -> String {
    skryb_core::in_words(&err)
}

/// What has come by now, with one stop at most: the speaker labels give the end of the sound again each time they are asked.
fn drain(inbox: &Receiver<InboxMsg>, block: bool) -> Vec<InboxMsg> {
    let mut items = Vec::new();
    let mut next = if block { inbox.recv().map_err(TryRecvError::from) } else { inbox.try_recv() };
    loop {
        match next {
            Ok(InboxMsg::Stop) | Err(TryRecvError::Disconnected) => {
                items.push(InboxMsg::Stop);
                return items;
            }
            Ok(msg) => items.push(msg),
            Err(TryRecvError::Empty) => return items,
        }
        next = inbox.try_recv();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use skryb_listen::{Labeller, SILENCE, read_flac_mono_f32};
    use skryb_text::Term;

    use super::*;
    use crate::testing::wait_until;

    struct FakeCapture {
        them_chunks: VecDeque<Vec<f32>>,
        me_chunks: VecDeque<Vec<f32>>,
        stopped: Arc<AtomicBool>,
    }

    impl LiveCapture for FakeCapture {
        fn start(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn stop(&mut self) {
            self.stopped.store(true, Ordering::Release);
        }
        fn read_them(&mut self) -> Vec<f32> {
            self.them_chunks.pop_front().unwrap_or_default()
        }
        fn read_me(&mut self) -> Vec<f32> {
            self.me_chunks.pop_front().unwrap_or_default()
        }
        fn output_name(&self) -> Option<String> {
            Some("Test Speakers".into())
        }
        fn take_warning(&mut self) -> Option<String> {
            None
        }
    }

    /// Emits speaker 0 for non-silent chunks and SILENCE for zero chunks (1 frame = 0.5 s = 8000 samples).
    struct SimpleLabeller;
    impl Labeller for SimpleLabeller {
        fn frame_seconds(&self) -> f64 {
            0.5
        }
        fn push(&mut self, audio: &[f32], _last: bool) -> skryb_listen::Result<Vec<i32>> {
            let mut out = Vec::new();
            for chunk in audio.chunks(8000) {
                let peak = chunk.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
                out.push(if peak > 0.05 { 0 } else { SILENCE });
            }
            Ok(out)
        }
    }

    type ScriptedTranscribeFn = Box<dyn FnMut(&[f32]) -> Result<String, MeetingSpeechError> + Send>;

    struct ScriptedModels {
        fail_load: Option<String>,
        transcribe_fn: ScriptedTranscribeFn,
    }

    impl Models for ScriptedModels {
        fn voice_detector(&self) -> Box<dyn Labeller> {
            Box::new(SimpleLabeller)
        }
        fn speaker_labeller(
            &mut self,
            _finished: bool,
        ) -> Result<(Box<dyn Labeller>, Option<String>), MeetingSpeechError> {
            if let Some(err) = &self.fail_load {
                return Err(MeetingSpeechError::Fatal(err.clone()));
            }
            Ok((Box::new(SimpleLabeller), None))
        }
        fn lines_ahead(&self) -> usize {
            0
        }
        fn expect(&mut self, _lines: Vec<Vec<f32>>) {}
        fn transcribe(&mut self, audio: &[f32], _terms: &[Term]) -> Result<String, MeetingSpeechError> {
            (self.transcribe_fn)(audio)
        }
        fn take_news(&mut self) -> Option<String> {
            None
        }
        fn release(&mut self) {}
    }

    #[test]
    fn flac_recording_survives_fatal_asr_failure() {
        let dir = crate::testing::home("session-flac-safe");
        let folder = dir.join("2026-01-01 10-00");
        let stopped = Arc::new(AtomicBool::new(false));
        let capture = Box::new(FakeCapture {
            them_chunks: VecDeque::from([vec![0.25f32; 16_000], vec![0.25f32; 16_000]]),
            me_chunks: VecDeque::from([vec![0.1f32; 16_000]]),
            stopped: Arc::clone(&stopped),
        });
        let models = Box::new(ScriptedModels {
            fail_load: Some("model corrupt".into()),
            transcribe_fn: Box::new(|_| Ok(String::new())),
        });
        let events = Arc::new(Mutex::new(Vec::<Value>::new()));
        let ev_cl = Arc::clone(&events);
        let session = Session::new(
            folder.clone(),
            MeetingDateTime::now(),
            capture,
            models,
            dir.join("people.json"),
            Arc::new(move |e| unpoisoned(&ev_cl).push(e)),
            true,
        );
        session.start().unwrap();
        // Let the record loop pull the two 1s chunks even after ASR failed.
        thread::sleep(Duration::from_millis(350));
        session.stop();

        assert!(stopped.load(Ordering::Acquire));
        assert_eq!(session.status(), "Saved");
        let warning = session.warning().expect("expected warning about stopped transcription");
        assert!(warning.contains("still recording the sound"));

        // Both FLAC files exist and are valid readable audio!
        let (them_samples, rate) = read_flac_mono_f32(&folder.join("them.flac")).unwrap();
        assert_eq!(rate, RATE);
        assert_eq!(them_samples.len(), 32_000);
        let (me_samples, _) = read_flac_mono_f32(&folder.join("me.flac")).unwrap();
        assert_eq!(me_samples.len(), 16_000);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_meeting_that_stops_while_people_talk_ends_and_has_each_line_once() {
        /// Knows of the last two seconds only at the end, and says so each time, as the real ones do.
        struct KnowsTheEndLast(Arc<AtomicUsize>);
        impl Labeller for KnowsTheEndLast {
            fn frame_seconds(&self) -> f64 {
                0.5
            }
            fn push(&mut self, audio: &[f32], last: bool) -> skryb_listen::Result<Vec<i32>> {
                if last {
                    self.0.fetch_add(1, Ordering::AcqRel);
                    return Ok(vec![0, 0, 1, 1]);
                }
                Ok(vec![0; (audio.len() / 8000).saturating_sub(4)])
            }
        }
        struct TwoTalk {
            ends: Arc<AtomicUsize>,
            lines: usize,
        }
        impl Models for TwoTalk {
            fn voice_detector(&self) -> Box<dyn Labeller> {
                Box::new(SimpleLabeller)
            }
            fn speaker_labeller(&mut self, _: bool) -> Result<(Box<dyn Labeller>, Option<String>), MeetingSpeechError> {
                Ok((Box::new(KnowsTheEndLast(Arc::clone(&self.ends))), None))
            }
            fn lines_ahead(&self) -> usize {
                0
            }
            fn expect(&mut self, _: Vec<Vec<f32>>) {}
            fn transcribe(&mut self, _: &[f32], _: &[Term]) -> Result<String, MeetingSpeechError> {
                self.lines += 1;
                Ok(format!("Line {}", self.lines))
            }
            fn take_news(&mut self) -> Option<String> {
                None
            }
            fn release(&mut self) {}
        }

        let dir = crate::testing::home("session-talk-to-the-end");
        let capture = Box::new(FakeCapture {
            them_chunks: VecDeque::from([vec![0.25f32; 48_000]]),
            me_chunks: VecDeque::new(),
            stopped: Arc::new(AtomicBool::new(false)),
        });
        let ends = Arc::new(AtomicUsize::new(0));
        let models = Box::new(TwoTalk { ends: Arc::clone(&ends), lines: 0 });
        let (folder, people) = (dir.join("2026-01-01 13-00"), dir.join("people.json"));
        let session =
            Arc::new(Session::new(folder, MeetingDateTime::now(), capture, models, people, Arc::new(|_| {}), false));
        session.start().unwrap();
        thread::sleep(Duration::from_millis(350));
        let (tx, rx) = mpsc::channel();
        let stopping = Arc::clone(&session);
        thread::spawn(move || {
            stopping.stop();
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(5)).expect("the meeting never ends");
        assert_eq!(ends.load(Ordering::Acquire), 1);
        let texts: Vec<_> = session.transcript().entries().into_iter().map(|line| line.text).collect();
        assert_eq!(texts, ["Line 1", "Line 2"]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn silence_does_not_pile_up_in_memory() {
        let dir = crate::testing::home("session-silence");
        let quiet = || VecDeque::from(vec![vec![0.0f32; 80_000]; 4]);
        let capture = Box::new(FakeCapture {
            them_chunks: quiet(),
            me_chunks: quiet(),
            stopped: Arc::new(AtomicBool::new(false)),
        });
        let models = Box::new(ScriptedModels { fail_load: None, transcribe_fn: Box::new(|_| Ok(String::new())) });
        let folder = dir.join("2026-01-01 12-00");
        let people = dir.join("people.json");
        let session = Session::new(folder, MeetingDateTime::now(), capture, models, people, Arc::new(|_| {}), true);
        session.start().unwrap();
        thread::sleep(Duration::from_millis(700));
        let first_seconds = |sound: &AudioBuffer| sound.cut(&[Segment::new(0.0, 5.0, 0)], 0.0)[0].len();
        assert_eq!(first_seconds(&session.shared.them_audio), 0);
        assert_eq!(first_seconds(session.shared.me_audio.as_ref().unwrap()), 0);
        session.stop();
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn line_writer_retries_transient_reload_oom_and_preserves_order() {
        let dir = crate::testing::home("session-linewriter-retry");
        fs::create_dir_all(&dir).unwrap();
        let transcript = Transcript::new(dir.clone(), MeetingDateTime::now(), true);
        let mut writer = LineWriter::new(dir.join("people.json"), transcript.clone());

        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_cl = Arc::clone(&attempts);
        let mut models = ScriptedModels {
            fail_load: None,
            transcribe_fn: Box::new(move |_| {
                let n = attempts_cl.fetch_add(1, Ordering::Relaxed);
                if n == 0 {
                    Err(MeetingSpeechError::Reload("not enough memory right now".into()))
                } else {
                    Ok(format!("Line {n}"))
                }
            }),
        };

        // First line hits transient reload error -> stays queued, does NOT fail the session.
        writer.write(&mut models, "them", Segment::new(0.0, 1.0, 0), vec![0.1; 1600]).unwrap();
        assert_eq!(writer.waiting(), 1);
        assert!(transcript.entries().is_empty());

        // Second line succeeds -> both waiting line 1 and line 2 are written in order!
        writer.write(&mut models, "them", Segment::new(3.0, 4.0, 1), vec![0.1; 1600]).unwrap();
        assert_eq!(writer.waiting(), 0);
        let entries = transcript.entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].text, "Line 1");
        assert_eq!(entries[1].text, "Line 2");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn close_quickly_finalizes_flac_without_blocking_on_slow_asr() {
        let dir = crate::testing::home("session-close-quickly");
        let folder = dir.join("2026-01-01 11-00");
        let stopped = Arc::new(AtomicBool::new(false));
        let capture = Box::new(FakeCapture {
            them_chunks: VecDeque::from([vec![0.3f32; 16_000], vec![0.0f32; 16_000], vec![0.0f32; 16_000]]),
            me_chunks: VecDeque::new(),
            stopped: Arc::clone(&stopped),
        });
        let models = Box::new(ScriptedModels {
            fail_load: None,
            transcribe_fn: Box::new(|_| {
                thread::sleep(Duration::from_secs(5));
                Ok("slow line".into())
            }),
        });
        let session = Session::new(
            folder.clone(),
            MeetingDateTime::now(),
            capture,
            models,
            dir.join("people.json"),
            Arc::new(|_| {}),
            false,
        );
        session.start().unwrap();
        thread::sleep(Duration::from_millis(350));

        let started = Instant::now();
        session.close_quickly();
        assert!(started.elapsed() < Duration::from_secs(2), "close_quickly blocked too long");
        assert!(stopped.load(Ordering::Acquire));

        let (them_samples, rate) = read_flac_mono_f32(&folder.join("them.flac")).unwrap();
        assert_eq!(rate, RATE);
        assert!(!them_samples.is_empty());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn line_writer_propagates_transcript_write_error_so_user_is_warned() {
        let dir = crate::testing::home("session-linewriter-io-err");
        fs::create_dir_all(&dir).unwrap();
        // Put a directory where `transcript.jsonl` should be so appending a line fails with an I/O error.
        fs::create_dir_all(dir.join("transcript.jsonl")).unwrap();
        let transcript = Transcript::new(dir.clone(), MeetingDateTime::now(), true);
        let mut writer = LineWriter::new(dir.join("people.json"), transcript);
        let mut models = ScriptedModels { fail_load: None, transcribe_fn: Box::new(|_| Ok("Hello team".into())) };

        let err = writer.write(&mut models, "them", Segment::new(0.0, 1.0, 0), vec![0.1; 1600]).unwrap_err();
        assert!(matches!(err, MeetingSpeechError::Fatal(_)));
        assert_eq!(writer.waiting(), 1, "unsaved line stays queued instead of silently disappearing");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn panic_while_loading_models_unblocks_recording_releases_models_and_lets_stop_return() {
        struct PanickingLoadModels {
            entered: Mutex<Option<mpsc::Sender<()>>>,
            released: Arc<AtomicBool>,
        }
        impl Models for PanickingLoadModels {
            fn voice_detector(&self) -> Box<dyn Labeller> {
                Box::new(SimpleLabeller)
            }
            fn speaker_labeller(&mut self, _: bool) -> Result<(Box<dyn Labeller>, Option<String>), MeetingSpeechError> {
                if let Some(tx) = unpoisoned(&self.entered).take() {
                    let _ = tx.send(());
                }
                panic!("simulated engine crash during live meeting load");
            }
            fn lines_ahead(&self) -> usize {
                0
            }
            fn expect(&mut self, _: Vec<Vec<f32>>) {}
            fn transcribe(&mut self, _: &[f32], _: &[Term]) -> Result<String, MeetingSpeechError> {
                unreachable!()
            }
            fn take_news(&mut self) -> Option<String> {
                None
            }
            fn release(&mut self) {
                self.released.store(true, Ordering::Release);
            }
        }

        let dir = crate::testing::home("session-panic-load");
        let folder = dir.join("2026-01-01 12-00");
        let stopped = Arc::new(AtomicBool::new(false));
        let released = Arc::new(AtomicBool::new(false));
        let (entered_tx, entered_rx) = mpsc::channel();
        let capture = Box::new(FakeCapture {
            them_chunks: VecDeque::from([vec![0.25f32; 16_000]]),
            me_chunks: VecDeque::new(),
            stopped: Arc::clone(&stopped),
        });
        let session = Arc::new(Session::new(
            folder.clone(),
            MeetingDateTime::now(),
            capture,
            Box::new(PanickingLoadModels { entered: Mutex::new(Some(entered_tx)), released: Arc::clone(&released) }),
            dir.join("people.json"),
            Arc::new(|_| {}),
            false,
        ));
        session.start().unwrap();
        entered_rx.recv_timeout(Duration::from_secs(5)).expect("transcribe thread entered speaker_labeller");
        let deadline = Instant::now() + Duration::from_secs(5);
        while session.warning().is_none() && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(session.warning().is_some(), "warning must be recorded after transcribe panic");

        // stop() must return cleanly (never deadlock on models_loaded) and preserve FLAC + warning.
        let (tx, rx) = mpsc::channel();
        let s_stop = Arc::clone(&session);
        thread::spawn(move || {
            s_stop.stop();
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(5)).expect("session.stop() deadlocked after transcribe panic");

        assert!(stopped.load(Ordering::Acquire));
        assert!(released.load(Ordering::Acquire), "models.release() must run after panic");
        assert_eq!(session.status(), "Saved");
        assert!(session.warning().as_deref().is_some_and(|w| w.contains("still recording the sound")));
        let (them_samples, rate) = read_flac_mono_f32(&folder.join("them.flac")).unwrap();
        assert_eq!(rate, RATE);
        assert_eq!(them_samples.len(), 16_000);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn flac_disk_full_error_is_phrased_in_plain_words() {
        let full = skryb_listen::ListenError::Io(std::io::Error::from_raw_os_error(112));
        let msg = listen_err_in_words(full);
        assert!(
            msg.contains("disk") || msg.contains("drive") || msg.contains("full") || msg.contains("space"),
            "{msg}"
        );
        assert!(!msg.contains("os error 112"), "{msg}");
    }
    /// 20 seconds of the others, in which somebody talks for a second at 0, 5, 10 and 15.
    fn four_lines(home: &Path, fail_load: Option<String>, transcribe_fn: ScriptedTranscribeFn) -> Session {
        let line = [vec![0.25f32; 16_000], vec![0.0; 64_000]].concat();
        let capture = Box::new(FakeCapture {
            them_chunks: VecDeque::from(vec![line; 4]),
            me_chunks: VecDeque::new(),
            stopped: Arc::new(AtomicBool::new(false)),
        });
        let (folder, people) = (home.join("2026-01-01 12-00"), home.join("people.json"));
        let models = Box::new(ScriptedModels { fail_load, transcribe_fn });
        Session::new(folder, MeetingDateTime::now(), capture, models, people, Arc::new(|_| {}), false)
    }

    #[test]
    fn a_heard_as_spelling_is_written_the_entrys_way() {
        let home = crate::testing::home("session-heard-as");
        let people = r#"{"version": 1, "people": [{"written": "NORTHWYND", "heard_as": ["north wind"]}]}"#;
        fs::write(home.join("people.json"), people).unwrap();
        let said = Box::new(|_: &[f32]| Ok("Is North Wind ready? By the way, northwinds.".into()));
        let session = four_lines(&home, None, said);
        session.start().unwrap();
        wait_until(|| session.shared.them_audio.seconds() == 20.0);
        session.stop();
        let lines = session.transcript().entries();
        assert_eq!(lines.len(), 4);
        assert!(lines.iter().all(|line| line.text == "Is NORTHWYND ready? By the way, northwinds."), "{lines:?}");
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn a_meeting_no_longer_written_down_keeps_no_sound_in_memory_but_all_on_disk() {
        for fail_load in [Some("model corrupt".to_owned()), None] {
            let home = crate::testing::home("session-no-longer-written");
            let written = usize::from(fail_load.is_none());
            let mut lines = 0;
            let one_line = Box::new(move |_: &[f32]| {
                lines += 1;
                if lines == 1 { Ok("Hello.".into()) } else { Err(MeetingSpeechError::Fatal("model corrupt".into())) }
            });
            let session = four_lines(&home, fail_load, one_line);
            session.start().unwrap();
            let them = &session.shared.them_audio;
            wait_until(|| them.seconds() == 20.0 && session.warning().is_some());
            wait_until(|| them.cut(&[Segment::new(0.0, 20.0, 0)], 0.0)[0].is_empty());
            session.stop();

            assert_eq!(session.transcript().seconds(), 20.0);
            assert_eq!(session.transcript().entries().len(), written);
            let (on_disk, _) = read_flac_mono_f32(&session.folder().join("them.flac")).unwrap();
            assert_eq!(on_disk.len(), 20 * RATE as usize);
            let _ = fs::remove_dir_all(home);
        }
    }

    #[test]
    fn lines_that_wait_for_the_model_are_all_written_once_it_is_back() {
        let home = crate::testing::home("session-lines-wait");
        let is_back = Arc::new(AtomicBool::new(false));
        let is_there = Arc::clone(&is_back);
        let once_back = Box::new(move |_: &[f32]| {
            if is_there.load(Ordering::Acquire) {
                Ok("Hello.".into())
            } else {
                Err(MeetingSpeechError::Reload("not enough memory right now".into()))
            }
        });
        let session = four_lines(&home, None, once_back);
        session.start().unwrap();
        wait_until(|| session.shared.them_audio.seconds() == 20.0);
        is_back.store(true, Ordering::Release);
        session.stop();
        let starts: Vec<f64> = session.transcript().entries().iter().map(|line| line.start).collect();
        assert_eq!(starts, [0.0, 5.0, 10.0, 15.0]);
        let _ = fs::remove_dir_all(home);
    }
}
