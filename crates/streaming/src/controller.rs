//! Threaded live streaming controller connecting mic frames, engine, and output writer.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use skryb_text::StreamingPipeline;

use crate::engine::{AudioSegment, StreamingEngine, StreamingSession, TranscriptionResult};
use crate::error::{Result, StreamingError};
use crate::writer::{StreamingOutputWriter, TextOutputHandler};

/// The box with the caret has this long to say whether it is one for passwords.
const LONGEST_LOOK: Duration = Duration::from_secs(2);

/// Callback invoked once when a live streaming session completes, cancels, or fails.
pub type OnComplete = Box<dyn FnOnce(StreamCompletion) + Send + 'static>;

/// Callback invoked whenever streaming cleanup fires one or more dictionary rules.
pub type OnFired = Arc<dyn Fn(Vec<String>) + Send + Sync>;

type PasswordBoxCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// Outcome delivered to the caller when a live streaming run finishes.
#[derive(Debug)]
pub struct StreamCompletion {
    pub result: Option<TranscriptionResult>,
    pub error: Option<StreamingError>,
    pub audio: Option<AudioSegment>,
    pub secret: bool,
}

/// Audio capture interface driven by `LiveStreamingController`.
pub trait AudioRecorder: Send + Sync {
    /// Starts capturing 16 kHz mono float32 frames and forwarding each to `on_frame`.
    fn start_recording(&self, on_frame: Box<dyn Fn(Vec<f32>) + Send + Sync>) -> Result<()>;

    /// Stops capture and returns the full recorded audio if available.
    fn stop_recording(&self) -> Result<Option<AudioSegment>>;
}

enum WorkerMessage {
    Frame(Vec<f32>),
    Stop,
    Cancel,
}

/// Finds out whether the caret is in a password box, beside whatever goes on meanwhile. The program in front can take its
/// time to answer.
struct Look {
    answer: mpsc::Receiver<bool>,
    until: Instant,
    found: Option<bool>,
}

impl Look {
    fn start(check: Option<&PasswordBoxCheck>) -> Self {
        let (tell, answer) = mpsc::channel();
        let found = check.is_none().then_some(false);
        if let Some(check) = check.cloned() {
            let looking = thread::Builder::new().name("password-box".to_owned()).spawn(move || {
                let _ = tell.send(check());
            });
            if let Err(error) = looking {
                log::warn!("Nobody can look for a password box: {error}");
            }
        }
        Self { answer, until: Instant::now() + LONGEST_LOOK, found }
    }

    /// None while there may still be an answer.
    fn so_far(&mut self) -> Option<bool> {
        let left = self.until.saturating_duration_since(Instant::now());
        if self.found.is_none() {
            self.found = match self.answer.try_recv() {
                Err(mpsc::TryRecvError::Empty) if !left.is_zero() => None,
                answer => Some(answer.unwrap_or(true)),
            };
        }
        self.found
    }

    /// No answer counts as yes: what may be a password is kept nowhere.
    fn wait(&mut self) -> bool {
        let left = self.until.saturating_duration_since(Instant::now());
        *self.found.get_or_insert_with(|| self.answer.recv_timeout(left).unwrap_or(true))
    }
}

struct RecorderStopState {
    stopped: bool,
    audio: Option<AudioSegment>,
}

struct ActiveRun {
    id: u64,
    sender: mpsc::Sender<WorkerMessage>,
    worker: Option<JoinHandle<()>>,
    recorder_state: Arc<Mutex<RecorderStopState>>,
}

/// Orchestrates one live streaming session across recorder, worker thread, and output writer.
pub struct LiveStreamingController {
    recorder: Arc<dyn AudioRecorder>,
    writer: Arc<Mutex<StreamingOutputWriter>>,
    engine: Mutex<Option<Box<dyn StreamingEngine>>>,
    active: Arc<Mutex<Option<ActiveRun>>>,
    active_flag: Arc<AtomicBool>,
    next_run_id: AtomicU64,
    into_password_box: Option<PasswordBoxCheck>,
    on_fired: Option<OnFired>,
}

impl LiveStreamingController {
    /// Creates a controller without a loaded engine yet.
    pub fn new(recorder: Arc<dyn AudioRecorder>, output: Arc<dyn TextOutputHandler>) -> Self {
        Self {
            recorder,
            writer: Arc::new(Mutex::new(StreamingOutputWriter::new(output))),
            engine: Mutex::new(None),
            active: Arc::new(Mutex::new(None)),
            active_flag: Arc::new(AtomicBool::new(false)),
            next_run_id: AtomicU64::new(1),
            into_password_box: None,
            on_fired: None,
        }
    }

    /// Attaches a streaming text cleanup pipeline to the output writer.
    pub fn with_pipeline(self, pipeline: StreamingPipeline) -> Self {
        if let Ok(mut writer) = self.writer.lock() {
            writer.set_pipeline(Some(pipeline));
        }
        self
    }

    /// Configures a callback reporting whether the active caret sits inside a password box.
    pub fn with_password_box_check(mut self, check: PasswordBoxCheck) -> Self {
        self.into_password_box = Some(check);
        self
    }

    /// Configures a callback receiving dictionary rule keys fired while streaming text is cleaned up.
    pub fn with_on_fired(mut self, on_fired: OnFired) -> Self {
        self.on_fired = Some(on_fired);
        self
    }

    /// Installs a streaming engine and disposes any previous engine.
    pub fn set_engine(&self, engine: Option<Box<dyn StreamingEngine>>) {
        let mut slot = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let old = slot.take();
        *slot = engine;
        drop(slot);
        if let Some(mut previous) = old {
            previous.dispose();
        }
    }

    /// Swaps the output destination mid-run without resetting the emitted word count.
    pub fn set_output(&self, output: Arc<dyn TextOutputHandler>) {
        self.writer.lock().unwrap_or_else(|e| e.into_inner()).set_output(output);
    }

    /// Replaces the streaming text cleanup pipeline on the output writer.
    pub fn set_pipeline(&self, pipeline: Option<StreamingPipeline>) {
        self.writer.lock().unwrap_or_else(|e| e.into_inner()).set_pipeline(pipeline);
    }

    /// Whether a streaming engine is currently installed.
    pub fn has_engine(&self) -> bool {
        self.engine.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// Whether a live streaming session is currently active.
    pub fn is_active(&self) -> bool {
        self.active_flag.load(Ordering::Acquire)
    }

    /// Starts recording and streaming frames to the worker; double-start is a no-op.
    pub fn start(&self, on_complete: OnComplete) -> Result<()> {
        let stale_handle = {
            let mut active_guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
            if self.active_flag.load(Ordering::Acquire) {
                return Ok(());
            }
            active_guard.take().and_then(|mut run| run.worker.take())
        };
        if let Some(handle) = stale_handle
            && handle.thread().id() != thread::current().id()
        {
            let _ = handle.join();
        }

        let mut active_guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if self.active_flag.load(Ordering::Acquire) {
            return Ok(());
        }

        let session = {
            let engine_guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
            let engine = engine_guard
                .as_ref()
                .ok_or_else(|| StreamingError::NotLoaded("no streaming engine loaded".to_owned()))?;
            engine.start_session()?
        };

        self.writer.lock().unwrap_or_else(|e| e.into_inner()).reset();

        let (tx, rx) = mpsc::channel::<WorkerMessage>();
        let frame_tx = tx.clone();
        // Start recording before spawning the worker so a mic failure leaves nothing running.
        self.recorder.start_recording(Box::new(move |frame| {
            let _ = frame_tx.send(WorkerMessage::Frame(frame));
        }))?;

        let run_id = self.next_run_id.fetch_add(1, Ordering::Relaxed);
        let recorder_state = Arc::new(Mutex::new(RecorderStopState { stopped: false, audio: None }));
        let active_slot = Arc::clone(&self.active);
        let active_flag = Arc::clone(&self.active_flag);
        let writer = Arc::clone(&self.writer);
        let recorder = Arc::clone(&self.recorder);
        let password_check = self.into_password_box.clone();
        let on_fired = self.on_fired.clone();
        let worker_recorder_state = Arc::clone(&recorder_state);

        active_flag.store(true, Ordering::Release);
        let worker = thread::Builder::new()
            .name("stream-worker".to_owned())
            .spawn(move || {
                run_worker(
                    run_id,
                    session,
                    rx,
                    writer,
                    recorder,
                    worker_recorder_state,
                    active_slot,
                    active_flag,
                    password_check,
                    on_fired,
                    on_complete,
                );
            })
            .map_err(|err| {
                self.active_flag.store(false, Ordering::Release);
                let _ = self.recorder.stop_recording();
                StreamingError::Io(err)
            })?;

        *active_guard = Some(ActiveRun { id: run_id, sender: tx, worker: Some(worker), recorder_state });
        Ok(())
    }

    /// Stops capture, finalizes the streaming session, and blocks until completion finishes.
    pub fn stop(&self) {
        self.finish(WorkerMessage::Stop);
    }

    /// Stops capture without finalizing and blocks until the worker exits.
    pub fn cancel(&self) {
        self.finish(WorkerMessage::Cancel);
    }

    fn finish(&self, signal: WorkerMessage) {
        let run = {
            let mut active_guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
            active_guard.take()
        };
        let Some(mut run) = run else {
            return;
        };

        // Stop the recorder before enqueueing the sentinel so no late frame lands after it.
        stop_recorder_once(&*self.recorder, &run.recorder_state);
        let _ = run.sender.send(signal);
        if let Some(handle) = run.worker.take()
            && handle.thread().id() != thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

fn stop_recorder_once(recorder: &dyn AudioRecorder, state: &Mutex<RecorderStopState>) {
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.stopped {
        guard.stopped = true;
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recorder.stop_recording())) {
            Ok(Ok(audio)) => guard.audio = audio,
            Ok(Err(_)) => log::debug!("recorder stop during stream shutdown failed"),
            Err(_) => log::error!("recorder stop during stream shutdown panicked"),
        }
    }
}

fn panic_message(panic: Box<dyn std::any::Any + Send>) -> String {
    panic
        .downcast_ref::<&str>()
        .copied()
        .map(str::to_owned)
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "streaming worker panicked".to_owned())
}

#[allow(clippy::too_many_arguments)]
fn run_worker(
    run_id: u64,
    mut session: Box<dyn StreamingSession>,
    rx: mpsc::Receiver<WorkerMessage>,
    writer: Arc<Mutex<StreamingOutputWriter>>,
    recorder: Arc<dyn AudioRecorder>,
    recorder_state: Arc<Mutex<RecorderStopState>>,
    active_slot: Arc<Mutex<Option<ActiveRun>>>,
    active_flag: Arc<AtomicBool>,
    password_check: Option<PasswordBoxCheck>,
    on_fired: Option<OnFired>,
    on_complete: OnComplete,
) {
    let mut look = Look::start(password_check.as_ref());
    let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        consume_until_sentinel(&mut *session, &rx, &writer, &mut look, on_fired.as_ref())
    })) {
        Ok(res) => res,
        Err(panic) => Err(StreamingError::Engine(panic_message(panic))),
    };

    let (result, error) = match outcome {
        Ok(res) => (res, None),
        Err(err) => {
            log::error!("streaming worker failed: {err}");
            stop_recorder_once(&*recorder, &recorder_state);
            (None, Some(err))
        }
    };

    // Nothing is kept of a run that was cancelled or heard nothing, so nobody waits to learn what box it was in.
    let came_to_nothing = result.is_none() && error.is_none();
    let secret = came_to_nothing || look.wait() || Look::start(password_check.as_ref()).wait();
    let audio = recorder_state.lock().unwrap_or_else(|e| e.into_inner()).audio.take();

    // Detach this run before invoking on_complete so re-entrant start/stop/cancel never deadlocks.
    {
        let mut guard = active_slot.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_some_and(|run| run.id == run_id) {
            let _ = guard.take();
        }
    }
    active_flag.store(false, Ordering::Release);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        on_complete(StreamCompletion { result, error, audio, secret });
    }));
}

fn consume_until_sentinel(
    session: &mut dyn StreamingSession,
    rx: &mpsc::Receiver<WorkerMessage>,
    writer: &Arc<Mutex<StreamingOutputWriter>>,
    look: &mut Look,
    on_fired: Option<&OnFired>,
) -> Result<Option<TranscriptionResult>> {
    let emit_and_record = |text: &str, is_secret: bool| {
        let emitted = {
            let mut writer = writer.lock().unwrap_or_else(|e| e.into_inner());
            writer.set_secret(is_secret);
            writer.emit(text)
        };
        if let (Some(cb), Some(processed)) = (on_fired, emitted)
            && !processed.rules_fired.is_empty()
        {
            cb(processed.rules_fired);
        }
    };
    let mut heard = false;
    while let Ok(message) = rx.recv() {
        match message {
            WorkerMessage::Frame(frame) => {
                heard = true;
                let update = session.feed(&frame)?;
                // The first words wait until it is known what box they go into. The next update has them again.
                if let Some(is_secret) = look.so_far() {
                    emit_and_record(&update.committed_text, is_secret);
                }
            }
            WorkerMessage::Stop => break,
            WorkerMessage::Cancel => return Ok(None),
        }
    }
    if !heard {
        return Ok(None);
    }
    let result = session.finalize()?;
    emit_and_record(&result.text, look.wait());
    Ok(Some(result))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Condvar, Mutex};
    use std::time::{Duration, Instant};

    use crate::engine::StreamingUpdate;

    use super::*;

    const LONGEST_WAIT: Duration = Duration::from_secs(5);

    type FrameCallback = Box<dyn Fn(Vec<f32>) + Send + Sync>;

    struct FakeRecorder {
        on_frame: Mutex<Option<FrameCallback>>,
        start_calls: Mutex<usize>,
        stop_calls: Mutex<usize>,
        audio: Mutex<Option<AudioSegment>>,
        fail_start: Mutex<Option<String>>,
    }

    impl FakeRecorder {
        fn new() -> Self {
            Self {
                on_frame: Mutex::new(None),
                start_calls: Mutex::new(0),
                stop_calls: Mutex::new(0),
                audio: Mutex::new(None),
                fail_start: Mutex::new(None),
            }
        }

        fn will_return(&self, audio: AudioSegment) {
            *self.audio.lock().unwrap() = Some(audio);
        }

        fn will_fail_start(&self, msg: Option<&str>) {
            *self.fail_start.lock().unwrap() = msg.map(str::to_owned);
        }

        fn push_frame(&self, frame: Vec<f32>) {
            if let Some(cb) = self.on_frame.lock().unwrap().as_ref() {
                cb(frame);
            }
        }

        fn start_calls(&self) -> usize {
            *self.start_calls.lock().unwrap()
        }

        fn stop_calls(&self) -> usize {
            *self.stop_calls.lock().unwrap()
        }
    }

    impl AudioRecorder for FakeRecorder {
        fn start_recording(&self, on_frame: FrameCallback) -> Result<()> {
            if let Some(msg) = self.fail_start.lock().unwrap().clone() {
                return Err(StreamingError::Audio(msg));
            }
            *self.start_calls.lock().unwrap() += 1;
            *self.on_frame.lock().unwrap() = Some(on_frame);
            Ok(())
        }

        fn stop_recording(&self) -> Result<Option<AudioSegment>> {
            *self.stop_calls.lock().unwrap() += 1;
            *self.on_frame.lock().unwrap() = None;
            Ok(self.audio.lock().unwrap().clone())
        }
    }

    #[derive(Default)]
    struct FakeOutput {
        outputs: Mutex<Vec<String>>,
        secrets: Mutex<Vec<bool>>,
    }

    impl FakeOutput {
        fn outputs(&self) -> Vec<String> {
            self.outputs.lock().unwrap().clone()
        }

        fn secrets(&self) -> Vec<bool> {
            self.secrets.lock().unwrap().clone()
        }

        fn joined(&self) -> String {
            self.outputs().concat()
        }
    }

    impl TextOutputHandler for FakeOutput {
        fn output(&self, text: &str) {
            self.outputs.lock().unwrap().push(text.to_owned());
        }

        fn output_with_secret(&self, text: &str, secret: bool) {
            self.secrets.lock().unwrap().push(secret);
            self.output(text);
        }
    }

    struct FakeSession {
        committed: Vec<String>,
        final_text: String,
        feed_error_at: Option<usize>,
        finalize_error: Option<String>,
        calls: usize,
    }

    impl StreamingSession for FakeSession {
        fn feed(&mut self, _chunk: &[f32]) -> Result<StreamingUpdate> {
            self.calls += 1;
            if self.feed_error_at == Some(self.calls) {
                return Err(StreamingError::Engine("feed boom".to_owned()));
            }
            let idx = (self.calls - 1).min(self.committed.len().saturating_sub(1));
            let committed = self.committed.get(idx).cloned().unwrap_or_default();
            Ok(StreamingUpdate::new(committed, "", false))
        }

        fn finalize(&mut self) -> Result<TranscriptionResult> {
            if let Some(msg) = &self.finalize_error {
                return Err(StreamingError::Engine(msg.clone()));
            }
            Ok(TranscriptionResult::new(&self.final_text, "en", 0.0, 0.0))
        }
    }

    struct FakeEngine {
        make_session: Box<dyn Fn() -> Box<dyn StreamingSession> + Send + Sync>,
        disposed: Arc<AtomicBool>,
    }

    impl FakeEngine {
        fn scripted(committed: Vec<&str>, final_text: &str) -> (Box<dyn StreamingEngine>, Arc<AtomicBool>) {
            let committed: Vec<String> = committed.into_iter().map(str::to_owned).collect();
            let final_text = final_text.to_owned();
            let disposed = Arc::new(AtomicBool::new(false));
            let engine = Self {
                make_session: Box::new(move || {
                    Box::new(FakeSession {
                        committed: committed.clone(),
                        final_text: final_text.clone(),
                        feed_error_at: None,
                        finalize_error: None,
                        calls: 0,
                    })
                }),
                disposed: Arc::clone(&disposed),
            };
            (Box::new(engine), disposed)
        }
    }

    impl StreamingEngine for FakeEngine {
        fn load_model(&mut self) -> Result<()> {
            Ok(())
        }

        fn is_model_loaded(&self) -> bool {
            true
        }

        fn start_session(&self) -> Result<Box<dyn StreamingSession>> {
            Ok((self.make_session)())
        }

        fn dispose(&mut self) {
            self.disposed.store(true, Ordering::SeqCst);
        }
    }

    fn frame() -> Vec<f32> {
        vec![0.0; 10]
    }

    #[test]
    fn emits_committed_deltas_and_completes() {
        let recorder = Arc::new(FakeRecorder::new());
        let output = Arc::new(FakeOutput::default());
        let controller = LiveStreamingController::new(recorder.clone(), output.clone());
        let (engine, _) = FakeEngine::scripted(vec!["", "hello", "hello world"], "hello world done");
        controller.set_engine(Some(engine));

        let audio = AudioSegment::new(vec![0.0; 30], 16_000);
        recorder.will_return(audio.clone());
        let completions = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&completions);

        controller.start(Box::new(move |c| sink.lock().unwrap().push(c))).unwrap();
        for _ in 0..3 {
            recorder.push_frame(frame());
        }
        controller.stop();

        assert_eq!(output.joined(), "hello world done");
        let list = completions.lock().unwrap();
        assert_eq!(list.len(), 1);
        assert!(list[0].error.is_none());
        assert_eq!(list[0].result.as_ref().unwrap().text, "hello world done");
        assert_eq!(list[0].audio, Some(audio));
        assert_eq!(recorder.stop_calls(), 1);
        assert!(!controller.is_active());
    }

    #[test]
    fn pastes_final_word_when_finalize_repunctuates_earlier_word() {
        let recorder = Arc::new(FakeRecorder::new());
        let output = Arc::new(FakeOutput::default());
        let controller = LiveStreamingController::new(recorder.clone(), output.clone());
        let (engine, _) =
            FakeEngine::scripted(vec!["Testing", "Testing one", "Testing one two,"], "Testing. one two, three.");
        controller.set_engine(Some(engine));

        controller.start(Box::new(|_| {})).unwrap();
        for _ in 0..3 {
            recorder.push_frame(frame());
        }
        controller.stop();

        assert!(output.joined().contains("three."));
    }

    #[test]
    fn tracks_active_state_and_treats_double_start_as_noop() {
        let recorder = Arc::new(FakeRecorder::new());
        let output = Arc::new(FakeOutput::default());
        let controller = LiveStreamingController::new(recorder.clone(), output);
        let (engine, _) = FakeEngine::scripted(vec!["x"], "x");
        controller.set_engine(Some(engine));

        controller.start(Box::new(|_| {})).unwrap();
        assert!(controller.is_active());
        controller.start(Box::new(|_| {})).unwrap();
        assert_eq!(recorder.start_calls(), 1);

        controller.stop();
        assert!(!controller.is_active());
    }

    #[test]
    fn feed_error_completes_with_error_and_stops_recorder() {
        let recorder = Arc::new(FakeRecorder::new());
        let audio = AudioSegment::new(vec![0.5; 16], 16_000);
        recorder.will_return(audio.clone());
        let output = Arc::new(FakeOutput::default());
        let controller = LiveStreamingController::new(recorder.clone(), output);
        let engine = FakeEngine {
            make_session: Box::new(|| {
                Box::new(FakeSession {
                    committed: vec!["a".into(), "b".into()],
                    final_text: "final".into(),
                    feed_error_at: Some(2),
                    finalize_error: None,
                    calls: 0,
                })
            }),
            disposed: Arc::new(AtomicBool::new(false)),
        };
        controller.set_engine(Some(Box::new(engine)));

        let done = Arc::new((Mutex::new(None::<StreamCompletion>), Condvar::new()));
        let done_cb = Arc::clone(&done);
        controller
            .start(Box::new(move |completion| {
                let (lock, cv) = &*done_cb;
                *lock.lock().unwrap() = Some(completion);
                cv.notify_all();
            }))
            .unwrap();

        recorder.push_frame(frame());
        recorder.push_frame(frame());

        let (lock, cv) = &*done;
        let guard =
            cv.wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(3), |slot| slot.is_none()).unwrap().0;
        let completion = guard.as_ref().expect("worker should report error");
        assert!(completion.error.is_some());
        assert!(completion.result.is_none());
        assert_eq!(completion.audio, Some(audio));
        assert_eq!(recorder.stop_calls(), 1);
        assert!(!controller.is_active());
    }

    #[test]
    fn finalize_error_completes_with_error() {
        let recorder = Arc::new(FakeRecorder::new());
        let output = Arc::new(FakeOutput::default());
        let controller = LiveStreamingController::new(recorder.clone(), output);
        let engine = FakeEngine {
            make_session: Box::new(|| {
                Box::new(FakeSession {
                    committed: vec!["a".into()],
                    final_text: "final".into(),
                    feed_error_at: None,
                    finalize_error: Some("fin boom".into()),
                    calls: 0,
                })
            }),
            disposed: Arc::new(AtomicBool::new(false)),
        };
        controller.set_engine(Some(Box::new(engine)));

        let completion = Arc::new(Mutex::new(None));
        let sink = Arc::clone(&completion);
        controller.start(Box::new(move |c| *sink.lock().unwrap() = Some(c))).unwrap();
        recorder.push_frame(frame());
        controller.stop();

        let guard = completion.lock().unwrap();
        let c = guard.as_ref().unwrap();
        assert!(c.result.is_none());
        assert!(c.error.is_some());
        assert!(!controller.is_active());
    }

    #[test]
    fn mic_open_failure_does_not_block_next_start() {
        let recorder = Arc::new(FakeRecorder::new());
        let output = Arc::new(FakeOutput::default());
        let looks = Arc::new(AtomicUsize::new(0));
        let counting = Arc::clone(&looks);
        let controller = LiveStreamingController::new(recorder.clone(), output.clone()).with_password_box_check(
            Arc::new(move || {
                counting.fetch_add(1, Ordering::SeqCst);
                false
            }),
        );
        let (engine, _) = FakeEngine::scripted(vec!["hello"], "hello Zoë");
        controller.set_engine(Some(engine));

        recorder.will_fail_start(Some("Device unavailable"));
        assert!(controller.start(Box::new(|_| {})).is_err());
        assert!(!controller.is_active());
        assert_eq!(looks.load(Ordering::SeqCst), 0, "the error comes at once");

        recorder.will_fail_start(None);
        let count = Arc::new(Mutex::new(0usize));
        let count_cb = Arc::clone(&count);
        controller.start(Box::new(move |_| *count_cb.lock().unwrap() += 1)).unwrap();
        recorder.push_frame(frame());
        controller.stop();

        assert_eq!(output.joined(), "hello Zoë");
        assert_eq!(*count.lock().unwrap(), 1);
    }

    #[test]
    fn engine_slot_disposes_previous_and_rejects_start_when_empty() {
        let recorder = Arc::new(FakeRecorder::new());
        let output = Arc::new(FakeOutput::default());
        let controller = LiveStreamingController::new(recorder, output);

        let err = controller.start(Box::new(|_| {})).unwrap_err();
        assert!(err.to_string().contains("no streaming engine"));

        let (first, first_disposed) = FakeEngine::scripted(vec!["x"], "x");
        let (second, second_disposed) = FakeEngine::scripted(vec!["y"], "y");
        controller.set_engine(Some(first));
        controller.set_engine(Some(second));
        assert!(first_disposed.load(Ordering::SeqCst));
        assert!(controller.has_engine());

        controller.set_engine(None);
        assert!(second_disposed.load(Ordering::SeqCst));
        assert!(!controller.has_engine());
    }

    #[test]
    fn swapping_output_mid_run_only_pastes_new_words() {
        struct Gate {
            reached: (Mutex<bool>, Condvar),
            proceed: (Mutex<bool>, Condvar),
        }

        struct PausedSession {
            feeds: usize,
            gate: Arc<Gate>,
        }

        impl StreamingSession for PausedSession {
            fn feed(&mut self, _chunk: &[f32]) -> Result<StreamingUpdate> {
                self.feeds += 1;
                if self.feeds == 2 {
                    let (lock, cv) = &self.gate.reached;
                    *lock.lock().unwrap() = true;
                    cv.notify_all();
                    let (lock, cv) = &self.gate.proceed;
                    let _ = cv.wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(5), |go| !*go).unwrap();
                }
                let text = if self.feeds == 1 { "hello" } else { "hello world" };
                Ok(StreamingUpdate::new(text, "", false))
            }

            fn finalize(&mut self) -> Result<TranscriptionResult> {
                Ok(TranscriptionResult::new("hello world", "en", 0.0, 0.0))
            }
        }

        let gate = Arc::new(Gate {
            reached: (Mutex::new(false), Condvar::new()),
            proceed: (Mutex::new(false), Condvar::new()),
        });
        let gate_for_engine = Arc::clone(&gate);
        let engine = FakeEngine {
            make_session: Box::new(move || Box::new(PausedSession { feeds: 0, gate: Arc::clone(&gate_for_engine) })),
            disposed: Arc::new(AtomicBool::new(false)),
        };

        let recorder = Arc::new(FakeRecorder::new());
        let first = Arc::new(FakeOutput::default());
        let second = Arc::new(FakeOutput::default());
        let controller = LiveStreamingController::new(recorder.clone(), first.clone());
        controller.set_engine(Some(Box::new(engine)));

        controller.start(Box::new(|_| {})).unwrap();
        recorder.push_frame(frame());
        recorder.push_frame(frame());

        let (lock, cv) = &gate.reached;
        let reached = cv.wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(5), |r| !*r).unwrap().0;
        assert!(*reached);

        controller.set_output(second.clone());
        {
            let (lock, cv) = &gate.proceed;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
        controller.stop();

        assert_eq!(first.outputs(), vec!["hello"]);
        assert_eq!(second.outputs(), vec![" world"]);
    }

    #[test]
    fn password_box_still_types_words_and_checks_only_at_start_and_end() {
        for (start_pw, end_pw, expected_secret) in
            [(true, true, true), (true, false, true), (false, true, true), (false, false, false)]
        {
            let in_pw = Arc::new(AtomicBool::new(start_pw));
            let check_calls = Arc::new(AtomicUsize::new(0));
            let in_pw_cb = Arc::clone(&in_pw);
            let calls_cb = Arc::clone(&check_calls);
            let (tell, looked) = mpsc::channel();
            let recorder = Arc::new(FakeRecorder::new());
            let output = Arc::new(FakeOutput::default());
            let controller = LiveStreamingController::new(recorder.clone(), output.clone()).with_password_box_check(
                Arc::new(move || {
                    calls_cb.fetch_add(1, Ordering::SeqCst);
                    let is_in_one = in_pw_cb.load(Ordering::SeqCst);
                    let _ = tell.send(());
                    is_in_one
                }),
            );
            let (engine, _) = FakeEngine::scripted(
                vec!["correct", "correct horse", "correct horse", "correct horse"],
                "correct horse battery",
            );
            controller.set_engine(Some(engine));

            let completion = Arc::new(Mutex::new(None));
            let sink = Arc::clone(&completion);
            controller.start(Box::new(move |c| *sink.lock().unwrap() = Some(c))).unwrap();
            looked.recv_timeout(LONGEST_WAIT).expect("the look at the start");
            in_pw.store(end_pw, Ordering::SeqCst);
            for _ in 0..4 {
                recorder.push_frame(frame());
            }
            controller.stop();

            let guard = completion.lock().unwrap();
            let c = guard.as_ref().unwrap();
            assert_eq!(c.secret, expected_secret);
            assert_eq!(output.joined(), "correct horse battery");
            assert_eq!(check_calls.load(Ordering::SeqCst), if start_pw { 1 } else { 2 });
            assert!(output.secrets().iter().all(|&s| s == start_pw));
        }
    }

    /// Live text into a program that says what box the caret is in only when it is told to.
    struct SlowProgram {
        recorder: Arc<FakeRecorder>,
        output: Arc<FakeOutput>,
        controller: LiveStreamingController,
        /// How often the microphone was open already when the program was asked.
        asked: mpsc::Receiver<usize>,
        answer: mpsc::Sender<bool>,
        /// Told whenever the model has read something.
        read: mpsc::Receiver<()>,
        ended: mpsc::Receiver<StreamCompletion>,
        ends: mpsc::Sender<StreamCompletion>,
    }

    impl SlowProgram {
        fn new(model_fails: bool) -> Self {
            struct Password(mpsc::Sender<()>, bool);
            impl StreamingSession for Password {
                fn feed(&mut self, _: &[f32]) -> Result<StreamingUpdate> {
                    let _ = self.0.send(());
                    if self.1 {
                        return Err(StreamingError::Engine("feed boom".to_owned()));
                    }
                    Ok(StreamingUpdate::new("correct horse", "", false))
                }

                fn finalize(&mut self) -> Result<TranscriptionResult> {
                    let _ = self.0.send(());
                    Ok(TranscriptionResult::new("correct horse battery", "en", 0.0, 0.0))
                }
            }

            let (recorder, output) = (Arc::new(FakeRecorder::new()), Arc::new(FakeOutput::default()));
            let (ask, asked) = mpsc::channel();
            let (answer, answers) = mpsc::channel();
            let (tell, read) = mpsc::channel();
            let (ends, ended) = mpsc::channel();
            let (microphone, answers) = (Arc::clone(&recorder), Mutex::new(answers));
            let controller = LiveStreamingController::new(recorder.clone(), output.clone()).with_password_box_check(
                Arc::new(move || {
                    let _ = ask.send(microphone.start_calls());
                    answers.lock().unwrap().recv_timeout(LONGEST_WAIT).unwrap_or(false)
                }),
            );
            controller.set_engine(Some(Box::new(FakeEngine {
                make_session: Box::new(move || Box::new(Password(tell.clone(), model_fails))),
                disposed: Arc::default(),
            })));
            Self { recorder, output, controller, asked, answer, read, ended, ends }
        }

        /// Starts, and talks until the model has words that could be typed.
        fn talk(&self) {
            let ends = self.ends.clone();
            self.controller.start(Box::new(move |completion| drop(ends.send(completion)))).unwrap();
            for _ in 0..2 {
                self.recorder.push_frame(frame());
                self.read.recv_timeout(LONGEST_WAIT).expect("the model reads while the program is asked");
            }
        }

        fn completion(&self) -> StreamCompletion {
            self.ended.recv_timeout(LONGEST_WAIT).expect("it ends")
        }
    }

    #[test]
    fn the_microphone_opens_before_the_look_for_a_password_box_and_the_first_words_wait_for_it() {
        for is_secret in [true, false] {
            let slow = SlowProgram::new(false);
            slow.talk();
            assert_eq!(slow.asked.recv_timeout(LONGEST_WAIT), Ok(1), "the microphone comes first");
            assert_eq!(slow.output.outputs(), Vec::<String>::new());

            slow.answer.send(is_secret).unwrap();
            let latest = Instant::now() + LONGEST_WAIT;
            while slow.output.outputs().is_empty() {
                assert!(Instant::now() < latest, "the words that waited are never typed");
                slow.recorder.push_frame(frame());
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(slow.output.outputs(), ["correct horse"]);

            slow.answer.send(false).unwrap();
            slow.controller.stop();
            assert_eq!(slow.output.joined(), "correct horse battery");
            assert_eq!(slow.output.secrets(), [is_secret; 2]);
            assert_eq!(slow.completion().secret, is_secret);
        }
    }

    #[test]
    fn a_dictation_stopped_before_it_is_known_what_box_it_goes_into_waits_with_all_its_words() {
        for is_secret in [true, false] {
            let slow = SlowProgram::new(false);
            slow.talk();
            thread::scope(|scope| {
                scope.spawn(|| slow.controller.stop());
                slow.read.recv_timeout(LONGEST_WAIT).expect("the model reads the rest");
                assert!(slow.ended.recv_timeout(Duration::from_millis(50)).is_err());
                assert_eq!(slow.output.outputs(), Vec::<String>::new());
                slow.answer.send(is_secret).unwrap();
                slow.answer.send(false).unwrap();
            });
            assert_eq!(slow.output.outputs(), ["correct horse battery"]);
            assert_eq!(slow.output.secrets(), [is_secret]);
            assert_eq!(slow.completion().secret, is_secret);
        }
    }

    #[test]
    fn a_program_that_never_says_what_box_it_is_counts_as_a_password_box() {
        let slow = SlowProgram::new(false);
        slow.talk();
        slow.controller.stop();
        assert_eq!(slow.output.outputs(), ["correct horse battery"]);
        assert_eq!(slow.output.secrets(), [true]);
        assert!(slow.completion().secret);
    }

    #[test]
    fn nothing_is_typed_of_a_dictation_cancelled_before_it_is_known_what_box_it_goes_into() {
        let slow = SlowProgram::new(false);
        slow.talk();
        let cancelling = Instant::now();
        slow.controller.cancel();
        assert!(cancelling.elapsed() < Duration::from_secs(1), "it waited for the program");
        let cancelled = slow.completion();
        assert!(cancelled.result.is_none() && cancelled.error.is_none() && cancelled.secret);

        // The answer for the one before comes while the next one goes on, and says nothing about that.
        slow.talk();
        slow.answer.send(false).unwrap();
        slow.answer.send(true).unwrap();
        slow.controller.stop();
        assert_eq!(slow.output.outputs().concat(), "correct horse battery");
        assert!(slow.output.secrets().iter().all(|&secret| secret));
        assert!(slow.completion().secret);
    }

    #[test]
    fn a_model_that_fails_before_it_is_known_what_box_the_words_go_into_keeps_the_mark() {
        for is_secret in [true, false] {
            let slow = SlowProgram::new(true);
            let ends = slow.ends.clone();
            slow.controller.start(Box::new(move |completion| drop(ends.send(completion)))).unwrap();
            slow.recorder.push_frame(frame());
            slow.read.recv_timeout(LONGEST_WAIT).expect("the model fails");
            assert!(slow.ended.recv_timeout(Duration::from_millis(50)).is_err(), "nobody knows yet what may be kept");
            slow.answer.send(is_secret).unwrap();
            slow.answer.send(false).unwrap();
            let failed = slow.completion();
            assert!(failed.error.is_some());
            assert_eq!(failed.secret, is_secret);
            assert_eq!(slow.output.outputs(), Vec::<String>::new());
        }
    }

    #[test]
    fn reentrant_start_stop_and_cancel_inside_on_complete_do_not_deadlock() {
        let recorder = Arc::new(FakeRecorder::new());
        let output = Arc::new(FakeOutput::default());
        let controller = Arc::new(LiveStreamingController::new(recorder.clone(), output.clone()));
        let (engine, _) = FakeEngine::scripted(vec!["first"], "first");
        controller.set_engine(Some(engine));

        let second_started = Arc::new((Mutex::new(false), Condvar::new()));
        let second_started_cb = Arc::clone(&second_started);
        let controller_cb = Arc::clone(&controller);

        controller
            .start(Box::new(move |_| {
                controller_cb.stop();
                controller_cb.cancel();
                controller_cb.start(Box::new(|_| {})).unwrap();
                let (lock, cv) = &*second_started_cb;
                *lock.lock().unwrap() = true;
                cv.notify_all();
            }))
            .unwrap();
        recorder.push_frame(frame());
        controller.stop();

        let (lock, cv) = &*second_started;
        let started = cv.wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(3), |s| !*s).unwrap().0;
        assert!(*started);
        assert!(controller.is_active());
        recorder.push_frame(frame());
        controller.stop();
        assert!(!controller.is_active());
        assert_eq!(output.outputs(), vec!["first", "first"]);
    }

    #[test]
    fn cancel_stops_cleanly_without_finalizing() {
        let recorder = Arc::new(FakeRecorder::new());
        let output = Arc::new(FakeOutput::default());
        let controller = LiveStreamingController::new(recorder.clone(), output);
        let engine = FakeEngine {
            make_session: Box::new(|| {
                Box::new(FakeSession {
                    committed: vec!["partial".into()],
                    final_text: "should not finalize".into(),
                    feed_error_at: None,
                    finalize_error: Some("finalize must not run on cancel".into()),
                    calls: 0,
                })
            }),
            disposed: Arc::new(AtomicBool::new(false)),
        };
        controller.set_engine(Some(Box::new(engine)));

        let completion = Arc::new(Mutex::new(None));
        let sink = Arc::clone(&completion);
        controller.start(Box::new(move |c| *sink.lock().unwrap() = Some(c))).unwrap();
        recorder.push_frame(frame());
        controller.cancel();

        let guard = completion.lock().unwrap();
        let c = guard.as_ref().unwrap();
        assert!(c.result.is_none());
        assert!(c.error.is_none());
        assert!(!controller.is_active());
    }

    #[test]
    fn reentrant_restart_inside_mid_run_error_callback_does_not_deadlock() {
        let recorder = Arc::new(FakeRecorder::new());
        let output = Arc::new(FakeOutput::default());
        let controller = Arc::new(LiveStreamingController::new(recorder.clone(), output.clone()));
        let attempt = Arc::new(AtomicUsize::new(0));
        let attempt_for_engine = Arc::clone(&attempt);
        let engine = FakeEngine {
            make_session: Box::new(move || {
                let n = attempt_for_engine.fetch_add(1, Ordering::SeqCst);
                Box::new(FakeSession {
                    committed: vec!["ok".into()],
                    final_text: "ok".into(),
                    feed_error_at: if n == 0 { Some(1) } else { None },
                    finalize_error: None,
                    calls: 0,
                })
            }),
            disposed: Arc::new(AtomicBool::new(false)),
        };
        controller.set_engine(Some(Box::new(engine)));

        let restarted = Arc::new((Mutex::new(false), Condvar::new()));
        let restarted_cb = Arc::clone(&restarted);
        let ctrl_cb = Arc::clone(&controller);
        controller
            .start(Box::new(move |c| {
                assert!(c.error.is_some());
                ctrl_cb.stop();
                ctrl_cb.start(Box::new(|_| {})).unwrap();
                let (lock, cv) = &*restarted_cb;
                *lock.lock().unwrap() = true;
                cv.notify_all();
            }))
            .unwrap();
        recorder.push_frame(frame());

        let (lock, cv) = &*restarted;
        let ok = cv.wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(3), |r| !*r).unwrap().0;
        assert!(*ok);
        assert!(controller.is_active());
        recorder.push_frame(frame());
        controller.stop();
        assert_eq!(output.joined(), "ok");
    }

    #[test]
    fn concurrent_stop_and_feed_error_never_drops_recorded_audio() {
        struct SlowStopRecorder {
            on_frame: Mutex<Option<FrameCallback>>,
            stop_calls: AtomicUsize,
            audio: AudioSegment,
        }

        impl AudioRecorder for SlowStopRecorder {
            fn start_recording(&self, on_frame: FrameCallback) -> Result<()> {
                *self.on_frame.lock().unwrap() = Some(on_frame);
                Ok(())
            }

            fn stop_recording(&self) -> Result<Option<AudioSegment>> {
                self.stop_calls.fetch_add(1, Ordering::SeqCst);
                thread::sleep(Duration::from_millis(25));
                *self.on_frame.lock().unwrap() = None;
                Ok(Some(self.audio.clone()))
            }
        }

        let audio = AudioSegment::new(vec![0.25; 64], 16_000);
        let recorder = Arc::new(SlowStopRecorder {
            on_frame: Mutex::new(None),
            stop_calls: AtomicUsize::new(0),
            audio: audio.clone(),
        });
        let output = Arc::new(FakeOutput::default());
        let controller = LiveStreamingController::new(recorder.clone(), output);
        let engine = FakeEngine {
            make_session: Box::new(|| {
                Box::new(FakeSession {
                    committed: vec!["a".into()],
                    final_text: "a".into(),
                    feed_error_at: Some(1),
                    finalize_error: None,
                    calls: 0,
                })
            }),
            disposed: Arc::new(AtomicBool::new(false)),
        };
        controller.set_engine(Some(Box::new(engine)));

        let completion = Arc::new(Mutex::new(None::<StreamCompletion>));
        let sink = Arc::clone(&completion);
        controller.start(Box::new(move |c| *sink.lock().unwrap() = Some(c))).unwrap();
        if let Some(cb) = recorder.on_frame.lock().unwrap().as_ref() {
            cb(frame());
        }
        controller.stop();

        let guard = completion.lock().unwrap();
        let c = guard.as_ref().unwrap();
        assert_eq!(c.audio, Some(audio));
        assert_eq!(recorder.stop_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn streaming_rule_counts_callback_receives_fired_rules() {
        let recorder = Arc::new(FakeRecorder::new());
        let output = Arc::new(FakeOutput::default());
        let fired_log = Arc::new(Mutex::new(Vec::<String>::new()));
        let fired_sink = Arc::clone(&fired_log);
        let dict = serde_json::json!({
            "version": 2,
            "options": {"clean_up": true},
            "rules": [{"type": "literal", "spoken": ["skribe"], "replacement": "Skryb"}]
        });
        let people = serde_json::json!({"version": 1, "entries": []});
        let pipeline = skryb_text::Pipeline::new(&dict, &people).streaming();
        let controller = LiveStreamingController::new(recorder.clone(), output.clone())
            .with_pipeline(pipeline)
            .with_on_fired(Arc::new(move |keys| fired_sink.lock().unwrap().extend(keys)));
        controller.set_engine(Some(Box::new(FakeEngine {
            make_session: Box::new(|| {
                Box::new(FakeSession {
                    committed: vec!["use skribe".into()],
                    final_text: "use skribe now".into(),
                    feed_error_at: None,
                    finalize_error: None,
                    calls: 0,
                })
            }),
            disposed: Arc::new(AtomicBool::new(false)),
        })));

        controller.start(Box::new(|_| {})).unwrap();
        recorder.push_frame(frame());
        controller.stop();

        assert!(output.joined().contains("Skryb"));
        assert_eq!(fired_log.lock().unwrap().len(), 1);
    }

    #[test]
    fn worker_panic_stops_recorder_keeps_audio_and_allows_next_session() {
        struct PanicSession {
            panic_on_feed: bool,
            panic_on_finalize: bool,
        }
        impl StreamingSession for PanicSession {
            fn feed(&mut self, _audio: &[f32]) -> Result<StreamingUpdate> {
                if self.panic_on_feed {
                    panic!("simulated streaming feed panic");
                }
                Ok(StreamingUpdate::new("before panic", "", false))
            }
            fn finalize(&mut self) -> Result<TranscriptionResult> {
                if self.panic_on_finalize {
                    panic!("simulated streaming finalize panic");
                }
                Ok(TranscriptionResult::new("recovered", "en", 1.0, 0.05))
            }
        }

        let audio = AudioSegment::new(vec![0.25; 128], 16_000);
        let recorder = Arc::new(FakeRecorder::new());
        recorder.will_return(audio.clone());
        let output = Arc::new(FakeOutput::default());
        let controller = LiveStreamingController::new(recorder.clone(), output.clone());
        let attempt = Arc::new(AtomicUsize::new(0));
        let attempt_cl = Arc::clone(&attempt);
        controller.set_engine(Some(Box::new(FakeEngine {
            make_session: Box::new(move || match attempt_cl.fetch_add(1, Ordering::SeqCst) {
                0 => Box::new(PanicSession { panic_on_feed: true, panic_on_finalize: false }),
                1 => Box::new(PanicSession { panic_on_feed: false, panic_on_finalize: true }),
                _ => Box::new(PanicSession { panic_on_feed: false, panic_on_finalize: false }),
            }),
            disposed: Arc::new(AtomicBool::new(false)),
        })));

        // 1. Panic during feed(): must stop recorder, preserve audio, clear active flag, and call on_complete with error.
        let (done1_tx, done1_rx) = std::sync::mpsc::channel::<StreamCompletion>();
        controller
            .start(Box::new(move |c| {
                let _ = done1_tx.send(c);
            }))
            .unwrap();
        recorder.push_frame(frame());
        controller.stop();
        let c1 = done1_rx.recv_timeout(Duration::from_secs(5)).expect("on_complete must run after feed panic");
        assert!(c1.error.is_some());
        assert_eq!(c1.audio, Some(audio.clone()));
        assert!(!controller.is_active());
        assert_eq!(recorder.stop_calls(), 1);

        // 2. Panic during finalize(): must also recover cleanly.
        recorder.will_return(audio.clone());
        let (done2_tx, done2_rx) = std::sync::mpsc::channel::<StreamCompletion>();
        controller
            .start(Box::new(move |c| {
                let _ = done2_tx.send(c);
            }))
            .unwrap();
        recorder.push_frame(frame());
        controller.stop();
        let c2 = done2_rx.recv_timeout(Duration::from_secs(5)).expect("on_complete must run after finalize panic");
        assert!(c2.error.is_some());
        assert_eq!(c2.audio, Some(audio));
        assert!(!controller.is_active());

        // 3. Subsequent session must still work cleanly on the same controller.
        let done3 = Arc::new(Mutex::new(None::<StreamCompletion>));
        let done3_sink = Arc::clone(&done3);
        controller.start(Box::new(move |c| *done3_sink.lock().unwrap() = Some(c))).unwrap();
        recorder.push_frame(frame());
        controller.stop();
        let c3 = done3.lock().unwrap().take().expect("subsequent session completes");
        assert!(c3.error.is_none());
        assert_eq!(c3.result.as_ref().map(|r| r.text.as_str()), Some("recovered"));
    }
}
