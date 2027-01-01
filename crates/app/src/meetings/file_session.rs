//! A video or audio file transcribed as a meeting: read, separated by speaker, transcribed, and saved as it goes.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};
use skryb_desktop::system::StayAwake;
use skryb_listen::media_file::decode_pieces;
use skryb_listen::thumbnail::save_shell_thumbnail;
use skryb_listen::{FlacWriter, RATE};
use skryb_meetings::{AudioBuffer, MeetingDateTime, Publish, Segmenter, SegmenterConfig, Transcript};

use crate::meetings::asr::{MeetingSpeechError, Models};
use crate::meetings::session::LineWriter;
use crate::unpoisoned;

/// Quitting keeps every line already saved without waiting for the rest.
const QUIT_WAIT: Duration = Duration::from_secs(1);
/// "Saved" waits at most this long for a thumbnail still being rendered.
const THUMBNAIL_WAIT: Duration = Duration::from_secs(2);
/// Progress is published in steps of a percent, not for every block read.
const PROGRESS_STEP: f64 = 0.01;

/// Streaming audio decoder hook matching `skryb_listen::media_file::decode_pieces`.
pub type DecodePiecesFn = Box<
    dyn FnMut(&Path, &mut dyn FnMut(f64), &mut dyn FnMut() -> bool, &mut dyn FnMut(Vec<f32>)) -> Result<(), String>
        + Send,
>;

/// Thumbnail generator hook matching `skryb_listen::thumbnail::save_thumbnail`.
pub type ThumbnailFn = Box<dyn FnOnce(&Path, &Path) + Send>;

pub fn default_decode_pieces() -> DecodePiecesFn {
    Box::new(|path, on_progress, is_cancelled, on_piece| {
        decode_pieces(path, on_progress, is_cancelled, on_piece).map_err(|e| match e {
            skryb_listen::ListenError::MediaFile(msg) => msg,
            other => file_stopped_msg(&skryb_core::in_words(&other)),
        })
    })
}

fn file_stopped_msg(reason: &str) -> String {
    let plain = skryb_core::text_in_words(reason);
    if plain.starts_with("Skryb stopped partway through the file.") {
        plain
    } else {
        format!("Skryb stopped partway through the file. {plain}")
    }
}

pub fn default_thumbnail() -> ThumbnailFn {
    Box::new(|source, folder| {
        let _ = save_shell_thumbnail(source, folder);
    })
}

/// How many lines may wait behind the one being written so early text shows right away before batching ramps up.
pub fn lookahead_cap(written: usize, max_ahead: usize) -> usize {
    (2 * written).min(max_ahead)
}

#[derive(Clone, Debug)]
struct FileMeta {
    status: String,
    device: Option<String>,
    warning: Option<String>,
    progress: Option<f64>,
    published_status: String,
    published_progress: Option<f64>,
    read_share: f64,
    read_seconds: f64,
}

struct SharedFile {
    folder: PathBuf,
    id: String,
    source: PathBuf,
    source_name: String,
    transcript: Transcript,
    publish: Publish,
    meta: Mutex<FileMeta>,
    cancel: Arc<AtomicBool>,
    cancel_models: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

impl SharedFile {
    fn set_status(&self, status: &str, warning: Option<String>, progress: Option<f64>) {
        let should_publish = {
            let mut meta = unpoisoned(&self.meta);
            meta.status = status.to_owned();
            meta.progress = progress;
            let has_warning = warning.as_ref().is_some_and(|w| !w.is_empty());
            if has_warning {
                meta.warning = warning;
            }
            let throttled = !has_warning
                && meta.status == meta.published_status
                && match (progress, meta.published_progress) {
                    (Some(cur), Some(prev)) => cur < 1.0 && (cur - prev) < PROGRESS_STEP,
                    _ => false,
                };
            if throttled {
                false
            } else {
                meta.published_status = meta.status.clone();
                meta.published_progress = progress;
                true
            }
        };
        if !should_publish {
            return;
        }
        let meta = unpoisoned(&self.meta).clone();
        (self.publish)(json!({
            "type": "status",
            "id": self.id,
            "status": meta.status,
            "folder": self.folder.to_string_lossy(),
            "device": meta.device,
            "warning": meta.warning,
            "source": self.source_name,
            "progress": meta.progress,
            "seconds": self.transcript.seconds(),
        }));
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
        map.insert("source".into(), Value::String(self.source_name.clone()));
        map.insert("progress".into(), meta.progress.map_or(Value::Null, |p| json!(p)));
        Value::Object(map)
    }
}

type OnDoneFn = Box<dyn FnOnce(Arc<FileSession>) + Send>;

/// Transcribes a media file into a meeting folder; [`stop`](Self::stop) cancels and keeps every line written so far.
pub struct FileSession {
    shared: Arc<SharedFile>,
    models: Mutex<Option<Box<dyn Models>>>,
    decode: Mutex<Option<DecodePiecesFn>>,
    thumbnail_fn: Mutex<Option<ThumbnailFn>>,
    people: PathBuf,
    on_done: Mutex<Option<OnDoneFn>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    awake: StayAwake,
}

impl FileSession {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        folder: PathBuf,
        started: MeetingDateTime,
        source: PathBuf,
        models: Box<dyn Models>,
        people: PathBuf,
        publish: Publish,
        on_done: impl FnOnce(Arc<FileSession>) + Send + 'static,
        decode: DecodePiecesFn,
        thumbnail: ThumbnailFn,
    ) -> Arc<Self> {
        let id = folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let source_name = source.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let transcript = Transcript::with_publish(folder.clone(), started, Arc::clone(&publish), true);
        let cancel_flag = models.cancel_handle();
        let cancel_models: Arc<dyn Fn() + Send + Sync> = {
            let flag = Arc::clone(&cancel_flag);
            Arc::new(move || flag.store(true, Ordering::Release))
        };
        let shared = Arc::new(SharedFile {
            folder,
            id,
            source,
            source_name,
            transcript,
            publish,
            meta: Mutex::new(FileMeta {
                status: "Starting".into(),
                device: None,
                warning: None,
                progress: None,
                published_status: String::new(),
                published_progress: None,
                read_share: 0.0,
                read_seconds: 0.0,
            }),
            cancel: Arc::new(AtomicBool::new(false)),
            cancel_models: Mutex::new(Some(cancel_models)),
        });
        Arc::new(Self {
            shared,
            models: Mutex::new(Some(models)),
            decode: Mutex::new(Some(decode)),
            thumbnail_fn: Mutex::new(Some(thumbnail)),
            people,
            on_done: Mutex::new(Some(Box::new(on_done))),
            worker: Mutex::new(None),
            awake: StayAwake::system_only("Skryb is recording or transcribing a meeting."),
        })
    }

    pub fn folder(&self) -> &Path {
        &self.shared.folder
    }

    pub fn id(&self) -> &str {
        &self.shared.id
    }

    pub fn source(&self) -> &Path {
        &self.shared.source
    }

    pub fn transcript(&self) -> &Transcript {
        &self.shared.transcript
    }

    pub fn status(&self) -> String {
        unpoisoned(&self.shared.meta).status.clone()
    }

    pub fn warning(&self) -> Option<String> {
        unpoisoned(&self.shared.meta).warning.clone()
    }

    pub fn state(&self) -> Value {
        self.shared.state()
    }

    /// Creates the meeting folder and initial transcript files; nothing is read or published until [`begin`].
    pub fn start(&self) -> Result<(), String> {
        fs::create_dir_all(&self.shared.folder).map_err(|e| skryb_core::in_words(&e))?;
        self.shared.transcript.save().map_err(|e| skryb_core::in_words(&e))?;
        let mut meta = unpoisoned(&self.shared.meta);
        meta.status = "Reading the file".into();
        meta.progress = Some(0.0);
        Ok(())
    }

    /// Spawns background thumbnail extraction and concurrent decode + transcribe work.
    pub fn begin(self: &Arc<Self>) {
        self.awake.hold(true);
        let thumb_handle = if let Some(thumb_fn) = unpoisoned(&self.thumbnail_fn).take() {
            let source = self.shared.source.clone();
            let folder = self.shared.folder.clone();
            thread::Builder::new().name("meeting-thumbnail".into()).spawn(move || thumb_fn(&source, &folder)).ok()
        } else {
            None
        };

        let this = Arc::clone(self);
        let handle = thread::Builder::new().name("meeting-file".into()).spawn(move || this.run(thumb_handle)).ok();
        if handle.is_none() {
            self.awake.hold(false);
            if let Some(mut models) = unpoisoned(&self.models).take() {
                models.release();
            }
            unpoisoned(&self.shared.meta).warning = Some("Couldn't start transcribing this file.".into());
            self.shared.set_status("Saved", None, None);
            if let Some(on_done) = unpoisoned(&self.on_done).take() {
                on_done(Arc::clone(self));
            }
            return;
        }
        *unpoisoned(&self.worker) = handle;
    }

    /// Cancels after the line currently being transcribed, keeping every line already saved.
    pub fn stop(&self) {
        self.shared.cancel.store(true, Ordering::Release);
        if let Some(cancel) = unpoisoned(&self.shared.cancel_models).as_ref() {
            cancel();
        }
        let handle = unpoisoned(&self.worker).take();
        if let Some(handle) = handle
            && handle.thread().id() != thread::current().id()
        {
            let _ = handle.join();
        }
    }

    /// Fast shutdown path on app quit: signals cancellation and finishes the transcript with lines saved so far.
    pub fn close_quickly(&self) {
        self.shared.cancel.store(true, Ordering::Release);
        if let Some(cancel) = unpoisoned(&self.shared.cancel_models).as_ref() {
            cancel();
        }
        if let Some(handle) = unpoisoned(&self.worker).take() {
            let deadline = Instant::now() + QUIT_WAIT;
            while !handle.is_finished() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(20));
            }
            if handle.is_finished() {
                let _ = handle.join();
            }
        }
        let secs = unpoisoned(&self.shared.meta).read_seconds;
        self.awake.hold(false);
        self.shared.transcript.finish(secs);
    }

    fn run(self: Arc<Self>, thumb_handle: Option<JoinHandle<()>>) {
        struct RunCleanup {
            session: Arc<FileSession>,
            models: Option<Box<dyn Models>>,
            thumb_handle: Option<JoinHandle<()>>,
        }

        impl Drop for RunCleanup {
            fn drop(&mut self) {
                let read_seconds = unpoisoned(&self.session.shared.meta).read_seconds;
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.session.shared.transcript.finish(read_seconds);
                }));
                if let Some(mut models) = self.models.take() {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        models.release();
                    }));
                }
                self.session.awake.hold(false);
                if let Some(handle) = self.thumb_handle.take() {
                    let deadline = Instant::now() + THUMBNAIL_WAIT;
                    while !handle.is_finished() && Instant::now() < deadline {
                        thread::sleep(Duration::from_millis(20));
                    }
                    if handle.is_finished() {
                        let _ = handle.join();
                    }
                }
                if self.session.shared.cancel.load(Ordering::Acquire) && self.session.warning().is_none() {
                    unpoisoned(&self.session.shared.meta).warning =
                        Some("You cancelled this. Everything written so far is saved.".into());
                }
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.session.shared.set_status("Saved", None, None);
                }));
                if let Some(on_done) = unpoisoned(&self.session.on_done).take() {
                    on_done(Arc::clone(&self.session));
                }
            }
        }

        let models = unpoisoned(&self.models).take();
        let decode = unpoisoned(&self.decode).take();
        let mut cleanup = RunCleanup { session: Arc::clone(&self), models, thumb_handle };
        let Some(models_ref) = cleanup.models.as_deref_mut() else {
            return;
        };
        let Some(decode) = decode else {
            return;
        };

        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.transcribe_file(models_ref, decode)));
        match outcome {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                log::error!("Transcribing {} failed: {err}", self.shared.source.display());
                unpoisoned(&self.shared.meta).warning = Some(err);
            }
            Err(_) => {
                log::error!("Transcribing {} panicked.", self.shared.source.display());
                unpoisoned(&self.shared.meta).warning =
                    Some("Skryb stopped partway through the file because something went wrong unexpectedly.".into());
            }
        }
    }

    fn transcribe_file(&self, models: &mut dyn Models, mut decode: DecodePiecesFn) -> Result<(), String> {
        let (tx, rx) = mpsc::channel::<Option<Vec<f32>>>();
        let read_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let reader_stop = Arc::new(AtomicBool::new(false));

        let shared_read = Arc::clone(&self.shared);
        let read_error_cl = Arc::clone(&read_error);
        let reader_stop_cl = Arc::clone(&reader_stop);
        let reader = thread::Builder::new()
            .name("meeting-file-read".into())
            .spawn(move || {
                read_file_audio(shared_read, &mut decode, tx, read_error_cl, reader_stop_cl);
            })
            .map_err(|e| file_stopped_msg(&skryb_core::in_words(&e)))?;

        struct ReaderGuard {
            stop: Arc<AtomicBool>,
            handle: Option<JoinHandle<()>>,
        }
        impl Drop for ReaderGuard {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                if let Some(handle) = self.handle.take() {
                    let _ = handle.join();
                }
            }
        }
        let mut reader_guard = ReaderGuard { stop: reader_stop, handle: Some(reader) };
        let result = self.transcribe_as_it_is_read(models, &rx, &read_error);
        if let Some(handle) = reader_guard.handle.take() {
            let _ = handle.join();
        }
        result
    }

    fn transcribe_as_it_is_read(
        &self,
        models: &mut dyn Models,
        pieces: &Receiver<Option<Vec<f32>>>,
        read_error: &Arc<Mutex<Option<String>>>,
    ) -> Result<(), String> {
        let mut piece = pieces.recv().unwrap_or(None);
        if self.shared.cancel.load(Ordering::Acquire) {
            return Ok(());
        }
        if piece.is_none() {
            if let Some(err) = unpoisoned(read_error).take() {
                return Err(err);
            }
            return Err(format!("{} has no sound to transcribe.", self.shared.source_name));
        }

        self.shared.set_status("Loading models", None, None);
        let (mut labeller, warning) = models.speaker_labeller(true).map_err(|e| file_stopped_msg(&e.to_string()))?;
        self.shared.set_status("Transcribing", warning, Some(0.0));

        let sound = Arc::new(AudioBuffer::new());
        let sound_cut = Arc::clone(&sound);
        let mut segmenter =
            Segmenter::with_config(labeller.frame_seconds(), SegmenterConfig::FILE, move |start, end| {
                sound_cut.quietest(start, end)
            });
        let mut lines = LineWriter::new(self.people.clone(), self.shared.transcript.clone());
        let mut written = 0usize;

        while let Some(current) = piece {
            sound.append(current.clone());
            let following = self.next_piece(pieces, models, &mut lines, &mut written)?;
            let is_last = following.is_none();
            let labels = labeller.push(&current, is_last).map_err(|e| file_stopped_msg(&skryb_core::in_words(&e)))?;
            let mut segments = segmenter.push(labels);
            if is_last {
                segments.extend(segmenter.flush());
            }
            let clips = sound.cut(&segments, segmenter.needed_since()); // lets go of old silence too
            for (segment, audio) in segments.into_iter().zip(clips) {
                if self.shared.cancel.load(Ordering::Acquire) {
                    return Ok(());
                }
                lines.add("them", segment, audio);
                let leave = lookahead_cap(written, models.lines_ahead());
                self.catch_up(models, &mut lines, leave, &mut written)?;
            }
            piece = following;
        }

        self.write_lines(models, &mut lines, 0, &mut written).map_err(|e| file_stopped_msg(&e.to_string()))?;
        if let Some(err) = unpoisoned(read_error).take() {
            return Err(err);
        }
        if !self.shared.cancel.load(Ordering::Acquire) {
            self.shared.set_status("Transcribing", None, Some(1.0));
        }
        Ok(())
    }

    fn next_piece(
        &self,
        pieces: &Receiver<Option<Vec<f32>>>,
        models: &mut dyn Models,
        lines: &mut LineWriter,
        written: &mut usize,
    ) -> Result<Option<Vec<f32>>, String> {
        loop {
            match pieces.try_recv() {
                Ok(item) => return Ok(item),
                Err(mpsc::TryRecvError::Disconnected) => return Ok(None),
                Err(mpsc::TryRecvError::Empty) => {
                    if lines.waiting() == 0 || self.shared.cancel.load(Ordering::Acquire) {
                        return Ok(pieces.recv().unwrap_or(None));
                    }
                    let leave = lines.waiting().saturating_sub(1);
                    if !self.catch_up(models, lines, leave, written)? {
                        return Ok(pieces.recv().unwrap_or(None));
                    }
                }
            }
        }
    }

    fn catch_up(
        &self,
        models: &mut dyn Models,
        lines: &mut LineWriter,
        leave: usize,
        written: &mut usize,
    ) -> Result<bool, String> {
        match self.write_lines(models, lines, leave, written) {
            Ok(()) => Ok(true),
            Err(MeetingSpeechError::Reload(err)) => {
                log::warn!("{} lines wait for the model: {err}", lines.waiting());
                Ok(false)
            }
            Err(other) => Err(file_stopped_msg(&other.to_string())),
        }
    }

    fn write_lines(
        &self,
        models: &mut dyn Models,
        lines: &mut LineWriter,
        leave: usize,
        written: &mut usize,
    ) -> Result<(), MeetingSpeechError> {
        while lines.waiting() > leave && !self.shared.cancel.load(Ordering::Acquire) {
            let ahead = lookahead_cap(*written, models.lines_ahead());
            let segment = lines.write_next(models, ahead)?;
            *written += 1;
            let (read_seconds, read_share, prev_progress) = {
                let meta = unpoisoned(&self.shared.meta);
                (meta.read_seconds, meta.read_share, meta.progress.unwrap_or(0.0))
            };
            let done = if read_seconds > 0.0 {
                (segment.end / read_seconds * read_share).clamp(prev_progress, 1.0)
            } else {
                prev_progress
            };
            let rounded = (done * 1000.0).round() / 1000.0;
            self.shared.set_status("Transcribing", models.take_news(), Some(rounded));
        }
        Ok(())
    }
}

fn read_file_audio(
    shared: Arc<SharedFile>,
    decode: &mut DecodePiecesFn,
    tx: Sender<Option<Vec<f32>>>,
    read_error: Arc<Mutex<Option<String>>>,
    reader_stop: Arc<AtomicBool>,
) {
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
        let mut flac = FlacWriter::create(&shared.folder.join("them.flac"), RATE)
            .map_err(|e| file_stopped_msg(&skryb_core::in_words(&e)))?;
        let mut on_progress = |share: f64| {
            let has_audio = {
                let mut meta = unpoisoned(&shared.meta);
                meta.read_share = share;
                meta.read_seconds > 0.0
            };
            if !has_audio {
                let rounded = (share * 1000.0).round() / 1000.0;
                shared.set_status("Reading the file", None, Some(rounded));
            }
        };
        let write_failed = AtomicBool::new(false);
        let mut is_cancelled = || {
            shared.cancel.load(Ordering::Acquire)
                || reader_stop.load(Ordering::Acquire)
                || write_failed.load(Ordering::Acquire)
        };
        let mut write_err: Option<String> = None;
        let mut on_piece = |piece: Vec<f32>| {
            if piece.is_empty() || write_failed.load(Ordering::Acquire) {
                return;
            }
            if let Err(err) = flac.write_f32(&piece) {
                write_failed.store(true, Ordering::Release);
                write_err = Some(file_stopped_msg(&skryb_core::in_words(&err)));
                return;
            }
            unpoisoned(&shared.meta).read_seconds += piece.len() as f64 / RATE as f64;
            let _ = tx.send(Some(piece));
        };
        let decode_result = decode(&shared.source, &mut on_progress, &mut is_cancelled, &mut on_piece);
        if let Some(err) = write_err {
            return Err(err);
        }
        decode_result.map_err(|err| skryb_core::text_in_words(&err))?;
        flac.finish().map_err(|e| file_stopped_msg(&skryb_core::in_words(&e)))?;
        unpoisoned(&shared.meta).read_share = 1.0;
        Ok(())
    }));

    match run {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            *unpoisoned(&read_error) = Some(err);
        }
        Err(_) => {
            *unpoisoned(&read_error) = Some(file_stopped_msg("Reading the file stopped unexpectedly."));
        }
    }
    let _ = tx.send(None);
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use skryb_listen::{Labeller, SILENCE};
    use skryb_text::Term;

    use super::*;

    /// 1 frame = 0.5 s = 8000 samples.
    struct ChunkLabeller;
    impl Labeller for ChunkLabeller {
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

    struct TrackingModels {
        max_ahead: usize,
        seen_ahead: Arc<Mutex<Vec<usize>>>,
        count: Arc<AtomicUsize>,
        cancel_after: Option<usize>,
        cancel_trigger: Option<Arc<AtomicBool>>,
    }

    impl Models for TrackingModels {
        fn voice_detector(&self) -> Box<dyn Labeller> {
            Box::new(ChunkLabeller)
        }
        fn speaker_labeller(
            &mut self,
            _finished: bool,
        ) -> Result<(Box<dyn Labeller>, Option<String>), MeetingSpeechError> {
            Ok((Box::new(ChunkLabeller), None))
        }
        fn lines_ahead(&self) -> usize {
            self.max_ahead
        }
        fn expect(&mut self, lines: Vec<Vec<f32>>) {
            unpoisoned(&self.seen_ahead).push(lines.len());
        }
        fn transcribe(&mut self, _audio: &[f32], _terms: &[Term]) -> Result<String, MeetingSpeechError> {
            let n = self.count.fetch_add(1, Ordering::Relaxed) + 1;
            if let (Some(limit), Some(trigger)) = (self.cancel_after, &self.cancel_trigger)
                && n >= limit
            {
                trigger.store(true, Ordering::Release);
            }
            Ok(format!("Utterance {n}"))
        }
        fn take_news(&mut self) -> Option<String> {
            None
        }
        fn release(&mut self) {}
    }

    fn make_utterance_audio(utterances: usize) -> Vec<Vec<f32>> {
        // Each utterance: 1s speech (16000 samples @ 0.3) followed by 2.5s silence (40000 samples @ 0.0 > FILE min_silence=2.0s).
        (0..utterances)
            .map(|_| {
                let mut buf = vec![0.3f32; 16_000];
                buf.extend(std::iter::repeat_n(0.0f32, 40_000));
                buf
            })
            .collect()
    }

    #[test]
    fn lookahead_cap_ramps_smoothly_and_progress_throttles_sub_percent_steps() {
        assert_eq!(lookahead_cap(0, 6), 0);
        assert_eq!(lookahead_cap(1, 6), 2);
        assert_eq!(lookahead_cap(2, 6), 4);
        assert_eq!(lookahead_cap(3, 6), 6);
        assert_eq!(lookahead_cap(10, 6), 6);

        let dir = crate::testing::home("filesession-progress");
        let folder = dir.join("2026-01-01 12-00 sample");
        let source = dir.join("sample.mp4");
        fs::create_dir_all(&dir).unwrap();
        fs::write(&source, b"fake").unwrap();

        let seen_ahead = Arc::new(Mutex::new(Vec::new()));
        let count = Arc::new(AtomicUsize::new(0));
        let models = Box::new(TrackingModels {
            max_ahead: 4,
            seen_ahead: Arc::clone(&seen_ahead),
            count: Arc::clone(&count),
            cancel_after: None,
            cancel_trigger: None,
        });

        let events = Arc::new(Mutex::new(Vec::<Value>::new()));
        let ev_cl = Arc::clone(&events);
        let done_tx = Arc::new(Mutex::new(None::<mpsc::Sender<()>>));
        let (tx, rx) = mpsc::channel();
        *unpoisoned(&done_tx) = Some(tx);

        // Emit sub-percent progress updates before audio to exercise progress throttling (>= 1%).
        let pieces = make_utterance_audio(5);
        let decode: DecodePiecesFn = Box::new(move |_, on_progress, _, on_piece| {
            for step in 1..=20 {
                on_progress(step as f64 * 0.002); // 0.2% steps -> only ~4 should publish (>= 1%)
            }
            for (i, p) in pieces.iter().enumerate() {
                on_progress((i + 1) as f64 / pieces.len() as f64);
                on_piece(p.clone());
            }
            Ok(())
        });

        let thumb_ran = Arc::new(AtomicBool::new(false));
        let thumb_cl = Arc::clone(&thumb_ran);
        let thumb: ThumbnailFn = Box::new(move |_, folder| {
            let _ = fs::write(folder.join("thumbnail.jpg"), b"jpg");
            thumb_cl.store(true, Ordering::Release);
        });

        let session = FileSession::new(
            folder.clone(),
            MeetingDateTime::now(),
            source,
            models,
            dir.join("people.json"),
            Arc::new(move |e| unpoisoned(&ev_cl).push(e)),
            move |_| {
                if let Some(tx) = unpoisoned(&done_tx).take() {
                    let _ = tx.send(());
                }
            },
            decode,
            thumb,
        );
        session.start().unwrap();
        session.begin();
        rx.recv_timeout(Duration::from_secs(5)).expect("file session finished");

        assert_eq!(session.status(), "Saved");
        assert!(thumb_ran.load(Ordering::Acquire));
        assert_eq!(session.transcript().entries().len(), 5);
        // First written line must have had 0 lookahead so it showed immediately!
        assert_eq!(unpoisoned(&seen_ahead).first().copied(), Some(0));

        // Reading-the-file progress events must be throttled to >= 1% deltas.
        let reading_progress: Vec<f64> = unpoisoned(&events)
            .iter()
            .filter(|e| e["type"] == "status" && e["status"] == "Reading the file")
            .filter_map(|e| e["progress"].as_f64())
            .collect();
        for pair in reading_progress.windows(2) {
            assert!(pair[1] - pair[0] >= PROGRESS_STEP - 1e-6, "unthrottled progress: {reading_progress:?}");
        }

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cancellation_keeps_lines_written_so_far_and_sets_cancel_warning() {
        let dir = crate::testing::home("filesession-cancel");
        let folder = dir.join("2026-01-01 13-00 sample");
        let source = dir.join("sample.mp4");
        fs::create_dir_all(&dir).unwrap();
        fs::write(&source, b"fake").unwrap();

        let count = Arc::new(AtomicUsize::new(0));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let models = Box::new(TrackingModels {
            max_ahead: 0,
            seen_ahead: Arc::new(Mutex::new(Vec::new())),
            count: Arc::clone(&count),
            cancel_after: Some(2),
            cancel_trigger: Some(Arc::clone(&cancel_flag)),
        });

        let (tx, rx) = mpsc::channel();
        let pieces = make_utterance_audio(6);
        let cancel_for_decode = Arc::clone(&cancel_flag);
        let decode: DecodePiecesFn = Box::new(move |_, on_progress, is_cancelled, on_piece| {
            for (i, p) in pieces.iter().enumerate() {
                if is_cancelled() || cancel_for_decode.load(Ordering::Acquire) {
                    break;
                }
                on_progress((i + 1) as f64 / pieces.len() as f64);
                on_piece(p.clone());
                thread::sleep(Duration::from_millis(25));
            }
            Ok(())
        });

        let session = FileSession::new(
            folder.clone(),
            MeetingDateTime::now(),
            source,
            models,
            dir.join("people.json"),
            Arc::new(|_| {}),
            move |_| {
                let _ = tx.send(());
            },
            decode,
            Box::new(|_, _| {}),
        );
        session.start().unwrap();
        session.begin();

        // Wait until 2 lines have been transcribed, then cancel cleanly.
        let deadline = Instant::now() + Duration::from_secs(3);
        while !cancel_flag.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        session.stop();
        rx.recv_timeout(Duration::from_secs(5)).expect("file session ended after cancel");

        assert_eq!(session.status(), "Saved");
        assert!(session.warning().as_deref().is_some_and(|w| w.contains("cancelled")));
        let kept = session.transcript().entries().len();
        assert!((2..6).contains(&kept), "expected partial lines kept on cancel, got {kept}");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn panic_during_file_transcription_still_releases_models_marks_saved_and_calls_on_done() {
        struct PanickingModels {
            released: Arc<AtomicBool>,
        }
        impl Models for PanickingModels {
            fn voice_detector(&self) -> Box<dyn Labeller> {
                Box::new(ChunkLabeller)
            }
            fn speaker_labeller(&mut self, _: bool) -> Result<(Box<dyn Labeller>, Option<String>), MeetingSpeechError> {
                panic!("simulated engine crash during file transcription");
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

        let dir = crate::testing::home("filesession-panic");
        let folder = dir.join("2026-01-01 14-00 panic");
        let source = dir.join("sample.mp4");
        fs::create_dir_all(&dir).unwrap();
        fs::write(&source, b"fake").unwrap();

        let released = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let pieces = make_utterance_audio(1);
        let decode: DecodePiecesFn = Box::new(move |_, on_progress, _, on_piece| {
            on_progress(0.5);
            on_piece(pieces[0].clone());
            on_progress(1.0);
            Ok(())
        });

        let session = FileSession::new(
            folder.clone(),
            MeetingDateTime::now(),
            source,
            Box::new(PanickingModels { released: Arc::clone(&released) }),
            dir.join("people.json"),
            Arc::new(|_| {}),
            move |_| {
                let _ = tx.send(());
            },
            decode,
            Box::new(|_, _| {}),
        );
        session.start().unwrap();
        session.begin();
        rx.recv_timeout(Duration::from_secs(5)).expect("on_done must fire even after a panic");

        assert_eq!(session.status(), "Saved");
        assert!(released.load(Ordering::Acquire), "models.release() must run after panic");
        assert!(session.warning().as_deref().is_some_and(|w| w.contains("stopped partway")));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn file_write_and_labeller_errors_use_plain_words_and_stop_decoding_immediately() {
        // 1. Failing labeller error with raw Windows OS wording must be phrased in plain words with the opening sentence.
        struct RawErrModels;
        impl Models for RawErrModels {
            fn voice_detector(&self) -> Box<dyn Labeller> {
                Box::new(ChunkLabeller)
            }
            fn speaker_labeller(&mut self, _: bool) -> Result<(Box<dyn Labeller>, Option<String>), MeetingSpeechError> {
                Err(MeetingSpeechError::Fatal("There is not enough space on the disk. (os error 112)".into()))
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
            fn release(&mut self) {}
        }

        let dir = crate::testing::home("filesession-raw-err");
        let folder = dir.join("2026-01-01 15-00 raw-err");
        let source = dir.join("sample.mp4");
        fs::create_dir_all(&dir).unwrap();
        fs::write(&source, b"fake").unwrap();

        let (tx, rx) = mpsc::channel();
        let pieces = make_utterance_audio(1);
        let decode: DecodePiecesFn = Box::new(move |_, on_progress, _, on_piece| {
            on_progress(1.0);
            on_piece(pieces[0].clone());
            Ok(())
        });
        let session = FileSession::new(
            folder.clone(),
            MeetingDateTime::now(),
            source.clone(),
            Box::new(RawErrModels),
            dir.join("people.json"),
            Arc::new(|_| {}),
            move |_| {
                let _ = tx.send(());
            },
            decode,
            Box::new(|_, _| {}),
        );
        session.start().unwrap();
        session.begin();
        rx.recv_timeout(Duration::from_secs(5)).expect("session ended");
        let warning = session.warning().unwrap_or_default();
        assert!(warning.starts_with("Skryb stopped partway through the file. "), "got: {warning}");
        assert!(!warning.contains("os error"), "raw OS error leaked: {warning}");

        // 2. A FLAC creation/write error must use plain words and stop decoding instead of reading remaining pieces.
        let folder2 = dir.join("2026-01-01 15-01 flac-locked");
        fs::create_dir_all(&folder2).unwrap();
        // Create a directory at `them.flac` so `FlacWriter::create` fails with PermissionDenied (os error 5).
        fs::create_dir_all(folder2.join("them.flac")).unwrap();
        let decoded_count = Arc::new(AtomicUsize::new(0));
        let decoded_cl = Arc::clone(&decoded_count);
        let (tx2, rx2) = mpsc::channel();
        let pieces2 = make_utterance_audio(6);
        let decode2: DecodePiecesFn = Box::new(move |_, on_progress, is_cancelled, on_piece| {
            for (i, p) in pieces2.iter().enumerate() {
                if is_cancelled() {
                    break;
                }
                decoded_cl.fetch_add(1, Ordering::SeqCst);
                on_progress((i + 1) as f64 / pieces2.len() as f64);
                on_piece(p.clone());
            }
            Ok(())
        });
        let session2 = FileSession::new(
            folder2,
            MeetingDateTime::now(),
            source,
            Box::new(RawErrModels),
            dir.join("people.json"),
            Arc::new(|_| {}),
            move |_| {
                let _ = tx2.send(());
            },
            decode2,
            Box::new(|_, _| {}),
        );
        session2.start().unwrap();
        session2.begin();
        rx2.recv_timeout(Duration::from_secs(5)).expect("session2 ended");
        let warning2 = session2.warning().unwrap_or_default();
        assert!(warning2.starts_with("Skryb stopped partway through the file. "), "got: {warning2}");
        assert!(!warning2.contains("os error"), "raw OS error leaked: {warning2}");
        assert_eq!(decoded_count.load(Ordering::SeqCst), 0, "decoder must not run after FLAC create fails");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn panic_in_transcribe_cancels_and_joins_reader_before_on_done() {
        struct PanicMidTranscribeModels;
        impl Models for PanicMidTranscribeModels {
            fn voice_detector(&self) -> Box<dyn Labeller> {
                Box::new(ChunkLabeller)
            }
            fn speaker_labeller(&mut self, _: bool) -> Result<(Box<dyn Labeller>, Option<String>), MeetingSpeechError> {
                Ok((Box::new(ChunkLabeller), None))
            }
            fn lines_ahead(&self) -> usize {
                0
            }
            fn expect(&mut self, _: Vec<Vec<f32>>) {}
            fn transcribe(&mut self, _: &[f32], _: &[Term]) -> Result<String, MeetingSpeechError> {
                panic!("simulated mid-file transcribe panic");
            }
            fn take_news(&mut self) -> Option<String> {
                None
            }
            fn release(&mut self) {}
        }

        let dir = crate::testing::home("filesession-panic-joins-reader");
        let folder = dir.join("2026-01-01 16-00 panic-reader");
        let source = dir.join("sample.wav");
        fs::create_dir_all(&dir).unwrap();
        fs::write(&source, b"fake").unwrap();

        let reader_finished = Arc::new(AtomicBool::new(false));
        let reader_saw_cancel = Arc::new(AtomicBool::new(false));
        let reader_finished_at_done = Arc::new(AtomicBool::new(false));
        let reader_finished_dec = Arc::clone(&reader_finished);
        let reader_saw_cancel_dec = Arc::clone(&reader_saw_cancel);
        let reader_finished_cb = Arc::clone(&reader_finished);
        let reader_finished_at_done_cb = Arc::clone(&reader_finished_at_done);

        let pieces = make_utterance_audio(2);
        let decode: DecodePiecesFn = Box::new(move |_, on_progress, is_cancelled, on_piece| {
            on_progress(0.1);
            on_piece(pieces[0].clone());
            on_progress(0.2);
            on_piece(pieces[1].clone());
            // Keep looping until cancelled (bounded at 2s so buggy un-cancelled reader fails cleanly instead of hanging).
            let deadline = Instant::now() + Duration::from_secs(2);
            while !is_cancelled() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(5));
            }
            reader_saw_cancel_dec.store(is_cancelled(), Ordering::Release);
            reader_finished_dec.store(true, Ordering::Release);
            Ok(())
        });

        let (done_tx, done_rx) = mpsc::channel();
        let session = FileSession::new(
            folder,
            MeetingDateTime::now(),
            source,
            Box::new(PanicMidTranscribeModels),
            dir.join("people.json"),
            Arc::new(|_| {}),
            move |_| {
                reader_finished_at_done_cb.store(reader_finished_cb.load(Ordering::Acquire), Ordering::Release);
                let _ = done_tx.send(());
            },
            decode,
            Box::new(|_, _| {}),
        );
        session.start().unwrap();
        session.begin();
        done_rx.recv_timeout(Duration::from_secs(5)).expect("on_done must fire");

        assert!(reader_saw_cancel.load(Ordering::Acquire), "reader thread must be cancelled when transcribe panics");
        assert!(
            reader_finished_at_done.load(Ordering::Acquire),
            "reader thread must be joined before RunCleanup finishes and calls on_done"
        );
        let _ = fs::remove_dir_all(dir);
    }
}
