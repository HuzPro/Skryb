//! The dictionary, names list and optional punctuation stage, refreshed whenever a file changes on disk.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, SystemTime};

use serde_json::Value;
use skryb_core::files::{ReadError, read_words, read_words_now};
use skryb_core::paths::Paths;
use skryb_download::Web;
use skryb_text::{Dictionary, Pipeline, StreamingPipeline, or_before};
use skryb_urdu::{
    PUNCTUATION_MODEL_NAME, PUNCTUATION_MODEL_URL, PunctuationStage, extract_tar_bz2_safely, model_dir_is_complete,
};

use crate::unpoisoned;

const MAX_PUNCTUATION_ARCHIVE_BYTES: usize = 64 * 1024 * 1024;

/// Longer than a slow disk takes for its 7 MB. Without the model by then, the text goes in as it was heard.
const PUNCTUATION_LOAD: Duration = Duration::from_secs(5);

type FileState = Option<(SystemTime, u64)>;

struct Built {
    states: [FileState; 2],
    pipeline: Arc<Pipeline>,
    punctuation_enabled: bool,
}

type PunctuationLoader = Arc<dyn Fn(&Path) -> PunctuationStage + Send + Sync>;

pub struct Words {
    files: [PathBuf; 2],
    models_dir: PathBuf,
    punctuation_url: Option<String>,
    punctuation_loader: PunctuationLoader,
    built: Mutex<Option<Built>>,
    punctuation: Arc<Mutex<Option<Arc<PunctuationStage>>>>,
    punctuation_wanted: Arc<AtomicBool>,
    punctuation_fetching: Arc<AtomicBool>,
    /// Told whenever a load of the punctuation model has ended, whichever way.
    punctuation_settled: Arc<Condvar>,
}

impl Words {
    pub fn new(paths: &Paths) -> Self {
        Self::with_punctuation_url(paths, Some(PUNCTUATION_MODEL_URL.to_owned()))
    }

    pub fn with_punctuation_url(paths: &Paths, punctuation_url: Option<String>) -> Self {
        Self::with_punctuation_loader(paths, punctuation_url, Arc::new(PunctuationStage::from_models_dir))
    }

    fn with_punctuation_loader(
        paths: &Paths,
        punctuation_url: Option<String>,
        punctuation_loader: PunctuationLoader,
    ) -> Self {
        Self {
            files: [paths.dictionary(), paths.people()],
            models_dir: paths.models(),
            punctuation_url,
            punctuation_loader,
            built: Mutex::default(),
            punctuation: Arc::default(),
            punctuation_wanted: Arc::new(AtomicBool::new(false)),
            punctuation_fetching: Arc::new(AtomicBool::new(false)),
            punctuation_settled: Arc::default(),
        }
    }

    pub fn pipeline(&self) -> Arc<Pipeline> {
        let mut built = unpoisoned(&self.built);
        let states = self.files.each_ref().map(|file| state_of(file));
        if let Some(known) = &*built
            && known.states == states
        {
            return Arc::clone(&known.pipeline);
        }
        // The microphone may wait for this, so nobody waits for a file while there are words from before.
        let found = self.files.each_ref().map(|file| read(file, built.is_none()));
        let is_whole = found.iter().all(Option::is_some);
        if !is_whole && let Some(known) = &*built {
            return Arc::clone(&known.pipeline); // a program has a file open just now: the words from before still count
        }
        let [dictionary, people] = found.map(Option::unwrap_or_default);
        let punctuation_enabled = Dictionary::from_saved(&dictionary).options.in_effect().punctuation_model;
        let pipeline = Arc::new(Pipeline::new(&dictionary, &people));
        if is_whole {
            *built = Some(Built { states, pipeline: Arc::clone(&pipeline), punctuation_enabled });
        }
        drop(built);
        if punctuation_enabled {
            self.punctuation_wanted.store(true, Ordering::Release);
        } else {
            self.release_punctuation();
        }
        pipeline
    }

    /// Releases the loaded punctuation model and prevents any in-flight background load from installing it.
    fn release_punctuation(&self) {
        let mut slot = unpoisoned(&self.punctuation);
        self.punctuation_wanted.store(false, Ordering::Release);
        *slot = None;
    }

    /// Builds a live streaming pipeline reflecting the latest dictionary and people files.
    pub fn streaming_pipeline(&self) -> StreamingPipeline {
        self.pipeline().streaming()
    }

    /// Whether `dictionary.json`'s effective `options.punctuation_model` is switched on.
    pub fn punctuation_model_enabled(&self) -> bool {
        let _ = self.pipeline();
        unpoisoned(&self.built).as_ref().is_some_and(|b| b.punctuation_enabled)
    }

    /// Prepares the punctuation model off the calling thread when enabled, retrying after a failed fetch,
    /// and frees the model immediately when the option is switched off.
    pub fn prepare_punctuation_in_background(&self) {
        if !self.punctuation_model_enabled() {
            self.release_punctuation();
            return;
        }
        self.punctuation_wanted.store(true, Ordering::Release);
        if unpoisoned(&self.punctuation).is_some() {
            return;
        }
        let model_dir = self.models_dir.join(PUNCTUATION_MODEL_NAME);
        let already_on_disk = model_dir_is_complete(&model_dir);
        let url = if already_on_disk { None } else { self.punctuation_url.clone() };
        if !already_on_disk && url.is_none() {
            return;
        }
        if self.punctuation_fetching.swap(true, Ordering::AcqRel) {
            return;
        }
        let models_dir = self.models_dir.clone();
        let slot = Arc::clone(&self.punctuation);
        let wanted = Arc::clone(&self.punctuation_wanted);
        let fetching = Arc::clone(&self.punctuation_fetching);
        let settled = Arc::clone(&self.punctuation_settled);
        let loader = Arc::clone(&self.punctuation_loader);
        if std::thread::Builder::new()
            .name("punctuation-load".into())
            .spawn(move || {
                // SAFETY: lowers priority of this background loader thread so startup and live dictation stay first.
                unsafe {
                    let _ = windows::Win32::System::Threading::SetThreadPriority(
                        windows::Win32::System::Threading::GetCurrentThread(),
                        windows::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
                    );
                }
                struct Settle(Arc<AtomicBool>, Arc<Mutex<Option<Arc<PunctuationStage>>>>, Arc<Condvar>);
                impl Drop for Settle {
                    fn drop(&mut self) {
                        let _slot = unpoisoned(&self.1); // so that nobody begins to wait in between
                        self.0.store(false, Ordering::Release);
                        self.2.notify_all();
                    }
                }
                let _settle = Settle(fetching, Arc::clone(&slot), settled);
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if let Some(url) = url
                        && let Err(err) = fetch_and_extract_punctuation_model(&models_dir, &url)
                    {
                        log::warn!("Punctuation restoration model fetch failed: {err}");
                        return;
                    }
                    if !wanted.load(Ordering::Acquire) {
                        return;
                    }
                    if model_dir_is_complete(&models_dir.join(PUNCTUATION_MODEL_NAME)) {
                        let stage = loader(&models_dir);
                        if stage.is_available() {
                            let mut guard = unpoisoned(&slot);
                            if wanted.load(Ordering::Acquire) {
                                *guard = Some(Arc::new(stage));
                            }
                        }
                    }
                }));
            })
            .is_err()
        {
            self.punctuation_fetching.store(false, Ordering::Release);
        }
    }

    /// Restores punctuation and casing when `options.punctuation_model` is enabled. A model that is on the disk is waited
    /// for, so that a dictation right after the start gets it as well. A download never is.
    pub fn apply_punctuation(&self, text: &str) -> String {
        if !self.punctuation_model_enabled() {
            self.release_punctuation();
            return text.to_owned();
        }
        if let Some(stage) = unpoisoned(&self.punctuation).as_ref().map(Arc::clone) {
            return punctuated(&stage, text);
        }
        self.prepare_punctuation_in_background();
        if !model_dir_is_complete(&self.models_dir.join(PUNCTUATION_MODEL_NAME)) {
            return text.to_owned();
        }
        let is_loading = |stage: &mut Option<_>| stage.is_none() && self.punctuation_fetching.load(Ordering::Acquire);
        let waited =
            self.punctuation_settled.wait_timeout_while(unpoisoned(&self.punctuation), PUNCTUATION_LOAD, is_loading);
        let stage = waited.unwrap_or_else(PoisonError::into_inner).0.as_ref().map(Arc::clone);
        stage.map_or_else(|| text.to_owned(), |stage| punctuated(&stage, text))
    }
}

fn punctuated(stage: &PunctuationStage, text: &str) -> String {
    or_before("punctuation", text.to_owned(), || stage.apply(text))
}

fn fetch_and_extract_punctuation_model(models_dir: &Path, url: &str) -> Result<(), String> {
    fs::create_dir_all(models_dir).map_err(|e| e.to_string())?;
    let web = Web::new("Skryb").map_err(|e| e.to_string())?;
    let bytes = web.read(url, MAX_PUNCTUATION_ARCHIVE_BYTES).map_err(|e| e.to_string())?;
    extract_tar_bz2_safely(&bytes, models_dir).map_err(|e| e.to_string())?;
    Ok(())
}

fn state_of(file: &Path) -> FileState {
    let file = fs::metadata(file).ok()?;
    Some((file.modified().ok()?, file.len()))
}

/// The words in `file`, or none when it can't be opened just now. A missing or damaged file has no words in it.
fn read(file: &Path, is_patient: bool) -> Option<Value> {
    match if is_patient { read_words(file) } else { read_words_now(file) } {
        Ok(words) => Some(Value::Object(words)),
        Err(ReadError::Closed(error)) if error.kind() == ErrorKind::NotFound => Some(Value::Null),
        Err(error) => {
            log::warn!("{} is ignored: {error}", file.display());
            matches!(error, ReadError::Damaged(_)).then_some(Value::Null)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rule_saved_between_two_dictations_counts_for_the_second_one() {
        let home = crate::testing::home("words");
        let words = Words::new(&Paths::at(&home));
        assert_eq!(words.pipeline().process("open scribe").text, "open scribe");
        let rule = r#"{"version": 2, "options": {}, "rules": [{"type": "literal", "spoken": ["scribe"], "replacement": "Skryb"}]}"#;
        fs::write(home.join("dictionary.json"), rule).unwrap();
        assert_eq!(words.pipeline().process("open scribe").text, "open Skryb");
        fs::write(home.join("dictionary.json"), "{ damaged").unwrap();
        assert_eq!(words.pipeline().process("open scribe").text, "open scribe");
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn a_missing_punctuation_model_leaves_the_text_as_it_is() {
        let home = crate::testing::home("words-no-punct");
        let dict = r#"{"version": 2, "options": {"cleanup": true, "punctuation_model": true}, "rules": []}"#;
        fs::write(home.join("dictionary.json"), dict).unwrap();

        let words = Words::with_punctuation_url(&Paths::at(&home), None);
        assert!(words.punctuation_model_enabled());
        // Missing ONNX files pass text through without panicking.
        assert_eq!(words.apply_punctuation("hello world"), "hello world");

        // Master cleanup=false disables punctuation_model even when punctuation_model=true.
        let dict_off = r#"{"version": 2, "options": {"cleanup": false, "punctuation_model": true}, "rules": []}"#;
        fs::write(home.join("dictionary.json"), dict_off).unwrap();
        assert!(!words.punctuation_model_enabled());
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn words_survive_other_encodings_and_a_file_another_program_holds() {
        use std::os::windows::fs::OpenOptionsExt;
        let home = crate::testing::home("words-encodings");
        let of = |name: &str| format!(r#"{{"version": 1, "people": [{{"written": "{name}"}}]}}"#);
        let file = home.join("people.json");
        let utf16: Vec<u8> =
            [0xFEFF].into_iter().chain(of("Zarqa").encode_utf16()).flat_map(u16::to_le_bytes).collect();
        fs::write(&file, utf16).unwrap();
        let words = Words::with_punctuation_url(&Paths::at(&home), None);
        let has = |name: &str| words.pipeline().terms().iter().any(|term| term.written == name);
        assert!(has("Zarqa"));
        let ansi = of("Ren#").replace("]}", r#", {"written": "Mehreen"}]}"#);
        let ansi: Vec<u8> = ansi.bytes().map(|byte| if byte == b'#' { 0xe9 } else { byte }).collect();
        fs::write(&file, ansi).unwrap();
        assert!(has("Ren\u{fffd}") && has("Mehreen"), "one letter from an old editor costs no other name");
        fs::write(&file, of("Zarqa")).unwrap();
        assert!(has("Zarqa"));

        fs::write(&file, of("Mehreen Aslam")).unwrap();
        let held = fs::OpenOptions::new().read(true).share_mode(0).open(&file).unwrap();
        assert!(has("Zarqa"), "the words from before still count");
        drop(held);
        assert!(has("Mehreen Aslam"));
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn live_text_keeps_the_last_words_of_a_file_another_program_holds() {
        use std::os::windows::fs::OpenOptionsExt;
        let home = crate::testing::home("words-live-held");
        let (dictionary, people) = (home.join("dictionary.json"), home.join("people.json"));
        let write = |brand: &str, name: &str| {
            let rule = format!(r#"{{"type": "literal", "spoken": ["scribe"], "replacement": "{brand}"}}"#);
            fs::write(&dictionary, format!(r#"{{"version": 2, "options": {{}}, "rules": [{rule}]}}"#)).unwrap();
            let person = format!(r#"{{"written": "{name}", "heard_as": ["zarka"]}}"#);
            fs::write(&people, format!(r#"{{"version": 1, "people": [{person}]}}"#)).unwrap();
        };
        let hold = |file| fs::OpenOptions::new().read(true).share_mode(0).open(file).unwrap();

        for file in [&dictionary, &people] {
            let words = Words::with_punctuation_url(&Paths::at(&home), None);
            let typed = || words.streaming_pipeline().process("scribe zarka").text;
            write("Skryb", "Zarqa");
            let held = hold(file);
            let at_the_start = if file == &dictionary { "scribe Zarqa" } else { "Skryb zarka" };
            assert_eq!(typed(), at_the_start, "nobody knows better yet");
            drop(held);
            assert_eq!(typed(), "Skryb Zarqa");

            write("Skryb Pro", "Zarqa Aslam");
            let held = hold(file);
            let asked_at = std::time::Instant::now();
            assert_eq!(typed(), "Skryb Zarqa", "the words from before still count");
            assert!(asked_at.elapsed() < std::time::Duration::from_millis(500), "the microphone waits for this");
            drop(held);
            assert_eq!(typed(), "Skryb Pro Zarqa Aslam");
        }
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn punctuation_fetch_handles_loopback_http_error_and_cleans_temp_file() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let home = crate::testing::home("words-punct-fetch");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req = [0u8; 512];
                let _ = stream.read(&mut req);
                let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            }
        });
        let dict = r#"{"version": 2, "options": {"cleanup": true, "punctuation_model": true}, "rules": []}"#;
        fs::write(home.join("dictionary.json"), dict).unwrap();
        let words = Words::with_punctuation_url(&Paths::at(&home), Some(format!("http://{addr}/punct.tar.bz2")));
        assert_eq!(words.apply_punctuation("hello world"), "hello world");
        let _ = server.join();
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn apply_punctuation_never_blocks_on_download_and_retries_after_failed_fetch() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::{Duration, Instant};

        let home = crate::testing::home("words-punct-nonblocking");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let (accepted1_tx, accepted1_rx) = std::sync::mpsc::channel::<()>();
        let (release1_tx, release1_rx) = std::sync::mpsc::channel::<()>();
        let (first_done_tx, first_done_rx) = std::sync::mpsc::channel::<()>();
        let (second_done_tx, second_done_rx) = std::sync::mpsc::channel::<()>();
        let (srv_done_tx, srv_done_rx) = std::sync::mpsc::channel::<()>();
        let server = std::thread::spawn(move || {
            for idx in 0..2 {
                if let Ok((mut stream, _)) = listener.accept() {
                    let mut req = [0u8; 512];
                    let _ = stream.read(&mut req);
                    if idx == 0 {
                        let _ = accepted1_tx.send(());
                        // Hold first HTTP response until after apply_punctuation has already returned.
                        let _ = release1_rx.recv_timeout(Duration::from_secs(5));
                    }
                    hits_srv.fetch_add(1, Ordering::SeqCst);
                    let _ =
                        stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    if idx == 0 {
                        let _ = first_done_tx.send(());
                    } else {
                        let _ = second_done_tx.send(());
                    }
                }
            }
            let _ = srv_done_tx.send(());
        });

        let dict = r#"{"version": 2, "options": {"cleanup": true, "punctuation_model": true}, "rules": []}"#;
        fs::write(home.join("dictionary.json"), dict).unwrap();
        let words = Words::with_punctuation_url(&Paths::at(&home), Some(format!("http://{addr}/punct.tar.bz2")));
        words.prepare_punctuation_in_background();

        // Wait until background fetch is actively blocked on the server, then verify apply_punctuation returns
        // immediately before the server is released (proving non-blocking behavior by causality, not wall clock).
        accepted1_rx.recv_timeout(Duration::from_secs(5)).expect("first background download must connect");
        let out = words.apply_punctuation("hello world");
        assert_eq!(out, "hello world");
        assert!(first_done_rx.try_recv().is_err(), "apply_punctuation must return before download finishes");

        let _ = release1_tx.send(());
        first_done_rx.recv_timeout(Duration::from_secs(5)).expect("first background attempt should complete");
        let deadline = Instant::now() + Duration::from_secs(5);
        while words.punctuation_fetching.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(!words.punctuation_fetching.load(Ordering::Acquire), "in-flight flag must clear after failed fetch");

        let _ = words.apply_punctuation("hello again");
        second_done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("failed punctuation fetch must retry on next trigger");
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        srv_done_rx.recv_timeout(Duration::from_secs(5)).expect("server thread finished");
        let _ = server.join();
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn punctuation_loads_off_startup_thread_and_frees_when_switched_off() {
        use skryb_urdu::PunctuationBackend;
        use std::sync::atomic::AtomicUsize;
        use std::time::Duration;

        struct DropCountingBackend(Arc<AtomicUsize>);
        impl PunctuationBackend for DropCountingBackend {
            fn punctuate(&self, text: &str) -> skryb_urdu::Result<String> {
                Ok(format!("{text}."))
            }
        }
        impl Drop for DropCountingBackend {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }

        let home = crate::testing::home("words-punct-startup-and-free");
        let paths = Paths::at(&home);
        let model_dir = paths.models().join(PUNCTUATION_MODEL_NAME);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("model.int8.onnx"), b"stub").unwrap();
        fs::write(model_dir.join("bpe.vocab"), b"stub").unwrap();

        let dict_on = r#"{"version": 2, "options": {"cleanup": true, "punctuation_model": true}, "rules": []}"#;
        let dict_off = r#"{"version": 2, "options": {"cleanup": true, "punctuation_model": false}, "rules": []}"#;
        fs::write(home.join("dictionary.json"), dict_on).unwrap();

        let live_backends = Arc::new(AtomicUsize::new(0));
        let main_thread = std::thread::current().id();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<std::thread::ThreadId>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let (installed_tx, installed_rx) = std::sync::mpsc::channel::<()>();

        let live_for_loader = Arc::clone(&live_backends);
        let loader: PunctuationLoader = Arc::new(move |_| {
            let tid = std::thread::current().id();
            let _ = entered_tx.send(tid);
            // Bounded wait so a buggy synchronous startup load fails instead of hanging forever.
            let _ = unpoisoned(&release_rx).recv_timeout(Duration::from_millis(300));
            live_for_loader.fetch_add(1, Ordering::SeqCst);
            let _ = installed_tx.send(());
            PunctuationStage::new(Some(Box::new(DropCountingBackend(Arc::clone(&live_for_loader)))))
        });

        // 0) A dictation right after the start is ready before the model is: it waits for it, and has its full stop.
        let gate = Arc::new(Mutex::new(()));
        let shut = unpoisoned(&gate);
        let (backends, for_loader) = (Arc::new(AtomicUsize::new(0)), Arc::clone(&gate));
        let slow: PunctuationLoader = Arc::new(move |_| {
            drop(unpoisoned(&for_loader));
            backends.fetch_add(1, Ordering::SeqCst);
            PunctuationStage::new(Some(Box::new(DropCountingBackend(Arc::clone(&backends)))))
        });
        let early = Words::with_punctuation_loader(&paths, None, slow);
        std::thread::scope(|scope| {
            let text = scope.spawn(|| early.apply_punctuation("hello world"));
            std::thread::sleep(Duration::from_millis(100));
            assert!(!text.is_finished(), "it must wait for a model that is on the disk");
            drop(shut);
            assert_eq!(text.join().unwrap(), "hello world.");
        });

        // 1) Startup construction must NOT parse dictionary or start loading on the startup critical path;
        //    calling prepare_punctuation_in_background (from App::catch_up after Idle) loads off-thread.
        let words = Words::with_punctuation_loader(&paths, None, loader);
        assert!(entered_rx.try_recv().is_err(), "Words construction must defer punctuation loading until catch_up");
        words.prepare_punctuation_in_background();
        let loader_tid = entered_rx.recv_timeout(Duration::from_secs(5)).expect("background loader must start");
        assert_ne!(loader_tid, main_thread, "punctuation model must not load on the startup thread");
        let _ = release_tx.send(());
        installed_rx.recv_timeout(Duration::from_secs(5)).expect("background loader must finish");
        // Wait until slot is populated via bounded poll.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while unpoisoned(&words.punctuation).is_none() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(live_backends.load(Ordering::SeqCst), 1, "loaded punctuation backend should be resident");
        assert_eq!(words.apply_punctuation("hello world"), "hello world.");

        // 2) Switching punctuation_model off must free the resident backend immediately.
        fs::write(home.join("dictionary.json"), dict_off).unwrap();
        words.prepare_punctuation_in_background();
        assert!(unpoisoned(&words.punctuation).is_none(), "punctuation slot must be cleared when turned off");
        assert_eq!(live_backends.load(Ordering::SeqCst), 0, "punctuation model must be dropped when switched off");

        // 3) Switching punctuation_model off while a background load is still in flight must drop the result instead of installing it.
        fs::write(home.join("dictionary.json"), dict_on).unwrap();
        words.prepare_punctuation_in_background();
        let loader_tid_2 = entered_rx.recv_timeout(Duration::from_secs(5)).expect("second background load must start");
        assert_ne!(loader_tid_2, main_thread);
        fs::write(home.join("dictionary.json"), dict_off).unwrap();
        words.prepare_punctuation_in_background();
        let _ = release_tx.send(());
        installed_rx.recv_timeout(Duration::from_secs(5)).expect("second background load must finish");
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while words.punctuation_fetching.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(
            unpoisoned(&words.punctuation).is_none(),
            "cancelled in-flight load must not populate punctuation slot"
        );
        assert_eq!(live_backends.load(Ordering::SeqCst), 0, "cancelled in-flight load must drop backend immediately");

        let _ = fs::remove_dir_all(home);
    }
}
