//! Single-queue background observer and JSONL writer for edit capture.

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use log::warn;
use serde_json::Value;
use skryb_core::time::Stamp;

use super::input::{caps_lock_enabled, clicked_since_last_check, key_character};
use super::recorder::EditRecorder;
use super::replay::{EditFlag, KeyStroke, VK_BACK, VK_V};
use super::window::{ForegroundWindow, foreground_hwnd, foreground_window};
use crate::hotkeys::{KeySeen, OnKeySeen};
use crate::keyboard::INPUT_TAG;

const VK_CAPITAL: u32 = 0x14;
const VK_SHIFT_KEYS: [u32; 3] = [0xA0, 0xA1, 0x10];
const VK_CTRL_KEYS: [u32; 3] = [0xA2, 0xA3, 0x11];
const VK_ALT_KEYS: [u32; 3] = [0xA4, 0xA5, 0x12];
/// `LLKHF_INJECTED`: synthetic input from another tool (password-manager auto-type, AHK, remote desktop).
const LLKHF_INJECTED: u32 = 0x10;
const IDLE_POLL: Duration = Duration::from_secs(30);

/// Appends one JSON object per line to `edits.jsonl`.
#[derive(Clone)]
pub struct EditsWriter {
    path: PathBuf,
}

impl EditsWriter {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn append(&self, event: &Value) -> io::Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut line = serde_json::to_vec(event)?;
        line.push(b'\n');
        let mut file = OpenOptions::new().create(true).append(true).open(&self.path)?;
        file.write_all(&line)
    }
}

/// Platform inputs queried by the observer thread (replaceable in tests).
pub(crate) trait CaptureEnv: Send + 'static {
    fn foreground_hwnd(&self) -> isize;
    fn foreground_window(&self) -> ForegroundWindow;
    fn caps_lock_enabled(&self) -> bool;
    fn key_character(&self, vk: u32, shift: bool, ctrl: bool, alt: bool, caps_lock: bool) -> String;
    fn clicked_since_last_check(&self) -> bool;
}

struct Win32CaptureEnv;

impl CaptureEnv for Win32CaptureEnv {
    fn foreground_hwnd(&self) -> isize {
        foreground_hwnd()
    }
    fn foreground_window(&self) -> ForegroundWindow {
        foreground_window()
    }
    fn caps_lock_enabled(&self) -> bool {
        caps_lock_enabled()
    }
    fn key_character(&self, vk: u32, shift: bool, ctrl: bool, alt: bool, caps_lock: bool) -> String {
        key_character(vk, shift, ctrl, alt, caps_lock)
    }
    fn clicked_since_last_check(&self) -> bool {
        clicked_since_last_check()
    }
}

enum QueueItem {
    RawKey(KeySeen),
    Delivery { text: String, pipeline_mode: String, output_mode: String },
    LookAway,
    Stop,
}

/// Feeds an [`EditRecorder`] from the shared keyboard hook and delivery callbacks on one ordered queue.
pub struct Win32EditObserver {
    tx: Sender<QueueItem>,
    rx: Option<Receiver<QueueItem>>,
    recorder: Option<EditRecorder>,
    env: Option<Box<dyn CaptureEnv>>,
    thread: Option<JoinHandle<()>>,
}

impl Win32EditObserver {
    pub fn new(recorder: EditRecorder) -> Self {
        Self::with_env(recorder, Box::new(Win32CaptureEnv))
    }

    /// Convenience constructor writing JSONL events to `path` while `enabled()` returns true.
    pub fn to_jsonl(path: impl Into<PathBuf>, enabled: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        let writer = EditsWriter::new(path);
        let gate = std::sync::Arc::new(enabled);
        let write_gate = std::sync::Arc::clone(&gate);
        let recorder = EditRecorder::new(
            Box::new(move |event| if write_gate() { writer.append(&event) } else { Ok(()) }),
            Box::new(Stamp::now),
            Box::new(move || gate()),
        );
        Self::new(recorder)
    }

    pub(crate) fn with_env(recorder: EditRecorder, env: Box<dyn CaptureEnv>) -> Self {
        let (tx, rx) = mpsc::channel();
        Self { tx, rx: Some(rx), recorder: Some(recorder), env: Some(env), thread: None }
    }

    pub fn start(&mut self) {
        if self.thread.is_some() {
            return;
        }
        let Some(rx) = self.rx.take() else {
            return;
        };
        let Some(recorder) = self.recorder.take() else {
            return;
        };
        let Some(env) = self.env.take() else {
            return;
        };
        let handle =
            thread::Builder::new().name("edit-capture".into()).spawn(move || run_worker(rx, recorder, env)).ok();
        self.thread = handle;
    }

    pub fn stop(&mut self) {
        let Some(thread) = self.thread.take() else {
            return;
        };
        let _ = self.tx.send(QueueItem::Stop);
        let _ = thread.join();
    }

    /// Enqueues a delivered transcription onto the same ordered queue as key events.
    pub fn observe_delivery(&self, text: &str, pipeline_mode: &str, output_mode: &str) {
        let _ = self.tx.send(QueueItem::Delivery {
            text: text.to_owned(),
            pipeline_mode: pipeline_mode.to_owned(),
            output_mode: output_mode.to_owned(),
        });
    }

    /// A paste into a password box is about to go out.
    pub fn look_away(&self) {
        let _ = self.tx.send(QueueItem::LookAway);
    }

    /// Builds an [`OnKeySeen`] hook callback that shares the single keyboard hook without blocking it.
    pub fn key_observer(&self) -> OnKeySeen {
        let tx = self.tx.clone();
        Box::new(move |key| {
            let _ = tx.send(QueueItem::RawKey(key));
        })
    }
}

impl Drop for Win32EditObserver {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_worker(rx: Receiver<QueueItem>, mut recorder: EditRecorder, env: Box<dyn CaptureEnv>) {
    let mut held: HashSet<u32> = HashSet::new();
    let mut caps_lock = env.caps_lock_enabled();

    loop {
        match rx.recv_timeout(IDLE_POLL) {
            Err(RecvTimeoutError::Timeout) => {
                if let Err(err) = recorder.expire_idle_block() {
                    warn!("Edit capture failed to close an idle block: {err}");
                }
            }
            Err(RecvTimeoutError::Disconnected) | Ok(QueueItem::Stop) => {
                if let Err(err) = recorder.dispose() {
                    warn!("Edit capture failed to flush on stop: {err}");
                }
                return;
            }
            Ok(item) => {
                if let Err(err) = recorder.expire_idle_block() {
                    warn!("Edit capture failed to close an idle block: {err}");
                }
                if let Err(err) = dispatch_item(item, &mut recorder, &*env, &mut held, &mut caps_lock) {
                    warn!("Edit capture dropped an event: {err}");
                }
            }
        }
    }
}

fn dispatch_item(
    item: QueueItem,
    recorder: &mut EditRecorder,
    env: &dyn CaptureEnv,
    held: &mut HashSet<u32>,
    caps_lock: &mut bool,
) -> io::Result<()> {
    match item {
        QueueItem::Delivery { text, pipeline_mode, output_mode } => {
            recorder.delivered(&text, &pipeline_mode, &output_mode)
        }
        QueueItem::RawKey(raw) => dispatch_key(raw, recorder, env, held, caps_lock),
        QueueItem::LookAway => recorder.look_away(),
        QueueItem::Stop => Ok(()),
    }
}

fn dispatch_key(
    raw: KeySeen,
    recorder: &mut EditRecorder,
    env: &dyn CaptureEnv,
    held: &mut HashSet<u32>,
    caps_lock: &mut bool,
) -> io::Result<()> {
    if raw.extra == INPUT_TAG {
        if raw.is_down && raw.vk == VK_V {
            if env.clicked_since_last_check() {
                recorder.abandon(EditFlag::MouseClick)?;
            }
            return recorder.pasted(env.foreground_window());
        }
        if raw.is_down && raw.vk == VK_BACK {
            return recorder.abandon(EditFlag::Undo);
        }
        return Ok(());
    }
    if raw.vk == VK_CAPITAL {
        if raw.is_down {
            if held.insert(raw.vk) {
                *caps_lock = !*caps_lock;
            }
        } else {
            held.remove(&raw.vk);
        }
    }
    if (raw.flags & LLKHF_INJECTED) != 0 {
        return recorder.abandon(EditFlag::ExternalInput);
    }
    if is_modifier(raw.vk) {
        if raw.is_down {
            held.insert(raw.vk);
        } else {
            held.remove(&raw.vk);
        }
        return Ok(());
    }
    if !raw.is_down {
        return Ok(());
    }
    let watched = recorder.watching_hwnd();
    if watched == 0 {
        return Ok(());
    }
    if env.foreground_hwnd() != watched {
        return recorder.abandon(EditFlag::FocusChanged);
    }
    let shift = VK_SHIFT_KEYS.iter().any(|vk| held.contains(vk));
    let ctrl = VK_CTRL_KEYS.iter().any(|vk| held.contains(vk));
    let alt = VK_ALT_KEYS.iter().any(|vk| held.contains(vk));
    let stroke = KeyStroke {
        vk: raw.vk,
        ch: env.key_character(raw.vk, shift, ctrl, alt, *caps_lock),
        shift,
        ctrl,
        alt,
        click_since_last: env.clicked_since_last_check(),
    };
    recorder.keyed(&stroke, watched)
}

fn is_modifier(vk: u32) -> bool {
    VK_SHIFT_KEYS.contains(&vk) || VK_CTRL_KEYS.contains(&vk) || VK_ALT_KEYS.contains(&vk)
}
