//! Tracks pasted transcriptions through edits and emits structured JSONL events.

use std::io;
use std::time::Duration;

use serde_json::{Value, json};
use skryb_core::time::Stamp;

use super::replay::{EditFlag, EditReplay, EditState, KeyStroke, VK_ESCAPE, VK_TAB};
use super::window::ForegroundWindow;

/// A dictation left untouched for this long is treated as finished.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(15 * 60);

/// Deliveries older than this never became a paste (e.g. clipboard-only or elevated window).
pub const DELIVERY_TIMEOUT: Duration = Duration::from_secs(5);

/// Processes where edit capture refuses to watch keys (terminals and password managers).
pub const DENIED_PROCESSES: &[&str] = &[
    "windowsterminal.exe",
    "wt.exe",
    "powershell.exe",
    "pwsh.exe",
    "cmd.exe",
    "conhost.exe",
    "keepass.exe",
    "keepassxc.exe",
    "1password.exe",
    "bitwarden.exe",
];

type EventWriter = Box<dyn FnMut(Value) -> io::Result<()> + Send>;
type Clock = Box<dyn FnMut() -> Stamp + Send>;
type ConsentCheck = Box<dyn Fn() -> bool + Send>;

struct Delivery {
    seq: u64,
    text: String,
    at: Stamp,
}

struct Block {
    identifier: u64,
    window: ForegroundWindow,
    replay: EditReplay,
    last_at: Stamp,
    deliveries: Vec<u64>,
    key_count: u64,
}

/// Records what each pasted transcription became before it was sent.
pub struct EditRecorder {
    write_event: EventWriter,
    now: Clock,
    enabled: ConsentCheck,
    pending: Option<Delivery>,
    block: Option<Block>,
    deliveries: u64,
    blocks: u64,
}

impl EditRecorder {
    pub fn new(write_event: EventWriter, now: Clock, enabled: ConsentCheck) -> Self {
        Self { write_event, now, enabled, pending: None, block: None, deliveries: 0, blocks: 0 }
    }

    pub fn watching_hwnd(&self) -> isize {
        self.block.as_ref().map_or(0, |block| block.window.hwnd)
    }

    pub fn delivered(&mut self, text: &str, pipeline_mode: &str, output_mode: &str) -> io::Result<()> {
        self.deliveries += 1;
        let at = (self.now)();
        let seq = self.deliveries;
        self.pending = Some(Delivery { seq, text: text.to_owned(), at });
        self.write(json!({
            "event": "delivered",
            "seq": seq,
            "at": at.utc_iso(),
            "text": text,
            "pipeline_mode": pipeline_mode,
            "output_mode": output_mode,
        }))
    }

    /// What is pasted next goes into a password box. Neither that nor what is typed after it is ever recorded.
    pub fn look_away(&mut self) -> io::Result<()> {
        self.pending = None;
        self.abandon(EditFlag::FocusChanged)
    }

    pub fn pasted(&mut self, window: ForegroundWindow) -> io::Result<()> {
        let Some(delivery) = self.claim_delivery() else {
            return Ok(());
        };
        if let Some(reason) = refusal_for(&window) {
            let at = (self.now)();
            return self.write(json!({
                "event": "skipped",
                "seq": delivery.seq,
                "at": at.utc_iso(),
                "process": window.process,
                "reason": reason,
            }));
        }
        let block_id = self.ensure_block_for(window.clone())?;
        let at = (self.now)();
        if let Some(block) = self.block.as_mut() {
            block.replay.apply_paste(&delivery.text);
            block.deliveries.push(delivery.seq);
            block.last_at = at;
        }
        self.write(json!({
            "event": "paste",
            "block": block_id,
            "seq": delivery.seq,
            "at": at.utc_iso(),
            "hwnd": window.hwnd,
            "pid": window.pid,
            "process": window.process,
            "title": window.title,
        }))
    }

    pub fn keyed(&mut self, stroke: &KeyStroke, hwnd: isize) -> io::Result<()> {
        if self.block.as_ref().is_none_or(|block| block.window.hwnd != hwnd) {
            return Ok(());
        }
        if stroke.click_since_last {
            return self.abandon(EditFlag::MouseClick);
        }
        let at = (self.now)();
        let (block_id, state) = {
            let block = self.block.as_mut().expect("checked above");
            block.last_at = at;
            block.key_count += 1;
            let state = block.replay.apply_key(stroke);
            (block.identifier, state)
        };
        let ending = ending_for(stroke, &state);
        let key_write = self.write(json!({
            "event": "key",
            "block": block_id,
            "at": at.utc_iso(),
            "vk": stroke.vk,
            "char": stroke.ch,
            "shift": stroke.shift,
            "ctrl": stroke.ctrl,
            "alt": stroke.alt,
            "click": stroke.click_since_last,
        }));
        if let Some(reason) = ending
            && let Some(block) = self.block.take()
        {
            let finish_write = self.finish(block, &state, reason);
            key_write?;
            return finish_write;
        }
        key_write
    }

    pub fn abandon(&mut self, flag: EditFlag) -> io::Result<()> {
        let Some(block) = self.block.take() else {
            return Ok(());
        };
        let mut state = block.replay.snapshot();
        state.flags.insert(flag);
        self.finish(block, &state, "focus_left")
    }

    pub fn expire_idle_block(&mut self) -> io::Result<()> {
        let now = (self.now)();
        let expired = self.block.as_ref().is_some_and(|block| block.last_at <= now.minus(IDLE_TIMEOUT));
        if !expired {
            return Ok(());
        }
        if let Some(block) = self.block.take() {
            let state = block.replay.snapshot();
            return self.finish(block, &state, "idle");
        }
        Ok(())
    }

    pub fn dispose(&mut self) -> io::Result<()> {
        let Some(block) = self.block.take() else {
            return Ok(());
        };
        let state = block.replay.snapshot();
        self.finish(block, &state, "shutdown")
    }

    fn write(&mut self, event: Value) -> io::Result<()> {
        if (self.enabled)() {
            (self.write_event)(event)
        } else {
            self.pending = None;
            self.block = None;
            Ok(())
        }
    }

    fn claim_delivery(&mut self) -> Option<Delivery> {
        let delivery = self.pending.take()?;
        let cutoff = (self.now)().minus(DELIVERY_TIMEOUT);
        (delivery.at >= cutoff).then_some(delivery)
    }

    fn ensure_block_for(&mut self, window: ForegroundWindow) -> io::Result<u64> {
        if let Some(existing) = self.block.as_ref()
            && existing.window.hwnd == window.hwnd
        {
            return Ok(existing.identifier);
        }
        if let Some(previous) = self.block.take() {
            let state = previous.replay.snapshot();
            self.finish(previous, &state, "paste_elsewhere")?;
        }
        self.blocks += 1;
        let identifier = self.blocks;
        let at = (self.now)();
        self.block = Some(Block {
            identifier,
            window,
            replay: EditReplay::new(),
            last_at: at,
            deliveries: Vec::new(),
            key_count: 0,
        });
        Ok(identifier)
    }

    fn finish(&mut self, block: Block, state: &EditState, reason: &str) -> io::Result<()> {
        let at = (self.now)();
        let mut flags: Vec<&str> = state.flags.iter().map(|flag| flag.as_str()).collect();
        flags.sort_unstable();
        let spans: Vec<Value> = state
            .spans
            .iter()
            .filter_map(|span| {
                let seq = *block.deliveries.get(span.ordinal)?;
                Some(json!({
                    "seq": seq,
                    "pasted_text": span.pasted_text,
                    "final_text": span.final_text,
                }))
            })
            .collect();
        let mut obj = serde_json::Map::new();
        obj.insert("event".into(), json!("sent"));
        obj.insert("block".into(), json!(block.identifier));
        obj.insert("at".into(), json!(at.utc_iso()));
        obj.insert("reason".into(), json!(reason));
        obj.insert("process".into(), json!(block.window.process));
        obj.insert("title".into(), json!(block.window.title));
        obj.insert("text".into(), json!(state.text));
        obj.insert("reliable".into(), json!(state.reliable()));
        if unchanged_until_click(&block, state) {
            obj.insert("unchanged_until_click".into(), json!(true));
        }
        obj.insert("flags".into(), json!(flags));
        obj.insert("key_count".into(), json!(block.key_count));
        obj.insert("spans".into(), json!(spans));
        self.write(Value::Object(obj))
    }
}

fn refusal_for(window: &ForegroundWindow) -> Option<&'static str> {
    if window.hwnd == 0 {
        return Some("unknown_window");
    }
    if DENIED_PROCESSES.iter().any(|&denied| denied.eq_ignore_ascii_case(&window.process)) {
        return Some("denied_process");
    }
    None
}

fn ending_for(stroke: &KeyStroke, state: &EditState) -> Option<&'static str> {
    if state.committed {
        Some("enter")
    } else if matches!(stroke.vk, VK_TAB | VK_ESCAPE) {
        Some("focus_left")
    } else {
        None
    }
}

fn unchanged_until_click(block: &Block, state: &EditState) -> bool {
    if !state.flags.contains(&EditFlag::MouseClick) || block.key_count != 0 || state.spans.is_empty() {
        return false;
    }
    let other_unreliable = state.flags.iter().any(|&flag| flag != EditFlag::MouseClick && flag.is_unreliable());
    if other_unreliable {
        return false;
    }
    state.spans.iter().all(|span| span.final_text == span.pasted_text)
}
