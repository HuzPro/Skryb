//! Qwen3-ASR on the CPU via `qasr_cpu_{avx2,avxvnni,avx512}.dll` (`PKCPU002`).
//!
//! Includes KV prefix cache reuse, chunked droppable prompt reads (`ROWS_AT_ONCE = 48`),
//! `NOBODY` (`" None"`, `0.99`) silence gating when language is forced, speculative `Draft` verification,
//! loop stopping, and lazy background Phonon drafter lifecycle.

use std::ffi::{c_double, c_float, c_int, c_void};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::Value;
use tokenizers::Tokenizer;
use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
};
use windows::core::{HSTRING, PCSTR};

use crate::cpu_pack_file::{ERROR_FILE_CORRUPT, LoadError, PACK_DIRECTORY_NAME, PackView, fetch, load_packed};
use crate::cpu_parakeet::{engine_threads, processor_engine};
use crate::cpu_qwen3_asr_pack::{self, EMBEDDING_KEY};
use crate::cuts::{mended, split_at_pauses};
use crate::loops::{fold_loops, is_looping, new_token_budget};
use crate::prompt::{language_name, prompt_text};
use crate::roman_urdu::{heard_language, romanize};
use crate::safetensors::{Bf16Buf, SafetensorsCheckpoint, bf16_to_f32};
use crate::seh::{seh_to_engine_error, seh_to_load_error, seh_try};
use crate::speculative_draft::Draft;
use crate::speech_engine::{DeviceInfo, SpeechEngine, TranscribeOptions};
use crate::whisper_mel::log_mel_features;
use crate::{EngineError, Result, SAMPLE_RATE, Transcript};

pub const PASS_WIDTH: usize = 16;
pub const MAX_RESPONSE_TOKENS: usize = 512;
pub const WINDOW_FRAMES: usize = 800;
pub const PIECE_SECONDS: usize = 45;
pub const HINDI_PIECE_SECONDS: usize = 28;
pub const SHORTEST_SAMPLES: usize = 8_000;
pub const ROWS_AT_ONCE: usize = 48;
pub const TOKENS_PER_SECOND: usize = 13;
pub const NOBODY: &str = " None";
pub const SURE_OF_NOBODY: f64 = 0.99;
pub const ASR_TEXT_MARK: &str = "<asr_text>";

type FnQOpen = unsafe extern "C" fn(*const u16, c_int) -> *mut c_void;
type FnQAudio = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_float) -> c_int;
type FnQText = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, c_int, c_int, *mut c_int) -> c_int;
type FnQLikely = unsafe extern "C" fn(*mut c_void, c_int) -> c_double;
type FnQTimes = unsafe extern "C" fn(*mut c_void) -> *const c_double;
type FnQClose = unsafe extern "C" fn(*mut c_void);

/// Loaded `qasr_cpu_{avx2,avxvnni,avx512}.dll` library.
#[derive(Clone, Copy)]
pub struct CpuQwenLib {
    q_open: FnQOpen,
    q_audio: FnQAudio,
    q_text: FnQText,
    q_likely: FnQLikely,
    q_times: Option<FnQTimes>,
    q_close: FnQClose,
}

// SAFETY: Immutable C function pointers from a permanently loaded DLL.
unsafe impl Send for CpuQwenLib {}
unsafe impl Sync for CpuQwenLib {}

impl CpuQwenLib {
    pub fn open(dll: &Path) -> Result<Self> {
        if !dll.is_file() {
            return Err(EngineError::new(format!("Part of Skryb is missing ({}). Reinstall Skryb.", dll.display())));
        }
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        let module = unsafe { LoadLibraryExW(&HSTRING::from(dll), None, flags) }
            .map_err(|e| EngineError::new(format!("{} didn't load. {}", dll.display(), e.message())))?;
        unsafe {
            Ok(Self {
                q_open: std::mem::transmute::<*const c_void, FnQOpen>(req_proc(module, c"q_open")?),
                q_audio: std::mem::transmute::<*const c_void, FnQAudio>(req_proc(module, c"q_audio")?),
                q_text: std::mem::transmute::<*const c_void, FnQText>(req_proc(module, c"q_text")?),
                q_likely: std::mem::transmute::<*const c_void, FnQLikely>(req_proc(module, c"q_likely")?),
                q_times: opt_proc(module, c"q_times").map(|p| std::mem::transmute::<*const c_void, FnQTimes>(p)),
                q_close: std::mem::transmute::<*const c_void, FnQClose>(req_proc(module, c"q_close")?),
            })
        }
    }
}

/// Live handle to `qasr_cpu_*.dll`.
pub struct CpuQwenHandle {
    lib: CpuQwenLib,
    raw: *mut c_void,
    hidden: usize,
    vocab: usize,
    build: String,
}

// SAFETY: Exclusively owns `raw`; all calls take `&mut self`.
unsafe impl Send for CpuQwenHandle {}

impl CpuQwenHandle {
    pub fn open(dll: &Path, packed: &Path, threads: usize) -> std::result::Result<Self, LoadError> {
        let lib = CpuQwenLib::open(dll).map_err(LoadError::System)?;
        let wide = HSTRING::from(packed);
        let thread_count = c_int::try_from(threads.max(1)).unwrap_or(8);
        let open_fn = lib.q_open;
        let path_ptr = wide.as_ptr();
        let raw = unsafe { seh_try(|| open_fn(path_ptr, thread_count)) }.map_err(|c| seh_to_load_error(c, "q_open"))?;
        if raw.is_null() {
            let io_err = std::io::Error::last_os_error();
            if io_err.raw_os_error() == Some(ERROR_FILE_CORRUPT) {
                return Err(LoadError::Corrupt(format!("{} reported damaged pack", dll.display())));
            }
            return Err(LoadError::System(EngineError::new(format!(
                "{} can't run {}",
                dll.display(),
                packed.display()
            ))));
        }
        let dims = PackView::open(packed).and_then(|v| v.read_i32("config")).and_then(|cfg| {
            let hidden = cfg.get(1).copied().unwrap_or(0);
            let vocab = cfg.get(5).copied().unwrap_or(0);
            if hidden <= 0 || vocab <= 0 {
                Err(LoadError::Corrupt("invalid Qwen3-ASR config dimensions".into()))
            } else {
                Ok((hidden as usize, vocab as usize))
            }
        });
        let (hidden, vocab) = match dims {
            Ok(d) => d,
            Err(err) => {
                unsafe { (lib.q_close)(raw) };
                return Err(err);
            }
        };
        let build = dll.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Self { lib, raw, hidden, vocab, build })
    }

    pub fn times(&self) -> Option<[f64; 8]> {
        let call = self.lib.q_times?;
        let ptr = unsafe { call(self.raw) };
        if ptr.is_null() {
            return None;
        }
        let mut out = [0.0; 8];
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(ptr, 8) });
        Some(out)
    }
}

impl Drop for CpuQwenHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.lib.q_close)(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Abstract backend for `CpuQwenDecoder` (implemented by `CpuQwenHandle` and unit-test mocks).
pub trait CpuQwenBackend: Send {
    fn build_name(&self) -> &str;
    fn audio(&mut self, mel: &[f32], frames: usize, width: usize, drop_flag: Option<&AtomicI32>) -> Result<Vec<f32>>;
    fn text(&mut self, rows: &[f32], n_rows: usize, start: usize, wanted: usize) -> Result<Vec<i32>>;
    fn likely(&mut self, token: i32) -> f64;
}

impl CpuQwenBackend for Box<dyn CpuQwenBackend> {
    fn build_name(&self) -> &str {
        (**self).build_name()
    }
    fn audio(&mut self, mel: &[f32], frames: usize, width: usize, drop_flag: Option<&AtomicI32>) -> Result<Vec<f32>> {
        (**self).audio(mel, frames, width, drop_flag)
    }
    fn text(&mut self, rows: &[f32], n_rows: usize, start: usize, wanted: usize) -> Result<Vec<i32>> {
        (**self).text(rows, n_rows, start, wanted)
    }
    fn likely(&mut self, token: i32) -> f64 {
        (**self).likely(token)
    }
}

impl CpuQwenBackend for CpuQwenHandle {
    fn build_name(&self) -> &str {
        &self.build
    }

    fn audio(&mut self, mel: &[f32], frames: usize, width: usize, drop_flag: Option<&AtomicI32>) -> Result<Vec<f32>> {
        if frames == 0 {
            return Ok(Vec::new());
        }
        if width != self.hidden {
            return Err(EngineError::new(format!(
                "q_audio width mismatch: got {width}, model hidden is {}",
                self.hidden
            )));
        }
        let _ = c_int::try_from(frames).map_err(|_| EngineError::new("q_audio frames overflow"))?;
        let need_mel = frames.checked_mul(128).ok_or_else(|| EngineError::new("q_audio mel size overflow"))?;
        if mel.len() < need_mel {
            return Err(EngineError::new(format!("q_audio mel buffer too small: got {}, need {need_mel}", mel.len())));
        }
        let hidden = self.hidden;
        let max_rows = frames
            .div_ceil(100)
            .checked_mul(TOKENS_PER_SECOND)
            .ok_or_else(|| EngineError::new("q_audio row count overflow"))?;
        let total_out = max_rows.checked_mul(hidden).ok_or_else(|| EngineError::new("q_audio output size overflow"))?;
        let mut out = vec![0.0_f32; total_out];
        let mut written_rows = 0usize;
        let at_once = if drop_flag.is_some() { WINDOW_FRAMES } else { frames };

        let mut start = 0;
        while start < frames {
            if is_dropped(drop_flag) {
                break;
            }
            let len = at_once.min(frames - start);
            let len_i = c_int::try_from(len).map_err(|_| EngineError::new("q_audio window overflow"))?;
            let window_max = len.div_ceil(100) * TOKENS_PER_SECOND;
            if written_rows.checked_add(window_max).is_none_or(|end| end > max_rows) {
                return Err(EngineError::new("q_audio output buffer capacity exceeded"));
            }
            let mut window = vec![0.0_f32; 128 * len];
            for m in 0..128 {
                window[m * len..(m + 1) * len].copy_from_slice(&mel[m * frames + start..m * frames + start + len]);
            }
            let audio_fn = self.lib.q_audio;
            let raw = self.raw;
            let win_ptr = window.as_ptr();
            let dst_ptr = out[written_rows * hidden..].as_mut_ptr();
            let got = unsafe { seh_try(|| audio_fn(raw, win_ptr, len_i, dst_ptr)) }
                .map_err(|c| seh_to_engine_error(c, "q_audio"))?;
            written_rows += (got.max(0) as usize).min(window_max);
            start += len;
        }
        out.truncate(written_rows * hidden);
        Ok(out)
    }

    fn text(&mut self, rows: &[f32], n_rows: usize, start: usize, wanted: usize) -> Result<Vec<i32>> {
        if n_rows == 0 || wanted == 0 || wanted > n_rows {
            return Err(EngineError::new(format!("q_text invalid n_rows={n_rows}, wanted={wanted}")));
        }
        let need_rows =
            n_rows.checked_mul(self.hidden).ok_or_else(|| EngineError::new("q_text input size overflow"))?;
        if rows.len() < need_rows {
            return Err(EngineError::new(format!(
                "q_text rows buffer too small: got {}, need {need_rows}",
                rows.len()
            )));
        }
        let n_i = c_int::try_from(n_rows).map_err(|_| EngineError::new("q_text n_rows overflow"))?;
        let start_i = c_int::try_from(start).map_err(|_| EngineError::new("q_text start overflow"))?;
        let wanted_i = c_int::try_from(wanted).map_err(|_| EngineError::new("q_text wanted overflow"))?;
        let mut choices = vec![0i32; wanted];
        let text_fn = self.lib.q_text;
        let raw = self.raw;
        let rows_ptr = rows.as_ptr();
        let out_ptr = choices.as_mut_ptr();
        let rc = unsafe { seh_try(|| text_fn(raw, rows_ptr, n_i, start_i, wanted_i, out_ptr)) }
            .map_err(|c| seh_to_engine_error(c, "q_text"))?;
        if rc < 0 {
            return Err(EngineError::new("qasr_cpu ran out of memory"));
        }
        Ok(choices)
    }

    fn likely(&mut self, token: i32) -> f64 {
        if token < 0 || (token as usize) >= self.vocab {
            return 0.0;
        }
        let likely_fn = self.lib.q_likely;
        let raw = self.raw;
        unsafe { seh_try(|| likely_fn(raw, token)) }.unwrap_or(0.0)
    }
}

/// Stateful greedy + speculative decoder over any [`CpuQwenBackend`] with KV prefix caching.
pub struct CpuQwenDecoder<B: CpuQwenBackend> {
    pub backend: B,
    width: usize,
    cached_prompt: Option<Vec<f32>>,
}

impl<B: CpuQwenBackend> CpuQwenDecoder<B> {
    pub fn new(backend: B, width: usize) -> Self {
        Self { backend, width, cached_prompt: None }
    }

    pub fn audio(&mut self, mel: &[f32], frames: usize, drop_flag: Option<&AtomicI32>) -> Result<Vec<f32>> {
        self.backend.audio(mel, frames, self.width, drop_flag)
    }

    /// Runs greedy decoding with speculative draft verification, `NOBODY` silence gating,
    /// loop stop, and droppable chunked prompt reads.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &mut self,
        prompt: &[f32],
        drafted: &[i32],
        embeds: &dyn Fn(&[i32]) -> Vec<f32>,
        budget: usize,
        eos: &[i32],
        told: usize,
        nobody: i32,
        drop_flag: Option<&AtomicI32>,
    ) -> Result<Vec<i32>> {
        let draft_tokens = if !drafted.is_empty() && !eos.is_empty() {
            let mut d = drafted.to_vec();
            d.push(*eos.last().unwrap());
            d
        } else {
            Vec::new()
        };
        let mut draft = Draft::new(draft_tokens);
        let mut proposal = draft.propose(drafted.len() + 1);
        let drafted_embeds = if proposal.is_empty() { Vec::new() } else { embeds(&proposal) };

        let Some(all_choices) = self.read_prompt(prompt, &drafted_embeds, told, drop_flag)? else {
            return Ok(Vec::new());
        };
        if told > 0 && all_choices[0] == nobody && self.backend.likely(nobody) > SURE_OF_NOBODY {
            return Ok(Vec::new());
        }
        let mut choices = all_choices[told..].to_vec();
        let mut kept = prompt.len() / self.width;
        let mut tokens = Vec::new();

        while !is_dropped(drop_flag) {
            let mut accepted = 0usize;
            while accepted < proposal.len() && choices[accepted] == proposal[accepted] {
                accepted += 1;
            }
            let mut new_tokens = Vec::with_capacity(accepted + 1);
            new_tokens.extend_from_slice(&proposal[..accepted]);
            new_tokens.push(choices[accepted]);
            for &tok in &new_tokens {
                if eos.contains(&tok) {
                    return Ok(tokens);
                }
                tokens.push(tok);
                if tokens.len() == budget || is_looping(&tokens, budget) {
                    return Ok(tokens);
                }
            }
            draft.advance(&new_tokens);
            kept += accepted;
            proposal = draft.propose(PASS_WIDTH - 1);
            let mut feed = Vec::with_capacity(1 + proposal.len());
            feed.push(*new_tokens.last().unwrap());
            feed.extend_from_slice(&proposal);
            let feed_embeds = embeds(&feed);
            choices = self.backend.text(&feed_embeds, feed.len(), kept, feed.len())?;
            kept += 1;
        }
        Ok(tokens)
    }

    fn read_prompt(
        &mut self,
        prompt: &[f32],
        drafted: &[f32],
        told: usize,
        drop_flag: Option<&AtomicI32>,
    ) -> Result<Option<Vec<i32>>> {
        let w = self.width;
        let prompt_rows = prompt.len() / w;
        let drafted_rows = drafted.len() / w;
        // Clear cache before running so any error forces the next clip to start fresh.
        let cached = self.cached_prompt.take();
        let known = cached.as_deref().map_or(0, |c| shared_rows(c, &prompt[..prompt_rows.saturating_sub(told) * w], w));

        let tail_prompt = &prompt[known * w..];
        let mut rows = Vec::with_capacity(tail_prompt.len() + drafted.len());
        rows.extend_from_slice(tail_prompt);
        rows.extend_from_slice(drafted);

        let total_rows = rows.len() / w;
        let wanted = told + 1 + drafted_rows;
        let step = if drop_flag.is_some() { ROWS_AT_ONCE } else { total_rows.max(1) };
        let limit = total_rows.saturating_sub(wanted).max(1);

        let mut starts = Vec::new();
        let mut s = 0;
        while s < limit {
            starts.push(s);
            s += step;
        }
        starts.push(total_rows);

        let mut choices = Vec::new();
        for pair in starts.windows(2) {
            let (start, end) = (pair[0], pair[1]);
            if is_dropped(drop_flag) {
                self.cached_prompt = Some(prompt[..(known + start).min(prompt_rows) * w].to_vec());
                return Ok(None);
            }
            let want = if end == total_rows { wanted } else { 1 };
            choices = self.backend.text(&rows[start * w..end * w], end - start, known + start, want)?;
        }
        self.cached_prompt = Some(prompt.to_vec());
        Ok(Some(choices))
    }
}

/// Counts identical leading rows shared between `cached` and `prompt`, never matching `prompt`'s last row.
pub fn shared_rows(cached: &[f32], prompt: &[f32], width: usize) -> usize {
    if width == 0 {
        return 0;
    }
    let cached_rows = cached.len() / width;
    let prompt_rows = prompt.len() / width;
    let most = cached_rows.min(prompt_rows.saturating_sub(1));
    for r in 0..most {
        if cached[r * width..(r + 1) * width] != prompt[r * width..(r + 1) * width] {
            return r;
        }
    }
    most
}

fn is_dropped(drop_flag: Option<&AtomicI32>) -> bool {
    drop_flag.is_some_and(|f| f.load(Ordering::Acquire) != 0)
}

/// Background drafting engine lifecycle (for Phonon behind CPU Qwen3-ASR).
pub trait BackgroundDrafter: Send + Sync {
    fn load_model(&self) -> Result<()>;
    fn transcribe_draft(&self, samples: &[f32]) -> Result<String>;
    fn recording_begins(&self);
    fn dispose(&self);
}

/// What another engine makes of the samples, empty when it makes nothing of them.
pub type ExternalDrafter = Arc<dyn Fn(&[f32]) -> String + Send + Sync>;
type FetchHook = Arc<dyn Fn(&Path) + Send + Sync>;

struct Loaded {
    decoder: CpuQwenDecoder<Box<dyn CpuQwenBackend>>,
    embed_bf16: Bf16Buf,
    hidden: usize,
    tokenizer: Tokenizer,
    eos: Vec<i32>,
    packed: PathBuf,
}

struct DraftState {
    drafter: Option<ExternalDrafter>,
    asked: bool,
    ready_engine: bool,
    disposed: bool,
}

/// Qwen3-ASR on the processor (`qasr_cpu_*.dll`) with optional background Phonon drafter.
pub struct CpuQwen3AsrAdapter {
    snapshot: PathBuf,
    language: String,
    dll_override: Option<PathBuf>,
    packed_override: Option<PathBuf>,
    draft_engine: Option<Arc<dyn BackgroundDrafter>>,
    loaded: Mutex<Option<Loaded>>,
    draft_state: Arc<Mutex<DraftState>>,
    fetch_hook: Mutex<Option<FetchHook>>,
}

impl CpuQwen3AsrAdapter {
    pub fn new(
        snapshot: PathBuf,
        language: &str,
        dll_override: Option<PathBuf>,
        draft_engine: Option<Arc<dyn BackgroundDrafter>>,
    ) -> Self {
        let lang = if language_name(language).is_some() { language.to_owned() } else { "en".to_owned() };
        Self {
            snapshot,
            language: lang,
            dll_override,
            packed_override: None,
            draft_engine,
            loaded: Mutex::new(None),
            draft_state: Arc::new(Mutex::new(DraftState {
                drafter: None,
                asked: false,
                ready_engine: false,
                disposed: false,
            })),
            fetch_hook: Mutex::new(None),
        }
    }

    pub fn with_packed_path(mut self, packed: PathBuf) -> Self {
        self.packed_override = Some(packed);
        self
    }

    pub fn packed_path(&self) -> PathBuf {
        self.packed_override.clone().unwrap_or_else(|| self.snapshot.join(PACK_DIRECTORY_NAME).join("qwen3-asr.bin"))
    }

    /// Sets an external drafter (e.g. dictation's active Parakeet engine during a meeting).
    /// Suppresses loading the internal `draft_engine`.
    pub fn set_external_drafter(&self, drafter: ExternalDrafter) {
        let mut ds = self.draft_state.lock().unwrap_or_else(|e| e.into_inner());
        ds.drafter = Some(drafter);
    }

    pub fn has_drafter(&self) -> bool {
        self.draft_state.lock().unwrap_or_else(|e| e.into_inner()).drafter.is_some()
    }

    pub fn load_model(&self) -> Result<()> {
        let started = Instant::now();
        let dll = match &self.dll_override {
            Some(p) => p.clone(),
            None => processor_engine("qasr")?,
        };
        let packed = self.packed_path();
        let snapshot = self.snapshot.clone();

        let ckpt = SafetensorsCheckpoint::open_snapshot(&snapshot).map_err(|_| EngineError::incomplete())?;
        let emb_shape = ckpt.shape(EMBEDDING_KEY).map_err(|_| EngineError::damaged())?.to_vec();
        let hidden = *emb_shape.get(1).ok_or_else(EngineError::damaged)?;
        let embed_bf16 = ckpt.read_bf16_buf(EMBEDDING_KEY).map_err(|_| EngineError::damaged())?;

        let tokenizer = Tokenizer::from_file(snapshot.join("tokenizer.json"))
            .map_err(|e| EngineError::new(format!("The model's tokenizer can't be used. {e}")))?;
        let eos = read_eos_ids(&snapshot)?;

        let handle = load_packed(
            &packed,
            |writer| cpu_qwen3_asr_pack::pack(&snapshot, writer),
            |path| CpuQwenHandle::open(&dll, path, engine_threads()),
        )?;
        let build = handle.build_name().to_owned();
        let decoder = CpuQwenDecoder::new(Box::new(handle) as Box<dyn CpuQwenBackend>, hidden);

        *self.loaded.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(Loaded { decoder, embed_bf16, hidden, tokenizer, eos, packed });
        {
            let mut ds = self.draft_state.lock().unwrap_or_else(|e| e.into_inner());
            ds.disposed = false;
        }
        log::info!("[load_model Qwen3-ASR cpu] {build} in {:.2}s", started.elapsed().as_secs_f64());
        if self.language == "en" {
            self.ask_for_drafter();
        }
        Ok(())
    }

    pub fn is_model_loaded(&self) -> bool {
        self.loaded.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    pub fn dispose(&self) {
        let _ = self.loaded.lock().unwrap_or_else(|e| e.into_inner()).take();
        let should_dispose_engine = {
            let mut ds = self.draft_state.lock().unwrap_or_else(|e| e.into_inner());
            ds.drafter = None;
            ds.asked = false;
            ds.disposed = true;
            let was_ready = ds.ready_engine;
            ds.ready_engine = false;
            was_ready
        };
        if should_dispose_engine && let Some(engine) = &self.draft_engine {
            engine.dispose();
        }
    }

    fn ask_for_drafter(&self) {
        let Some(engine) = self.draft_engine.clone() else {
            return;
        };
        {
            let mut ds = self.draft_state.lock().unwrap_or_else(|e| e.into_inner());
            if ds.drafter.is_some() || ds.asked || ds.disposed {
                return;
            }
            ds.asked = true;
        }
        let draft_state = Arc::clone(&self.draft_state);
        let _ = std::thread::Builder::new().name("drafter".into()).spawn(move || {
            if let Err(err) = engine.load_model() {
                log::warn!("The drafting engine did not load, so Qwen3-ASR writes token by token: {err}");
                return;
            }
            let engine_for_closure = Arc::clone(&engine);
            let keep = {
                let mut ds = draft_state.lock().unwrap_or_else(|e| e.into_inner());
                if ds.asked && !ds.disposed {
                    ds.ready_engine = true;
                    ds.drafter = Some(Arc::new(move |samples: &[f32]| {
                        engine_for_closure.transcribe_draft(samples).unwrap_or_default()
                    }));
                    true
                } else {
                    false
                }
            };
            if !keep {
                engine.dispose();
            }
        });
    }

    fn draft_tokens(&self, samples: &[f32], language: Option<&str>, tokenizer: &Tokenizer) -> Vec<i32> {
        if language != Some("en") {
            return Vec::new();
        }
        let drafter = self.draft_state.lock().unwrap_or_else(|e| e.into_inner()).drafter.clone();
        let Some(drafter) = drafter else {
            return Vec::new();
        };
        let text = drafter(samples);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        encode_text(tokenizer, trimmed).unwrap_or_default()
    }
}

impl SpeechEngine for CpuQwen3AsrAdapter {
    fn transcribe(&self, samples: &[f32], options: &TranscribeOptions<'_>) -> Result<Transcript> {
        let started = Instant::now();
        let language = options.language.filter(|code| language_name(code).is_some());
        if language == Some("en") {
            self.ask_for_drafter();
        }
        let drop_flag = options.so_far.map(|sf| &sf.drop);

        let mut guard = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
        let Some(loaded) = guard.as_mut() else {
            return Err(EngineError::not_loaded());
        };

        let longest = if matches!(language, Some("hi") | None) { HINDI_PIECE_SECONDS } else { PIECE_SECONDS };
        let pieces = split_at_pauses(samples, longest * SAMPLE_RATE);
        let pieces = if pieces.is_empty() { vec![samples] } else { pieces };

        let mut read_piece = |piece: &[f32]| -> Result<String> {
            if is_dropped(drop_flag) {
                return Ok(String::new());
            }
            let draft = self.draft_tokens(piece, language, &loaded.tokenizer);
            let (prefix_str, suffix_str) = prompt_text(options.context, language);
            let prefix_ids = encode_text(&loaded.tokenizer, &prefix_str)?;
            let suffix_ids = encode_text(&loaded.tokenizer, &suffix_str)?;
            let asr_mark_ids = encode_text(&loaded.tokenizer, ASR_TEXT_MARK)?;
            let nobody_id = encode_text(&loaded.tokenizer, NOBODY)?.first().copied().unwrap_or(-1);
            let told = if !asr_mark_ids.is_empty() && suffix_ids.ends_with(&asr_mark_ids) { 2 } else { 0 };

            let padded_slice;
            let audio_in: &[f32] = if piece.len() < SHORTEST_SAMPLES {
                padded_slice = [piece, &vec![0.0_f32; SHORTEST_SAMPLES - piece.len()]].concat();
                &padded_slice
            } else {
                piece
            };
            let (mel, mel_frames) = log_mel_features(audio_in);
            let audio_embeds = loaded.decoder.audio(&mel, mel_frames, drop_flag)?;

            let lookup = |ids: &[i32]| -> Vec<f32> { embed_rows(&loaded.embed_bf16, loaded.hidden, ids) };
            let mut prompt = lookup(&prefix_ids);
            prompt.extend_from_slice(&audio_embeds);
            prompt.extend_from_slice(&lookup(&suffix_ids));

            let budget =
                new_token_budget(piece.len() as f64 / SAMPLE_RATE as f64).min(MAX_RESPONSE_TOKENS - PASS_WIDTH);
            let tokens =
                loaded.decoder.decode(&prompt, &draft, &lookup, budget, &loaded.eos, told, nobody_id, drop_flag)?;
            let raw_text = decode_tokens(&loaded.tokenizer, &tokens)?;
            Ok(raw_text.rsplit(ASR_TEXT_MARK).next().unwrap_or("").trim().to_owned())
        };

        let mut initial = Vec::with_capacity(pieces.len());
        for piece in &pieces {
            initial.push(read_piece(piece)?);
        }
        let merged = if pieces.len() <= 1 || is_dropped(drop_flag) {
            initial
        } else {
            let mut err: Option<EngineError> = None;
            let m = mended(&initial, &pieces, |seam, _| match read_piece(seam) {
                Ok(t) => t,
                Err(e) => {
                    err = Some(e);
                    String::new()
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
            m
        };

        let joined = merged.into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ");
        let clean = romanize(&fold_loops(&joined));
        let lang = language.map(str::to_owned).unwrap_or_else(|| heard_language(&joined).to_owned());
        Ok(Transcript::new(clean, (!lang.is_empty()).then_some(lang.as_str()), 0.0, started.elapsed().as_secs_f64()))
    }

    fn takes_hint(&self) -> bool {
        true
    }

    fn recording_begins(&self) {
        let ready = self.draft_state.lock().unwrap_or_else(|e| e.into_inner()).ready_engine;
        if ready && let Some(engine) = &self.draft_engine {
            engine.recording_begins();
        }
        // One at work has its weights in memory already, and the microphone waits for this.
        let Ok(loaded) = self.loaded.try_lock() else { return };
        let packed = loaded.as_ref().map_or_else(|| self.packed_path(), |loaded| loaded.packed.clone());
        drop(loaded);
        if let Some(hook) = self.fetch_hook.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            hook(&packed);
        } else {
            fetch(packed, None);
        }
    }

    fn packed_file(&self) -> Option<PathBuf> {
        Some(self.packed_path())
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            encoder_device: "CPU".to_owned(),
            note: None,
            works_ahead: false,
            works_ahead_only_at_pauses: false,
            supports_alternatives: false,
        }
    }
}

fn embed_rows(table: &[u16], hidden: usize, ids: &[i32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(ids.len() * hidden);
    let vocab_rows = table.len() / hidden;
    for &id in ids {
        let r = (id.max(0) as usize).min(vocab_rows.saturating_sub(1));
        for &b in &table[r * hidden..(r + 1) * hidden] {
            out.push(bf16_to_f32(b));
        }
    }
    out
}

fn encode_text(tokenizer: &Tokenizer, text: &str) -> Result<Vec<i32>> {
    let enc = tokenizer.encode_fast(text, false).map_err(|e| EngineError::new(e.to_string()))?;
    Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
}

fn decode_tokens(tokenizer: &Tokenizer, tokens: &[i32]) -> Result<String> {
    let ids: Vec<u32> = tokens.iter().filter_map(|&t| u32::try_from(t).ok()).collect();
    tokenizer.decode(&ids, true).map_err(|e| EngineError::new(e.to_string()))
}

fn read_eos_ids(snapshot: &Path) -> Result<Vec<i32>> {
    let raw = fs::read_to_string(snapshot.join("generation_config.json")).map_err(|_| EngineError::incomplete())?;
    let val: Value = serde_json::from_str(&raw).map_err(|_| EngineError::damaged())?;
    let eos = &val["eos_token_id"];
    if let Some(n) = eos.as_i64() {
        return Ok(vec![n as i32]);
    }
    if let Some(arr) = eos.as_array() {
        let ids: Vec<i32> = arr.iter().filter_map(|v| v.as_i64().map(|n| n as i32)).collect();
        if !ids.is_empty() {
            return Ok(ids);
        }
    }
    Err(EngineError::damaged())
}

unsafe fn opt_proc(module: HMODULE, name: &std::ffi::CStr) -> Option<*const c_void> {
    unsafe { GetProcAddress(module, PCSTR(name.as_ptr().cast())) }.map(|p| p as *const c_void)
}

unsafe fn req_proc(module: HMODULE, name: &std::ffi::CStr) -> Result<*const c_void> {
    unsafe { opt_proc(module, name) }
        .ok_or_else(|| EngineError::new(format!("qasr_cpu.dll is missing symbol {}", name.to_string_lossy())))
}

#[cfg(test)]
mod tests {
    use std::sync::Condvar;
    use std::time::Duration;

    use super::*;

    const EOS: [i32; 2] = [48, 49];

    struct MadeUpModel {
        cache: Vec<i32>,
        rows_read: usize,
        longest_extra: usize,
        fails: bool,
        sureness: f64,
        stuck: bool,
        drop_after_passes: Option<(usize, Arc<AtomicI32>)>,
        drop_on_second_chunk: Option<Arc<AtomicI32>>,
        passes: usize,
    }

    impl MadeUpModel {
        fn new() -> Self {
            Self {
                cache: Vec::new(),
                rows_read: 0,
                longest_extra: 0,
                fails: false,
                sureness: 1.0,
                stuck: false,
                drop_after_passes: None,
                drop_on_second_chunk: None,
                passes: 0,
            }
        }

        fn next_token(tokens: &[i32], stuck: bool) -> i32 {
            if stuck {
                return 7 + (tokens.len() % 2) as i32;
            }
            let sum: i64 = tokens.iter().enumerate().map(|(i, &t)| (i as i64 + 1) * i64::from(t)).sum();
            ((sum * 7 + 3).rem_euclid(50)) as i32
        }
    }

    impl CpuQwenBackend for MadeUpModel {
        fn build_name(&self) -> &str {
            "mock"
        }

        fn audio(
            &mut self,
            _mel: &[f32],
            _frames: usize,
            _width: usize,
            _drop: Option<&AtomicI32>,
        ) -> Result<Vec<f32>> {
            Ok(vec![0.0])
        }

        fn text(&mut self, rows: &[f32], n_rows: usize, start: usize, wanted: usize) -> Result<Vec<i32>> {
            if self.fails {
                return Err(EngineError::new("not enough memory"));
            }
            self.passes += 1;
            if let Some((at, flag)) = &self.drop_after_passes
                && self.passes == *at
            {
                flag.store(1, Ordering::Release);
            }
            if let Some(flag) = &self.drop_on_second_chunk
                && start > 0
            {
                flag.store(1, Ordering::Release);
            }
            assert!(start <= self.cache.len());
            self.longest_extra = self.longest_extra.max(n_rows.saturating_sub(wanted));
            self.cache.truncate(start);
            self.cache.extend(rows.iter().map(|&v| v as i32));
            self.rows_read += n_rows;
            let first = self.cache.len() - wanted + 1;
            Ok((0..wanted).map(|i| Self::next_token(&self.cache[..first + i], self.stuck)).collect())
        }

        fn likely(&mut self, _token: i32) -> f64 {
            self.sureness
        }
    }

    fn rows_of(ids: &[i32]) -> Vec<f32> {
        ids.iter().map(|&t| t as f32).collect()
    }

    fn one_by_one(prompt: &[i32], budget: usize, stuck: bool) -> Vec<i32> {
        let mut written = Vec::new();
        while written.len() < budget && !is_looping(&written, budget) {
            let mut full = prompt.to_vec();
            full.extend_from_slice(&written);
            let tok = MadeUpModel::next_token(&full, stuck);
            if EOS.contains(&tok) {
                break;
            }
            written.push(tok);
        }
        written
    }

    #[test]
    fn drafts_never_change_decoded_tokens_however_wrong_they_are() {
        for seed in 0u64..10 {
            let mut s = seed.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let prompt: Vec<i32> = (0..30)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((s >> 40) % 48) as i32
                })
                .collect();
            let expected = one_by_one(&prompt, 40, false);
            let mut off = expected.clone();
            if off.len() > 5 {
                off[5] = 1;
            }
            let drafts = [
                vec![],
                expected.clone(),
                expected[..expected.len().min(3)].to_vec(),
                off,
                expected[expected.len().min(4)..].to_vec(),
                [expected.as_slice(), expected.as_slice()].concat(),
            ];
            for draft in drafts {
                let mut dec = CpuQwenDecoder::new(MadeUpModel::new(), 1);
                let got = dec.decode(&rows_of(&prompt), &draft, &rows_of, 40, &EOS, 0, -1, None).unwrap();
                assert_eq!(got, expected);
            }
        }
    }

    #[test]
    fn nobody_silence_gate_triggers_only_when_language_forced_and_sureness_exceeds_threshold() {
        let prompt = vec![3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8];
        let text = one_by_one(&prompt, 40, false);
        let instead_of_lang = MadeUpModel::next_token(&prompt[..prompt.len() - 2], false);
        let other = (instead_of_lang + 1) % 50;

        for draft in [vec![], text.clone()] {
            let mut m = MadeUpModel::new();
            m.sureness = 0.999;
            let mut dec = CpuQwenDecoder::new(m, 1);
            assert!(
                dec.decode(&rows_of(&prompt), &draft, &rows_of, 40, &EOS, 2, instead_of_lang, None).unwrap().is_empty()
            );

            let mut m2 = MadeUpModel::new();
            m2.sureness = 0.98;
            let mut dec2 = CpuQwenDecoder::new(m2, 1);
            assert_eq!(
                dec2.decode(&rows_of(&prompt), &draft, &rows_of, 40, &EOS, 2, instead_of_lang, None).unwrap(),
                text
            );

            let mut m3 = MadeUpModel::new();
            m3.sureness = 0.999;
            let mut dec3 = CpuQwenDecoder::new(m3, 1);
            assert_eq!(dec3.decode(&rows_of(&prompt), &draft, &rows_of, 40, &EOS, 2, other, None).unwrap(), text);
        }
    }

    #[test]
    fn stuck_model_stops_halfway_regardless_of_draft() {
        let budget = new_token_budget(8.0);
        let mut expected = Vec::new();
        for _ in 0..48 {
            expected.push(8);
            expected.push(7);
        }
        expected.push(8);
        assert_eq!(expected.len(), budget / 2 + 1);

        let repeated_draft: Vec<i32> = std::iter::repeat_n([8, 7], 100).flatten().collect();
        for draft in [vec![], repeated_draft, vec![3; 30]] {
            let mut m = MadeUpModel::new();
            m.stuck = true;
            let mut dec = CpuQwenDecoder::new(m, 1);
            let got = dec.decode(&rows_of(&[1, 2, 3]), &draft, &rows_of, budget, &EOS, 0, -1, None).unwrap();
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn kv_prefix_cache_reuses_shared_rows_and_partial_dropped_chunks_and_recovers_after_oom() {
        let names: Vec<i32> = (1..=40).collect();
        let mut dec = CpuQwenDecoder::new(MadeUpModel::new(), 1);
        let p1 = [names.as_slice(), &[7, 8, 9]].concat();
        dec.decode(&rows_of(&p1), &[], &rows_of, 1, &EOS, 0, -1, None).unwrap();
        dec.backend.rows_read = 0;

        let p2 = [names.as_slice(), &[5, 6]].concat();
        let got = dec.decode(&rows_of(&p2), &[], &rows_of, 1, &EOS, 0, -1, None).unwrap();
        assert_eq!(dec.backend.rows_read, 2);
        assert_eq!(got, one_by_one(&p2, 1, false));

        // Chunked prompt reads never feed more than ROWS_AT_ONCE extra rows and match unchunked output.
        for size in [3usize, 49, 50, 99, 199] {
            let prompt: Vec<i32> = (0..size).map(|i| (i * 11 % 48) as i32).collect();
            let expected = one_by_one(&prompt, 40, false);
            let flag = AtomicI32::new(0);
            let mut dec_c = CpuQwenDecoder::new(MadeUpModel::new(), 1);
            let got_c = dec_c.decode(&rows_of(&prompt), &expected, &rows_of, 40, &EOS, 2, -1, Some(&flag)).unwrap();
            assert_eq!(got_c, expected);
            assert!(dec_c.backend.longest_extra <= ROWS_AT_ONCE);
        }

        // Dropped during second chunk caches the already-read prefix for the next prompt.
        let names60: Vec<i32> = (0..60).map(|i| i % 48).collect();
        let flag = Arc::new(AtomicI32::new(0));
        let mut m = MadeUpModel::new();
        m.drop_on_second_chunk = Some(Arc::clone(&flag));
        let mut dec_d = CpuQwenDecoder::new(m, 1);
        let long_p = [names60.as_slice(), &vec![7; 140]].concat();
        let abandoned = dec_d.decode(&rows_of(&long_p), &[], &rows_of, 20, &EOS, 2, -1, Some(&flag)).unwrap();
        assert!(abandoned.is_empty());
        assert_eq!(dec_d.backend.rows_read, 2 * ROWS_AT_ONCE);

        dec_d.backend.drop_on_second_chunk = None;
        dec_d.backend.rows_read = 0;
        let next_p = [names60.as_slice(), &[9; 30]].concat();
        let got_next = dec_d.decode(&rows_of(&next_p), &[], &rows_of, 1, &EOS, 0, -1, None).unwrap();
        assert_eq!(got_next, one_by_one(&next_p, 1, false));
        assert_eq!(dec_d.backend.rows_read, 30);

        // OOM resets cached prompt so the next clip starts fresh without panicking.
        let mut dec_oom = CpuQwenDecoder::new(MadeUpModel::new(), 1);
        let p = vec![2, 7, 1, 8];
        dec_oom.decode(&rows_of(&p), &[], &rows_of, 5, &EOS, 0, -1, None).unwrap();
        dec_oom.backend.fails = true;
        assert!(dec_oom.decode(&rows_of(&[2, 7, 1, 8, 1]), &[], &rows_of, 5, &EOS, 0, -1, None).is_err());
        dec_oom.backend.fails = false;
        dec_oom.backend.cache.clear();
        assert_eq!(
            dec_oom.decode(&rows_of(&p), &[], &rows_of, 5, &EOS, 0, -1, None).unwrap(),
            one_by_one(&p, 5, false)
        );
    }

    struct FakePhonon {
        asked: (Mutex<bool>, Condvar),
        allow_finish: (Mutex<bool>, Condvar),
        disposed: (Mutex<bool>, Condvar),
        rec_begins: Mutex<Vec<&'static str>>,
    }

    impl FakePhonon {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                asked: (Mutex::new(false), Condvar::new()),
                allow_finish: (Mutex::new(false), Condvar::new()),
                disposed: (Mutex::new(false), Condvar::new()),
                rec_begins: Mutex::new(Vec::new()),
            })
        }

        fn wait_asked(&self, ms: u64) -> bool {
            let (m, cv) = &self.asked;
            let g = m.lock().unwrap();
            let (g, _) = cv.wait_timeout_while(g, Duration::from_millis(ms), |v| !*v).unwrap();
            *g
        }

        fn unblock(&self) {
            let (m, cv) = &self.allow_finish;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }

        fn wait_disposed(&self, ms: u64) -> bool {
            let (m, cv) = &self.disposed;
            let g = m.lock().unwrap();
            let (g, _) = cv.wait_timeout_while(g, Duration::from_millis(ms), |v| !*v).unwrap();
            *g
        }
    }

    impl BackgroundDrafter for FakePhonon {
        fn load_model(&self) -> Result<()> {
            {
                let (m, cv) = &self.asked;
                *m.lock().unwrap() = true;
                cv.notify_all();
            }
            let (m, cv) = &self.allow_finish;
            let g = m.lock().unwrap();
            let _ = cv.wait_timeout_while(g, Duration::from_secs(5), |v| !*v).unwrap();
            Ok(())
        }

        fn transcribe_draft(&self, _samples: &[f32]) -> Result<String> {
            Ok("drafted".into())
        }

        fn recording_begins(&self) {
            self.rec_begins.lock().unwrap().push("phonon");
        }

        fn dispose(&self) {
            let (m, cv) = &self.disposed;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
    }

    #[test]
    fn async_phonon_drafter_lifecycle_disposes_if_parent_disposes_mid_load_and_fetches_once_ready() {
        // Dispose while drafter is still loading -> drafter disposes itself once load finishes.
        let phonon = FakePhonon::new();
        let adapter = CpuQwen3AsrAdapter::new(PathBuf::from("not-read"), "en", None, Some(phonon.clone()));
        adapter.ask_for_drafter();
        assert!(phonon.wait_asked(2000));
        adapter.dispose();
        phonon.unblock();
        assert!(phonon.wait_disposed(2000));
        assert!(!adapter.has_drafter());

        // External drafter suppresses background Phonon loading.
        let phonon2 = FakePhonon::new();
        let adapter2 = CpuQwen3AsrAdapter::new(PathBuf::from("not-read"), "en", None, Some(phonon2.clone()));
        adapter2.set_external_drafter(Arc::new(|_| "external".into()));
        adapter2.ask_for_drafter();
        assert!(!phonon2.wait_asked(100));

        // Recording begins fetches qwen pack first, and phonon + qwen once phonon finishes loading.
        let phonon3 = FakePhonon::new();
        let adapter3 = CpuQwen3AsrAdapter::new(PathBuf::from("not-read"), "en", None, Some(phonon3.clone()));
        let fetched = Arc::new(Mutex::new(Vec::<String>::new()));
        let f_c = Arc::clone(&fetched);
        let p3_c = Arc::clone(&phonon3);
        *adapter3.fetch_hook.lock().unwrap() = Some(Arc::new(move |p: &Path| {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            let mut log = f_c.lock().unwrap();
            for item in p3_c.rec_begins.lock().unwrap().drain(..) {
                log.push(item.to_owned());
            }
            log.push(name);
        }));
        adapter3.ask_for_drafter();
        assert!(phonon3.wait_asked(2000));
        adapter3.recording_begins();
        assert_eq!(*fetched.lock().unwrap(), vec!["qwen3-asr.bin"]);

        phonon3.unblock();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !adapter3.has_drafter() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(adapter3.has_drafter());
        adapter3.recording_begins();
        assert_eq!(*fetched.lock().unwrap(), vec!["qwen3-asr.bin", "phonon", "qwen3-asr.bin"]);
        adapter3.dispose();
        assert!(phonon3.wait_disposed(2000));
    }
}
