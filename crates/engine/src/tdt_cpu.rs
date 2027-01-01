//! Native CPU TDT greedy decoder & fast log-mel preprocessor (`tdt_cpu.dll`), plus pure-Rust walk & hotword tables.
//!
//! Publicly exposes `NativeTdtDecoder` (`log_mel`, `set_names`, `names_heard`, `decode`, `decode_projected`)
//! for CPU Parakeet, GPU Parakeet hotword re-decoding, OpenVINO Parakeet, and Parakeet Streaming engines.

use std::collections::HashMap;
use std::ffi::{c_float, c_int, c_void};
use std::path::Path;

use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
};
use windows::core::{HSTRING, PCSTR};

use crate::parakeet_mel::{hann_window_512, log_mel_features, slaney_filterbank};
use crate::parakeet_pack::DecodingHalf;
use crate::{EngineError, Result};

pub const KERNEL_AUTO: i32 = 0;
pub const KERNEL_SCALAR: i32 = 1;
pub const KERNEL_SSE41: i32 = 2;
pub const KERNEL_AVX2: i32 = 3;
pub const KERNEL_VNNI: i32 = 4;
pub const KERNEL_VNNI_INT8: i32 = 5;

pub const BLANK: usize = 8192;
pub const MAX_SYMBOLS_PER_FRAME: usize = 10;
pub const WORD_MARK: char = '\u{2581}';
pub const DURATIONS: [usize; 5] = [0, 1, 2, 3, 4];

const HOP: usize = 160;
const MELS: usize = 128;
const HIDDEN: usize = 640;
const ENCODER_DIM: usize = 1024;
const ENDINGS: [&str; 5] = ["s", "es", "ed", "er", "ing"];

pub fn kernel_name(kernel: i32) -> &'static str {
    match kernel {
        KERNEL_SCALAR => "C",
        KERNEL_SSE41 => "SSE4.1",
        KERNEL_AVX2 => "AVX2",
        KERNEL_VNNI => "VNNI",
        KERNEL_VNNI_INT8 => "AVX-VNNI-INT8",
        _ => "unknown",
    }
}

/// Flattened hotword tables as `tdt_set_names` expects them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NameTables {
    pub count: i32,
    pub first: Vec<i32>,
    pub at: Vec<i32>,
    pub token: Vec<i32>,
    pub length: Vec<i32>,
    pub starts_word: Vec<u8>,
    pub goes_on: Vec<u8>,
}

/// Encodes `names` into the exact BPE-cut tables accepted by `tdt_set_names`.
/// Names containing letters absent from `pieces` are omitted; Greek final sigma (`ς`) maps to `<unk>`.
pub fn name_tables(names: &[String], pieces: &[String]) -> NameTables {
    let limit = pieces.len().min(BLANK);
    let mut ids: HashMap<&str, usize> = HashMap::with_capacity(limit);
    for (token, piece) in pieces[..limit].iter().enumerate() {
        if !piece.is_empty() {
            ids.insert(piece.as_str(), token);
        }
    }

    let mut first = vec![0i32];
    let mut at = vec![0i32];
    let mut token = Vec::<i32>::new();
    let mut length = Vec::<i32>::new();

    for name in names {
        let joined: String = name.split_whitespace().map(|w| format!("{WORD_MARK}{w}")).collect();
        let text = joined.replace('\u{03C2}', "<unk>");
        let cut = as_the_tokenizer_cuts(&text, &ids);
        if cut.is_empty() || cut.iter().any(|p| !ids.contains_key(p.as_str())) {
            continue;
        }
        for piece in cut {
            let char_len = piece.chars().count();
            token.push(ids[piece.as_str()] as i32);
            length.push(char_len as i32);
            let next_idx = token.len() as i32;
            at.extend(std::iter::repeat_n(next_idx, char_len));
        }
        first.push((at.len() - 1) as i32);
    }

    let mut starts_word = vec![0u8; BLANK + 1];
    let mut goes_on = vec![0u8; BLANK + 1];
    for (&piece, &index) in &ids {
        starts_word[index] = u8::from(piece.starts_with(WORD_MARK));
        goes_on[index] = u8::from(piece.chars().next().is_some_and(char::is_alphabetic) && !ENDINGS.contains(&piece));
    }

    let count = (first.len() - 1) as i32;
    NameTables { count, first, at, token, length, starts_word, goes_on }
}

/// Splits `text` into `<unk>` or single characters, then repeatedly merges the adjacent pair whose
/// concatenation has the lowest token id in `ids` (matching SentencePiece BPE merge order).
fn as_the_tokenizer_cuts(text: &str, ids: &HashMap<&str, usize>) -> Vec<String> {
    let mut cut = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("<unk>") {
            cut.push("<unk>".to_owned());
            rest = after;
        } else {
            let ch = rest.chars().next().unwrap();
            cut.push(ch.to_string());
            rest = &rest[ch.len_utf8()..];
        }
    }
    loop {
        let mut best: Option<(usize, usize)> = None;
        for i in 0..cut.len().saturating_sub(1) {
            let mut merged = String::with_capacity(cut[i].len() + cut[i + 1].len());
            merged.push_str(&cut[i]);
            merged.push_str(&cut[i + 1]);
            if let Some(&id) = ids.get(merged.as_str()) {
                let cand = (id, i);
                if best.is_none_or(|b| cand < b) {
                    best = Some(cand);
                }
            }
        }
        let Some((_, pos)) = best else { break };
        let next = cut.remove(pos + 1);
        cut[pos].push_str(&next);
    }
    cut
}

/// Quantizes `weight` (`rows x cols`) to per-row symmetric int8 (`[-127, 127]`, half to even) for `tdt_create`.
pub fn int8_rows(weight: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(weight.len(), rows * cols);
    let mut q = vec![0i8; rows * cols];
    let mut scales = vec![1.0_f32; rows];
    for r in 0..rows {
        let row = &weight[r * cols..(r + 1) * cols];
        let mut largest = 0.0_f32;
        for &v in row {
            largest = largest.max(v.abs());
        }
        let scale = if largest == 0.0 { 1.0 } else { largest / 127.0 };
        scales[r] = scale;
        let dst = &mut q[r * cols..(r + 1) * cols];
        for (out, &v) in dst.iter_mut().zip(row) {
            *out = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
    (q, scales)
}

/// One TDT token with its inclusive start frame and exclusive end frame (80 ms encoder frames).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimedToken {
    pub id: i32,
    pub start_frame: usize,
    pub end_frame: usize,
}

/// Pure-Rust greedy TDT walk matching `GreedyTDTInfer` and `parakeet_numpy.greedy_tdt_walk`.
pub fn greedy_tdt_walk<S, StepFn, ScoreFn>(frames: usize, step: StepFn, score: ScoreFn, initial_state: S) -> Vec<i32>
where
    S: Clone,
    StepFn: FnMut(usize, &S) -> (Vec<f32>, S),
    ScoreFn: FnMut(usize, usize, &[f32]) -> Vec<(usize, usize)>,
{
    greedy_tdt_walk_timed(frames, step, score, initial_state).into_iter().map(|t| t.id).collect()
}

/// Pure-Rust greedy TDT walk returning each emitted token alongside its `[start_frame, end_frame)` span.
pub fn greedy_tdt_walk_timed<S, StepFn, ScoreFn>(
    frames: usize,
    mut step: StepFn,
    mut score: ScoreFn,
    initial_state: S,
) -> Vec<TimedToken>
where
    S: Clone,
    StepFn: FnMut(usize, &S) -> (Vec<f32>, S),
    ScoreFn: FnMut(usize, usize, &[f32]) -> Vec<(usize, usize)>,
{
    const MAX_WINDOW: usize = 16;
    const FIRST_WINDOW: usize = 1;

    let mut state = initial_state;
    let mut candidate = step(BLANK, &state);
    let mut scored_from: Option<usize> = None;
    let mut scored: Vec<(usize, usize)> = Vec::new();
    let mut window = MAX_WINDOW;
    let mut tokens = Vec::new();
    let mut t = 0usize;

    while t < frames {
        let frame_start = t;
        let mut symbols = 0usize;
        let mut need_loop = true;
        while need_loop && symbols < MAX_SYMBOLS_PER_FRAME && t < frames {
            let need_rescore = match scored_from {
                None => true,
                Some(from) => t < from || t >= from + scored.len(),
            };
            if need_rescore {
                if scored_from.is_some() {
                    window = (window * 2).min(MAX_WINDOW);
                }
                let end = (t + window).min(frames);
                scored = score(t, end, &candidate.0);
                scored_from = Some(t);
            }
            let (token, duration) = scored[t - scored_from.unwrap()];
            let skip = DURATIONS[duration];
            if token == BLANK {
                need_loop = false;
            } else {
                let end_frame = (t + skip.max(1)).min(frames);
                tokens.push(TimedToken { id: token as i32, start_frame: t, end_frame });
                state = candidate.1.clone();
                candidate = step(token, &state);
                scored_from = None;
                scored.clear();
                window = FIRST_WINDOW;
            }
            symbols += 1;
            t += skip;
            need_loop = need_loop && skip == 0;
        }
        if t <= frame_start {
            t = frame_start + 1;
        }
    }
    tokens
}

type FnCpuLevel = unsafe extern "C" fn() -> c_int;
type FnTdtCreate = unsafe extern "C" fn(
    c_int,
    c_int,
    *const c_float,
    *const i8,
    *const c_float,
    *const c_float,
    *const i8,
    *const c_float,
    *const c_float,
    *const i8,
    *const c_float,
    *const c_float,
    *const i8,
    *const c_float,
    *const c_float,
) -> *mut c_void;
type FnTdtKernel = unsafe extern "C" fn(*const c_void) -> c_int;
type FnTdtSetMel = unsafe extern "C" fn(*mut c_void, *const c_float, *const c_float) -> c_int;
type FnTdtLogMel = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_float) -> c_int;
type FnTdtSetNames = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const c_int,
    *const c_int,
    *const c_int,
    *const c_int,
    *const u8,
    *const u8,
) -> c_int;
type FnTdtNamesHeard = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnTdtDecode = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_int, c_int) -> c_int;
type FnTdtDecodeTimed =
    unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_int, *mut c_int, *mut c_int, c_int) -> c_int;
type FnTdtDestroy = unsafe extern "C" fn(*mut c_void);

/// Loaded `tdt_cpu.dll` library handle.
#[derive(Clone, Copy)]
pub struct TdtLib {
    cpu_level: Option<FnCpuLevel>,
    tdt_create: FnTdtCreate,
    tdt_kernel: FnTdtKernel,
    tdt_set_mel: FnTdtSetMel,
    tdt_log_mel: FnTdtLogMel,
    tdt_set_names: FnTdtSetNames,
    tdt_names_heard: FnTdtNamesHeard,
    tdt_decode: FnTdtDecode,
    tdt_decode_timed: Option<FnTdtDecodeTimed>,
    tdt_destroy: FnTdtDestroy,
}

// SAFETY: `TdtLib` contains only immutable C function pointers from a permanently loaded DLL.
unsafe impl Send for TdtLib {}
unsafe impl Sync for TdtLib {}

impl TdtLib {
    pub fn open(dll: &Path) -> Result<Self> {
        if !dll.is_file() {
            return Err(EngineError::new(format!("Part of Skryb is missing ({}). Reinstall Skryb.", dll.display())));
        }
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        let module = unsafe { LoadLibraryExW(&HSTRING::from(dll), None, flags) }
            .map_err(|e| EngineError::new(format!("{} didn't load. {}", dll.display(), e.message())))?;
        unsafe {
            Ok(Self {
                cpu_level: opt_proc(module, c"cpu_level").map(|p| std::mem::transmute::<*const c_void, FnCpuLevel>(p)),
                tdt_create: std::mem::transmute::<*const c_void, FnTdtCreate>(req_proc(module, c"tdt_create")?),
                tdt_kernel: std::mem::transmute::<*const c_void, FnTdtKernel>(req_proc(module, c"tdt_kernel")?),
                tdt_set_mel: std::mem::transmute::<*const c_void, FnTdtSetMel>(req_proc(module, c"tdt_set_mel")?),
                tdt_log_mel: std::mem::transmute::<*const c_void, FnTdtLogMel>(req_proc(module, c"tdt_log_mel")?),
                tdt_set_names: std::mem::transmute::<*const c_void, FnTdtSetNames>(req_proc(module, c"tdt_set_names")?),
                tdt_names_heard: std::mem::transmute::<*const c_void, FnTdtNamesHeard>(req_proc(
                    module,
                    c"tdt_names_heard",
                )?),
                tdt_decode: std::mem::transmute::<*const c_void, FnTdtDecode>(req_proc(module, c"tdt_decode")?),
                tdt_decode_timed: opt_proc(module, c"tdt_decode_timed")
                    .map(|p| std::mem::transmute::<*const c_void, FnTdtDecodeTimed>(p)),
                tdt_destroy: std::mem::transmute::<*const c_void, FnTdtDestroy>(req_proc(module, c"tdt_destroy")?),
            })
        }
    }

    pub fn cpu_level(self) -> Option<i32> {
        let f = self.cpu_level?;
        unsafe { crate::seh::seh_try(|| f()) }.ok()
    }
}

fn validate_decoding_half(half: &DecodingHalf) -> Result<()> {
    let ok = half.embed.len() == (BLANK + 1) * HIDDEN
        && half.lstm0_ih.len() == 4 * HIDDEN * HIDDEN
        && half.lstm0_hh.len() == 4 * HIDDEN * HIDDEN
        && half.lstm0_b.len() == 4 * HIDDEN
        && half.lstm1_ih.len() == 4 * HIDDEN * HIDDEN
        && half.lstm1_hh.len() == 4 * HIDDEN * HIDDEN
        && half.lstm1_b.len() == 4 * HIDDEN
        && half.joint_enc_w.len() == HIDDEN * ENCODER_DIM
        && half.joint_enc_b.len() == HIDDEN
        && half.joint_pred_w.len() == HIDDEN * HIDDEN
        && half.joint_pred_b.len() == HIDDEN
        && half.joint_out_w.len() == 8198 * HIDDEN
        && half.joint_out_b.len() == 8198;
    if ok { Ok(()) } else { Err(EngineError::damaged()) }
}

/// Native C TDT decoder + log-mel preprocessor backed by `tdt_cpu.dll`.
/// One call at a time per instance (`&mut self`).
pub struct NativeTdtDecoder {
    lib: TdtLib,
    handle: *mut c_void,
    enc_w_t: Vec<f32>,
    enc_b: Vec<f32>,
    names: Vec<String>,
    names_heard: usize,
}

// SAFETY: `NativeTdtDecoder` exclusively owns `handle`, and all FFI mutations require `&mut self`.
unsafe impl Send for NativeTdtDecoder {}

impl NativeTdtDecoder {
    /// Creates a `NativeTdtDecoder` from `library_path` and a `DecodingHalf` (`kernel = KERNEL_AUTO`, `threads = 3`).
    pub fn open(library_path: &Path, half: &DecodingHalf, kernel: i32, threads: i32) -> Result<Self> {
        let lib = TdtLib::open(library_path)?;
        Self::from_lib(lib, half, kernel, threads)
    }

    pub fn from_lib(lib: TdtLib, half: &DecodingHalf, kernel: i32, threads: i32) -> Result<Self> {
        validate_decoding_half(half)?;
        let (lstm0_q, lstm0_s) = concat_lstm_int8(&half.lstm0_ih, &half.lstm0_hh);
        let (lstm1_q, lstm1_s) = concat_lstm_int8(&half.lstm1_ih, &half.lstm1_hh);
        let (pred_q, pred_s) = int8_rows(&half.joint_pred_w, HIDDEN, HIDDEN);
        let (out_q, out_s) = int8_rows(&half.joint_out_w, 8198, HIDDEN);

        let handle = unsafe {
            (lib.tdt_create)(
                kernel,
                threads,
                half.embed.as_ptr(),
                lstm0_q.as_ptr(),
                lstm0_s.as_ptr(),
                half.lstm0_b.as_ptr(),
                lstm1_q.as_ptr(),
                lstm1_s.as_ptr(),
                half.lstm1_b.as_ptr(),
                pred_q.as_ptr(),
                pred_s.as_ptr(),
                half.joint_pred_b.as_ptr(),
                out_q.as_ptr(),
                out_s.as_ptr(),
                half.joint_out_b.as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(EngineError::new(format!(
                "tdt_cpu refused kernel {kernel}: this CPU lacks it, or memory ran out"
            )));
        }

        let window = hann_window_512();
        let filterbank = slaney_filterbank();
        if unsafe { (lib.tdt_set_mel)(handle, window.as_ptr(), filterbank.as_ptr()) } == 0 {
            unsafe { (lib.tdt_destroy)(handle) };
            return Err(EngineError::new("tdt_cpu ran out of memory for the mel filters"));
        }

        let mut enc_w_t = vec![0.0_f32; ENCODER_DIM * HIDDEN];
        for r in 0..HIDDEN {
            for c in 0..ENCODER_DIM {
                enc_w_t[c * HIDDEN + r] = half.joint_enc_w[r * ENCODER_DIM + c];
            }
        }

        Ok(Self { lib, handle, enc_w_t, enc_b: half.joint_enc_b.clone(), names: Vec::new(), names_heard: 0 })
    }

    pub fn kernel(&self) -> &'static str {
        let k = unsafe { (self.lib.tdt_kernel)(self.handle) };
        kernel_name(k)
    }

    /// Computes `[128, frames]` normalized log-mel features (falling back to pure-Rust FFT for `<= 256` samples).
    pub fn log_mel(&mut self, samples: &[f32]) -> (Vec<f32>, usize) {
        let Ok(sample_len) = c_int::try_from(samples.len()) else {
            return log_mel_features(samples);
        };
        let frames = 1 + samples.len() / HOP;
        let Some(total) = MELS.checked_mul(frames) else {
            return log_mel_features(samples);
        };
        let mut features = vec![0.0_f32; total];
        let got = unsafe { (self.lib.tdt_log_mel)(self.handle, samples.as_ptr(), sample_len, features.as_mut_ptr()) };
        if got < 0 || got as usize != frames {
            return log_mel_features(samples);
        }
        (features, frames)
    }

    /// Updates the hotword list to listen for in subsequent decodes (empty slice clears all names).
    pub fn set_names(&mut self, names: &[String], pieces: &[String]) -> Result<()> {
        let tables = name_tables(names, pieces);
        let ok = unsafe {
            (self.lib.tdt_set_names)(
                self.handle,
                tables.count,
                tables.first.as_ptr(),
                tables.at.as_ptr(),
                tables.token.as_ptr(),
                tables.length.as_ptr(),
                tables.starts_word.as_ptr(),
                tables.goes_on.as_ptr(),
            )
        };
        if ok == 0 {
            return Err(EngineError::new("tdt_cpu ran out of memory for the names"));
        }
        self.names = names.to_vec();
        Ok(())
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Number of listed names chosen by the last `decode` / `decode_projected` call.
    pub fn names_heard(&self) -> usize {
        self.names_heard
    }

    /// Decodes `[frames, 1024]` raw encoder frames by projecting through `joint.enc` first.
    pub fn decode(&mut self, encoded: &[f32], frames: usize) -> Result<Vec<i32>> {
        let projected = self.project_encoder_frames(encoded, frames)?;
        self.decode_projected(&projected, frames)
    }

    /// Decodes `[frames, 1024]` raw encoder frames returning each token with its `[start_frame, end_frame)` span.
    pub fn decode_timed(&mut self, encoded: &[f32], frames: usize) -> Result<Vec<TimedToken>> {
        let projected = self.project_encoder_frames(encoded, frames)?;
        self.decode_projected_timed(&projected, frames)
    }

    fn project_encoder_frames(&self, encoded: &[f32], frames: usize) -> Result<Vec<f32>> {
        let need_in = frames.checked_mul(ENCODER_DIM).ok_or_else(|| EngineError::new("tdt decode frame overflow"))?;
        if encoded.len() != need_in {
            return Err(EngineError::new(format!(
                "tdt decode encoded length mismatch: got {}, expected {need_in}",
                encoded.len()
            )));
        }
        let proj_len = frames.checked_mul(HIDDEN).ok_or_else(|| EngineError::new("tdt projected size overflow"))?;
        let mut projected = vec![0.0_f32; proj_len];
        for t in 0..frames {
            let src = &encoded[t * ENCODER_DIM..(t + 1) * ENCODER_DIM];
            let dst = &mut projected[t * HIDDEN..(t + 1) * HIDDEN];
            dst.copy_from_slice(&self.enc_b);
            for (c, &x) in src.iter().enumerate().take(ENCODER_DIM) {
                if x == 0.0 {
                    continue;
                }
                let row = &self.enc_w_t[c * HIDDEN..(c + 1) * HIDDEN];
                for (d, &w) in dst.iter_mut().zip(row) {
                    *d += x * w;
                }
            }
        }
        Ok(projected)
    }

    /// Decodes `[frames, 640]` already joint-projected encoder frames.
    pub fn decode_projected(&mut self, projected: &[f32], frames: usize) -> Result<Vec<i32>> {
        let need_in = frames.checked_mul(HIDDEN).ok_or_else(|| EngineError::new("tdt decode frame overflow"))?;
        if projected.len() != need_in {
            return Err(EngineError::new(format!(
                "tdt decode_projected length mismatch: got {}, expected {need_in}",
                projected.len()
            )));
        }
        let frames_i = c_int::try_from(frames).map_err(|_| EngineError::new("tdt decode frames overflow"))?;
        let cap = frames
            .checked_mul(3)
            .and_then(|n| n.checked_mul(MAX_SYMBOLS_PER_FRAME))
            .ok_or_else(|| EngineError::new("tdt decode token capacity overflow"))?
            .max(1);
        let cap_i = c_int::try_from(cap).map_err(|_| EngineError::new("tdt decode capacity overflow"))?;
        let mut tokens = vec![0i32; cap];
        let count =
            unsafe { (self.lib.tdt_decode)(self.handle, projected.as_ptr(), frames_i, tokens.as_mut_ptr(), cap_i) };
        self.names_heard = unsafe { (self.lib.tdt_names_heard)(self.handle) }.max(0) as usize;
        if count < 0 {
            return Err(EngineError::new("tdt_cpu ran out of room for tokens"));
        }
        tokens.truncate((count as usize).min(cap));
        Ok(tokens)
    }

    /// Decodes `[frames, 640]` already joint-projected encoder frames with exact 80 ms TDT frame bounds.
    pub fn decode_projected_timed(&mut self, projected: &[f32], frames: usize) -> Result<Vec<TimedToken>> {
        let Some(timed_fn) = self.lib.tdt_decode_timed else {
            return Err(EngineError::new(
                "tdt_cpu.dll is outdated and lacks tdt_decode_timed. Rebuild native/tdt/build.py.",
            ));
        };
        let need_in = frames.checked_mul(HIDDEN).ok_or_else(|| EngineError::new("tdt decode frame overflow"))?;
        if projected.len() != need_in {
            return Err(EngineError::new(format!(
                "tdt decode_projected_timed length mismatch: got {}, expected {need_in}",
                projected.len()
            )));
        }
        let frames_i = c_int::try_from(frames).map_err(|_| EngineError::new("tdt decode frames overflow"))?;
        let cap = frames
            .checked_mul(3)
            .and_then(|n| n.checked_mul(MAX_SYMBOLS_PER_FRAME))
            .ok_or_else(|| EngineError::new("tdt decode token capacity overflow"))?
            .max(1);
        let cap_i = c_int::try_from(cap).map_err(|_| EngineError::new("tdt decode capacity overflow"))?;
        let mut tokens = vec![0i32; cap];
        let mut starts = vec![0i32; cap];
        let mut ends = vec![0i32; cap];
        let count = unsafe {
            timed_fn(
                self.handle,
                projected.as_ptr(),
                frames_i,
                tokens.as_mut_ptr(),
                starts.as_mut_ptr(),
                ends.as_mut_ptr(),
                cap_i,
            )
        };
        self.names_heard = unsafe { (self.lib.tdt_names_heard)(self.handle) }.max(0) as usize;
        if count < 0 {
            return Err(EngineError::new("tdt_cpu ran out of room for tokens"));
        }
        let n = (count as usize).min(cap);
        Ok((0..n)
            .map(|i| TimedToken {
                id: tokens[i],
                start_frame: starts[i].max(0) as usize,
                end_frame: ends[i].max(starts[i] + 1) as usize,
            })
            .collect())
    }
}

impl Drop for NativeTdtDecoder {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.lib.tdt_destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

fn concat_lstm_int8(ih: &[f32], hh: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let rows = 2560;
    let mut joined = Vec::with_capacity(rows * 2 * HIDDEN);
    for r in 0..rows {
        joined.extend_from_slice(&ih[r * HIDDEN..(r + 1) * HIDDEN]);
        joined.extend_from_slice(&hh[r * HIDDEN..(r + 1) * HIDDEN]);
    }
    int8_rows(&joined, rows, 2 * HIDDEN)
}

unsafe fn opt_proc(module: HMODULE, name: &std::ffi::CStr) -> Option<*const c_void> {
    unsafe { GetProcAddress(module, PCSTR(name.as_ptr().cast())) }.map(|p| p as *const c_void)
}

unsafe fn req_proc(module: HMODULE, name: &std::ffi::CStr) -> Result<*const c_void> {
    unsafe { opt_proc(module, name) }
        .ok_or_else(|| EngineError::new(format!("tdt_cpu.dll is missing symbol {}", name.to_string_lossy())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vocab() -> Vec<String> {
        let letters: Vec<char> = ('a'..='z').collect();
        let mut pieces = Vec::new();
        for start in ["", "\u{2581}"] {
            for &a in &letters {
                pieces.push(format!("{start}{a}"));
            }
            for &a in &letters {
                for &b in &letters {
                    pieces.push(format!("{start}{a}{b}"));
                }
            }
        }
        pieces.push(WORD_MARK.to_string());
        while pieces.len() < 8192 {
            pieces.push(format!("{WORD_MARK}filler{}", pieces.len()));
        }
        pieces
    }

    #[test]
    fn name_tables_match_bpe_merge_order_and_letter_positions() {
        let pieces = test_vocab();
        for name in ["ngozi", "qwerty", "ab", "zoe", "transactions", "ngozi okonjo iweala", "a b c"] {
            let tables = name_tables(&[name.to_owned()], &pieces);
            let text: String = name.split_whitespace().map(|w| format!("{WORD_MARK}{w}")).collect();
            let spelled: String = tables.token.iter().map(|&t| pieces[t as usize].as_str()).collect();
            assert_eq!(spelled, text);
            assert_eq!(tables.first, vec![0, text.chars().count() as i32]);
            assert_eq!(*tables.at.last().unwrap(), tables.token.len() as i32);

            let diffs: Vec<usize> =
                tables.at.windows(2).enumerate().filter(|(_, w)| w[0] != w[1]).map(|(i, _)| i).collect();
            let mut expected_starts = vec![0usize];
            let mut acc = 0usize;
            for &l in &tables.length[..tables.length.len() - 1] {
                acc += l as usize;
                expected_starts.push(acc);
            }
            assert_eq!(diffs, expected_starts);
        }
    }

    #[test]
    fn name_tables_skip_unknown_letters_and_set_word_and_continuation_flags() {
        let pieces: Vec<String> =
            ["\u{2581}", "Z", "o", "e", "\u{2581}Z", "oe", "", "\u{00EB}"].into_iter().map(str::to_owned).collect();
        let names: Vec<String> = ["Zoe", "Zo\u{00EB}", "Zorro", "", "  "].into_iter().map(str::to_owned).collect();

        let tables = name_tables(&names, &pieces);

        assert_eq!(tables.first, vec![0, 4, 8]);
        let spelled: Vec<&str> = tables.token.iter().map(|&t| pieces[t as usize].as_str()).collect();
        assert_eq!(spelled, vec!["\u{2581}Z", "oe", "\u{2581}Z", "o", "\u{00EB}"]);
        assert_eq!(tables.length, vec![2, 2, 2, 1, 1]);
        assert_eq!(&tables.starts_word[..8], &[1, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(&tables.goes_on[..8], &[0, 1, 1, 1, 0, 1, 0, 1]);
    }

    #[test]
    fn greek_final_sigma_maps_to_unk_token_in_name_tables() {
        let pieces: Vec<String> = [
            "<unk>",
            "\u{2581}",
            "\u{039C}",
            "\u{03AC}",
            "\u{03C1}",
            "\u{03C4}",
            "\u{03BF}",
            "\u{2581}\u{039C}",
            "\u{2581}\u{039C}\u{03AC}",
            "\u{03C1}\u{03C4}",
            "\u{03C1}\u{03C4}\u{03BF}",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let tables = name_tables(&["\u{039C}\u{03AC}\u{03C1}\u{03C4}\u{03BF}\u{03C2}".to_owned()], &pieces);

        assert_eq!(
            tables.first,
            vec![0, "\u{2581}\u{039C}\u{03AC}\u{03C1}\u{03C4}\u{03BF}<unk>".chars().count() as i32]
        );
        let spelled: Vec<&str> = tables.token.iter().map(|&t| pieces[t as usize].as_str()).collect();
        assert_eq!(spelled, vec!["\u{2581}\u{039C}\u{03AC}", "\u{03C1}\u{03C4}\u{03BF}", "<unk>"]);
        assert_eq!(tables.length, vec![3, 3, 5]);
    }

    #[test]
    fn greedy_tdt_walk_emits_tokens_and_advances_by_duration() {
        // Frame 0: emit token 5 with skip 0, then blank with skip 2 -> jumps to frame 2.
        // Frame 2: emit token 9 with skip 1 -> jumps to frame 3.
        // Frame 3: blank with skip 0 -> advances to frame 4 (done).
        let tokens = greedy_tdt_walk(
            4,
            |label, state: &usize| (vec![label as f32], state + 1),
            |from, end, pred| {
                (from..end)
                    .map(|t| match (t, pred[0] as usize) {
                        (0, BLANK) => (5, 0),
                        (0, 5) => (BLANK, 2),
                        (2, 5) => (9, 1),
                        _ => (BLANK, 0),
                    })
                    .collect()
            },
            0usize,
        );
        assert_eq!(tokens, vec![5, 9]);
    }
}
