//! Native GPU Parakeet TDT 0.6B (Parakeet Ultra & Phonon 2.5) through `npk.dll` / `npk_cuda.dll`.
//!
//! Publicly exposes `NpkLib`, `NpkHandle`, and `NpkHandle::frames` (`npk_frames`) so streaming engines
//! can read projected encoder frames directly.

use std::ffi::{CStr, CString, c_char, c_float, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::GetProcAddress;
use windows::core::PCSTR;

use crate::cuts::split_at_pauses;
use crate::dll_lookup::{native_parakeet_dll, native_tdt_dll, open_native_dll};
use crate::parakeet_pack::{PhononParakeetState, SafetensorsParakeetState, decoder_half, is_npk_packed, pack_state};
use crate::phonon_weights::{phonon_archive, phonon_weights};
use crate::speech_engine::{DeviceInfo, LONG_LOAD_SECONDS, SpeechEngine, TimedPiece, TranscribeOptions};
use crate::tdt_cpu::{KERNEL_AUTO, NativeTdtDecoder, TimedToken, WORD_MARK};
use crate::{EngineError, Result, SAMPLE_RATE, Transcript};

pub const PACK_DIRECTORY_NAME: &str = ".npk";
pub const PACK_FILENAME: &str = "parakeet.bin";
const TEXT_BUFFER_BYTES: usize = 1 << 20;
const ERROR_BUFFER_BYTES: usize = 1024;
const CHUNK_SECONDS: usize = 60;
const SAMPLES_PER_FRAME: usize = 1280;
const FRAME_WIDTH: usize = 640;

/// Returns where `parakeet.bin` lives for the snapshot holding `weights` (beside `.bark` if present).
pub fn packed_model_path(weights: &Path) -> PathBuf {
    let parent = weights.parent().unwrap_or(Path::new("."));
    let snapshot =
        if parent.file_name().is_some_and(|n| n == ".bark") { parent.parent().unwrap_or(parent) } else { parent };
    snapshot.join(PACK_DIRECTORY_NAME).join(PACK_FILENAME)
}

type FnNpkLoad = unsafe extern "C" fn(*const c_char, *mut c_char, c_int) -> *mut c_void;
type FnNpkTranscribe = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_char, c_int) -> c_int;
type FnNpkFrames = unsafe extern "C" fn(*mut c_void, *mut c_float, c_int) -> c_int;
type FnNpkStats = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnNpkFree = unsafe extern "C" fn(*mut c_void);

/// Loaded `npk.dll` / `npk_cuda.dll` library handle.
#[derive(Clone, Copy)]
pub struct NpkLib {
    npk_load: FnNpkLoad,
    npk_transcribe: FnNpkTranscribe,
    npk_frames: Option<FnNpkFrames>,
    npk_stats: FnNpkStats,
    npk_free: FnNpkFree,
}

// SAFETY: `NpkLib` holds only immutable C function pointers from a permanently loaded DLL.
unsafe impl Send for NpkLib {}
unsafe impl Sync for NpkLib {}

impl NpkLib {
    pub fn open(dll: &Path) -> Result<Self> {
        Self::open_with_hip_dir(dll, None)
    }

    pub fn open_with_hip_dir(dll: &Path, extra_hip_dir: Option<&Path>) -> Result<Self> {
        if !dll.is_file() {
            return Err(EngineError::new(format!(
                "Part of Skryb is missing ({}). Reinstall Skryb, or in a source checkout run \
                 native/parakeet/build.sh (native/cuda/build.py for NVIDIA).",
                dll.display()
            )));
        }
        let module = open_native_dll(dll, extra_hip_dir).map_err(|e| EngineError::gpu(e.message))?;
        unsafe {
            Ok(Self {
                npk_load: std::mem::transmute::<*const c_void, FnNpkLoad>(req_proc(module, c"npk_load")?),
                npk_transcribe: std::mem::transmute::<*const c_void, FnNpkTranscribe>(req_proc(
                    module,
                    c"npk_transcribe",
                )?),
                npk_frames: opt_proc(module, c"npk_frames")
                    .map(|p| std::mem::transmute::<*const c_void, FnNpkFrames>(p)),
                npk_stats: std::mem::transmute::<*const c_void, FnNpkStats>(req_proc(module, c"npk_stats")?),
                npk_free: std::mem::transmute::<*const c_void, FnNpkFree>(req_proc(module, c"npk_free")?),
            })
        }
    }

    pub fn has_frames(self) -> bool {
        self.npk_frames.is_some()
    }
}

/// Live GPU handle returned by `npk_load`. Exposes `transcribe`, `frames`, and `stats`.
pub struct NpkHandle {
    lib: NpkLib,
    raw: *mut c_void,
    text_buf: Vec<u8>,
}

// SAFETY: `NpkHandle` exclusively owns `raw` and requires `&mut self` for calls.
unsafe impl Send for NpkHandle {}

impl NpkHandle {
    pub fn load(lib: NpkLib, packed: &Path) -> Result<Self> {
        let c_path = CString::new(packed.to_string_lossy().as_bytes())
            .map_err(|_| EngineError::new("Parakeet path contains a null byte."))?;
        let mut err = vec![0u8; ERROR_BUFFER_BYTES];
        let raw = unsafe { (lib.npk_load)(c_path.as_ptr(), err.as_mut_ptr().cast(), ERROR_BUFFER_BYTES as c_int) };
        if raw.is_null() {
            let msg = c_string_from_buf(&err);
            return Err(EngineError::gpu(format!("Parakeet didn't start on your graphics card. {msg}")));
        }
        Ok(Self { lib, raw, text_buf: vec![0u8; TEXT_BUFFER_BYTES] })
    }

    pub fn transcribe(&mut self, samples: &[f32]) -> Result<String> {
        if samples.len() < 2 {
            return Ok(String::new());
        }
        let sample_len = c_int::try_from(samples.len()).map_err(|_| EngineError::new("audio too long for Parakeet"))?;
        let text_len =
            c_int::try_from(self.text_buf.len()).map_err(|_| EngineError::new("Parakeet text buffer overflow"))?;
        let len = unsafe {
            (self.lib.npk_transcribe)(
                self.raw,
                samples.as_ptr(),
                sample_len,
                self.text_buf.as_mut_ptr().cast(),
                text_len,
            )
        };
        if len < 0 {
            let msg = c_string_from_buf(&self.text_buf);
            return Err(EngineError::gpu(format!("Parakeet stopped with an error. {msg}")));
        }
        let bytes = &self.text_buf[..(len as usize).min(self.text_buf.len())];
        Ok(String::from_utf8_lossy(bytes).trim().to_owned())
    }

    /// Reads the joint-projected encoder frames (`[count, 640]`) from the last `transcribe` call.
    pub fn frames(&mut self, max_frames: usize) -> Option<Vec<f32>> {
        let call = self.lib.npk_frames?;
        let max_i = c_int::try_from(max_frames).ok()?;
        let total = max_frames.checked_mul(FRAME_WIDTH)?;
        let mut out = vec![0.0_f32; total];
        let count = unsafe { call(self.raw, out.as_mut_ptr(), max_i) };
        let valid = count.max(0) as usize;
        out.truncate(valid.min(max_frames) * FRAME_WIDTH);
        Some(out)
    }

    pub fn has_frames(&self) -> bool {
        self.lib.has_frames()
    }

    pub fn stats(&self) -> String {
        let ptr = unsafe { (self.lib.npk_stats)(self.raw) };
        if ptr.is_null() {
            return "{}".to_owned();
        }
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
    }
}

impl Drop for NpkHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.lib.npk_free)(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Abstract GPU Parakeet runtime for unit-testing pause splitting, hotword re-decoding, and rest/wake.
pub trait ParakeetGpuBackend: Send {
    fn transcribe(&mut self, samples: &[f32]) -> Result<String>;
    fn frames(&mut self, max_frames: usize) -> Option<Vec<f32>>;
    fn has_frames(&self) -> bool;
}

impl ParakeetGpuBackend for NpkHandle {
    fn transcribe(&mut self, samples: &[f32]) -> Result<String> {
        NpkHandle::transcribe(self, samples)
    }
    fn frames(&mut self, max_frames: usize) -> Option<Vec<f32>> {
        NpkHandle::frames(self, max_frames)
    }
    fn has_frames(&self) -> bool {
        NpkHandle::has_frames(self)
    }
}

/// Abstract CPU names re-decoder paired with GPU Parakeet frames.
pub trait ParakeetNamesDecoder: Send {
    fn set_names(&mut self, names: &[String], pieces: &[String]) -> Result<()>;
    fn names(&self) -> &[String];
    fn decode_projected(&mut self, frames: &[f32], count: usize) -> Result<Vec<i32>>;
    fn decode_projected_timed(&mut self, frames: &[f32], count: usize) -> Result<Vec<TimedToken>>;
    fn names_heard(&self) -> usize;
}

impl ParakeetNamesDecoder for NativeTdtDecoder {
    fn set_names(&mut self, names: &[String], pieces: &[String]) -> Result<()> {
        NativeTdtDecoder::set_names(self, names, pieces)
    }
    fn names(&self) -> &[String] {
        NativeTdtDecoder::names(self)
    }
    fn decode_projected(&mut self, frames: &[f32], count: usize) -> Result<Vec<i32>> {
        NativeTdtDecoder::decode_projected(self, frames, count)
    }
    fn decode_projected_timed(&mut self, frames: &[f32], count: usize) -> Result<Vec<TimedToken>> {
        NativeTdtDecoder::decode_projected_timed(self, frames, count)
    }
    fn names_heard(&self) -> usize {
        NativeTdtDecoder::names_heard(self)
    }
}

type BackendFactory = Box<dyn Fn(&Path) -> Result<Box<dyn ParakeetGpuBackend>> + Send + Sync>;
type NamesFactory = Box<dyn Fn(&Path) -> Result<Option<(Box<dyn ParakeetNamesDecoder>, Vec<String>)>> + Send + Sync>;

struct State {
    backend: Option<Box<dyn ParakeetGpuBackend>>,
    load_seconds: f64,
    rested: bool,
    packed: Option<PathBuf>,
    names_decoder: Option<Box<dyn ParakeetNamesDecoder>>,
    pieces: Vec<String>,
    pending_hotwords: Vec<String>,
}

/// Batch Parakeet TDT (Parakeet Ultra or Phonon 2.5) through `npk.dll` or `npk_cuda.dll`.
pub struct NativeParakeetAdapter {
    snapshot: PathBuf,
    dll_path: PathBuf,
    cuda: bool,
    backend_factory: BackendFactory,
    names_factory: NamesFactory,
    load_mark: Option<Arc<crate::load_mark::LoadMark>>,
    state: Mutex<State>,
}

impl NativeParakeetAdapter {
    pub fn new(snapshot: PathBuf, dll_path: Option<PathBuf>, cuda: bool) -> Self {
        let dll = dll_path
            .or_else(|| native_parakeet_dll(cuda))
            .unwrap_or_else(|| PathBuf::from(if cuda { "npk_cuda.dll" } else { "npk.dll" }));
        let dll_for_load = dll.clone();
        let backend_factory: BackendFactory = Box::new(move |packed: &Path| {
            let lib = NpkLib::open(&dll_for_load)?;
            let handle = NpkHandle::load(lib, packed)?;
            Ok(Box::new(handle))
        });
        let names_factory: NamesFactory = Box::new(|packed: &Path| {
            let Some(tdt_dll) = native_tdt_dll() else { return Ok(None) };
            let half = decoder_half(packed).map_err(|_| EngineError::damaged())?;
            let pieces = half.pieces.clone();
            let dec = NativeTdtDecoder::open(&tdt_dll, &half, KERNEL_AUTO, 3)?;
            Ok(Some((Box::new(dec), pieces)))
        });
        Self::with_factories(snapshot, dll, cuda, backend_factory, names_factory)
    }

    pub fn with_factories(
        snapshot: PathBuf,
        dll_path: PathBuf,
        cuda: bool,
        backend_factory: BackendFactory,
        names_factory: NamesFactory,
    ) -> Self {
        Self {
            snapshot,
            dll_path,
            cuda,
            backend_factory,
            names_factory,
            load_mark: None,
            state: Mutex::new(State {
                backend: None,
                load_seconds: f64::INFINITY,
                rested: false,
                packed: None,
                names_decoder: None,
                pieces: Vec::new(),
                pending_hotwords: Vec::new(),
            }),
        }
    }

    pub fn with_load_mark(mut self, load_mark: Arc<crate::load_mark::LoadMark>) -> Self {
        self.load_mark = Some(load_mark);
        self
    }

    pub fn dll_path(&self) -> &Path {
        &self.dll_path
    }

    pub fn load_model(&self) -> Result<()> {
        let packed = ensure_packed_npk(&self.snapshot)?;
        if self.cuda {
            log::warn!("Running the experimental NVIDIA build of the native engine: {}", self.dll_path.display());
        }
        let started = Instant::now();
        let backend = (self.backend_factory)(&packed)?;
        let load_seconds = started.elapsed().as_secs_f64();
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.backend = Some(backend);
        s.load_seconds = load_seconds;
        s.rested = false;
        s.packed = Some(packed);
        Ok(())
    }

    pub fn is_model_loaded(&self) -> bool {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.backend.is_some() || s.rested
    }

    pub fn try_set_hotwords(&self, words: &[String]) -> Result<()> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.pending_hotwords = words.to_vec();
        self.apply_hotwords_locked(&mut s)
    }

    fn apply_hotwords_locked(&self, s: &mut State) -> Result<()> {
        let Some(backend) = s.backend.as_ref() else {
            return Ok(());
        };
        if !backend.has_frames() {
            return Ok(());
        }
        if s.names_decoder.is_none() && !s.pending_hotwords.is_empty() {
            let Some(packed) = s.packed.as_deref() else { return Ok(()) };
            if let Some((dec, pieces)) = (self.names_factory)(packed)? {
                s.names_decoder = Some(dec);
                s.pieces = pieces;
            }
        }
        let words = s.pending_hotwords.clone();
        let pieces = s.pieces.clone();
        if let Some(dec) = s.names_decoder.as_mut()
            && dec.names() != words.as_slice()
        {
            dec.set_names(&words, &pieces)?;
        }
        Ok(())
    }

    fn wake_locked(&self, s: &mut State) -> Result<()> {
        if s.backend.is_none() && s.rested {
            let _mark = self.load_mark.as_ref().map(|m| m.loading());
            let packed = match s.packed.clone() {
                Some(p) => p,
                None => ensure_packed_npk(&self.snapshot)?,
            };
            let started = Instant::now();
            let backend = (self.backend_factory)(&packed).map_err(EngineError::as_reload)?;
            s.backend = Some(backend);
            s.load_seconds = started.elapsed().as_secs_f64();
            s.rested = false;
            s.packed = Some(packed);
            self.apply_hotwords_locked(s)?;
        }
        Ok(())
    }

    pub fn dispose(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.backend = None;
        s.names_decoder = None;
        s.rested = false;
    }
}

impl SpeechEngine for NativeParakeetAdapter {
    fn transcribe(&self, samples: &[f32], options: &TranscribeOptions) -> Result<Transcript> {
        let started = Instant::now();
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.wake_locked(&mut s)?;
        if s.backend.is_none() {
            return Err(EngineError::not_loaded());
        }
        if !options.hotwords.is_empty() {
            s.pending_hotwords = options.hotwords.to_vec();
            self.apply_hotwords_locked(&mut s)?;
        }

        let mut parts = Vec::new();
        for piece in split_at_pauses(samples, CHUNK_SECONDS * SAMPLE_RATE) {
            if piece.len() < 2 {
                continue;
            }
            let base = s.backend.as_mut().unwrap().transcribe(piece)?;
            let with_names = redecode_with_names(&mut s, piece.len())?;
            let chosen = with_names.unwrap_or(base);
            if !chosen.is_empty() {
                parts.push(chosen);
            }
        }
        Ok(Transcript::new(parts.join(" "), Some("en"), 0.0, started.elapsed().as_secs_f64()))
    }

    fn transcribe_timed(&self, samples: &[f32], options: &TranscribeOptions<'_>) -> Result<Option<Vec<TimedPiece>>> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.wake_locked(&mut s)?;
        if s.backend.is_none() {
            return Err(EngineError::not_loaded());
        }
        if !s.backend.as_ref().unwrap().has_frames() {
            return Ok(None);
        }
        if s.names_decoder.is_none() {
            let Some(packed) = s.packed.as_deref() else {
                return Ok(None);
            };
            let Some((dec, pieces)) = (self.names_factory)(packed)? else {
                return Ok(None);
            };
            s.names_decoder = Some(dec);
            s.pieces = pieces;
        }
        if !options.hotwords.is_empty() {
            s.pending_hotwords = options.hotwords.to_vec();
        }
        let words = s.pending_hotwords.clone();
        let pieces_vocab = s.pieces.clone();
        if let Some(dec) = s.names_decoder.as_mut()
            && dec.names() != words.as_slice()
        {
            dec.set_names(&words, &pieces_vocab)?;
        }

        let mut timed = Vec::new();
        let mut sample_offset = 0usize;
        for piece in split_at_pauses(samples, CHUNK_SECONDS * SAMPLE_RATE) {
            if piece.len() >= 2 {
                let _ = s.backend.as_mut().unwrap().transcribe(piece)?;
                let max_frames = piece.len() / SAMPLES_PER_FRAME + 2;
                if let Some(raw_frames) = s.backend.as_mut().unwrap().frames(max_frames)
                    && !raw_frames.is_empty()
                {
                    let count = raw_frames.len() / FRAME_WIDTH;
                    let tokens = s.names_decoder.as_mut().unwrap().decode_projected_timed(&raw_frames, count)?;
                    let frame_offset = sample_offset / SAMPLES_PER_FRAME;
                    for tok in tokens {
                        if let Some(text) = s.pieces.get(tok.id as usize) {
                            timed.push(TimedPiece {
                                piece: text.clone(),
                                start_frame: tok.start_frame + frame_offset,
                                end_frame: tok.end_frame + frame_offset,
                            });
                        }
                    }
                }
            }
            sample_offset += piece.len();
        }
        Ok(Some(timed))
    }

    fn set_hotwords(&self, words: &[String]) {
        if let Err(err) = self.try_set_hotwords(words) {
            log::warn!("Could not update Parakeet hotwords: {err}");
        }
    }

    fn rest(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.backend.is_some() && s.load_seconds < LONG_LOAD_SECONDS {
            s.backend = None;
            s.names_decoder = None;
            s.rested = true;
        }
    }

    fn is_resting(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).rested
    }

    fn packed_file(&self) -> Option<PathBuf> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).packed.clone()
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            encoder_device: "GPU".to_owned(),
            note: None,
            works_ahead: false,
            works_ahead_only_at_pauses: false,
            supports_alternatives: false,
        }
    }
}

fn redecode_with_names(s: &mut State, sample_count: usize) -> Result<Option<String>> {
    let has_active_names = s.names_decoder.as_ref().is_some_and(|d| !d.names().is_empty());
    if !has_active_names {
        return Ok(None);
    }
    let max_frames = sample_count / SAMPLES_PER_FRAME + 2;
    let Some(frames) = s.backend.as_mut().and_then(|b| b.frames(max_frames)) else {
        return Ok(None);
    };
    let count = frames.len() / FRAME_WIDTH;
    let dec = s.names_decoder.as_mut().unwrap();
    let tokens = dec.decode_projected(&frames, count)?;
    if dec.names_heard() == 0 {
        return Ok(None);
    }
    let mut text = String::new();
    for tok in tokens {
        if let Some(piece) = s.pieces.get(tok as usize) {
            text.push_str(piece);
        }
    }
    Ok(Some(text.replace(WORD_MARK, " ").trim().to_owned()))
}

/// Ensures `parakeet.bin` (`NPK00001`) exists for a Parakeet Ultra or Phonon 2.5 snapshot.
pub fn ensure_packed_npk(snapshot: &Path) -> Result<PathBuf> {
    let safetensors_candidates = [snapshot.join("model.safetensors"), snapshot.join(".bark").join("model.safetensors")];
    if let Some(weights) = safetensors_candidates.into_iter().find(|p| p.is_file()) {
        let packed = packed_model_path(&weights);
        if !is_npk_packed(&packed) {
            let state = SafetensorsParakeetState::open(&weights, None).map_err(|_| EngineError::damaged())?;
            pack_state(&state, &packed).map_err(|e| EngineError::new(e.to_string()))?;
        }
        return Ok(packed);
    }

    // Otherwise expect a Phonon 2.5 snapshot with config.json pointing to `.bps.tar.zst`.
    let _archive = phonon_archive(snapshot)?;
    let packed = snapshot.join(PACK_DIRECTORY_NAME).join(PACK_FILENAME);
    if !is_npk_packed(&packed) {
        let weights = phonon_weights(snapshot)?;
        let fallback_vocab = crate::parakeet_pack::load_parakeet_vocab_from_snapshot(snapshot).ok();
        let state = PhononParakeetState::new(weights, fallback_vocab).map_err(|_| EngineError::damaged())?;
        pack_state(&state, &packed).map_err(|e| EngineError::new(e.to_string()))?;
    }
    Ok(packed)
}

fn c_string_from_buf(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

unsafe fn opt_proc(module: HMODULE, name: &CStr) -> Option<*const c_void> {
    unsafe { GetProcAddress(module, PCSTR(name.as_ptr().cast())) }.map(|p| p as *const c_void)
}

unsafe fn req_proc(module: HMODULE, name: &CStr) -> Result<*const c_void> {
    unsafe { opt_proc(module, name) }
        .ok_or_else(|| EngineError::new(format!("npk.dll is missing symbol {}", name.to_string_lossy())))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    static SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("skryb-npk-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn packed_model_path_sits_in_snapshot_and_beside_bark() {
        let snap = PathBuf::from(r"C:\models\snapshots\73175eb");
        assert_eq!(packed_model_path(&snap.join("model.safetensors")), snap.join(".npk").join("parakeet.bin"));
        assert_eq!(
            packed_model_path(&snap.join(".bark").join("model.safetensors")),
            snap.join(".npk").join("parakeet.bin")
        );
    }

    #[test]
    fn missing_download_and_missing_cuda_dll_report_expected_messages() {
        let dir = temp_dir("missing");
        let adapter = NativeParakeetAdapter::new(dir.clone(), Some(dir.join("npk.dll")), false);
        let err = adapter.load_model().unwrap_err();
        assert!(err.message.contains("The model isn't completely downloaded"));
        assert!(!adapter.is_model_loaded());

        let err_cuda = NpkLib::open(&dir.join("npk_cuda.dll")).err().unwrap();
        assert!(err_cuda.message.contains("native/cuda/build.py for NVIDIA"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn transcribing_before_loading_is_refused() {
        let dir = temp_dir("unloaded");
        let adapter = NativeParakeetAdapter::new(dir.clone(), Some(dir.join("npk.dll")), false);
        let err = adapter.transcribe(&vec![0.0; 1600], &TranscribeOptions::default()).unwrap_err();
        assert!(err.message.contains("isn't loaded"));
        let _ = fs::remove_dir_all(dir);
    }

    struct QuietAfterHalfWordBackend;
    impl ParakeetGpuBackend for QuietAfterHalfWordBackend {
        fn transcribe(&mut self, samples: &[f32]) -> Result<String> {
            const WORD_SAMPLES: usize = 8000;
            let mut written = Vec::new();
            let mut i = 0;
            while i < samples.len() {
                let v = samples[i].round() as i32;
                let start = i;
                while i < samples.len() && (samples[i].round() as i32) == v {
                    i += 1;
                }
                if v != 0 {
                    if i - start < WORD_SAMPLES {
                        break;
                    }
                    written.push(format!("word{v}"));
                }
            }
            Ok(written.join(" "))
        }
        fn frames(&mut self, _max_frames: usize) -> Option<Vec<f32>> {
            None
        }
        fn has_frames(&self) -> bool {
            false
        }
    }

    #[test]
    fn ten_minute_dictation_keeps_every_word_via_60s_pause_splits() {
        let dir = temp_dir("tenmin");
        let snap = dir.clone();
        fs::create_dir_all(snap.join(".npk")).unwrap();
        fs::write(snap.join("model.safetensors"), b"x").unwrap();
        fs::write(snap.join(".npk").join("parakeet.bin"), b"NPK00001").unwrap();

        let adapter = NativeParakeetAdapter::with_factories(
            snap,
            dir.join("npk.dll"),
            false,
            Box::new(|_| Ok(Box::new(QuietAfterHalfWordBackend))),
            Box::new(|_| Ok(None)),
        );
        adapter.load_model().unwrap();

        // 200 words (each 0.5s + 0.23s pause -> 146s > 2 * 60s chunks, never ending between words at 60s marks).
        let word_count = 200;
        let mut samples = Vec::with_capacity(word_count * 11_680);
        for w in 1..=word_count {
            samples.extend(std::iter::repeat_n(w as f32, 8000));
            samples.extend(std::iter::repeat_n(0.0_f32, 3680));
        }

        let tr = adapter.transcribe(&samples, &TranscribeOptions::default()).unwrap();
        let expected: Vec<String> = (1..=word_count).map(|w| format!("word{w}")).collect();
        assert_eq!(tr.text.split_whitespace().collect::<Vec<_>>(), expected);
        let _ = fs::remove_dir_all(dir);
    }

    struct FramedBackend {
        with_frames: bool,
        loads: Arc<AtomicUsize>,
    }
    impl ParakeetGpuBackend for FramedBackend {
        fn transcribe(&mut self, _samples: &[f32]) -> Result<String> {
            assert!(self.loads.load(Ordering::SeqCst) > 0);
            Ok("no goatee".to_owned())
        }
        fn frames(&mut self, _max_frames: usize) -> Option<Vec<f32>> {
            if !self.with_frames {
                return None;
            }
            let mut f = vec![0.0_f32; 2 * FRAME_WIDTH];
            f[0] = 1.0;
            f[FRAME_WIDTH] = 2.0;
            Some(f)
        }
        fn has_frames(&self) -> bool {
            self.with_frames
        }
    }
    impl Drop for FramedBackend {
        fn drop(&mut self) {
            self.loads.fetch_sub(1, Ordering::SeqCst);
        }
    }

    struct ListeningDecoder {
        names: Vec<String>,
        heard: usize,
    }
    impl ParakeetNamesDecoder for ListeningDecoder {
        fn set_names(&mut self, names: &[String], _pieces: &[String]) -> Result<()> {
            self.names = names.to_vec();
            Ok(())
        }
        fn names(&self) -> &[String] {
            &self.names
        }
        fn decode_projected(&mut self, frames: &[f32], count: usize) -> Result<Vec<i32>> {
            self.heard = usize::from(self.names.iter().any(|n| n == "Ngozi"));
            Ok((0..count).map(|i| frames[i * FRAME_WIDTH] as i32).collect())
        }
        fn decode_projected_timed(&mut self, frames: &[f32], count: usize) -> Result<Vec<TimedToken>> {
            self.heard = usize::from(self.names.iter().any(|n| n == "Ngozi"));
            Ok((0..count)
                .map(|i| TimedToken { id: frames[i * FRAME_WIDTH] as i32, start_frame: i * 4, end_frame: i * 4 + 3 })
                .collect())
        }
        fn names_heard(&self) -> usize {
            self.heard
        }
    }

    #[test]
    fn hotword_redecode_and_rest_wake_preserve_listed_names() {
        let dir = temp_dir("hotwords");
        fs::create_dir_all(dir.join(".npk")).unwrap();
        fs::write(dir.join("model.safetensors"), b"x").unwrap();
        fs::write(dir.join(".npk").join("parakeet.bin"), b"NPK00001").unwrap();

        let loads = Arc::new(AtomicUsize::new(0));
        let loads_c = Arc::clone(&loads);
        let adapter = NativeParakeetAdapter::with_factories(
            dir.clone(),
            dir.join("npk.dll"),
            false,
            Box::new(move |_| {
                loads_c.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(FramedBackend { with_frames: true, loads: Arc::clone(&loads_c) }))
            }),
            Box::new(|_| {
                Ok(Some((
                    Box::new(ListeningDecoder { names: Vec::new(), heard: 0 }),
                    vec!["".into(), "\u{2581}no".into(), "\u{2581}Ngozi".into()],
                )))
            }),
        );
        adapter.load_model().unwrap();

        let clip = vec![0.0_f32; 16_000];
        let mut texts = Vec::new();
        for names in [vec![], vec!["Ngozi".into()], vec!["Zoe".into()], vec!["Ngozi".into(), "Zoe".into()], vec![]] {
            adapter.try_set_hotwords(&names).unwrap();
            texts.push(adapter.transcribe(&clip, &TranscribeOptions::default()).unwrap().text);
        }
        assert_eq!(texts, vec!["no goatee", "no Ngozi", "no goatee", "no Ngozi", "no goatee"]);

        // Rest frees the GPU handle, keeps `is_model_loaded()`, and wakes on next transcribe with hotwords intact.
        adapter.rest();
        assert_eq!(loads.load(Ordering::SeqCst), 0);
        assert!(adapter.is_model_loaded());

        adapter.try_set_hotwords(&["Ngozi".into()]).unwrap();
        assert_eq!(adapter.transcribe(&clip, &TranscribeOptions::default()).unwrap().text, "no Ngozi");
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_model_that_took_3_seconds_to_load_keeps_its_place_on_the_card() {
        let dir = temp_dir("long-load");
        fs::create_dir_all(dir.join(".npk")).unwrap();
        fs::write(dir.join("model.safetensors"), b"x").unwrap();
        fs::write(dir.join(".npk").join("parakeet.bin"), b"NPK00001").unwrap();
        let adapter = NativeParakeetAdapter::with_factories(
            dir.clone(),
            dir.join("npk.dll"),
            false,
            Box::new(|_| Ok(Box::new(QuietAfterHalfWordBackend))),
            Box::new(|_| Ok(None)),
        );
        adapter.load_model().unwrap();
        assert!(adapter.state.lock().unwrap().load_seconds < LONG_LOAD_SECONDS, "loading is timed");
        for (seconds, rests) in [(LONG_LOAD_SECONDS, false), (LONG_LOAD_SECONDS - 0.1, true)] {
            adapter.state.lock().unwrap().load_seconds = seconds;
            adapter.rest();
            assert_eq!(adapter.is_resting(), rests, "after {seconds} s");
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn native_parakeet_reports_gpu_device_for_both_amd_and_cuda() {
        for cuda in [false, true] {
            let adapter = NativeParakeetAdapter::new(PathBuf::from("not-read"), Some(PathBuf::from("npk.dll")), cuda);
            assert_eq!(adapter.device_info().encoder_device, "GPU");
        }
    }

    #[test]
    fn waking_rested_parakeet_holds_load_mark() {
        let dir = temp_dir("wake-mark");
        fs::create_dir_all(dir.join(".npk")).unwrap();
        fs::write(dir.join("model.safetensors"), b"x").unwrap();
        fs::write(dir.join(".npk").join("parakeet.bin"), b"NPK00001").unwrap();
        let mark_file = dir.join("model-loading");
        let load_mark = Arc::new(crate::load_mark::LoadMark::new(mark_file.clone()));
        let mark_file_check = mark_file.clone();
        let saw_mark_on_wake = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_ref = Arc::clone(&saw_mark_on_wake);
        let loads = Arc::new(AtomicUsize::new(0));
        let opens = Arc::new(AtomicUsize::new(0));
        let opens_ref = Arc::clone(&opens);
        let loads_c = Arc::clone(&loads);

        let adapter = NativeParakeetAdapter::with_factories(
            dir.clone(),
            dir.join("npk.dll"),
            false,
            Box::new(move |_| {
                let n = opens_ref.fetch_add(1, Ordering::AcqRel);
                if n >= 1 {
                    saw_ref.store(mark_file_check.is_file(), Ordering::Release);
                }
                loads_c.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(FramedBackend { with_frames: false, loads: Arc::clone(&loads_c) }))
            }),
            Box::new(|_| Ok(None)),
        )
        .with_load_mark(Arc::clone(&load_mark));

        adapter.load_model().unwrap();
        adapter.rest();
        assert!(adapter.is_resting());
        let _ = adapter.transcribe(&vec![0.0_f32; 16_000], &TranscribeOptions::default()).unwrap();
        assert!(saw_mark_on_wake.load(Ordering::Acquire), "load_mark must be held while waking");
        assert!(!mark_file.is_file(), "load_mark must be cleared after wake completes");
        let _ = fs::remove_dir_all(dir);
    }
}
