//! Cohere Transcribe 2.0 on the processor (`ct_cpu_{sse41,avx2,avxvnni,avx512}.dll`).
//!
//! Exposes `CpuCohereLib` (`ct_begin`, `ct_finish`, `ct_read`, `ct_listen`, `works_here`) publicly so
//! OpenVINO Cohere NPU engines can wrap the CPU front-end and decoder cleanly.

use std::ffi::{CStr, c_float, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicI32;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
};
use windows::core::{HSTRING, PCSTR};

use crate::cohere_adapter::{CohereBackend, CohereCore, VoiceDetector, default_voice_detector, read_cohere_pieces};
use crate::cohere_pack;
use crate::cpu_pack_file::{ERROR_FILE_CORRUPT, LoadError, PACK_DIRECTORY_NAME, PackView, fetch, load_packed};
use crate::seh::{seh_to_engine_error, seh_to_load_error, seh_try};
use crate::speech_engine::{DeviceInfo, SpeechEngine, TranscribeOptions};
use crate::{EngineError, Result, Transcript};

const HOP: usize = 160;
const FRAMES: usize = 3500;
const HEARD: usize = 448;
const MOST_TOKENS: usize = 512;
const BANDS: usize = 128;

fn halve(n: usize) -> usize {
    (n - 1) / 2 + 1
}

/// Exact row count `ct_listen`/`ct_begin` produce for `sample_count` 16 kHz samples (`0` if out of bounds).
pub(crate) fn cohere_rows_for_samples(sample_count: usize) -> usize {
    if !(2 * HOP..=FRAMES * HOP).contains(&sample_count) {
        return 0;
    }
    halve(halve(halve(sample_count / HOP)))
}

type CtOpenW = unsafe extern "C" fn(*const u16, c_int) -> *mut c_void;
type CtListen = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_float, *const c_int) -> c_int;
type CtBegin = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_float) -> c_int;
type CtFinish = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_float) -> c_int;
type CtRead = unsafe extern "C" fn(*mut c_void, *const c_int, c_int, c_int, c_int, *mut c_float) -> c_int;
type CtVocabulary = unsafe extern "C" fn(*mut c_void) -> c_int;
type CtTimes = unsafe extern "C" fn(*mut c_void) -> *const f64;
type CtFeatures = unsafe extern "C" fn(*mut c_void) -> *const c_float;
type CtClose = unsafe extern "C" fn(*mut c_void);
type WorksHere = unsafe extern "C" fn() -> c_int;

/// Loaded `ct_cpu_*.dll` function table (`native/cpu/ct_cpu.c`).
#[derive(Clone, Copy)]
pub struct CpuCohereLib {
    open: CtOpenW,
    listen: CtListen,
    begin: CtBegin,
    finish: CtFinish,
    read: CtRead,
    vocabulary: CtVocabulary,
    times: CtTimes,
    features: CtFeatures,
    close: CtClose,
    works_here: Option<WorksHere>,
}

/// An open `ct_cpu_*.dll` instance with direct access to `ct_begin`, `ct_finish`, `ct_read`, and `ct_listen`.
pub struct CpuCohereHandle {
    lib: CpuCohereLib,
    handle: *mut c_void,
    vocab: usize,
    hidden: usize,
    width: usize,
    packed: PathBuf,
}

// SAFETY: one call at a time is enforced by `&mut self` (or caller mutex).
unsafe impl Send for CpuCohereHandle {}

impl CpuCohereLib {
    pub fn open(dll: &Path) -> Result<Self> {
        if !dll.is_file() {
            return Err(EngineError::new(format!("Part of Skryb is missing ({}). Reinstall Skryb.", dll.display())));
        }
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        let module = unsafe { LoadLibraryExW(&HSTRING::from(dll), None, flags) }
            .map_err(|e| EngineError::new(format!("{} didn't load. {}", dll.display(), e.message())))?;
        unsafe {
            Ok(Self {
                open: std::mem::transmute::<*const c_void, CtOpenW>(addr(module, c"ct_open")?),
                listen: std::mem::transmute::<*const c_void, CtListen>(addr(module, c"ct_listen")?),
                begin: std::mem::transmute::<*const c_void, CtBegin>(addr(module, c"ct_begin")?),
                finish: std::mem::transmute::<*const c_void, CtFinish>(addr(module, c"ct_finish")?),
                read: std::mem::transmute::<*const c_void, CtRead>(addr(module, c"ct_read")?),
                vocabulary: std::mem::transmute::<*const c_void, CtVocabulary>(addr(module, c"ct_vocabulary")?),
                times: std::mem::transmute::<*const c_void, CtTimes>(addr(module, c"ct_times")?),
                features: std::mem::transmute::<*const c_void, CtFeatures>(addr(module, c"ct_features")?),
                close: std::mem::transmute::<*const c_void, CtClose>(addr(module, c"ct_close")?),
                works_here: opt_addr(module, c"works_here").map(|p| std::mem::transmute::<*const c_void, WorksHere>(p)),
            })
        }
    }

    /// Runs the DLL's built-in arithmetic self-check (used before trusting `sse41`).
    pub fn works_here(self) -> bool {
        self.works_here.is_none_or(|f| unsafe { seh_try(|| f() != 0) }.unwrap_or(false))
    }

    /// Opens a packed `PKCPU002` Cohere file using `threads` worker threads.
    pub fn load(self, packed: &Path, threads: usize) -> std::result::Result<CpuCohereHandle, LoadError> {
        let wide = HSTRING::from(packed);
        let thread_count = c_int::try_from(threads.max(1)).unwrap_or(8);
        let open_fn = self.open;
        let path_ptr = wide.as_ptr();
        let handle =
            unsafe { seh_try(|| open_fn(path_ptr, thread_count)) }.map_err(|c| seh_to_load_error(c, "ct_open"))?;
        if handle.is_null() {
            let io_err = std::io::Error::last_os_error();
            if io_err.raw_os_error() == Some(ERROR_FILE_CORRUPT) {
                return Err(LoadError::Corrupt(format!("ct_cpu reported damaged pack {}", packed.display())));
            }
            return Err(LoadError::System(EngineError::new(format!("ct_cpu can't run {}", packed.display()))));
        }

        let vocab_fn = self.vocabulary;
        let raw_vocab = match unsafe { seh_try(|| vocab_fn(handle)) } {
            Ok(v) if v > 0 => v as usize,
            Ok(_) => {
                unsafe { (self.close)(handle) };
                return Err(LoadError::Corrupt("ct_cpu returned invalid vocabulary size".into()));
            }
            Err(code) => {
                unsafe { (self.close)(handle) };
                return Err(seh_to_load_error(code, "ct_vocabulary"));
            }
        };

        let dims = PackView::open(packed).and_then(|v| v.read_i32("config")).and_then(|cfg| {
            let hidden = cfg.get(1).copied().unwrap_or(0);
            let width = cfg.get(7).copied().unwrap_or(0);
            if hidden <= 0 || width <= 0 {
                Err(LoadError::Corrupt("invalid Cohere config dimensions".into()))
            } else {
                Ok((hidden as usize, width as usize))
            }
        });
        let (hidden, width) = match dims {
            Ok(d) => d,
            Err(err) => {
                unsafe { (self.close)(handle) };
                return Err(err);
            }
        };

        Ok(CpuCohereHandle { lib: self, handle, vocab: raw_vocab, hidden, width, packed: packed.to_owned() })
    }
}

impl CpuCohereHandle {
    pub fn vocabulary(&self) -> usize {
        self.vocab
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn packed_path(&self) -> &Path {
        &self.packed
    }

    /// Full CPU encoder pass (`ct_listen`). Returns encoded frame count (0 when too short/long or dropped).
    pub fn ct_listen(&mut self, samples: &[f32], out: Option<&mut [f32]>, drop: Option<&AtomicI32>) -> Result<usize> {
        let n = c_int::try_from(samples.len()).map_err(|_| EngineError::new("audio too long for ct_listen"))?;
        let expected_rows = cohere_rows_for_samples(samples.len());
        if expected_rows == 0 {
            return Ok(0);
        }
        let out_ptr = match out {
            Some(buf) => {
                let need = expected_rows
                    .checked_mul(self.hidden)
                    .ok_or_else(|| EngineError::new("ct_listen output size overflow"))?;
                if buf.len() < need {
                    return Err(EngineError::new(format!(
                        "ct_listen output buffer too small: got {}, need {need}",
                        buf.len()
                    )));
                }
                buf.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        let drop_ptr = drop.map_or(std::ptr::null(), |d| d.as_ptr().cast_const());
        let listen_fn = self.lib.listen;
        let handle = self.handle;
        let samples_ptr = samples.as_ptr();
        let rows = unsafe { seh_try(|| listen_fn(handle, samples_ptr, n, out_ptr, drop_ptr)) }
            .map_err(|c| seh_to_engine_error(c, "ct_listen"))?;
        Ok(rows.max(0) as usize)
    }

    /// Front-end mel + conv subsampling (`ct_begin`) for external NPU encoder wrappers.
    /// Writes subsampled rows into `out` and returns row count `T`.
    pub fn ct_begin(&mut self, samples: &[f32], out: &mut [f32]) -> Result<usize> {
        let n = c_int::try_from(samples.len()).map_err(|_| EngineError::new("audio too long for ct_begin"))?;
        let expected_rows = cohere_rows_for_samples(samples.len());
        if expected_rows == 0 {
            return Ok(0);
        }
        let need =
            expected_rows.checked_mul(self.width).ok_or_else(|| EngineError::new("ct_begin output size overflow"))?;
        if out.len() < need {
            return Err(EngineError::new(format!("ct_begin output buffer too small: got {}, need {need}", out.len())));
        }
        let begin_fn = self.lib.begin;
        let handle = self.handle;
        let samples_ptr = samples.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let rows = unsafe { seh_try(|| begin_fn(handle, samples_ptr, n, out_ptr)) }
            .map_err(|c| seh_to_engine_error(c, "ct_begin"))?;
        Ok(rows.max(0) as usize)
    }

    /// Final norm + bridge + cross-attention K/V projection (`ct_finish`) after external NPU encoder layers.
    pub fn ct_finish(&mut self, hidden: &[f32], rows: usize, out: Option<&mut [f32]>) -> Result<usize> {
        if rows == 0 || rows > HEARD {
            return Err(EngineError::new(format!("ct_finish rows {rows} outside 1..={HEARD}")));
        }
        let rows_i = c_int::try_from(rows).map_err(|_| EngineError::new("ct_finish rows overflow"))?;
        let need_in = rows.checked_mul(self.width).ok_or_else(|| EngineError::new("ct_finish input size overflow"))?;
        if hidden.len() < need_in {
            return Err(EngineError::new(format!(
                "ct_finish hidden buffer too small: got {}, need {need_in}",
                hidden.len()
            )));
        }
        let out_ptr = match out {
            Some(buf) => {
                let need_out =
                    rows.checked_mul(self.hidden).ok_or_else(|| EngineError::new("ct_finish output size overflow"))?;
                if buf.len() < need_out {
                    return Err(EngineError::new(format!(
                        "ct_finish output buffer too small: got {}, need {need_out}",
                        buf.len()
                    )));
                }
                buf.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        let finish_fn = self.lib.finish;
        let handle = self.handle;
        let hidden_ptr = hidden.as_ptr();
        let got = unsafe { seh_try(|| finish_fn(handle, hidden_ptr, rows_i, out_ptr)) }
            .map_err(|c| seh_to_engine_error(c, "ct_finish"))?;
        Ok(got.max(0) as usize)
    }

    /// Runs the CPU decoder (`ct_read`) on `tokens` at KV position `start`, returning `[wanted * vocab]` logits.
    pub fn ct_read(&mut self, tokens: &[i32], start: usize, wanted: usize) -> Result<Vec<f32>> {
        if wanted == 0 || wanted > tokens.len() {
            return Err(EngineError::new(format!("ct_read invalid wanted={wanted} for {} tokens", tokens.len())));
        }
        if start.checked_add(tokens.len()).is_none_or(|end| end > MOST_TOKENS) {
            return Err(EngineError::new(format!("ct_read range {start}..+{} exceeds {MOST_TOKENS}", tokens.len())));
        }
        for &tok in tokens {
            if tok < 0 || (tok as usize) >= self.vocab {
                return Err(EngineError::new(format!("ct_read token {tok} outside 0..{}", self.vocab)));
            }
        }
        let n_i = c_int::try_from(tokens.len()).map_err(|_| EngineError::new("ct_read tokens length overflow"))?;
        let start_i = c_int::try_from(start).map_err(|_| EngineError::new("ct_read start overflow"))?;
        let wanted_i = c_int::try_from(wanted).map_err(|_| EngineError::new("ct_read wanted overflow"))?;
        let total = wanted.checked_mul(self.vocab).ok_or_else(|| EngineError::new("ct_read output size overflow"))?;
        let mut scores = vec![0.0_f32; total];
        let read_fn = self.lib.read;
        let handle = self.handle;
        let tok_ptr = tokens.as_ptr();
        let out_ptr = scores.as_mut_ptr();
        let read = unsafe { seh_try(|| read_fn(handle, tok_ptr, n_i, start_i, wanted_i, out_ptr)) }
            .map_err(|c| seh_to_engine_error(c, "ct_read"))?;
        if read < 0 || read as usize != wanted {
            return Err(EngineError::new(format!("ct_read took no {} tokens at {start}", tokens.len())));
        }
        Ok(scores)
    }

    /// Raw pointer to the 8 microsecond timing counters (`ct_times`).
    pub fn ct_times(&self) -> [f64; 8] {
        let ptr = unsafe { (self.lib.times)(self.handle) };
        if ptr.is_null() {
            [0.0; 8]
        } else {
            let slice = unsafe { std::slice::from_raw_parts(ptr, 8) };
            slice.try_into().unwrap()
        }
    }

    /// Reads the last computed mel features (`frames * 128` floats) from `ct_features` (`frames <= 3500`).
    pub fn ct_features(&self, frames: usize) -> Vec<f32> {
        let ptr = unsafe { (self.lib.features)(self.handle) };
        if ptr.is_null() || frames == 0 || frames > FRAMES {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(ptr, frames * BANDS) }.to_vec()
        }
    }
}

impl Drop for CpuCohereHandle {
    fn drop(&mut self) {
        unsafe { (self.lib.close)(self.handle) }
    }
}

impl CohereBackend for CpuCohereHandle {
    fn vocabulary(&self) -> usize {
        self.vocab
    }

    fn pieces(&self) -> std::result::Result<Vec<String>, LoadError> {
        read_cohere_pieces(&self.packed, self.vocab)
    }

    fn listen(&mut self, samples: &[f32], drop: Option<&AtomicI32>) -> Result<usize> {
        self.ct_listen(samples, None, drop)
    }

    fn read(&mut self, tokens: &[i32], start: usize, wanted: usize) -> Result<Vec<f32>> {
        self.ct_read(tokens, start, wanted)
    }
}

/// Cohere Transcribe 2.0 on CPU (`ct_cpu_*.dll`).
pub struct CpuCohereAdapter {
    packed: PathBuf,
    core: Mutex<Option<CohereCore<CpuCohereHandle>>>,
}

impl CpuCohereAdapter {
    pub fn load(
        dll: &Path,
        snapshot: &Path,
        language: Option<String>,
        threads: usize,
        voice: Option<VoiceDetector>,
    ) -> Result<Self> {
        let packed = snapshot.join(PACK_DIRECTORY_NAME).join("cohere.bin");
        Self::load_at(dll, snapshot, packed, language, threads, voice)
    }

    pub fn load_at(
        dll: &Path,
        snapshot: &Path,
        packed: PathBuf,
        language: Option<String>,
        threads: usize,
        voice: Option<VoiceDetector>,
    ) -> Result<Self> {
        let started = Instant::now();
        let lib = CpuCohereLib::open(dll)?;
        let voice = voice.unwrap_or_else(default_voice_detector);
        let core = load_packed(
            &packed,
            |writer| cohere_pack::pack(snapshot, writer, 8),
            |file| {
                let handle = lib.load(file, threads)?;
                CohereCore::new(handle, language.clone(), Arc::clone(&voice))
            },
        )?;
        log::info!(
            "[load_model cohere cpu] {} in {:.2}s",
            dll.file_stem().and_then(|s| s.to_str()).unwrap_or("ct_cpu"),
            started.elapsed().as_secs_f64()
        );
        Ok(Self { packed, core: Mutex::new(Some(core)) })
    }

    pub fn dispose(&self) {
        *self.core.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

impl SpeechEngine for CpuCohereAdapter {
    fn transcribe(&self, samples: &[f32], options: &TranscribeOptions<'_>) -> Result<Transcript> {
        let mut guard = self.core.lock().unwrap_or_else(PoisonError::into_inner);
        let core = guard.as_mut().ok_or_else(EngineError::not_loaded)?;
        if !options.hotwords.is_empty() {
            core.set_hotwords(options.hotwords);
        }
        core.transcribe(samples, options.language, options.clean, options.alternatives, options.so_far)
    }

    fn set_hotwords(&self, words: &[String]) {
        if let Some(core) = self.core.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
            core.set_hotwords(words);
        }
    }

    fn recording_begins(&self) {
        fetch(self.packed.clone(), None);
    }

    fn packed_file(&self) -> Option<PathBuf> {
        Some(self.packed.clone())
    }

    fn single_word_alternatives(&self, samples: &[f32], language: &str, clean: bool) -> Vec<String> {
        let mut guard = self.core.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(core) = guard.as_mut() else { return Vec::new() };
        core.alternatives_for(samples, language, clean).unwrap_or_default()
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            encoder_device: "CPU".into(),
            note: None,
            works_ahead: true,
            works_ahead_only_at_pauses: true,
            supports_alternatives: true,
        }
    }
}

fn addr(module: HMODULE, name: &CStr) -> Result<*const c_void> {
    opt_addr(module, name)
        .ok_or_else(|| EngineError::new(format!("This ct_cpu DLL is too old: it has no {}.", name.to_string_lossy())))
}

fn opt_addr(module: HMODULE, name: &CStr) -> Option<*const c_void> {
    unsafe { GetProcAddress(module, PCSTR(name.as_ptr().cast())) }.map(|f| f as *const c_void)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_cpu_cohere_dll_reports_reinstall_message() {
        let err = CpuCohereLib::open(Path::new(r"C:\nowhere\ct_cpu_avx2.dll")).err().unwrap();
        assert!(err.message.starts_with("Part of Skryb is missing"));
    }
}
