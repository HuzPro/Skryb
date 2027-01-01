//! Parakeet (Phonon 2.5 or Ultra) on the CPU via `npk_cpu_{sse41,avx2,avxvnni,avx512}.dll` + `tdt_cpu.dll`.
//!
//! Packs weights once into `.native-cpu/parakeet.bin` (`PKCPU002`), prefetches on `recording_begins`,
//! splits long recordings at pauses (30s), and caches finished earlier parts in `SoFar` across gain changes.

use std::ffi::{c_double, c_float, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::AtomicI32;
use std::time::Instant;

use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
};
use windows::Win32::System::SystemInformation::{GetLogicalProcessorInformationEx, RelationProcessorCore};
use windows::core::{HSTRING, PCSTR};

use crate::cpu_pack_file::{LoadError, PACK_DIRECTORY_NAME, PackView, fetch, load_packed};
use crate::cpu_parakeet_pack;
use crate::cuts::split_at_pauses;
use crate::dll_lookup::{native_cpu_dll, native_tdt_dll};
use crate::parakeet_pack::{PhononParakeetState, SafetensorsParakeetState, decoding_half_from_cpu_pack};
use crate::phonon_weights::phonon_weights;
use crate::qwen::audio_fingerprint;
use crate::seh::{seh_to_engine_error, seh_to_load_error, seh_try};
use crate::speech_engine::{DeviceInfo, SpeechEngine, TimedPiece, TranscribeOptions};
use crate::tdt_cpu::{KERNEL_AUTO, NativeTdtDecoder, TimedToken, WORD_MARK};
use crate::{EngineError, Result, SAMPLE_RATE, Transcript};

const LONGEST_SECONDS: usize = 30;
const SHORTEST_SAMPLES: usize = 256;
const ENCODER_WIDTH: usize = 1024;
const MEL_BANDS: usize = 128;
const MOST_THREADS: usize = 8;

/// Physical CPU core count capped at 8 so sibling hyperthreads don't contend on SIMD multipliers.
pub fn engine_threads() -> usize {
    physical_core_count().unwrap_or(4).clamp(1, MOST_THREADS)
}

pub fn physical_core_count() -> Option<usize> {
    let mut len = 0u32;
    let _ = unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, None, &mut len) };
    if len == 0 {
        return std::thread::available_parallelism().ok().map(|n| (n.get() / 2).max(1));
    }
    let mut buf = vec![0u64; (len as usize).div_ceil(8)];
    if unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, Some(buf.as_mut_ptr().cast()), &mut len) }
        .is_err()
    {
        return std::thread::available_parallelism().ok().map(|n| (n.get() / 2).max(1));
    }
    let total = (len as usize).min(buf.len() * 8);
    let raw = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), total) };
    let mut count = 0usize;
    let mut offset = 0usize;
    while offset + 8 <= total {
        let relationship = u32::from_ne_bytes(raw[offset..offset + 4].try_into().unwrap());
        let size = u32::from_ne_bytes(raw[offset + 4..offset + 8].try_into().unwrap()) as usize;
        if size < 8 || offset.checked_add(size).is_none_or(|end| end > total) {
            break;
        }
        if relationship == RelationProcessorCore.0 as u32 {
            count += 1;
        }
        offset += size;
    }
    (count > 0).then_some(count)
}

/// Resolves a processor engine DLL or returns Skryb's user-facing missing-processor error.
pub fn processor_engine(name: &str) -> Result<PathBuf> {
    native_cpu_dll(name)
        .ok_or_else(|| EngineError::new("Skryb's fast engine needs a newer processor, or part of Skryb is missing."))
}

type FnPkOpen = unsafe extern "C" fn(*const u16, c_int) -> *mut c_void;
type FnPkEncode = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_float, *const c_int) -> c_int;
type FnPkTimes = unsafe extern "C" fn(*mut c_void) -> *const c_double;
type FnPkClose = unsafe extern "C" fn(*mut c_void);
type FnWorksHere = unsafe extern "C" fn() -> c_int;

/// Loaded `npk_cpu_*.dll` library.
#[derive(Clone, Copy)]
pub struct CpuParakeetLib {
    pk_open: FnPkOpen,
    pk_encode: FnPkEncode,
    pk_times: Option<FnPkTimes>,
    pk_close: FnPkClose,
    works_here: Option<FnWorksHere>,
}

// SAFETY: Immutable C function pointers from a permanently loaded DLL.
unsafe impl Send for CpuParakeetLib {}
unsafe impl Sync for CpuParakeetLib {}

impl CpuParakeetLib {
    pub fn open(dll: &Path) -> Result<Self> {
        if !dll.is_file() {
            return Err(EngineError::new(format!("Part of Skryb is missing ({}). Reinstall Skryb.", dll.display())));
        }
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        let module = unsafe { LoadLibraryExW(&HSTRING::from(dll), None, flags) }
            .map_err(|e| EngineError::new(format!("{} didn't load. {}", dll.display(), e.message())))?;
        unsafe {
            Ok(Self {
                pk_open: std::mem::transmute::<*const c_void, FnPkOpen>(req_proc(module, c"pk_open")?),
                pk_encode: std::mem::transmute::<*const c_void, FnPkEncode>(req_proc(module, c"pk_encode")?),
                pk_times: opt_proc(module, c"pk_times").map(|p| std::mem::transmute::<*const c_void, FnPkTimes>(p)),
                pk_close: std::mem::transmute::<*const c_void, FnPkClose>(req_proc(module, c"pk_close")?),
                works_here: opt_proc(module, c"works_here")
                    .map(|p| std::mem::transmute::<*const c_void, FnWorksHere>(p)),
            })
        }
    }

    pub fn works_here(self) -> bool {
        self.works_here.is_none_or(|f| unsafe { seh_try(|| f() != 0) }.unwrap_or(false))
    }
}

/// Live encoder handle for `npk_cpu_*.dll`.
pub struct CpuParakeetHandle {
    lib: CpuParakeetLib,
    raw: *mut c_void,
    build: String,
}

// SAFETY: Exclusively owns `raw`; all encoding calls take `&mut self`.
unsafe impl Send for CpuParakeetHandle {}

impl CpuParakeetHandle {
    pub fn open(dll: &Path, packed: &Path, threads: usize) -> std::result::Result<Self, LoadError> {
        let lib = CpuParakeetLib::open(dll).map_err(LoadError::System)?;
        let wide = HSTRING::from(packed);
        let thread_count = c_int::try_from(threads.max(1)).unwrap_or(8);
        let open_fn = lib.pk_open;
        let path_ptr = wide.as_ptr();
        let raw =
            unsafe { seh_try(|| open_fn(path_ptr, thread_count)) }.map_err(|c| seh_to_load_error(c, "pk_open"))?;
        if raw.is_null() {
            let io_err = std::io::Error::last_os_error();
            if io_err.raw_os_error() == Some(crate::cpu_pack_file::ERROR_FILE_CORRUPT) {
                return Err(LoadError::Corrupt(format!("{} reported damaged pack", dll.display())));
            }
            return Err(LoadError::System(EngineError::new(format!(
                "{} can't run {}",
                dll.display(),
                packed.display()
            ))));
        }
        let build = dll.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Self { lib, raw, build })
    }

    pub fn build_name(&self) -> &str {
        &self.build
    }

    /// Encodes `[128, frames]` log-mel features into `[out_frames, 1024]`, aborting if `drop_flag` becomes non-zero.
    pub fn encode(&mut self, mel: &[f32], frames: usize, drop_flag: Option<&AtomicI32>) -> Result<(Vec<f32>, usize)> {
        if frames == 0 {
            return Err(EngineError::new("pk_encode requires at least 1 frame"));
        }
        let frames_i = c_int::try_from(frames).map_err(|_| EngineError::new("pk_encode frames overflow"))?;
        let need_mel = frames.checked_mul(MEL_BANDS).ok_or_else(|| EngineError::new("pk_encode mel size overflow"))?;
        if mel.len() < need_mel {
            return Err(EngineError::new(format!(
                "pk_encode mel buffer too small: got {}, need {need_mel}",
                mel.len()
            )));
        }
        let cap_frames = frames / 8 + 2;
        let out_len =
            cap_frames.checked_mul(ENCODER_WIDTH).ok_or_else(|| EngineError::new("pk_encode output size overflow"))?;
        let mut out = vec![0.0_f32; out_len];
        let drop_ptr = drop_flag.map_or(std::ptr::null(), |f| f.as_ptr().cast_const());
        let encode_fn = self.lib.pk_encode;
        let raw = self.raw;
        let mel_ptr = mel.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let got = unsafe { seh_try(|| encode_fn(raw, mel_ptr, frames_i, out_ptr, drop_ptr)) }
            .map_err(|c| seh_to_engine_error(c, "pk_encode"))?;
        let got_frames = (got.max(0) as usize).min(cap_frames);
        out.truncate(got_frames * ENCODER_WIDTH);
        Ok((out, got_frames))
    }

    pub fn times(&self) -> Option<[f64; 8]> {
        let call = self.lib.pk_times?;
        let ptr = unsafe { call(self.raw) };
        if ptr.is_null() {
            return None;
        }
        let slice = unsafe { std::slice::from_raw_parts(ptr, 8) };
        let mut out = [0.0; 8];
        out.copy_from_slice(slice);
        Some(out)
    }
}

impl Drop for CpuParakeetHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.lib.pk_close)(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Abstract CPU Parakeet encoder for unit testing `SoFar` caching and hotword wiring without DLLs.
pub trait CpuParakeetEncoder: Send {
    fn build_name(&self) -> &str;
    fn encode(&mut self, mel: &[f32], frames: usize, drop_flag: Option<&AtomicI32>) -> Result<(Vec<f32>, usize)>;
}

impl CpuParakeetEncoder for CpuParakeetHandle {
    fn build_name(&self) -> &str {
        CpuParakeetHandle::build_name(self)
    }
    fn encode(&mut self, mel: &[f32], frames: usize, drop_flag: Option<&AtomicI32>) -> Result<(Vec<f32>, usize)> {
        CpuParakeetHandle::encode(self, mel, frames, drop_flag)
    }
}

/// Abstract TDT decoder paired with `CpuParakeetEncoder`.
pub trait CpuParakeetDecoder: Send {
    fn log_mel(&mut self, samples: &[f32]) -> (Vec<f32>, usize);
    fn set_names(&mut self, names: &[String], pieces: &[String]) -> Result<()>;
    fn names(&self) -> &[String];
    fn decode(&mut self, encoded: &[f32], frames: usize) -> Result<Vec<i32>>;
    fn decode_timed(&mut self, encoded: &[f32], frames: usize) -> Result<Vec<TimedToken>>;
}

impl CpuParakeetDecoder for NativeTdtDecoder {
    fn log_mel(&mut self, samples: &[f32]) -> (Vec<f32>, usize) {
        NativeTdtDecoder::log_mel(self, samples)
    }
    fn set_names(&mut self, names: &[String], pieces: &[String]) -> Result<()> {
        NativeTdtDecoder::set_names(self, names, pieces)
    }
    fn names(&self) -> &[String] {
        NativeTdtDecoder::names(self)
    }
    fn decode(&mut self, encoded: &[f32], frames: usize) -> Result<Vec<i32>> {
        NativeTdtDecoder::decode(self, encoded, frames)
    }
    fn decode_timed(&mut self, encoded: &[f32], frames: usize) -> Result<Vec<TimedToken>> {
        NativeTdtDecoder::decode_timed(self, encoded, frames)
    }
}

struct Loaded {
    encoder: Box<dyn CpuParakeetEncoder>,
    decoder: Box<dyn CpuParakeetDecoder>,
    pieces: Vec<String>,
    packed: PathBuf,
}

/// Parakeet (Phonon 2.5 or Ultra) on the CPU.
pub struct CpuParakeetAdapter {
    snapshot: PathBuf,
    dll_override: Option<PathBuf>,
    packed_override: Option<PathBuf>,
    state: Mutex<Option<Loaded>>,
}

impl CpuParakeetAdapter {
    pub fn new(snapshot: PathBuf) -> Self {
        Self { snapshot, dll_override: None, packed_override: None, state: Mutex::new(None) }
    }

    pub fn with_dll(snapshot: PathBuf, dll: PathBuf) -> Self {
        Self { snapshot, dll_override: Some(dll), packed_override: None, state: Mutex::new(None) }
    }

    pub fn with_packed_path(mut self, packed: PathBuf) -> Self {
        self.packed_override = Some(packed);
        self
    }

    /// Injects mock encoder/decoder components for CPU-only unit tests.
    pub fn from_parts(
        snapshot: PathBuf,
        encoder: Box<dyn CpuParakeetEncoder>,
        decoder: Box<dyn CpuParakeetDecoder>,
        pieces: Vec<String>,
    ) -> Self {
        let packed = snapshot.join(PACK_DIRECTORY_NAME).join("parakeet.bin");
        Self {
            snapshot,
            dll_override: None,
            packed_override: None,
            state: Mutex::new(Some(Loaded { encoder, decoder, pieces, packed })),
        }
    }

    pub fn load_model(&self) -> Result<()> {
        let started = Instant::now();
        let dll = match &self.dll_override {
            Some(p) => p.clone(),
            None => processor_engine("npk")?,
        };
        let tdt_dll = native_tdt_dll().ok_or_else(|| {
            EngineError::new("Skryb's fast engine needs a newer processor, or part of Skryb is missing.")
        })?;
        let packed = self
            .packed_override
            .clone()
            .unwrap_or_else(|| self.snapshot.join(PACK_DIRECTORY_NAME).join("parakeet.bin"));
        let snapshot = self.snapshot.clone();

        let (decoder, pieces, encoder) = load_packed(
            &packed,
            |writer| {
                let st_file = snapshot.join("model.safetensors");
                if st_file.is_file() {
                    let st = SafetensorsParakeetState::open(&st_file, None)
                        .map_err(|e| LoadError::Corrupt(e.to_string()))?;
                    cpu_parakeet_pack::pack(&st, writer).map_err(LoadError::from_io)
                } else {
                    let ph = phonon_weights(&snapshot).map_err(|e| LoadError::Corrupt(e.message))?;
                    let fallback_vocab = crate::parakeet_pack::load_parakeet_vocab_from_snapshot(&snapshot).ok();
                    let st =
                        PhononParakeetState::new(ph, fallback_vocab).map_err(|e| LoadError::Corrupt(e.to_string()))?;
                    cpu_parakeet_pack::pack(&st, writer).map_err(LoadError::from_io)
                }
            },
            |path| {
                let view = PackView::open(path)?;
                let half = decoding_half_from_cpu_pack(&view)?;
                let pieces = half.pieces.clone();
                let dec = NativeTdtDecoder::open(&tdt_dll, &half, KERNEL_AUTO, 3).map_err(LoadError::System)?;
                let enc = CpuParakeetHandle::open(&dll, path, engine_threads())?;
                Ok((Box::new(dec) as Box<dyn CpuParakeetDecoder>, pieces, Box::new(enc) as Box<dyn CpuParakeetEncoder>))
            },
        )?;

        log::info!("[load_model parakeet cpu] {} in {:.2}s", encoder.build_name(), started.elapsed().as_secs_f64());
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = Some(Loaded { encoder, decoder, pieces, packed });
        Ok(())
    }

    pub fn is_model_loaded(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    pub fn try_set_hotwords(&self, words: &[String]) -> Result<()> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(loaded) = guard.as_mut()
            && loaded.decoder.names() != words
        {
            loaded.decoder.set_names(words, &loaded.pieces)?;
        }
        Ok(())
    }

    pub fn dispose(&self) {
        let _ = self.state.lock().unwrap_or_else(|e| e.into_inner()).take();
    }
}

impl SpeechEngine for CpuParakeetAdapter {
    fn transcribe(&self, samples: &[f32], options: &TranscribeOptions<'_>) -> Result<Transcript> {
        let started = Instant::now();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(loaded) = guard.as_mut() else {
            return Err(EngineError::not_loaded());
        };
        if !options.hotwords.is_empty() && loaded.decoder.names() != options.hotwords {
            loaded.decoder.set_names(options.hotwords, &loaded.pieces)?;
        }

        let parts = split_at_pauses(samples, LONGEST_SECONDS * SAMPLE_RATE);
        let mut texts = Vec::with_capacity(parts.len());

        if let Some(so_far) = options.so_far {
            let active_names: Vec<String> = loaded.decoder.names().to_vec();
            for (at, part) in parts.iter().enumerate() {
                if so_far.is_dropped() {
                    break;
                }
                let is_last = at + 1 == parts.len();
                if is_last {
                    so_far.note_miss();
                    let text = transcribe_part(loaded, part, Some(&so_far.drop))?;
                    if !text.is_empty() {
                        texts.push(text);
                    }
                    break;
                }
                let key = (at as i64, part.len(), audio_fingerprint(part, &active_names));
                if let Some(cached) = so_far.get_finished(key) {
                    if !cached.text.is_empty() {
                        texts.push(cached.text);
                    }
                    continue;
                }
                so_far.note_miss();
                let text = transcribe_part(loaded, part, Some(&so_far.drop))?;
                if so_far.is_dropped() {
                    break;
                }
                so_far.put_finished(key, Transcript::new(&text, Some("en"), 0.0, 0.0));
                if !text.is_empty() {
                    texts.push(text);
                }
            }
        } else {
            for part in parts {
                let text = transcribe_part(loaded, part, None)?;
                if !text.is_empty() {
                    texts.push(text);
                }
            }
        }

        Ok(Transcript::new(texts.join(" "), Some("en"), 0.0, started.elapsed().as_secs_f64()))
    }

    fn set_hotwords(&self, words: &[String]) {
        if let Err(err) = self.try_set_hotwords(words) {
            log::warn!("Could not update CPU Parakeet hotwords: {err}");
        }
    }

    fn recording_begins(&self) {
        // One at work has its weights in memory already, and the microphone waits for this.
        let Ok(state) = self.state.try_lock() else { return };
        if let Some(loaded) = state.as_ref() {
            fetch(loaded.packed.clone(), None);
        }
    }

    fn packed_file(&self) -> Option<PathBuf> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|l| l.packed.clone())
    }

    fn transcribe_timed(&self, samples: &[f32], options: &TranscribeOptions<'_>) -> Result<Option<Vec<TimedPiece>>> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(loaded) = guard.as_mut() else {
            return Err(EngineError::not_loaded());
        };
        if !options.hotwords.is_empty() && loaded.decoder.names() != options.hotwords {
            loaded.decoder.set_names(options.hotwords, &loaded.pieces)?;
        }
        let mut timed = Vec::new();
        let mut sample_offset = 0usize;
        for piece in split_at_pauses(samples, LONGEST_SECONDS * SAMPLE_RATE) {
            if piece.len() > SHORTEST_SAMPLES {
                let (mel, mel_frames) = loaded.decoder.log_mel(piece);
                let (encoded, enc_frames) = loaded.encoder.encode(&mel, mel_frames, None)?;
                let tokens = loaded.decoder.decode_timed(&encoded, enc_frames)?;
                let frame_offset = sample_offset / 1280;
                for tok in tokens {
                    if let Some(text) = loaded.pieces.get(tok.id as usize) {
                        timed.push(TimedPiece {
                            piece: text.clone(),
                            start_frame: tok.start_frame + frame_offset,
                            end_frame: tok.end_frame + frame_offset,
                        });
                    }
                }
            }
            sample_offset += piece.len();
        }
        Ok(Some(timed))
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            encoder_device: "CPU".to_owned(),
            note: None,
            works_ahead: true,
            works_ahead_only_at_pauses: true,
            supports_alternatives: false,
        }
    }
}

fn transcribe_part(loaded: &mut Loaded, samples: &[f32], drop_flag: Option<&AtomicI32>) -> Result<String> {
    if samples.len() <= SHORTEST_SAMPLES {
        return Ok(String::new());
    }
    let (mel, mel_frames) = loaded.decoder.log_mel(samples);
    let (encoded, enc_frames) = loaded.encoder.encode(&mel, mel_frames, drop_flag)?;
    if drop_flag.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed) != 0) {
        return Ok(String::new());
    }
    let tokens = loaded.decoder.decode(&encoded, enc_frames)?;
    let mut text = String::new();
    for tok in tokens {
        if let Some(piece) = loaded.pieces.get(tok as usize) {
            text.push_str(piece);
        }
    }
    Ok(text.replace(WORD_MARK, " ").trim().to_owned())
}

unsafe fn opt_proc(module: HMODULE, name: &std::ffi::CStr) -> Option<*const c_void> {
    unsafe { GetProcAddress(module, PCSTR(name.as_ptr().cast())) }.map(|p| p as *const c_void)
}

unsafe fn req_proc(module: HMODULE, name: &std::ffi::CStr) -> Result<*const c_void> {
    unsafe { opt_proc(module, name) }
        .ok_or_else(|| EngineError::new(format!("npk_cpu.dll is missing symbol {}", name.to_string_lossy())))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::qwen::SoFar;

    struct MockDecoder {
        names: Vec<String>,
        seen_names: Arc<Mutex<Vec<Vec<String>>>>,
    }
    impl CpuParakeetDecoder for MockDecoder {
        fn log_mel(&mut self, samples: &[f32]) -> (Vec<f32>, usize) {
            (samples.to_vec(), samples.len())
        }
        fn set_names(&mut self, names: &[String], _pieces: &[String]) -> Result<()> {
            self.names = names.to_vec();
            Ok(())
        }
        fn names(&self) -> &[String] {
            &self.names
        }
        fn decode(&mut self, _encoded: &[f32], _frames: usize) -> Result<Vec<i32>> {
            self.seen_names.lock().unwrap().push(self.names.clone());
            Ok(vec![0, 1])
        }
        fn decode_timed(&mut self, _encoded: &[f32], _frames: usize) -> Result<Vec<TimedToken>> {
            self.seen_names.lock().unwrap().push(self.names.clone());
            Ok(vec![
                TimedToken { id: 0, start_frame: 2, end_frame: 5 },
                TimedToken { id: 1, start_frame: 5, end_frame: 7 },
            ])
        }
    }

    struct MockEncoder {
        read: Arc<Mutex<Vec<(usize, bool)>>>,
        dropped: Arc<AtomicBool>,
    }
    impl CpuParakeetEncoder for MockEncoder {
        fn build_name(&self) -> &str {
            "mock_avx2"
        }
        fn encode(&mut self, mel: &[f32], frames: usize, drop_flag: Option<&AtomicI32>) -> Result<(Vec<f32>, usize)> {
            self.read.lock().unwrap().push((frames, drop_flag.is_some()));
            Ok((mel.to_vec(), frames))
        }
    }
    impl Drop for MockEncoder {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn hotwords_reach_decoder_and_clear_when_removed() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let read = Arc::new(Mutex::new(Vec::new()));
        let dropped = Arc::new(AtomicBool::new(false));
        let engine = CpuParakeetAdapter::from_parts(
            PathBuf::from("not-read"),
            Box::new(MockEncoder { read, dropped: Arc::clone(&dropped) }),
            Box::new(MockDecoder { names: Vec::new(), seen_names: Arc::clone(&seen) }),
            vec!["\u{2581}Ngo".into(), "zi".into()],
        );
        let clip = vec![0.0_f32; 16_000];
        let mut texts = Vec::new();
        for names in [vec![], vec!["Ngozi".into(), "Zo\u{00EB}".into()], vec![]] {
            engine.try_set_hotwords(&names).unwrap();
            texts.push(engine.transcribe(&clip, &TranscribeOptions::default()).unwrap().text);
        }
        assert_eq!(texts, vec!["Ngozi", "Ngozi", "Ngozi"]);
        assert_eq!(*seen.lock().unwrap(), vec![vec![], vec!["Ngozi".to_owned(), "Zo\u{00EB}".to_owned()], vec![]]);

        engine.dispose();
        engine.dispose();
        assert!(!engine.is_model_loaded());
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn a_recording_begins_without_waiting_for_a_text_under_way() {
        let engine = Arc::new(CpuParakeetAdapter::from_parts(
            PathBuf::from("not-read"),
            Box::new(MockEncoder { read: Arc::default(), dropped: Arc::default() }),
            Box::new(MockDecoder { names: Vec::new(), seen_names: Arc::default() }),
            Vec::new(),
        ));
        let under_way = engine.state.lock().unwrap();
        let (tell, told) = std::sync::mpsc::channel();
        let other = Arc::clone(&engine);
        std::thread::spawn(move || {
            other.recording_begins();
            tell.send(other.works_ahead()).unwrap();
        });
        assert_eq!(told.recv_timeout(std::time::Duration::from_secs(5)), Ok(Some(true)));
        drop(under_way);
    }

    #[test]
    fn so_far_caches_earlier_parts_across_gain_changes_and_honors_drop() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let read = Arc::new(Mutex::new(Vec::new()));
        let dropped = Arc::new(AtomicBool::new(false));
        let engine = CpuParakeetAdapter::from_parts(
            PathBuf::from("not-read"),
            Box::new(MockEncoder { read: Arc::clone(&read), dropped }),
            Box::new(MockDecoder { names: Vec::new(), seen_names: seen }),
            vec!["\u{2581}Ngo".into(), "zi".into()],
        );

        // 70s of synthetic speech with 0.2s pauses at 28s and 56s.
        let mut speech = vec![0.0_f32; 70 * SAMPLE_RATE];
        let mut seed = 3u64;
        for s in &mut speech {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *s = (((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 0.2;
        }
        for pause in [28 * SAMPLE_RATE, 56 * SAMPLE_RATE] {
            for s in &mut speech[pause..pause + 3200] {
                *s = 0.0;
            }
        }

        let so_far = SoFar::default();
        let hear = |seconds: usize, gain: f32| -> (String, Vec<usize>) {
            read.lock().unwrap().clear();
            let clip: Vec<f32> = speech[..seconds * SAMPLE_RATE].iter().map(|&v| v * gain).collect();
            let opts = TranscribeOptions { so_far: Some(&so_far), ..Default::default() };
            let text = engine.transcribe(&clip, &opts).unwrap().text;
            let lens: Vec<usize> = read
                .lock()
                .unwrap()
                .iter()
                .map(|&(n, has_drop)| {
                    assert!(has_drop);
                    n
                })
                .collect();
            (text, lens)
        };

        let (t1, l1) = hear(20, 1.0);
        assert_eq!(t1, "Ngozi");
        assert_eq!(l1.len(), 1);

        let (t2, l2) = hear(40, 1.0);
        assert_eq!(t2, "Ngozi Ngozi");
        assert_eq!(l2.len(), 2);

        let (t3, l3) = hear(70, 1.0);
        assert_eq!(t3, "Ngozi Ngozi Ngozi");
        assert_eq!(l3.len(), 2); // first 28s part was cached!

        // Uniform gain boost keeps both earlier parts cached; only the final growing part runs.
        let (t4, l4) = hear(70, 1.5);
        assert_eq!(t4, "Ngozi Ngozi Ngozi");
        assert_eq!(l4.len(), 1);

        // Drop flag cancels immediately before encoding any part.
        so_far.set_dropped(true);
        let (t5, l5) = hear(70, 1.0);
        assert_eq!(t5, "");
        assert!(l5.is_empty());
    }
}
