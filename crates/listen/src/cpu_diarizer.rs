//! Nemotron-3 Diarization on the processor (`native/cpu/nd_cpu.c`), with ISA dispatch,
//! live chunk-size auto-tuning, and Silero VAD single-speaker fallback.

use std::ffi::{CStr, c_float, c_int, c_void};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use log::info;
use skryb_place::Place;
use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
};
use windows::Win32::System::SystemInformation::{
    GetLogicalProcessorInformationEx, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
};
use windows::core::{HSTRING, PCSTR, PCWSTR};

use crate::cpu_diarizer_pack::{PACK_DIRECTORY_NAME, load_packed, pack, parse_pack_header, read_pack_f32};
use crate::diarization::{
    AdaptiveLive, ChunkSizes, DiarizerBackend, FRAME_SECONDS, HIDDEN, NativeDiarizer, OFFLINE_SIZES, SPEAKERS,
    load_configs,
};
use crate::error::{ListenError, Result};
use crate::silero::Labeller;

const MOST_THREADS: i32 = 8;
const LIVE_SHARE: f64 = 0.1;
const LIVE_CHUNK: usize = 18;
const LIVE_LONG_CHUNK: usize = 36;
const LIVE_LOOKAHEAD: usize = 4;
const ROW_SECONDS: f64 = 0.08;
pub const FULL_STEP_ROWS: usize = 264 + 264 + LIVE_LONG_CHUNK + LIVE_LOOKAHEAD;

const WIDTH: usize = 512;
const MIDDLE: usize = 2048;
const HEADS: usize = 8;
const HEAD: usize = 192;
const UP: usize = 8;
const MOST_LAYERS: usize = 99;
const GROUP: usize = 64;

/// Processor SIMD tier for selecting `nd_cpu_{avx512,avxvnni,avx2}.dll`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CpuLevel {
    BelowAvx2 = 0,
    Avx2 = 1,
    AvxVnni = 2,
    Avx512 = 3,
}

impl CpuLevel {
    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let has_avx2_base =
                is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
            if has_avx2_base
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512dq")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vbmi")
                && is_x86_feature_detected!("avx512vnni")
            {
                return Self::Avx512;
            }
            if has_avx2_base && has_avx_vnni() {
                return Self::AvxVnni;
            }
            if has_avx2_base {
                return Self::Avx2;
            }
            Self::BelowAvx2
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            Self::BelowAvx2
        }
    }

    /// DLL filenames to probe in descending order of speed for this processor.
    pub fn nd_dll_candidates(self) -> &'static [&'static str] {
        match self {
            Self::Avx512 => &["nd_cpu_avx512.dll", "nd_cpu_avx2.dll"],
            Self::AvxVnni => &["nd_cpu_avxvnni.dll", "nd_cpu_avx2.dll"],
            Self::Avx2 => &["nd_cpu_avx2.dll"],
            Self::BelowAvx2 => &[],
        }
    }
}

/// Locate the best `nd_cpu_*.dll` in `search_dirs`, honoring `ND_CPU_DLL` when set.
pub fn find_cpu_diarizer_dll(search_dirs: &[PathBuf]) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("ND_CPU_DLL") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            return p.is_file().then_some(p);
        }
    }
    for name in CpuLevel::detect().nd_dll_candidates() {
        for dir in search_dirs {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Physical core count capped at 8.
pub fn engine_threads() -> i32 {
    physical_core_count().unwrap_or(4).clamp(1, MOST_THREADS)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn has_avx_vnni() -> bool {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{__cpuid, __cpuid_count};
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    if __cpuid(0).eax < 7 {
        return false;
    }
    if __cpuid_count(7, 0).eax < 1 {
        return false;
    }
    (__cpuid_count(7, 1).eax & (1 << 4)) != 0
}

fn physical_core_count() -> Option<i32> {
    let mut bytes = 0u32;
    // SAFETY: first call probes required buffer length.
    let _ = unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, None, &mut bytes) };
    if bytes == 0 {
        return None;
    }
    let words = (bytes as usize).div_ceil(size_of::<u64>());
    let mut buf = vec![0u64; words];
    // SAFETY: `buf` is 8-byte aligned and at least `bytes` long.
    unsafe {
        GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            Some(buf.as_mut_ptr().cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()),
            &mut bytes,
        )
    }
    .ok()?;
    let raw = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), bytes as usize) };
    let mut offset = 0usize;
    let mut cores = 0i32;
    while offset + 8 <= raw.len() {
        let size = u32::from_ne_bytes(raw[offset + 4..offset + 8].try_into().unwrap()) as usize;
        if size < 8 || offset.checked_add(size).is_none_or(|end| end > raw.len()) {
            break;
        }
        cores += 1;
        offset += size;
    }
    (cores > 0).then_some(cores)
}

/// Verify that `packed` contains every tensor `nd_cpu.c`'s `nd_open` expects before invoking FFI,
/// preventing `RaiseException(ERROR_FILE_CORRUPT)` from terminating the process.
pub fn validate_diarizer_pack(packed: &Path) -> Result<()> {
    let entries = parse_pack_header(packed)?;
    let cfg_entry =
        entries.get("config").ok_or_else(|| ListenError::InvalidData("diarizer pack is missing config".into()))?;
    if cfg_entry.size != 7 * 4 {
        return Err(ListenError::InvalidData("diarizer pack config has wrong size".into()));
    }
    let mut file = File::open(packed)?;
    file.seek(SeekFrom::Start(cfg_entry.offset))?;
    let mut raw_cfg = [0u8; 28];
    file.read_exact(&mut raw_cfg)?;
    let c: [i32; 7] = std::array::from_fn(|i| i32::from_le_bytes(raw_cfg[i * 4..(i + 1) * 4].try_into().unwrap()));
    let layers = usize::try_from(c[0]).unwrap_or(0);
    let expected = [WIDTH as i32, HEADS as i32, MIDDLE as i32, HEAD as i32, UP as i32, SPEAKERS as i32];
    if !(1..=MOST_LAYERS).contains(&layers) || c[1..7] != expected {
        return Err(ListenError::InvalidData("diarizer pack config dimensions are invalid".into()));
    }

    let check = |name: &str, bytes: u64| -> Result<()> {
        match entries.get(name) {
            Some(e) if e.size == bytes => Ok(()),
            _ => Err(ListenError::InvalidData(format!("diarizer pack missing or wrong-sized tensor {name}"))),
        }
    };
    let check_glin = |prefix: &str, outputs: usize, inputs: usize, has_bias: bool| -> Result<()> {
        let rows = outputs.next_multiple_of(64) as u64;
        let groups = inputs.div_ceil(GROUP) as u64;
        check(&format!("{prefix}.q"), rows * groups * GROUP as u64)?;
        check(&format!("{prefix}.z"), rows * groups * 2)?;
        check(&format!("{prefix}.s"), rows * 4)?;
        if has_bias {
            check(&format!("{prefix}.b"), rows * 4)?;
        }
        Ok(())
    };
    let check_dense = |prefix: &str, outputs: usize, inputs: usize| -> Result<()> {
        check(&format!("{prefix}.w"), (outputs * inputs * 4) as u64)?;
        check(&format!("{prefix}.b"), (outputs * 4) as u64)
    };

    for i in 0..layers {
        check(&format!("A{i}.n1.w"), (WIDTH * 4) as u64)?;
        check(&format!("A{i}.n1.b"), (WIDTH * 4) as u64)?;
        check(&format!("A{i}.n2.w"), (WIDTH * 4) as u64)?;
        check(&format!("A{i}.n2.b"), (WIDTH * 4) as u64)?;
        check_glin(&format!("A{i}.qkv"), 3 * WIDTH, WIDTH, false)?;
        check_glin(&format!("A{i}.out"), WIDTH, WIDTH, true)?;
        check_glin(&format!("A{i}.fc1"), MIDDLE, WIDTH, true)?;
        check_glin(&format!("A{i}.fc2"), WIDTH, MIDDLE, true)?;
    }
    check("in.w", (WIDTH * 4) as u64)?;
    check("in.b", (WIDTH * 4) as u64)?;
    check("post.w", (WIDTH * 4) as u64)?;
    check("post.b", (WIDTH * 4) as u64)?;
    check_dense("proj", HEAD, WIDTH)?;
    check_dense("up", UP * HEAD, 3 * HEAD)?;
    check_dense("dense", HEAD, HEAD)?;
    check_dense("out", 64, HEAD)?;
    check("embedder", (WIDTH * 1024 * 4) as u64)?;
    check("silence", (WIDTH * 4) as u64)?;
    Ok(())
}

type NdCpuOpenFn = unsafe extern "C" fn(PCWSTR, c_int) -> *mut c_void;
type NdCpuForwardFn = unsafe extern "C" fn(*mut c_void, *const c_float, c_int, *mut c_float);
type NdCpuCloseFn = unsafe extern "C" fn(*mut c_void);

#[derive(Clone, Copy)]
struct NdCpuCalls {
    open: NdCpuOpenFn,
    forward: NdCpuForwardFn,
    close: NdCpuCloseFn,
}

/// Processor Nemotron-3 Diarization engine wrapping `nd_cpu_{avx512,avxvnni,avx2}.dll`.
pub struct CpuDiarizerEngine {
    calls: NdCpuCalls,
    handle: *mut c_void,
}

// SAFETY: engine handle is accessed exclusively through `&mut self`.
unsafe impl Send for CpuDiarizerEngine {}

impl CpuDiarizerEngine {
    pub fn open(dll_path: &Path, packed_path: &Path, threads: i32) -> Result<Self> {
        if !dll_path.is_file() {
            return Err(ListenError::Runtime(format!(
                "Skryb's fast engine needs a newer processor, or {} is missing.",
                dll_path.display()
            )));
        }
        validate_diarizer_pack(packed_path)?;
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
        let module = unsafe { LoadLibraryExW(&HSTRING::from(dll_path), None, flags) }
            .map_err(|e| ListenError::Runtime(format!("{} failed to load: {e}", dll_path.display())))?;
        let calls = unsafe {
            NdCpuCalls {
                open: std::mem::transmute::<*const c_void, NdCpuOpenFn>(cpu_proc_addr(module, c"nd_open")?),
                forward: std::mem::transmute::<*const c_void, NdCpuForwardFn>(cpu_proc_addr(module, c"nd_forward")?),
                close: std::mem::transmute::<*const c_void, NdCpuCloseFn>(cpu_proc_addr(module, c"nd_close")?),
            }
        };
        let wide_path: Vec<u16> = packed_path.as_os_str().to_string_lossy().encode_utf16().chain([0]).collect();
        // SAFETY: `wide_path` is NUL-terminated UTF-16 and `packed_path` has been validated.
        let handle = unsafe { (calls.open)(PCWSTR(wide_path.as_ptr()), threads as c_int) };
        if handle.is_null() {
            return Err(ListenError::Runtime(format!("{} can't run {}", dll_path.display(), packed_path.display())));
        }
        Ok(Self { calls, handle })
    }
}

impl DiarizerBackend for CpuDiarizerEngine {
    fn forward(&mut self, step_input: &[f32], rows: usize) -> Result<Vec<f32>> {
        if self.handle.is_null() {
            return Err(ListenError::Diarization("The speaker model was let go".into()));
        }
        let rows_i32 = c_int::try_from(rows)
            .ok()
            .filter(|&r| r > 0)
            .ok_or_else(|| ListenError::InvalidData("invalid diarizer row count".into()))?;
        let needed_in =
            rows.checked_mul(HIDDEN).ok_or_else(|| ListenError::InvalidData("diarizer input size overflow".into()))?;
        if step_input.len() < needed_in {
            return Err(ListenError::InvalidData("diarizer input slice shorter than rows * hidden".into()));
        }
        let out_len = rows
            .checked_mul(SPEAKERS * SPEAKERS)
            .ok_or_else(|| ListenError::InvalidData("diarizer output size overflow".into()))?;
        let mut logits = vec![0.0f32; out_len];
        // SAFETY: `step_input` has at least `rows * HIDDEN` floats and `logits` has `rows * SPEAKERS * SPEAKERS` floats.
        unsafe { (self.calls.forward)(self.handle, step_input.as_ptr(), rows_i32, logits.as_mut_ptr()) };
        Ok(logits)
    }

    fn free(&mut self) {
        if !self.handle.is_null() {
            let handle = self.handle;
            self.handle = std::ptr::null_mut();
            // SAFETY: frees handle once.
            unsafe { (self.calls.close)(handle) };
        }
    }
}

impl Drop for CpuDiarizerEngine {
    fn drop(&mut self) {
        self.free();
    }
}

fn cpu_proc_addr(module: HMODULE, name: &CStr) -> Result<*const c_void> {
    let found = unsafe { GetProcAddress(module, PCSTR(name.as_ptr().cast())) };
    found
        .map(|f| f as *const c_void)
        .ok_or_else(|| ListenError::Runtime(format!("nd_cpu DLL is missing symbol {}.", name.to_string_lossy())))
}

/// Open the CPU diarizer backend using a specific `nd_cpu_*.dll` and optional pack path override.
pub fn open_engine_with_dll(
    snapshot: &Path,
    dll_path: &Path,
    pack_path: Option<&Path>,
) -> Result<Box<dyn DiarizerBackend>> {
    let target =
        pack_path.map(Path::to_path_buf).unwrap_or_else(|| snapshot.join(PACK_DIRECTORY_NAME).join("diarizer.bin"));
    let engine = load_packed(
        &target,
        |out| pack(snapshot, out),
        |packed| CpuDiarizerEngine::open(dll_path, packed, engine_threads()),
    )?;
    Ok(Box::new(engine))
}

/// Processor-backed Nemotron-3 Diarizer.
pub struct CpuDiarizer {
    inner: NativeDiarizer,
}

impl CpuDiarizer {
    pub fn open(snapshot: &Path, dll_path: &Path, finished: bool, pack_path: Option<&Path>) -> Result<Self> {
        let started = Instant::now();
        let (config, processor) = load_configs(snapshot)?;
        let target =
            pack_path.map(Path::to_path_buf).unwrap_or_else(|| snapshot.join(PACK_DIRECTORY_NAME).join("diarizer.bin"));
        let (embedder, silence, engine) = load_packed(
            &target,
            |out| pack(snapshot, out),
            |packed| {
                let embedder = read_pack_f32(packed, "embedder")?;
                let silence = read_pack_f32(packed, "silence")?;
                let engine = CpuDiarizerEngine::open(dll_path, packed, engine_threads())?;
                Ok((embedder, silence, engine))
            },
        )?;
        let sizes = if finished {
            OFFLINE_SIZES
        } else {
            ChunkSizes {
                chunk_length: LIVE_CHUNK,
                chunk_right_context: LIVE_LOOKAHEAD,
                fifo_length: 264,
                speaker_cache_update_period: 222,
            }
        };
        let embed_cols = embedder.len() / HIDDEN;
        let mut inner = NativeDiarizer::from_parts(
            snapshot.to_path_buf(),
            &config,
            &processor,
            embedder,
            embed_cols,
            silence,
            Box::new(engine),
            None,
            finished,
            Some(sizes),
        );
        if !finished {
            inner.enable_adaptive_live(AdaptiveLive {
                slow_chunk: LIVE_LONG_CHUNK,
                full_step_rows: FULL_STEP_ROWS,
                threshold_seconds: LIVE_SHARE * LIVE_CHUNK as f64 * ROW_SECONDS,
                steps_seen: 0,
                slow_streak: 0,
            });
        }
        info!(
            "[load diarizer cpu] {} in {:.2}s, {} rows a step",
            dll_path.file_stem().map(|s| s.to_string_lossy()).unwrap_or_default(),
            started.elapsed().as_secs_f64(),
            sizes.chunk_length
        );
        Ok(Self { inner })
    }

    pub fn dispose(&mut self) {
        self.inner.dispose();
    }
}

impl Labeller for CpuDiarizer {
    fn frame_seconds(&self) -> f64 {
        FRAME_SECONDS
    }

    fn push(&mut self, audio: &[f32], last: bool) -> Result<Vec<i32>> {
        self.inner.push(audio, last)
    }
}

/// Open a CPU diarizer backend, preferring `nd_cpu_*.dll` in `extra_dir` when provided.
pub fn open_engine_in(snapshot: &Path, extra_dir: Option<&Path>) -> Result<Box<dyn DiarizerBackend>> {
    let dll = default_cpu_dll(extra_dir)?;
    open_engine_with_dll(snapshot, &dll, None)
}

fn default_cpu_dll(extra_dir: Option<&Path>) -> Result<PathBuf> {
    let dirs: Vec<PathBuf> = extra_dir.into_iter().chain([Place::here().folder()]).map(Path::to_path_buf).collect();
    find_cpu_diarizer_dll(&dirs).ok_or_else(|| {
        ListenError::Runtime("Skryb's fast engine needs a newer processor, or part of Skryb is missing.".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_diarizer_pack::packed_once;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn scratch_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "skryb-listen-cpudiar-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn engine_refuses_pack_without_a_model_before_calling_dll() {
        let dir = scratch_dir("empty-pack");
        let empty = packed_once(&dir.join("empty.bin"), |out| out.tensor_f32("unrelated", &[0.0; 4])).unwrap();
        assert!(validate_diarizer_pack(&empty).is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cpu_level_and_thread_count_are_sane() {
        let threads = engine_threads();
        assert!((1..=MOST_THREADS).contains(&threads));
        assert!(CpuLevel::BelowAvx2.nd_dll_candidates().is_empty());
        assert_eq!(CpuLevel::Avx2.nd_dll_candidates(), &["nd_cpu_avx2.dll"]);
        assert_eq!(CpuLevel::Avx512.nd_dll_candidates(), &["nd_cpu_avx512.dll", "nd_cpu_avx2.dll"]);
    }

    /// Opt-in integration test: runs real `nd_cpu_*.dll` (and `nd.dll` when `SKRYB_ND_DLL` is set)
    /// on a real Nemotron-3-Diarization snapshot, packing into a scratch directory.
    #[test]
    #[ignore = "requires real Nemotron-3-Diarization weights and nd_cpu_*.dll"]
    fn real_cpu_diarizer_runs_and_matches_deterministically() {
        let snapshot = PathBuf::from(std::env::var_os("SKRYB_DIARIZER_SNAPSHOT").unwrap());
        let dll = PathBuf::from(std::env::var_os("SKRYB_ND_CPU_DLL").unwrap());
        let dir = scratch_dir("real-cpu");
        let pack_path = dir.join("diarizer.bin");

        let mut diarizer = CpuDiarizer::open(&snapshot, &dll, true, Some(&pack_path)).unwrap();
        let sound: Vec<f32> = (0..16_000 * 5).map(|i| (i as f32 * 0.02).sin() * 0.1).collect();
        let labels = diarizer.push(&sound, true).unwrap();
        diarizer.dispose();
        assert!((labels.len() as i64 - 500).abs() <= 8);
        assert!(labels.iter().all(|&l| (-1..8).contains(&l)));

        // Direct step logit determinism check and optional GPU nd.dll comparison.
        let mut cpu_engine = CpuDiarizerEngine::open(&dll, &pack_path, engine_threads()).unwrap();
        let mut seed = 13u64;
        let step: Vec<f32> = (0..13 * HIDDEN)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 0.5
            })
            .collect();
        let first = cpu_engine.forward(&step, 13).unwrap();
        let again = cpu_engine.forward(&step, 13).unwrap();
        assert_eq!(first, again);
        cpu_engine.free();

        if let Some(gpu_dll) = std::env::var_os("SKRYB_ND_DLL") {
            let (cfg, _) = load_configs(&snapshot).unwrap();
            let mut gpu = crate::diarization::GpuDiarizerEngine::load(
                Path::new(&gpu_dll),
                &snapshot.join("model.safetensors"),
                cfg.audio_config.num_hidden_layers,
            )
            .unwrap();
            let gpu_logits = gpu.forward(&step, 13).unwrap();
            gpu.free();
            let diff_sq: f64 = first.iter().zip(&gpu_logits).map(|(a, b)| f64::from(a - b).powi(2)).sum();
            let ref_sq: f64 = gpu_logits.iter().map(|&b| f64::from(b).powi(2)).sum();
            let rel_err = (diff_sq / ref_sq.max(1e-12)).sqrt();
            eprintln!("nd_cpu vs nd.dll relative L2 error on 13 rows: {rel_err:.6}");
            assert!(rel_err < 0.10, "CPU vs GPU logits diverged: rel_err={rel_err}");
        }
        let _ = fs::remove_dir_all(dir);
    }
}
