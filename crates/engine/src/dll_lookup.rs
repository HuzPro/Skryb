//! Resolves native GPU (`qasr`/`npk`/`nd` AMD & CUDA), CPU ISA (`*_cpu_{sse41,avx2,avxvnni,avx512}`),
//! and `tdt_cpu` DLLs, plus Windows HIP runtime discovery and `GetFileVersionInfoW` comparison.

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use skryb_place::Place;
use windows::Win32::Foundation::HMODULE;
use windows::Win32::Storage::FileSystem::{GetFileVersionInfoSizeW, GetFileVersionInfoW, VerQueryValueW};
use windows::Win32::System::LibraryLoader::{
    AddDllDirectory, GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW,
};
use windows::core::{HSTRING, PCSTR, PCWSTR};

use crate::{EngineError, Result};

/// GPU architectures compiled into the shipped native kernels (AMD gfx10-12 and NVIDIA sm_61-121).
pub const NATIVE_GPU_ARCHS: &[&str] = &[
    "gfx1010", "gfx1012", "gfx1030", "gfx1031", "gfx1032", "gfx1034", "gfx1035", "gfx1100", "gfx1101", "gfx1102",
    "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1200", "gfx1201", "sm_61", "sm_75", "sm_86", "sm_87",
    "sm_89", "sm_120", "sm_121",
];

pub const HIP_DLL: &str = "amdhip64_7.dll";
pub const DLL_ENV: &str = "QASR_DLL";
pub const PARAKEET_DLL_ENV: &str = "NPK_DLL";
pub const DIARIZER_DLL_ENV: &str = "ND_DLL";
pub const TDT_DLL_ENV: &str = "TDT_CPU_DLL";

const NOT_TRIED_YET: &str = "sse41";

static CACHED_CPU_LEVEL: OnceLock<i32> = OnceLock::new();
static WORKS_HERE_CACHE: OnceLock<Mutex<HashMap<PathBuf, bool>>> = OnceLock::new();

/// Source of the AMD HIP runtime DLL on Windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HipRuntimeSource {
    Driver,
    Installed,
}

impl HipRuntimeSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Driver => "driver",
            Self::Installed => "installed",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "driver" => Some(Self::Driver),
            "installed" => Some(Self::Installed),
            _ => None,
        }
    }
}

/// Returns `%SystemRoot%\System32`.
pub fn system32_dir() -> PathBuf {
    let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    PathBuf::from(root).join("System32")
}

/// Maps `npk.dll` -> `npk_cuda.dll`.
pub fn cuda_dll_name(dll: &Path) -> PathBuf {
    let stem = dll.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let ext = dll.extension().and_then(|s| s.to_str());
    match ext {
        Some(ext) => dll.with_file_name(format!("{stem}_cuda.{ext}")),
        None => dll.with_file_name(format!("{stem}_cuda")),
    }
}

/// Candidate CPU instruction-set builds for a given `cpu_level()` (best first).
pub fn cpu_builds_for_level(level: i32) -> &'static [&'static str] {
    match level {
        0 => &["sse41"],
        1 => &["avx2"],
        2 => &["avxvnni", "avx2"],
        3 => &["avx512", "avx2"],
        _ => &[],
    }
}

/// Resolves `qasr.dll` (or `qasr_cuda.dll` when `cuda` is true).
pub fn native_engine_dll(cuda: bool) -> Option<PathBuf> {
    find_dll_env(DLL_ENV, "qasr.dll", cached_search_dirs("engine"), cuda)
}

/// Resolves `npk.dll` (or `npk_cuda.dll` when `cuda` is true).
pub fn native_parakeet_dll(cuda: bool) -> Option<PathBuf> {
    find_dll_env(PARAKEET_DLL_ENV, "npk.dll", cached_search_dirs("parakeet"), cuda)
}

/// Resolves `nd.dll` (or `nd_cuda.dll` when `cuda` is true).
pub fn native_diarizer_dll(cuda: bool) -> Option<PathBuf> {
    find_dll_env(DIARIZER_DLL_ENV, "nd.dll", cached_search_dirs("diar"), cuda)
}

/// Resolves `tdt_cpu.dll`.
pub fn native_tdt_dll() -> Option<PathBuf> {
    find_dll_env(TDT_DLL_ENV, "tdt_cpu.dll", cached_search_dirs("tdt"), false)
}

/// Resolves the best processor engine DLL (`npk`, `qasr`, `ct`, or `nd`) for this CPU.
pub fn native_cpu_dll(engine: &str) -> Option<PathBuf> {
    let var = format!("{}_CPU_DLL", engine.to_ascii_uppercase());
    let search_dirs = cached_search_dirs("cpu");
    for &build in cpu_builds_for_level(cpu_level()) {
        let filename = format!("{engine}_cpu_{build}.dll");
        if let Some(found) = find_dll_env(&var, &filename, search_dirs, false)
            && (build != NOT_TRIED_YET || works_here_cached(&found))
        {
            return Some(found);
        }
    }
    None
}

/// Testable core of [`native_cpu_dll`] with injectable `level`, `environ`, `search_dirs`, and `check_works`.
pub fn native_cpu_dll_with<F>(
    engine: &str,
    level: i32,
    environ: &HashMap<String, String>,
    search_dirs: &[PathBuf],
    mut check_works: F,
) -> Option<PathBuf>
where
    F: FnMut(&Path) -> bool,
{
    let var = format!("{}_CPU_DLL", engine.to_ascii_uppercase());
    for &build in cpu_builds_for_level(level) {
        let filename = format!("{engine}_cpu_{build}.dll");
        if let Some(found) = find_dll_in(environ, &var, &filename, search_dirs, false)
            && (build != NOT_TRIED_YET || check_works(&found))
        {
            return Some(found);
        }
    }
    None
}

/// Returns the cached CPU ISA level from `tdt_cpu.dll`: `0=SSE4.1, 1=AVX2, 2=AVX-VNNI, 3=AVX-512 VNNI`.
pub fn cpu_level() -> i32 {
    *CACHED_CPU_LEVEL.get_or_init(|| native_tdt_dll().and_then(|dll| ask_cpu_level(&dll)).unwrap_or(0))
}

/// Queries `cpu_level()` directly from a specific `tdt_cpu.dll` path.
pub fn ask_cpu_level(dll: &Path) -> Option<i32> {
    let module = load_dll_default(dll).ok()?;
    let proc = unsafe { GetProcAddress(module, PCSTR(c"cpu_level".as_ptr().cast())) }?;
    let func: unsafe extern "C" fn() -> c_int = unsafe { std::mem::transmute(proc) };
    match unsafe { crate::seh::seh_try(|| func()) } {
        Ok(level) => Some(level),
        Err(code) => {
            log::warn!("{} cpu_level raised exception 0x{code:08X}", dll.display());
            None
        }
    }
}

/// Queries `works_here()` from a processor engine DLL (returns `false` on load, SEH fault, or arithmetic failure).
pub fn works_here(dll: &Path) -> bool {
    let Ok(module) = load_dll_default(dll) else {
        log::warn!("{} didn't load on this processor", dll.display());
        return false;
    };
    let Some(proc) = (unsafe { GetProcAddress(module, PCSTR(c"works_here".as_ptr().cast())) }) else {
        log::warn!("{} lacks works_here", dll.display());
        return false;
    };
    let func: unsafe extern "C" fn() -> c_int = unsafe { std::mem::transmute(proc) };
    let ok = match unsafe { crate::seh::seh_try(|| func() != 0) } {
        Ok(v) => v,
        Err(code) => {
            log::warn!("{} raised exception 0x{code:08X} on this processor", dll.display());
            return false;
        }
    };
    if !ok {
        log::warn!("{} gets its sums wrong on this processor", dll.display());
    }
    ok
}

fn works_here_cached(dll: &Path) -> bool {
    let cache = WORKS_HERE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&cached) = guard.get(dll) {
        return cached;
    }
    let ok = works_here(dll);
    guard.insert(dll.to_path_buf(), ok);
    ok
}

/// Adds `dir` to Windows' DLL search path (`AddDllDirectory`) when it exists.
pub fn add_dll_search_dir(dir: &Path) {
    if !dir.is_dir() {
        return;
    }
    let wide = HSTRING::from(dir);
    let _ = unsafe { AddDllDirectory(PCWSTR(wide.as_ptr())) };
}

/// Opens a native engine DLL, registering `extra_hip_dir` first when provided.
pub fn open_native_dll(dll: &Path, extra_hip_dir: Option<&Path>) -> Result<HMODULE> {
    if let Some(dir) = extra_hip_dir {
        add_dll_search_dir(dir);
    }
    load_dll_default(dll)
}

fn load_dll_default(dll: &Path) -> Result<HMODULE> {
    let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
    unsafe { LoadLibraryExW(&HSTRING::from(dll), None, flags) }
        .map_err(|e| EngineError::new(format!("{} didn't load. {}", dll.display(), e.message())))
}

/// Where `amd_runtime` places downloaded `amdhip64_7.dll` and `amd_comgr0702.dll`.
pub fn downloaded_hip_folder(models_dir: &Path) -> PathBuf {
    models_dir.join("amd-runtime").join("bin")
}

/// Discovers AMD HIP runtimes on this PC (System32 driver and installed `models_dir/amd-runtime/bin`),
/// sorted newest version first.
pub fn hip_runtimes(models_dir: Option<&Path>) -> Vec<(HipRuntimeSource, PathBuf)> {
    let mut copies = Vec::new();
    let driver = system32_dir().join(HIP_DLL);
    if driver.is_file() {
        copies.push((HipRuntimeSource::Driver, driver));
    }
    if let Some(dir) = models_dir {
        let installed = downloaded_hip_folder(dir).join(HIP_DLL);
        if installed.is_file() {
            copies.push((HipRuntimeSource::Installed, installed));
        }
    }
    copies.sort_by_key(|b| std::cmp::Reverse(file_version(&b.1)));
    copies
}

/// Reads the 4-part `VS_FIXEDFILEINFO` file version (`major, minor, build, revision`) of a Windows DLL.
pub fn file_version(path: &Path) -> Option<(u16, u16, u16, u16)> {
    let wide = HSTRING::from(path);
    let mut handle = 0u32;
    let size = unsafe { GetFileVersionInfoSizeW(PCWSTR(wide.as_ptr()), Some(&mut handle)) };
    if size == 0 {
        return None;
    }
    let mut data = vec![0u8; size as usize];
    if unsafe { GetFileVersionInfoW(PCWSTR(wide.as_ptr()), Some(0), size, data.as_mut_ptr().cast()) }.is_err() {
        return None;
    }
    let sub_block = HSTRING::from("\\");
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let mut len = 0u32;
    let ok = unsafe { VerQueryValueW(data.as_ptr().cast(), PCWSTR(sub_block.as_ptr()), &mut ptr, &mut len) };
    if !ok.as_bool() || ptr.is_null() || (len as usize) < 16 {
        return None;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), 16) };
    let minor = u16::from_le_bytes([bytes[8], bytes[9]]);
    let major = u16::from_le_bytes([bytes[10], bytes[11]]);
    let revision = u16::from_le_bytes([bytes[12], bytes[13]]);
    let build = u16::from_le_bytes([bytes[14], bytes[15]]);
    Some((major, minor, build, revision))
}

/// Resolves a DLL using `environ` override (which never falls back) or `search_dirs`.
pub fn find_dll_in(
    environ: &HashMap<String, String>,
    variable: &str,
    filename: &str,
    search_dirs: &[PathBuf],
    cuda: bool,
) -> Option<PathBuf> {
    let var = if cuda { variable.replace("_DLL", "_CUDA_DLL") } else { variable.to_owned() };
    let target_name = if cuda {
        cuda_dll_name(Path::new(filename)).file_name().unwrap().to_string_lossy().into_owned()
    } else {
        filename.to_owned()
    };
    if let Some(configured) = environ.get(&var).map(|v| v.trim()).filter(|v| !v.is_empty()) {
        let p = PathBuf::from(configured);
        return p.is_file().then_some(p);
    }
    search_dirs.iter().map(|d| d.join(&target_name)).find(|p| p.is_file())
}

fn find_dll_env(variable: &str, filename: &str, search_dirs: &[PathBuf], cuda: bool) -> Option<PathBuf> {
    let var = if cuda { variable.replace("_DLL", "_CUDA_DLL") } else { variable.to_owned() };
    if let Ok(raw) = std::env::var(&var) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            return p.is_file().then_some(p);
        }
    }
    let target_name = if cuda {
        cuda_dll_name(Path::new(filename)).file_name().unwrap().to_string_lossy().into_owned()
    } else {
        filename.to_owned()
    };
    search_dirs.iter().map(|d| d.join(&target_name)).find(|p| p.is_file())
}

fn cached_search_dirs(native_subdir: &str) -> &'static [PathBuf] {
    static ENGINE: OnceLock<Vec<PathBuf>> = OnceLock::new();
    static PARAKEET: OnceLock<Vec<PathBuf>> = OnceLock::new();
    static DIAR: OnceLock<Vec<PathBuf>> = OnceLock::new();
    static TDT: OnceLock<Vec<PathBuf>> = OnceLock::new();
    static CPU: OnceLock<Vec<PathBuf>> = OnceLock::new();
    let slot = match native_subdir {
        "engine" => &ENGINE,
        "parakeet" => &PARAKEET,
        "diar" => &DIAR,
        "tdt" => &TDT,
        _ => &CPU,
    };
    slot.get_or_init(|| default_search_dirs(native_subdir)).as_slice()
}

fn default_search_dirs(native_subdir: &str) -> Vec<PathBuf> {
    let mut dirs = vec![Place::here().folder().to_path_buf()];
    // In a source checkout, look for `native/<subdir>/build` and `build/engines-*`.
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(repo_root) = manifest_dir.parent().and_then(Path::parent) {
        dirs.push(repo_root.join("native").join(native_subdir).join("build"));
        if let Ok(entries) = std::fs::read_dir(repo_root.join("build")) {
            let mut engine_dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_dir() && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("engines-"))
                })
                .collect();
            engine_dirs.sort();
            engine_dirs.reverse();
            dirs.extend(engine_dirs);
        }
    }
    dirs
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    static SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("skryb-dll-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn each_processor_level_gets_the_best_matching_cpu_build() {
        let dir = temp_dir("levels");
        for build in ["sse41", "avx2", "avxvnni", "avx512"] {
            fs::write(dir.join(format!("npk_cpu_{build}.dll")), b"").unwrap();
        }
        let env = HashMap::new();
        for (level, expected) in
            [(0, "npk_cpu_sse41.dll"), (1, "npk_cpu_avx2.dll"), (2, "npk_cpu_avxvnni.dll"), (3, "npk_cpu_avx512.dll")]
        {
            let found = native_cpu_dll_with("npk", level, &env, std::slice::from_ref(&dir), |_| true);
            assert_eq!(found.as_deref(), Some(dir.join(expected).as_path()));
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn missing_best_build_falls_back_to_avx2() {
        let dir = temp_dir("fallback");
        fs::write(dir.join("npk_cpu_avx2.dll"), b"").unwrap();
        let env = HashMap::new();
        for level in [2, 3] {
            let found = native_cpu_dll_with("npk", level, &env, std::slice::from_ref(&dir), |_| true);
            assert_eq!(found.as_deref(), Some(dir.join("npk_cpu_avx2.dll").as_path()));
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn sse41_is_rejected_when_works_here_fails_or_dll_is_damaged() {
        let dir = temp_dir("sse41");
        fs::write(dir.join("npk_cpu_sse41.dll"), b"MZ damaged").unwrap();
        let env = HashMap::new();
        assert_eq!(native_cpu_dll_with("npk", 0, &env, std::slice::from_ref(&dir), |_| false), None);
        assert_eq!(native_cpu_dll_with("npk", 0, &env, std::slice::from_ref(&dir), works_here), None);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn processors_without_avx2_get_none_for_qasr_and_nd() {
        let dir = temp_dir("no-avx2");
        for engine in ["qasr", "nd"] {
            for build in ["avx2", "avxvnni", "avx512"] {
                fs::write(dir.join(format!("{engine}_cpu_{build}.dll")), b"").unwrap();
            }
            let env = HashMap::new();
            assert_eq!(native_cpu_dll_with(engine, 0, &env, std::slice::from_ref(&dir), |_| true), None);
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn env_override_wins_and_never_falls_back_to_search_dirs() {
        let dir = temp_dir("env");
        fs::write(dir.join("npk_cuda.dll"), b"").unwrap();
        let mut env = HashMap::new();
        env.insert("NPK_CUDA_DLL".into(), dir.join("missing.dll").to_string_lossy().into_owned());
        assert_eq!(find_dll_in(&env, PARAKEET_DLL_ENV, "npk.dll", std::slice::from_ref(&dir), true), None);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    #[ignore = "needs prebuilt native CPU DLLs in SKRYB_ENGINES_DIR"]
    fn prebuilt_cpu_dlls_resolve_all_ffi_symbols_and_pass_works_here() {
        let dir = PathBuf::from(std::env::var("SKRYB_ENGINES_DIR").expect("SKRYB_ENGINES_DIR"));
        let tdt = crate::tdt_cpu::TdtLib::open(&dir.join("tdt_cpu.dll")).unwrap();
        let level = tdt.cpu_level().unwrap();
        assert!((0..=3).contains(&level));

        let ct = crate::cpu_cohere::CpuCohereLib::open(&dir.join("ct_cpu_avx2.dll")).unwrap();
        assert!(ct.works_here());

        let npk = crate::cpu_parakeet::CpuParakeetLib::open(&dir.join("npk_cpu_avx2.dll")).unwrap();
        assert!(npk.works_here());

        let _qasr = crate::cpu_qwen3_asr::CpuQwenLib::open(&dir.join("qasr_cpu_avx2.dll")).unwrap();
    }

    #[test]
    #[ignore = "needs prebuilt native CPU DLLs in SKRYB_ENGINES_DIR"]
    fn prebuilt_cpu_dlls_catch_corrupt_pack_seh_without_aborting() {
        let dir = PathBuf::from(std::env::var("SKRYB_ENGINES_DIR").expect("SKRYB_ENGINES_DIR"));
        let scratch = temp_dir("corrupt-seh");
        let bad_pack = scratch.join("bad.bin");
        {
            let file = fs::File::create(&bad_pack).unwrap();
            let mut w = crate::cpu_pack_file::PackWriter::new(file);
            w.tensor_i32("config", &[1, 64, 1, 1, 64, 64, 1, 64, 1, 64, 1]).unwrap();
            w.finish().unwrap();
        }

        let ct = crate::cpu_cohere::CpuCohereLib::open(&dir.join("ct_cpu_avx2.dll")).unwrap();
        assert!(matches!(ct.load(&bad_pack, 1), Err(crate::cpu_pack_file::LoadError::Corrupt(_))));

        assert!(matches!(
            crate::cpu_parakeet::CpuParakeetHandle::open(&dir.join("npk_cpu_avx2.dll"), &bad_pack, 1),
            Err(crate::cpu_pack_file::LoadError::Corrupt(_))
        ));

        assert!(matches!(
            crate::cpu_qwen3_asr::CpuQwenHandle::open(&dir.join("qasr_cpu_avx2.dll"), &bad_pack, 1),
            Err(crate::cpu_pack_file::LoadError::Corrupt(_))
        ));

        let _ = fs::remove_dir_all(scratch);
    }
}
