//! Background fetcher for optional hardware runtimes (AMD's 44 MB HIP runtime and OpenVINO hook).
//!
//! Polls every 60s when offline, backs off exponentially (`60 -> 120 -> ... -> 3600s`) on transient errors,
//! stops retrying until next launch if SHA-256 verification fails, and deletes AMD's runtime once unneeded.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::amd_runtime::{
    AmdRuntimeSpec, FetchError, RangeHttpClient, fetch_amd_runtime_with, is_amd_runtime_installed,
};
use crate::dll_lookup::downloaded_hip_folder;
use crate::driver_hardware_detector::{HardwareKind, HardwareProfile};

pub const WAIT_SECONDS: f64 = 60.0;
pub const LONGEST_WAIT_SECONDS: f64 = 3600.0;

fn is_link_reparse(path: &Path, meta: &fs::Metadata) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::fs::MetadataExt;
    use windows::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows::Win32::Storage::FileSystem::{FindClose, FindFirstFileW, WIN32_FIND_DATAW};
    use windows::core::PCWSTR;
    const REPARSE: u32 = 0x400;
    const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
    const IO_REPARSE_TAG_SYMLINK: u32 = 0xA000_000C;

    if (meta.file_attributes() & REPARSE) == 0 {
        return false;
    }
    if meta.file_type().is_symlink() {
        return true;
    }
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    while wide.len() > 1 && (wide[wide.len() - 1] == b'\\' as u16 || wide[wide.len() - 1] == b'/' as u16) {
        if wide.len() == 3 && wide[1] == b':' as u16 {
            break;
        }
        wide.pop();
    }
    wide.push(0);
    let mut data = WIN32_FIND_DATAW::default();
    let Ok(handle) = (unsafe { FindFirstFileW(PCWSTR(wide.as_ptr()), &mut data) }) else { return true };
    if handle == INVALID_HANDLE_VALUE {
        return true;
    }
    let _ = unsafe { FindClose(handle) };
    matches!(data.dwReserved0, IO_REPARSE_TAG_MOUNT_POINT | IO_REPARSE_TAG_SYMLINK)
}

/// Deletes `models_dir/amd-runtime` once the active card runs without the downloaded `"installed"` copy
/// (for example on NVIDIA, or after an AMD driver update brings a newer built-in HIP runtime).
pub fn delete_unneeded_amds_runtime(models_dir: &Path, hardware: Option<&HardwareProfile>) {
    let Some(hw) = hardware else {
        return;
    };
    if hw.kind != HardwareKind::Cpu && hw.hip_runtime.as_deref() != Some("installed") {
        let dir = models_dir.join("amd-runtime");
        let Ok(meta) = fs::symlink_metadata(&dir) else { return };
        let aside_name = format!(
            ".deleting-amd-{:08x}",
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos())
        );
        let is_link = is_link_reparse(&dir, &meta);
        if is_link
            && let Ok(behind) = fs::canonicalize(&dir)
            && behind.is_dir()
            && let Some(parent) = behind.parent()
        {
            let probe = parent.join(&aside_name);
            if fs::rename(&behind, &probe).is_err() {
                return;
            }
            let _ = fs::rename(&probe, &behind);
            let _ = fs::remove_dir_all(&behind);
            let _ = fs::remove_dir(&dir).or_else(|_| fs::remove_file(&dir));
            return;
        }
        let aside = models_dir.join(&aside_name);
        if fs::rename(&dir, &aside).is_ok() {
            let _ = fs::remove_dir_all(&aside);
        }
    }
}

pub type OpenVinoFetchFn = Box<dyn Fn(&HardwareProfile) -> Option<std::result::Result<bool, FetchError>> + Send + Sync>;

/// Callbacks connecting [`HardwareFiles`] to the detector, runtime client, optional OpenVINO fetcher, and app reload hook.
pub struct HardwareFilesHooks {
    pub models_dir: PathBuf,
    pub peek_hardware: Box<dyn Fn() -> Option<HardwareProfile> + Send + Sync>,
    pub tried_amds_runtime: Box<dyn Fn() -> bool + Send + Sync>,
    pub radeon_here: Box<dyn Fn() -> Option<String> + Send + Sync>,
    pub remember_and_use_amds_runtime: Box<dyn Fn() + Send + Sync>,
    pub http_client: Box<dyn Fn() -> Box<dyn RangeHttpClient> + Send + Sync>,
    pub amd_spec: AmdRuntimeSpec,
    /// Optional hook for fetching OpenVINO (returns `Some(Ok(true))` when fetched, `None` when not needed).
    pub fetch_openvino: OpenVinoFetchFn,
    pub has_openvino: Box<dyn Fn() -> bool + Send + Sync>,
    pub on_ready: Box<dyn Fn() + Send + Sync>,
    pub sleep: Box<dyn Fn(f64) + Send + Sync>,
}

/// Coordinates background fetching of missing AMD/OpenVINO hardware files with catch-up around model loads.
pub struct HardwareFiles {
    hooks: Arc<HardwareFilesHooks>,
    at_it: Arc<Mutex<()>>,
    snapshot_at_load: Mutex<Option<(Option<HardwareProfile>, bool)>>,
}

impl HardwareFiles {
    pub fn new(hooks: HardwareFilesHooks) -> Self {
        Self { hooks: Arc::new(hooks), at_it: Arc::new(Mutex::new(())), snapshot_at_load: Mutex::new(None) }
    }

    /// Snapshots hardware/OpenVINO state when a model begins loading.
    pub fn model_loads(&self) {
        let state = ((self.hooks.peek_hardware)(), (self.hooks.has_openvino)());
        *self.snapshot_at_load.lock().unwrap_or_else(|e| e.into_inner()) = Some(state);
    }

    /// If hardware files landed while the model was loading, notifies `on_ready` immediately;
    /// otherwise triggers a background fetch check.
    pub fn model_has_loaded(&self) {
        let before = self.snapshot_at_load.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let now = ((self.hooks.peek_hardware)(), (self.hooks.has_openvino)());
        if let Some((Some(prev_hw), prev_ov)) = before
            && (Some(prev_hw), prev_ov) != now
        {
            (self.hooks.on_ready)();
        } else {
            let _ = self.bring();
        }
    }

    /// Runs the background fetch on a dedicated daemon thread (`hardware-files`).
    pub fn bring(&self) -> std::thread::JoinHandle<()> {
        let hooks = Arc::clone(&self.hooks);
        let at_it = Arc::clone(&self.at_it);
        std::thread::Builder::new()
            .name("hardware-files".into())
            .spawn(move || run_bring(&hooks, &at_it))
            .expect("spawn hardware-files thread")
    }
}

fn run_bring(hooks: &HardwareFilesHooks, at_it: &Mutex<()>) {
    let Ok(_guard) = at_it.try_lock() else {
        return;
    };
    if has_brought_something(hooks) {
        (hooks.on_ready)();
    }
}

fn has_brought_something(hooks: &HardwareFilesHooks) -> bool {
    let Some(hw) = (hooks.peek_hardware)() else {
        return false;
    };
    if hw.kind != HardwareKind::Cpu {
        return false;
    }

    if !(hooks.tried_amds_runtime)() && (hooks.radeon_here)().is_some() {
        let dest = downloaded_hip_folder(&hooks.models_dir);
        let client = (hooks.http_client)();
        let fetched = retry_until_fetched(
            || is_amd_runtime_installed(&dest),
            || client.check_online(&hooks.amd_spec.url).is_ok(),
            || fetch_amd_runtime_with(client.as_ref(), &hooks.amd_spec, &dest),
            &*hooks.sleep,
        );
        if !fetched {
            return false;
        }
        (hooks.remember_and_use_amds_runtime)();
        return true;
    }

    let mut wait = WAIT_SECONDS;
    loop {
        match (hooks.fetch_openvino)(&hw) {
            None => return false,
            Some(Ok(brought)) => return brought,
            Some(Err(FetchError::Damaged(_))) => return false,
            Some(Err(FetchError::Offline(_))) => (hooks.sleep)(WAIT_SECONDS),
            Some(Err(FetchError::Transient(_))) => {
                (hooks.sleep)(wait);
                wait = (wait * 2.0).min(LONGEST_WAIT_SECONDS);
            }
        }
    }
}

/// Retries `run` until `done()` or success, waiting 60s while offline, backing off `60..=3600s`
/// on transient errors, and stopping immediately on `FetchError::Damaged`.
pub fn retry_until_fetched<Done, Online, Run, Sleep>(
    mut done: Done,
    mut online: Online,
    mut run: Run,
    sleep: Sleep,
) -> bool
where
    Done: FnMut() -> bool,
    Online: FnMut() -> bool,
    Run: FnMut() -> std::result::Result<(), FetchError>,
    Sleep: Fn(f64),
{
    let mut wait = WAIT_SECONDS;
    loop {
        while !done() && !online() {
            sleep(WAIT_SECONDS);
        }
        if done() {
            return true;
        }
        match run() {
            Ok(()) => return true,
            Err(FetchError::Damaged(msg)) => {
                log::warn!("Hardware runtime package is damaged: {msg}");
                return false;
            }
            Err(FetchError::Offline(msg)) => {
                log::warn!("Hardware runtime fetch offline: {msg}");
                sleep(WAIT_SECONDS);
            }
            Err(FetchError::Transient(msg)) => {
                log::warn!("Hardware runtime fetch hit a transient error: {msg}");
                sleep(wait);
                wait = (wait * 2.0).min(LONGEST_WAIT_SECONDS);
            }
        }
    }
}

/// Default sleep helper used in production builds.
pub fn default_sleep(seconds: f64) {
    std::thread::sleep(Duration::from_secs_f64(seconds.max(0.0)));
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use flate2::Compression;
    use flate2::write::DeflateEncoder;

    use super::*;
    use crate::amd_runtime::PackageMember;
    use crate::dll_lookup::HIP_DLL;
    use crate::sha256::sha256_hex;

    static SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("skryb-hwfiles-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_pkg() -> (Vec<u8>, AmdRuntimeSpec) {
        let deflate = |data: &[u8]| {
            let mut e = DeflateEncoder::new(Vec::new(), Compression::default());
            e.write_all(data).unwrap();
            e.finish().unwrap()
        };
        let c1 = deflate(b"comgr-dll");
        let c2 = deflate(b"hip-dll");
        let mut blob = vec![0u8; 16];
        let o1 = blob.len();
        blob.extend_from_slice(&c1);
        let o2 = blob.len();
        blob.extend_from_slice(&c2);
        let spec = AmdRuntimeSpec {
            url: "https://example.invalid/rocm.whl".into(),
            size: blob.len() as u64,
            sha256: sha256_hex(&blob),
            files: vec![
                PackageMember { filename: "amd_comgr0702.dll", offset: o1, compressed_len: c1.len() },
                PackageMember { filename: HIP_DLL, offset: o2, compressed_len: c2.len() },
            ],
        };
        (blob, spec)
    }

    struct MockHttp {
        blob: Vec<u8>,
        offline_left: AtomicUsize,
        transient_left: AtomicUsize,
    }

    impl RangeHttpClient for MockHttp {
        fn check_online(&self, _url: &str) -> std::result::Result<(), FetchError> {
            let left = self.offline_left.load(Ordering::SeqCst);
            if left > 0 {
                self.offline_left.fetch_sub(1, Ordering::SeqCst);
                return Err(FetchError::Offline("offline".into()));
            }
            Ok(())
        }
        fn get_range(&self, _url: &str, start: u64, end: u64) -> std::result::Result<Vec<u8>, FetchError> {
            let left = self.transient_left.load(Ordering::SeqCst);
            if left > 0 {
                self.transient_left.fetch_sub(1, Ordering::SeqCst);
                return Err(FetchError::Transient("disk busy".into()));
            }
            Ok(self.blob[start as usize..=end as usize].to_vec())
        }
    }

    #[test]
    fn offline_polling_exponential_backoff_and_tamper_stop_match_python() {
        let dir = temp_dir("retries");
        let (blob, spec) = make_pkg();

        // 1. Offline 3 times -> waits [60, 60, 60], then downloads & calls on_ready.
        let waited = Arc::new(Mutex::new(Vec::<f64>::new()));
        let ready = Arc::new(AtomicUsize::new(0));
        let activated = Arc::new(AtomicBool::new(false));
        let (w_c, r_c, a_c, b_c) = (waited.clone(), ready.clone(), activated.clone(), blob.clone());
        let hf = HardwareFiles::new(HardwareFilesHooks {
            models_dir: dir.join("case1"),
            peek_hardware: Box::new(|| Some(HardwareProfile::cpu(Some("needs 44 MB".into())))),
            tried_amds_runtime: Box::new(|| false),
            radeon_here: Box::new(|| Some("AMD Radeon RX 6600".into())),
            remember_and_use_amds_runtime: Box::new(move || a_c.store(true, Ordering::SeqCst)),
            http_client: Box::new(move || {
                Box::new(MockHttp {
                    blob: b_c.clone(),
                    offline_left: AtomicUsize::new(3),
                    transient_left: AtomicUsize::new(0),
                })
            }),
            amd_spec: spec.clone(),
            fetch_openvino: Box::new(|_| None),
            has_openvino: Box::new(|| false),
            on_ready: Box::new(move || {
                r_c.fetch_add(1, Ordering::SeqCst);
            }),
            sleep: Box::new(move |s| w_c.lock().unwrap().push(s)),
        });
        hf.bring().join().unwrap();
        assert_eq!(*waited.lock().unwrap(), vec![60.0, 60.0, 60.0]);
        assert!(activated.load(Ordering::SeqCst));
        assert_eq!(ready.load(Ordering::SeqCst), 1);

        // 2. Transient errors back off exponentially and cap at 3600s.
        let waited2 = Arc::new(Mutex::new(Vec::<f64>::new()));
        let mut fails = 8usize;
        let ok = retry_until_fetched(
            || false,
            || true,
            || {
                if fails > 0 {
                    fails -= 1;
                    Err(FetchError::Transient("ENOSPC".into()))
                } else {
                    Ok(())
                }
            },
            |s| waited2.lock().unwrap().push(s),
        );
        assert!(ok);
        assert_eq!(*waited2.lock().unwrap(), vec![60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 3600.0, 3600.0]);

        // 3. Damaged package stops immediately with no sleep or retry.
        let waited3 = Arc::new(Mutex::new(Vec::<f64>::new()));
        let mut bad_blob = blob;
        bad_blob[16] ^= 0xFF;
        let dest_bad = dir.join("case3").join("amd-runtime").join("bin");
        let client =
            MockHttp { blob: bad_blob, offline_left: AtomicUsize::new(0), transient_left: AtomicUsize::new(0) };
        let ok_bad = retry_until_fetched(
            || is_amd_runtime_installed(&dest_bad),
            || true,
            || fetch_amd_runtime_with(&client, &spec, &dest_bad),
            |s| waited3.lock().unwrap().push(s),
        );
        assert!(!ok_bad);
        assert!(waited3.lock().unwrap().is_empty());
        assert!(!dest_bad.exists());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn model_load_catch_up_and_delete_unneeded_amds_runtime_work() {
        let dir = temp_dir("catchup");
        let hw_state = Arc::new(Mutex::new(HardwareProfile::cpu(None)));
        let ready = Arc::new(AtomicUsize::new(0));
        let (h_c, r_c) = (hw_state.clone(), ready.clone());
        let (_, spec) = make_pkg();

        let hf = HardwareFiles::new(HardwareFilesHooks {
            models_dir: dir.clone(),
            peek_hardware: Box::new(move || Some(h_c.lock().unwrap().clone())),
            tried_amds_runtime: Box::new(|| true),
            radeon_here: Box::new(|| None),
            remember_and_use_amds_runtime: Box::new(|| {}),
            http_client: Box::new(|| {
                Box::new(MockHttp {
                    blob: Vec::new(),
                    offline_left: AtomicUsize::new(0),
                    transient_left: AtomicUsize::new(0),
                })
            }),
            amd_spec: spec,
            fetch_openvino: Box::new(|_| None),
            has_openvino: Box::new(|| false),
            on_ready: Box::new(move || {
                r_c.fetch_add(1, Ordering::SeqCst);
            }),
            sleep: Box::new(|_| {}),
        });

        hf.model_loads();
        // Hardware upgraded while the model was loading -> model_has_loaded fires on_ready immediately.
        *hw_state.lock().unwrap() = HardwareProfile {
            kind: HardwareKind::AmdRocm,
            device_name: "AMD Radeon RX 6600".into(),
            gfx_arch: Some("gfx1032".into()),
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: Some("installed".into()),
            hip_device: Some("0".into()),
        };
        hf.model_has_loaded();
        assert_eq!(ready.load(Ordering::SeqCst), 1);

        // delete_unneeded_amds_runtime keeps runtime when installed or CPU, deletes when driver/NVIDIA.
        let rt_dir = dir.join("amd-runtime").join("bin");
        fs::create_dir_all(&rt_dir).unwrap();
        fs::write(rt_dir.join(HIP_DLL), b"x").unwrap();

        delete_unneeded_amds_runtime(&dir, Some(&hw_state.lock().unwrap()));
        assert!(dir.join("amd-runtime").exists());

        let nvidia = HardwareProfile {
            kind: HardwareKind::NvidiaCuda,
            device_name: "RTX 5070".into(),
            gfx_arch: Some("sm_120".into()),
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        };
        delete_unneeded_amds_runtime(&dir, Some(&nvidia));
        assert!(!dir.join("amd-runtime").exists());

        let _ = fs::remove_dir_all(dir);
    }
}
