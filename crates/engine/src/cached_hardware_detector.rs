//! Persists GPU probe results in config until the display-adapter fingerprint or app version changes.
//!
//! Always reads Intel NPU presence fresh from the registry and never writes NPU fields to config.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::Mutex;

use serde_json::{Map, Value, json};

use crate::driver_hardware_detector::{HardwareKind, HardwareProfile, failed_card};
use crate::whole_file::written_whole;

pub const KIND_KEY: &str = "hardware.probe.kind";
pub const DEVICE_NAME_KEY: &str = "hardware.probe.device_name";
pub const GFX_ARCH_KEY: &str = "hardware.probe.gfx_arch";
pub const FINGERPRINT_KEY: &str = "hardware.probe.fingerprint";
pub const PROBLEM_KEY: &str = "hardware.probe.problem";
pub const HIP_RUNTIME_KEY: &str = "hardware.probe.hip_runtime";
pub const HIP_DEVICE_KEY: &str = "hardware.probe.hip_device";
pub const HIP_RUNTIMES_KEY: &str = "hardware.probe.hip_runtimes";
pub const CHECKED_BY_KEY: &str = "hardware.probe.checked_by";

/// Minimal key-value store abstraction so `crates/engine` stays decoupled from `crates/core`.
pub trait ProbeStore: Send + Sync {
    fn get(&self, key: &str) -> Option<Value>;
    fn set(&self, key: &str, value: Value);
    fn save(&self) -> io::Result<()>;
}

/// In-memory [`ProbeStore`] for tests and ephemeral probes.
#[derive(Default)]
pub struct MemoryProbeStore {
    values: Mutex<HashMap<String, Value>>,
    save_count: Mutex<usize>,
    read_only: bool,
}

impl MemoryProbeStore {
    pub fn with_initial(entries: impl IntoIterator<Item = (&'static str, Value)>) -> Self {
        let map = entries.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
        Self { values: Mutex::new(map), save_count: Mutex::new(0), read_only: false }
    }

    pub fn read_only() -> Self {
        Self { values: Mutex::new(HashMap::new()), save_count: Mutex::new(0), read_only: true }
    }

    pub fn save_count(&self) -> usize {
        *self.save_count.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl ProbeStore for MemoryProbeStore {
    fn get(&self, key: &str) -> Option<Value> {
        self.values.lock().unwrap_or_else(|e| e.into_inner()).get(key).cloned()
    }

    fn set(&self, key: &str, value: Value) {
        self.values.lock().unwrap_or_else(|e| e.into_inner()).insert(key.to_owned(), value);
    }

    fn save(&self) -> io::Result<()> {
        if self.read_only {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "config.json is read-only"));
        }
        *self.save_count.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        Ok(())
    }
}

/// JSON-file-backed [`ProbeStore`] writing atomically via [`written_whole`].
pub struct JsonFileProbeStore {
    path: PathBuf,
    values: Mutex<Map<String, Value>>,
}

impl JsonFileProbeStore {
    pub fn load(path: PathBuf) -> Self {
        let values = fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        Self { path, values: Mutex::new(values) }
    }
}

impl ProbeStore for JsonFileProbeStore {
    fn get(&self, key: &str) -> Option<Value> {
        self.values.lock().unwrap_or_else(|e| e.into_inner()).get(key).cloned()
    }

    fn set(&self, key: &str, value: Value) {
        self.values.lock().unwrap_or_else(|e| e.into_inner()).insert(key.to_owned(), value);
    }

    fn save(&self) -> io::Result<()> {
        let raw = {
            let guard = self.values.lock().unwrap_or_else(|e| e.into_inner());
            serde_json::to_string_pretty(&Value::Object(guard.clone()))
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
        };
        written_whole(&self.path, |staged| fs::write(staged, &raw))
    }
}

type DriverFn = Box<dyn Fn(Option<&str>) -> Option<HardwareProfile> + Send + Sync>;
type FallbackFn = Box<dyn Fn() -> HardwareProfile + Send + Sync>;

/// Remembers the GPU probe in config until display adapters, their driver versions, or Skryb's version change.
pub struct CachedHardwareDetector<S: ProbeStore> {
    store: S,
    app_version: Box<dyn Fn() -> String + Send + Sync>,
    fingerprint: Box<dyn Fn() -> String + Send + Sync>,
    npu: Box<dyn Fn() -> Option<String> + Send + Sync>,
    has_npu: Box<dyn Fn() -> bool + Send + Sync>,
    hip_runtimes: Box<dyn Fn() -> Vec<String> + Send + Sync>,
    driver: DriverFn,
    fallback: FallbackFn,
    forgotten: Mutex<bool>,
}

impl<S: ProbeStore> CachedHardwareDetector<S> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        store: S,
        app_version: impl Fn() -> String + Send + Sync + 'static,
        fingerprint: impl Fn() -> String + Send + Sync + 'static,
        npu: impl Fn() -> Option<String> + Send + Sync + 'static,
        has_npu: impl Fn() -> bool + Send + Sync + 'static,
        hip_runtimes: impl Fn() -> Vec<String> + Send + Sync + 'static,
        driver: impl Fn(Option<&str>) -> Option<HardwareProfile> + Send + Sync + 'static,
        fallback: impl Fn() -> HardwareProfile + Send + Sync + 'static,
    ) -> Self {
        Self {
            store,
            app_version: Box::new(app_version),
            fingerprint: Box::new(fingerprint),
            npu: Box::new(npu),
            has_npu: Box::new(has_npu),
            hip_runtimes: Box::new(hip_runtimes),
            driver: Box::new(driver),
            fallback: Box::new(fallback),
            forgotten: Mutex::new(false),
        }
    }

    pub fn store(&self) -> &S {
        &self.store
    }

    /// Returns the remembered or freshly probed profile, falling back to `fallback` if `driver` returned `None`.
    pub fn detect(&self) -> HardwareProfile {
        if let Some(known) = self.detect_without_fallback() {
            return known;
        }
        let profile = (self.fallback)();
        self.save_profile(Some(&profile), &(self.fingerprint)());
        self.with_npu(profile)
    }

    /// Returns the remembered card or runs the driver trial once per Skryb version; `None` if unresolved.
    pub fn detect_without_fallback(&self) -> Option<HardwareProfile> {
        let fp = (self.fingerprint)();
        let mut profile = self.remembered(&fp);
        if !self.tried(&fp) {
            profile = (self.driver)(None).or(profile);
            self.save_profile(profile.as_ref(), &fp);
        }
        profile.map(|p| self.with_npu(p))
    }

    /// Reads the remembered profile without ever running a trial.
    pub fn peek(&self) -> Option<HardwareProfile> {
        self.remembered(&(self.fingerprint)()).map(|p| self.with_npu(p))
    }

    /// Clears `checked_by` on disk so the next launch retries the card, while keeping this run's probe steady.
    pub fn forget_trial(&self) {
        *self.forgotten.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.store.set(CHECKED_BY_KEY, Value::Null);
        self.save_quietly();
    }

    /// Whether the last remembered probe already had `"installed"` among its tested HIP runtimes.
    pub fn tried_amds_runtime(&self) -> bool {
        self.store
            .get(HIP_RUNTIMES_KEY)
            .and_then(|v| v.as_array().cloned())
            .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some("installed")))
    }

    /// Saves `profile` under the current display-adapter fingerprint.
    pub fn remember(&self, profile: Option<&HardwareProfile>) {
        self.save_profile(profile, &(self.fingerprint)());
    }

    /// Called after two consecutive crashes during model load: tries an alternate AMD runtime if available,
    /// otherwise records `failed_card(..., "crashed")`. Skips if the saved probe came from an older Skryb version.
    pub fn leave_card(&self) {
        let fp = (self.fingerprint)();
        let Some(card) = self.remembered(&fp) else {
            return;
        };
        let ver = (self.app_version)();
        let checked_by = self.store.get(CHECKED_BY_KEY).and_then(|v| v.as_str().map(str::to_owned));
        let crashed_older = checked_by.as_deref().is_some_and(|v| v != ver);
        if card.kind != HardwareKind::Cpu && !crashed_older {
            log::warn!(
                "Loading a model on {} ended Skryb twice in a row (AMD's runtime: {:?})",
                card.device_name,
                card.hip_runtime
            );
            let again = card.hip_runtime.as_deref().and_then(|rt| (self.driver)(Some(rt)));
            let passed = again.as_ref().is_some_and(|c| c.kind != HardwareKind::Cpu);
            let replacement = if passed { again.unwrap() } else { failed_card(&card.device_name, "crashed") };
            self.save_profile(Some(&replacement), &fp);
        }
    }

    fn with_npu(&self, mut profile: HardwareProfile) -> HardwareProfile {
        profile.npu = (self.npu)();
        profile.has_npu = (self.has_npu)();
        profile
    }

    fn tried(&self, fp: &str) -> bool {
        if fp.is_empty() {
            return false;
        }
        let same_card =
            self.store.get(FINGERPRINT_KEY).and_then(|v| v.as_str().map(str::to_owned)).as_deref() == Some(fp);
        if !same_card {
            return false;
        }
        if *self.forgotten.lock().unwrap_or_else(|e| e.into_inner()) {
            return true;
        }
        let ver = (self.app_version)();
        self.store.get(CHECKED_BY_KEY).and_then(|v| v.as_str().map(str::to_owned)).as_deref() == Some(ver.as_str())
    }

    fn remembered(&self, fp: &str) -> Option<HardwareProfile> {
        if fp.is_empty() {
            return None;
        }
        if self.store.get(FINGERPRINT_KEY).and_then(|v| v.as_str().map(str::to_owned)).as_deref() != Some(fp) {
            return None;
        }
        let kind_str = self.store.get(KIND_KEY)?.as_str()?.to_owned();
        let kind = HardwareKind::parse(&kind_str)?;
        let gfx_arch = self.store.get(GFX_ARCH_KEY).and_then(|v| v.as_str().map(str::to_owned));
        if kind == HardwareKind::NvidiaCuda && gfx_arch.is_none() {
            return None; // remembered before NVIDIA probes recorded compute capability
        }
        Some(HardwareProfile {
            kind,
            device_name: self
                .store
                .get(DEVICE_NAME_KEY)
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default(),
            gfx_arch,
            npu: None,
            has_npu: false,
            problem: self.store.get(PROBLEM_KEY).and_then(|v| v.as_str().map(str::to_owned)),
            hip_runtime: self.store.get(HIP_RUNTIME_KEY).and_then(|v| v.as_str().map(str::to_owned)),
            hip_device: self.store.get(HIP_DEVICE_KEY).and_then(|v| v.as_str().map(str::to_owned)),
        })
    }

    fn save_profile(&self, profile: Option<&HardwareProfile>, fp: &str) {
        if fp.is_empty() {
            return;
        }
        let opt_str = |s: Option<&str>| s.map_or(Value::Null, |v| Value::String(v.to_owned()));
        self.store.set(KIND_KEY, opt_str(profile.map(|p| p.kind.as_str())));
        self.store.set(DEVICE_NAME_KEY, opt_str(profile.map(|p| p.device_name.as_str())));
        self.store.set(GFX_ARCH_KEY, opt_str(profile.and_then(|p| p.gfx_arch.as_deref())));
        self.store.set(PROBLEM_KEY, opt_str(profile.and_then(|p| p.problem.as_deref())));
        self.store.set(HIP_RUNTIME_KEY, opt_str(profile.and_then(|p| p.hip_runtime.as_deref())));
        self.store.set(HIP_DEVICE_KEY, opt_str(profile.and_then(|p| p.hip_device.as_deref())));
        self.store.set(HIP_RUNTIMES_KEY, json!((self.hip_runtimes)()));
        self.store.set(FINGERPRINT_KEY, Value::String(fp.to_owned()));
        self.store.set(CHECKED_BY_KEY, Value::String((self.app_version)()));
        self.save_quietly();
    }

    fn save_quietly(&self) {
        if let Err(err) = self.store.save() {
            log::warn!("Could not save the hardware probe: {err}");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    static SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("skryb-hwcache-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn rx_9060() -> HardwareProfile {
        HardwareProfile {
            kind: HardwareKind::AmdRocm,
            device_name: "AMD Radeon RX 9060 XT".into(),
            gfx_arch: Some("gfx1200".into()),
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        }
    }

    fn rtx_4090() -> HardwareProfile {
        HardwareProfile {
            kind: HardwareKind::NvidiaCuda,
            device_name: "NVIDIA GeForce RTX 4090".into(),
            gfx_arch: Some("sm_89".into()),
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        }
    }

    #[test]
    fn probe_is_reused_across_restarts_invalidated_on_adapter_or_version_change_and_npu_is_never_saved() {
        let dir = temp_dir("reuse");
        let cfg_path = dir.join("config.json");
        let trials = Arc::new(AtomicUsize::new(0));
        let t1 = Arc::clone(&trials);

        let det1 = CachedHardwareDetector::new(
            JsonFileProbeStore::load(cfg_path.clone()),
            || "0.42.0".into(),
            || "AMD Radeon RX 9060 XT".into(),
            || Some("FD3E".into()),
            || true,
            Vec::new,
            move |_| {
                t1.fetch_add(1, Ordering::SeqCst);
                Some(rx_9060())
            },
            || HardwareProfile::cpu(None),
        );
        let first = det1.detect();
        assert_eq!(first.gfx_arch.as_deref(), Some("gfx1200"));
        assert_eq!((first.npu.as_deref(), first.has_npu), (Some("FD3E"), true));
        assert_eq!(trials.load(Ordering::SeqCst), 1);

        // NPU must never be saved to config.json, and is read fresh next start.
        assert!(!fs::read_to_string(&cfg_path).unwrap().contains("FD3E"));

        let t2 = Arc::clone(&trials);
        let det2 = CachedHardwareDetector::new(
            JsonFileProbeStore::load(cfg_path.clone()),
            || "0.42.0".into(),
            || "AMD Radeon RX 9060 XT".into(),
            || None,
            || false,
            Vec::new,
            move |_| {
                t2.fetch_add(1, Ordering::SeqCst);
                Some(rtx_4090())
            },
            || HardwareProfile::cpu(None),
        );
        assert_eq!(det2.peek().unwrap().device_name, "AMD Radeon RX 9060 XT");
        assert_eq!(det2.detect().npu, None);
        assert_eq!(trials.load(Ordering::SeqCst), 1);

        // Changed display adapter fingerprint triggers fresh probe.
        let t3 = Arc::clone(&trials);
        let det3 = CachedHardwareDetector::new(
            JsonFileProbeStore::load(cfg_path.clone()),
            || "0.42.0".into(),
            || "NVIDIA GeForce RTX 4090".into(),
            || None,
            || false,
            Vec::new,
            move |_| {
                t3.fetch_add(1, Ordering::SeqCst);
                Some(rtx_4090())
            },
            || HardwareProfile::cpu(None),
        );
        assert!(det3.peek().is_none());
        assert_eq!(det3.detect().gfx_arch.as_deref(), Some("sm_89"));
        assert_eq!(trials.load(Ordering::SeqCst), 2);

        // New app version also retries.
        let t4 = Arc::clone(&trials);
        let det4 = CachedHardwareDetector::new(
            JsonFileProbeStore::load(cfg_path),
            || "99.0.0".into(),
            || "NVIDIA GeForce RTX 4090".into(),
            || None,
            || false,
            Vec::new,
            move |_| {
                t4.fetch_add(1, Ordering::SeqCst);
                Some(rtx_4090())
            },
            || HardwareProfile::cpu(None),
        );
        let _ = det4.detect_without_fallback();
        assert_eq!(trials.load(Ordering::SeqCst), 3);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn empty_fingerprint_invalid_kind_missing_nvidia_arch_and_readonly_config_behave_safely() {
        // Empty fingerprint never remembers or reuses.
        let store = MemoryProbeStore::with_initial([(KIND_KEY, json!("amd_rocm")), (FINGERPRINT_KEY, json!(""))]);
        let det = CachedHardwareDetector::new(
            store,
            || "0.42.0".into(),
            String::new,
            || None,
            || false,
            Vec::new,
            |_| Some(rtx_4090()),
            || HardwareProfile::cpu(None),
        );
        assert!(det.peek().is_none());
        assert_eq!(det.detect().kind, HardwareKind::NvidiaCuda);
        assert_eq!(det.store().save_count(), 0);

        // Missing NVIDIA gfx_arch is re-probed.
        let store_nv = MemoryProbeStore::with_initial([
            (KIND_KEY, json!("nvidia_cuda")),
            (DEVICE_NAME_KEY, json!("NVIDIA GeForce RTX 5060")),
            (GFX_ARCH_KEY, Value::Null),
            (FINGERPRINT_KEY, json!("fp")),
            (CHECKED_BY_KEY, json!("0.42.0")),
        ]);
        let det_nv = CachedHardwareDetector::new(
            store_nv,
            || "0.42.0".into(),
            || "fp".into(),
            || None,
            || false,
            Vec::new,
            |_| None,
            rtx_4090,
        );
        assert!(det_nv.peek().is_none());
        assert_eq!(det_nv.detect().gfx_arch.as_deref(), Some("sm_89"));

        // Read-only config still returns answer without failing.
        let det_ro = CachedHardwareDetector::new(
            MemoryProbeStore::read_only(),
            || "0.42.0".into(),
            || "fp".into(),
            || None,
            || false,
            Vec::new,
            |_| Some(rx_9060()),
            || HardwareProfile::cpu(None),
        );
        assert_eq!(det_ro.detect().kind, HardwareKind::AmdRocm);
        assert_eq!(det_ro.peek().unwrap().kind, HardwareKind::AmdRocm);
    }

    #[test]
    fn forget_trial_and_leave_card_fall_back_across_amd_runtimes_before_disabling_card() {
        let dir = temp_dir("leave");
        let cfg = dir.join("config.json");
        let mut with_driver = rx_9060();
        with_driver.hip_runtime = Some("driver".into());
        with_driver.hip_device = Some("1".into());
        let mut with_inst = rx_9060();
        with_inst.hip_runtime = Some("installed".into());
        with_inst.hip_device = Some("0".into());

        let held = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let make = |version: &'static str| {
            let h = Arc::clone(&held);
            let wd = with_driver.clone();
            let wi = with_inst.clone();
            CachedHardwareDetector::new(
                JsonFileProbeStore::load(cfg.clone()),
                move || version.into(),
                || "AMD Radeon RX 9060 XT".into(),
                || None,
                || false,
                || vec!["driver".into(), "installed".into()],
                move |after| {
                    h.lock().unwrap().push(after.map(str::to_owned));
                    match after {
                        None => Some(wd.clone()),
                        Some("driver") => Some(wi.clone()),
                        _ => Some(HardwareProfile::cpu(None)),
                    }
                },
                || HardwareProfile::cpu(None),
            )
        };

        assert_eq!(make("0.42.0").detect(), with_driver);
        // First double-crash moves from driver -> installed runtime.
        make("0.42.0").leave_card();
        assert_eq!(make("0.42.0").detect(), with_inst);
        // Second double-crash disables the card.
        make("0.42.0").leave_card();
        let disabled = make("0.42.0").detect();
        assert_eq!(disabled.kind, HardwareKind::Cpu);
        assert!(
            disabled
                .problem
                .unwrap()
                .starts_with("Skryb isn't using your AMD Radeon RX 9060 XT, because its driver crashed")
        );
        assert_eq!(*held.lock().unwrap(), vec![None, Some("driver".into()), Some("installed".into())]);

        // forget_trial keeps this launch steady and forces retry on next launch.
        let run = make("99.0.0");
        assert_eq!(run.detect(), with_driver);
        run.forget_trial();
        assert_eq!(run.detect(), with_driver);
        let calls_before = held.lock().unwrap().len();
        let _ = make("99.0.0").detect_without_fallback();
        assert_eq!(held.lock().unwrap().len(), calls_before + 1);

        let _ = fs::remove_dir_all(dir);
    }
}
