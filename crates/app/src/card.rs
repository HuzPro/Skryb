//! Hardware probing, caching, crash tracking, and background runtime downloads.
//!
//! A driver that can't run the engine may take its whole process down, so an unknown card is tried in a process of its
//! own, and what came of it is remembered in the settings until the display adapters or Skryb's version change.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use serde_json::Value;
use skryb_core::config::Config;
use skryb_core::models::{HardwareKind as CoreHardwareKind, HardwareProfile as CoreHardwareProfile};
use skryb_download::Web;
use skryb_engine::amd_runtime::{AmdRuntimeSpec, FetchError, WinHttpClient, radeon_here};
use skryb_engine::cached_hardware_detector::{CachedHardwareDetector, ProbeStore};
use skryb_engine::dll_lookup::{HipRuntimeSource, hip_runtimes, native_cpu_dll};
use skryb_engine::driver_hardware_detector::{
    CHILD_TIMEOUT_SECONDS, HardwareKind as EngineHardwareKind, HardwareProfile as EngineHardwareProfile, TrialContext,
    card_with_amds_runtime_with, checked_card_with, native_card, run_child_process, run_native_self_checks,
    try_card_lines, use_card,
};
use skryb_engine::hardware_files::{HardwareFiles, HardwareFilesHooks, default_sleep, delete_unneeded_amds_runtime};
use skryb_engine::intel_npu::{has_intel_npu, tuned_intel_npu};
use skryb_engine::load_mark::{LoadMark, LoadMarkGuard};
use skryb_engine::win32_display_adapters::display_adapter_fingerprint;
use skryb_openvino::devices::clear_active_starting_marks;
use skryb_openvino::files::{delete_unneeded_openvino, installed_dll, openvino_job};
use skryb_place::Place;

use crate::VERSION;

pub const TRY_CARD: &str = "--try-card";
const RUNTIME_FLAG: &str = "--runtime";
const MODELS_DIR_FLAG: &str = "--models-dir";

/// Adapts `skryb_core::config::Config` to `CachedHardwareDetector`'s `ProbeStore` trait.
pub struct ConfigProbeStore {
    config: Arc<Config>,
}

impl ConfigProbeStore {
    pub fn new(config: Arc<Config>) -> Self {
        Self { config }
    }
}

impl ProbeStore for ConfigProbeStore {
    fn get(&self, key: &str) -> Option<Value> {
        self.config.get(key)
    }

    fn set(&self, key: &str, value: Value) {
        self.config.set(key, value);
    }

    fn save(&self) -> io::Result<()> {
        self.config.save()
    }
}

pub fn engine_to_core_kind(kind: EngineHardwareKind) -> CoreHardwareKind {
    match kind {
        EngineHardwareKind::NvidiaCuda => CoreHardwareKind::Nvidia,
        EngineHardwareKind::AmdRocm => CoreHardwareKind::Amd,
        EngineHardwareKind::Cpu => CoreHardwareKind::Cpu,
    }
}

#[cfg(test)]
pub fn core_to_engine_kind(kind: CoreHardwareKind) -> EngineHardwareKind {
    match kind {
        CoreHardwareKind::Nvidia => EngineHardwareKind::NvidiaCuda,
        CoreHardwareKind::Amd => EngineHardwareKind::AmdRocm,
        CoreHardwareKind::Cpu => EngineHardwareKind::Cpu,
    }
}

pub fn engine_to_core_profile(profile: &EngineHardwareProfile) -> CoreHardwareProfile {
    CoreHardwareProfile {
        kind: engine_to_core_kind(profile.kind),
        device_name: profile.device_name.clone(),
        gfx_arch: profile.gfx_arch.clone(),
        npu: profile.npu.clone(),
        has_npu: profile.has_npu,
        problem: profile.problem.clone(),
        hip_runtime: profile.hip_runtime.clone(),
        hip_device: profile.hip_device.clone(),
    }
}

#[cfg(test)]
pub fn core_to_engine_profile(profile: &CoreHardwareProfile) -> EngineHardwareProfile {
    EngineHardwareProfile {
        kind: core_to_engine_kind(profile.kind),
        device_name: profile.device_name.clone(),
        gfx_arch: profile.gfx_arch.clone(),
        npu: profile.npu.clone(),
        has_npu: profile.has_npu,
        problem: profile.problem.clone(),
        hip_runtime: profile.hip_runtime.clone(),
        hip_device: profile.hip_device.clone(),
    }
}

/// Manages cached GPU/NPU detection, isolated card trials, 2-crash fallback, and runtime files.
pub struct HardwareDetector {
    config: Arc<Config>,
    cached: Arc<CachedHardwareDetector<ConfigProbeStore>>,
    load_mark: Arc<LoadMark>,
    models_dir: PathBuf,
    hardware_files_stop: Arc<AtomicBool>,
}

impl HardwareDetector {
    pub fn new(config: Arc<Config>, models_dir: PathBuf, local_dir: PathBuf) -> Self {
        let models_for_hip = models_dir.clone();
        let models_for_driver = models_dir.clone();
        let cached = Arc::new(CachedHardwareDetector::new(
            ConfigProbeStore::new(Arc::clone(&config)),
            || VERSION.to_owned(),
            display_adapter_fingerprint,
            tuned_intel_npu,
            has_intel_npu,
            move || hip_runtimes(Some(&models_for_hip)).into_iter().map(|(k, _)| k.as_str().to_owned()).collect(),
            move |after| Some(run_isolated_trial(after.and_then(HipRuntimeSource::parse), &models_for_driver)),
            || EngineHardwareProfile::cpu(None),
        ));
        let load_mark = Arc::new(LoadMark::new(local_dir.join("model-loading")));
        Self { config, cached, load_mark, models_dir, hardware_files_stop: Arc::new(AtomicBool::new(false)) }
    }

    #[cfg(test)]
    pub(crate) fn with_test_hooks(
        config: Arc<Config>,
        models_dir: PathBuf,
        local_dir: PathBuf,
        app_version: impl Fn() -> String + Send + Sync + 'static,
        fingerprint: impl Fn() -> String + Send + Sync + 'static,
        driver: impl Fn(Option<&str>) -> Option<EngineHardwareProfile> + Send + Sync + 'static,
    ) -> Self {
        let cached = Arc::new(CachedHardwareDetector::new(
            ConfigProbeStore::new(Arc::clone(&config)),
            app_version,
            fingerprint,
            || None,
            || false,
            Vec::new,
            driver,
            || EngineHardwareProfile::cpu(None),
        ));
        let load_mark = Arc::new(LoadMark::new(local_dir.join("model-loading")));
        Self { config, cached, load_mark, models_dir, hardware_files_stop: Arc::new(AtomicBool::new(false)) }
    }

    /// Shared crash-mark tracker passed to GPU adapters so waking a rested model also guards against crashes.
    pub fn load_mark(&self) -> Arc<LoadMark> {
        Arc::clone(&self.load_mark)
    }

    /// Signals any in-flight OpenVINO or hardware runtime download to stop cleanly on quit.
    pub fn cancel_hardware_files(&self) {
        self.hardware_files_stop.store(true, std::sync::atomic::Ordering::Release);
    }

    #[cfg(test)]
    pub fn is_hardware_files_cancelled(&self) -> bool {
        self.hardware_files_stop.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Checks whether the previous two launches crashed during model load and falls back if so.
    pub fn check_prior_crashes(&self) {
        if self.load_mark.starts_ended_by_loading() > 1 {
            self.cached.leave_card();
        }
    }

    /// RAII guard recording this PID while a speech model loads.
    pub fn loading_guard(&self) -> LoadMarkGuard<'_> {
        self.load_mark.loading()
    }

    /// Try the card anew at the next start.
    pub fn forget_trial(&self) {
        self.cached.forget_trial();
    }

    /// Quitting while a model loads isn't a crash.
    pub fn clear_load_marks(&self) {
        self.load_mark.clear();
        clear_active_starting_marks();
    }

    /// Returns the remembered profile (with fresh Intel NPU fields) without running any trial.
    pub fn peek_profile(&self) -> Option<CoreHardwareProfile> {
        self.cached.peek().map(|p| engine_to_core_profile(&p))
    }

    /// Returns the remembered or freshly probed profile and activates the chosen card/runtime.
    pub fn detect_profile(&self) -> CoreHardwareProfile {
        let profile = self.cached.detect();
        use_card(Some(&profile), Some(&self.models_dir));
        engine_to_core_profile(&profile)
    }

    /// Prepares the chosen card's environment variables and HIP runtime if already known.
    pub fn apply_known_card(&self) {
        if let Some(profile) = self.cached.peek() {
            use_card(Some(&profile), Some(&self.models_dir));
        }
    }

    /// Runs a trial specifically against the downloaded AMD runtime and remembers the result.
    pub fn remember_and_use_amds_runtime(&self) -> CoreHardwareProfile {
        let profile = run_amd_installed_trial(&self.models_dir);
        self.cached.remember(Some(&profile));
        use_card(Some(&profile), Some(&self.models_dir));
        let full = self.cached.peek().unwrap_or(profile);
        engine_to_core_profile(&full)
    }

    /// Removes AMD or OpenVINO runtimes that the active hardware no longer needs.
    pub fn delete_unneeded_runtimes(&self, openvino_needed: bool) {
        let hw = self.cached.peek();
        delete_unneeded_amds_runtime(&self.models_dir, hw.as_ref());
        let loaded = crate::openvino_bridge::is_runtime_loaded();
        if let Err(err) = delete_unneeded_openvino(&self.models_dir, openvino_needed, loaded) {
            log::warn!("Couldn't clean up the unused OpenVINO files: {err}");
        }
    }

    /// Creates the background hardware files coordinator for AMD runtime and OpenVINO wheel downloads.
    pub fn hardware_files(self: &Arc<Self>, on_ready: impl Fn() + Send + Sync + 'static) -> Arc<HardwareFiles> {
        let det_peek = Arc::clone(self);
        let det_tried = Arc::clone(self);
        let det_use = Arc::clone(self);
        let models_for_ov = self.models_dir.clone();
        let models_for_has_ov = self.models_dir.clone();
        let config_for_ov = Arc::clone(&self.config);
        let stop_ov = Arc::clone(&self.hardware_files_stop);

        Arc::new(HardwareFiles::new(HardwareFilesHooks {
            models_dir: self.models_dir.clone(),
            peek_hardware: Box::new(move || det_peek.cached.peek()),
            tried_amds_runtime: Box::new(move || det_tried.cached.tried_amds_runtime()),
            radeon_here: Box::new(radeon_here),
            remember_and_use_amds_runtime: Box::new(move || {
                let _ = det_use.remember_and_use_amds_runtime();
            }),
            http_client: Box::new(|| Box::new(WinHttpClient)),
            amd_spec: AmdRuntimeSpec::pinned(),
            fetch_openvino: Box::new(move |hw| fetch_openvino_once(&config_for_ov, &models_for_ov, hw, &stop_ov)),
            has_openvino: Box::new(move || installed_dll(&models_for_has_ov).is_some()),
            on_ready: Box::new(on_ready),
            sleep: Box::new(default_sleep),
        }))
    }
}

fn runs_best_on_openvino(config: &Config, models_dir: &Path, hw: &EngineHardwareProfile) -> bool {
    let settings = config.read(skryb_core::settings::Settings::from_config);
    if !settings.engine.is_empty() && settings.engine != "auto" {
        return settings.engine.starts_with("openvino");
    }
    let Some(model) = skryb_core::models::Model::find(&settings.model_size) else {
        return false;
    };
    let core_hw = engine_to_core_profile(hw);
    let mut descriptors = crate::engines::descriptors_here(models_dir);
    for desc in &mut descriptors {
        if desc.id.is_openvino() {
            desc.available = true;
        }
    }
    skryb_core::models::rank_engines(model, &core_hw, &descriptors).first().is_some_and(|c| c.id.is_openvino())
}

fn selected_runs_only_on_openvino(config: &Config, models_dir: &Path, hw: &EngineHardwareProfile) -> bool {
    let settings = config.read(skryb_core::settings::Settings::from_config);
    let Some(model) = skryb_core::models::Model::find(&settings.model_size) else {
        return false;
    };
    // The one that is preset in setup may never be downloaded, and one that is brings OpenVINO itself.
    if !model.is_installed(models_dir) {
        return false;
    }
    let core_hw = engine_to_core_profile(hw);
    let descriptors = crate::engines::descriptors_here(models_dir);
    skryb_core::models::runs_only_on_openvino(model, &core_hw, &descriptors)
}

fn fetch_openvino_once(
    config: &Config,
    models_dir: &Path,
    hw: &EngineHardwareProfile,
    stop: &AtomicBool,
) -> Option<Result<bool, FetchError>> {
    let needs_ov = (hw.has_npu && runs_best_on_openvino(config, models_dir, hw))
        || selected_runs_only_on_openvino(config, models_dir, hw);
    if !needs_ov || installed_dll(models_dir).is_some() {
        return None;
    }
    let web = match Web::new("skryb") {
        Ok(web) => Arc::new(web),
        Err(err) => return Some(Err(FetchError::Transient(err.to_string()))),
    };
    let job = match openvino_job(models_dir, web) {
        Ok(job) => job,
        Err(err) => return Some(Err(FetchError::Damaged(err.to_string()))),
    };
    if job.is_done() {
        return Some(Ok(false));
    }
    match job.run(&|_, _| {}, &|| stop.load(std::sync::atomic::Ordering::Acquire)) {
        Ok(()) => Some(Ok(true)),
        Err(skryb_download::Failure::Stopped) => Some(Ok(false)),
        Err(skryb_download::Failure::Web(err)) => Some(Err(FetchError::Offline(err.to_string()))),
        Err(skryb_download::Failure::Unfit(why)) if !why.contains("still using Skryb's files") => {
            Some(Err(FetchError::Damaged(why)))
        }
        Err(err) => Some(Err(FetchError::Transient(err.to_string()))),
    }
}

/// Whether this CPU supports the native CPU diarizer (`nd_cpu_*.dll`).
pub fn has_cpu_diarizer() -> bool {
    native_cpu_dll("nd").is_some()
}

/// Direct probe of the PC's graphics card without touching config (for `--doctor`).
pub fn probe_for_doctor(models_dir: &Path) -> CoreHardwareProfile {
    let mut profile = run_isolated_trial(None, models_dir);
    profile.npu = tuned_intel_npu();
    profile.has_npu = has_intel_npu();
    engine_to_core_profile(&profile)
}

fn run_isolated_trial(after: Option<HipRuntimeSource>, models_dir: &Path) -> EngineHardwareProfile {
    let runtimes: Vec<HipRuntimeSource> = hip_runtimes(Some(models_dir)).into_iter().map(|(k, _)| k).collect();
    let current_env: HashMap<String, String> = std::env::vars().collect();
    let models_dir_owned = models_dir.to_path_buf();
    let models_dir_fb = models_dir.to_path_buf();

    let mut runner = |runtime: Option<HipRuntimeSource>, env: &HashMap<String, String>| {
        let mut args = vec![TRY_CARD.to_owned()];
        if let Some(rt) = runtime {
            args.push(RUNTIME_FLAG.to_owned());
            args.push(rt.as_str().to_owned());
        }
        args.push(MODELS_DIR_FLAG.to_owned());
        args.push(models_dir_owned.to_string_lossy().into_owned());
        run_child_process(&Place::here().own_program(), &args, env, Duration::from_secs_f64(CHILD_TIMEOUT_SECONDS))
    };
    let mut fallback = |runtime: Option<HipRuntimeSource>| native_card(runtime, Some(&models_dir_fb));
    let mut ctx = TrialContext {
        runtimes,
        current_env,
        radeon_name: radeon_here(),
        run_trial: &mut runner,
        fallback_in_process: &mut fallback,
    };
    checked_card_with(after, &mut ctx)
}

fn run_amd_installed_trial(models_dir: &Path) -> EngineHardwareProfile {
    let runtimes: Vec<HipRuntimeSource> = hip_runtimes(Some(models_dir)).into_iter().map(|(k, _)| k).collect();
    let current_env: HashMap<String, String> = std::env::vars().collect();
    let models_dir_owned = models_dir.to_path_buf();
    let models_dir_fb = models_dir.to_path_buf();

    let mut runner = |runtime: Option<HipRuntimeSource>, env: &HashMap<String, String>| {
        let mut args = vec![TRY_CARD.to_owned()];
        if let Some(rt) = runtime {
            args.push(RUNTIME_FLAG.to_owned());
            args.push(rt.as_str().to_owned());
        }
        args.push(MODELS_DIR_FLAG.to_owned());
        args.push(models_dir_owned.to_string_lossy().into_owned());
        run_child_process(&Place::here().own_program(), &args, env, Duration::from_secs_f64(CHILD_TIMEOUT_SECONDS))
    };
    let mut fallback = |runtime: Option<HipRuntimeSource>| native_card(runtime, Some(&models_dir_fb));
    let mut ctx = TrialContext {
        runtimes,
        current_env,
        radeon_name: radeon_here(),
        run_trial: &mut runner,
        fallback_in_process: &mut fallback,
    };
    card_with_amds_runtime_with(&mut ctx)
}

/// Child-process entry point for `--try-card [--runtime <driver|installed>] [--models-dir <path>]`.
pub fn try_card() {
    let args: Vec<String> = std::env::args().skip(2).collect();
    let mut runtime: Option<HipRuntimeSource> = None;
    let mut models_dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == RUNTIME_FLAG && i + 1 < args.len() {
            runtime = HipRuntimeSource::parse(&args[i + 1]);
            i += 2;
        } else if args[i] == MODELS_DIR_FLAG && i + 1 < args.len() {
            models_dir = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }
    let models_ref = models_dir.as_deref();
    let lines =
        try_card_lines(runtime, |rt| native_card(rt, models_ref), |cuda| run_native_self_checks(cuda, models_ref));
    for line in lines {
        println!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_roundtrips_between_engine_and_core_types() {
        let engine_profile = EngineHardwareProfile {
            kind: EngineHardwareKind::AmdRocm,
            device_name: "AMD Radeon RX 9060 XT".into(),
            gfx_arch: Some("gfx1200".into()),
            npu: Some("FD3E".into()),
            has_npu: true,
            problem: None,
            hip_runtime: Some("driver".into()),
            hip_device: Some("0".into()),
        };
        let core_profile = engine_to_core_profile(&engine_profile);
        assert_eq!(core_profile.kind, CoreHardwareKind::Amd);
        assert_eq!(core_profile.npu.as_deref(), Some("FD3E"));
        assert!(core_profile.has_npu);
        assert_eq!(core_to_engine_profile(&core_profile), engine_profile);
    }

    #[test]
    fn openvino_is_not_fetched_for_a_model_that_was_never_downloaded() {
        use skryb_core::models::{Engine, EngineDescriptor, Model, SMALLEST_MODEL};

        let home = crate::testing::home("openvino-for-nothing");
        let (paths, now) = (skryb_core::paths::Paths::at(&home), skryb_core::time::Stamp::now());
        let core = skryb_core::Core::open(paths, "test", now, &crate::ENGINES).unwrap();
        core.config.set("transcription.model_size", SMALLEST_MODEL);
        let (model, models_dir) = (Model::find(SMALLEST_MODEL).unwrap(), core.paths.models());
        let processor = EngineHardwareProfile {
            kind: EngineHardwareKind::Cpu,
            device_name: "An old processor".into(),
            gfx_arch: None,
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        };
        // As on a processor that is too old for Skryb's own engines.
        crate::engines::TEST_ENGINES.set(Some(vec![EngineDescriptor {
            available: false,
            comes_along: true,
            ..Engine::OpenvinoParakeet.descriptor()
        }]));

        assert!(!selected_runs_only_on_openvino(&core.config, &models_dir, &processor));
        let folder = models_dir.join(format!("models--{}", model.repo.replace('/', "--")));
        let snapshot = folder.join("snapshots").join(model.revision);
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(folder.join("refs")).unwrap();
        std::fs::write(folder.join("refs").join("main"), model.revision).unwrap();
        for file in ["config.json", model.weights] {
            std::fs::write(snapshot.join(if file.is_empty() { "model.safetensors" } else { file }), "{}").unwrap();
        }
        assert!(model.is_installed(&models_dir));
        assert!(selected_runs_only_on_openvino(&core.config, &models_dir, &processor));

        // A cancelled download of it takes what it brought of OpenVINO along.
        let core = Arc::new(core);
        let engines = crate::engines::Engines::new(Arc::clone(&core), Arc::new(crate::words::Words::new(&core.paths)));
        engines.set_test_hardware(engine_to_core_profile(&processor));
        let staged = models_dir.join("openvino").join("downloads").join("openvino.whl.part");
        std::fs::create_dir_all(staged.parent().unwrap()).unwrap();
        std::fs::write(&staged, "half").unwrap();
        engines.discard_comes_along(Model::find(skryb_core::models::NEMOTRON_STREAMING).unwrap());
        assert!(staged.exists(), "that one never needed it");
        engines.discard_comes_along(model);
        assert!(!staged.exists());
        let _ = std::fs::remove_dir_all(home);
    }
}
