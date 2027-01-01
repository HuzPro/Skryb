//! Driver-level GPU probing (NVIDIA `nvcuda.dll`, AMD `amdhip64_7.dll` with `amd_comgr` preload),
//! isolated child-process trial execution, discrete-over-iGPU preference, and `HIP_VISIBLE_DEVICES` management.

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::fs;
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use windows::Win32::System::Environment::SetEnvironmentVariableW;
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::core::{HSTRING, PCSTR, PCWSTR};

use crate::amd_runtime::still_to_come;
use crate::dll_lookup::{
    HipRuntimeSource, NATIVE_GPU_ARCHS, hip_runtimes, native_diarizer_dll, native_engine_dll, native_parakeet_dll,
    open_native_dll, system32_dir,
};

const COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const COMPUTE_CAPABILITY_MINOR: c_int = 76;
const HIP_ATTR_INTEGRATED: c_int = 16;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub const CHILD_TIMEOUT_SECONDS: f64 = 60.0;
pub const TRIAL_STARTED: &str = "started";
pub const TRIAL_PASSED: &str = "passed";
pub const TRIAL_WRONG: &str = "gave wrong answers";
pub const NO_MODEL_MARKER: &str = "cannot open";
pub const OURS_SUFFIX: &str = ",skryb";
pub const NO_CARDS: &str = "-1,skryb";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareKind {
    NvidiaCuda,
    AmdRocm,
    Cpu,
}

impl HardwareKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NvidiaCuda => "nvidia_cuda",
            Self::AmdRocm => "amd_rocm",
            Self::Cpu => "cpu",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "nvidia_cuda" => Some(Self::NvidiaCuda),
            "amd_rocm" => Some(Self::AmdRocm),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }
}

/// Hardware summary stored in config and used to choose speech engines.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub kind: HardwareKind,
    pub device_name: String,
    pub gfx_arch: Option<String>,
    #[serde(default)]
    pub npu: Option<String>,
    #[serde(default)]
    pub has_npu: bool,
    #[serde(default)]
    pub problem: Option<String>,
    #[serde(default)]
    pub hip_runtime: Option<String>,
    #[serde(default)]
    pub hip_device: Option<String>,
}

impl HardwareProfile {
    pub fn cpu(problem: Option<String>) -> Self {
        Self {
            kind: HardwareKind::Cpu,
            device_name: "CPU".to_owned(),
            gfx_arch: None,
            npu: None,
            has_npu: false,
            problem,
            hip_runtime: None,
            hip_device: None,
        }
    }
}

/// Returns a CPU fallback profile explaining why the graphics card is not used.
pub fn failed_card(name: &str, what_its_driver_did: &str) -> HardwareProfile {
    HardwareProfile::cpu(Some(format!(
        "Skryb isn't using your {name}, because its driver {what_its_driver_did} when Skryb tried it. \
         Update the driver, and Skryb will try again."
    )))
}

/// Whether `card` is not device `"0"` and therefore needs a second isolated trial with `HIP_VISIBLE_DEVICES`.
pub fn needs_a_new_process(card: &HardwareProfile) -> bool {
    !matches!(card.hip_device.as_deref(), None | Some("0"))
}

/// Sets an environment variable in the Win32 process block (`SetEnvironmentVariableW`) so loaded
/// native libraries see it without altering child-process env maps built separately.
pub fn tell_libraries(variable: &str, value: Option<&str>) {
    let var_w = HSTRING::from(variable);
    match value {
        Some(v) => {
            let val_w = HSTRING::from(v);
            let _ = unsafe { SetEnvironmentVariableW(PCWSTR(var_w.as_ptr()), PCWSTR(val_w.as_ptr())) };
        }
        None => {
            let _ = unsafe { SetEnvironmentVariableW(PCWSTR(var_w.as_ptr()), PCWSTR::null()) };
        }
    }
}

/// Hides or reveals graphics cards for GPU libraries via `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`,
/// preserving any user-supplied value that does not end with `,skryb`.
pub fn hide_cards(hidden: bool) {
    for var in ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"] {
        if hidden {
            tell_libraries(var, Some(NO_CARDS));
        } else if std::env::var(var).is_ok_and(|v| v.ends_with(OURS_SUFFIX)) {
            tell_libraries(var, None);
        }
    }
}

/// Configures the current process to use `hardware`'s chosen card and AMD HIP runtime (preloading `amd_comgr*.dll`
/// before `amdhip64_7.dll` for installed runtimes so non-ASCII profile paths resolve cleanly).
pub fn use_card(hardware: Option<&HardwareProfile>, models_dir: Option<&Path>) {
    let this_card = hardware.and_then(|h| h.hip_device.as_deref()).map(|d| format!("{d}{OURS_SUFFIX}"));
    let current_hip = std::env::var("HIP_VISIBLE_DEVICES").ok();
    if this_card.is_none() || current_hip.as_deref() != this_card.as_deref() {
        hide_cards(hardware.is_some_and(|h| h.problem.is_some()));
    }
    let Some(hw) = hardware else {
        return;
    };
    let Some(rt_name) = hw.hip_runtime.as_deref() else {
        return;
    };
    let Some(runtime) = HipRuntimeSource::parse(rt_name) else {
        return;
    };
    if let Some(card_env) = this_card.as_deref()
        && std::env::var_os("HIP_VISIBLE_DEVICES").is_none()
    {
        tell_libraries("HIP_VISIBLE_DEVICES", Some(card_env));
    }
    let _ = load_amd_runtime(runtime, models_dir);
    log::info!("AMD's runtime: the {} one, card {:?}", runtime.as_str(), hw.hip_device);
}

/// Queries the NVIDIA driver (`System32\nvcuda.dll`) for device 0's name and `sm_XX` compute capability.
pub fn nvidia_card() -> Option<HardwareProfile> {
    let path = system32_dir().join("nvcuda.dll");
    let module = unsafe { LoadLibraryW(&HSTRING::from(path.as_path())) }.ok()?;
    type CuInit = unsafe extern "C" fn(u32) -> c_int;
    type CuDeviceGet = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
    type CuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
    type CuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;

    let cu_init: CuInit = unsafe { std::mem::transmute(GetProcAddress(module, PCSTR(c"cuInit".as_ptr().cast()))?) };
    let cu_dev_get: CuDeviceGet =
        unsafe { std::mem::transmute(GetProcAddress(module, PCSTR(c"cuDeviceGet".as_ptr().cast()))?) };
    let cu_dev_name: CuDeviceGetName =
        unsafe { std::mem::transmute(GetProcAddress(module, PCSTR(c"cuDeviceGetName".as_ptr().cast()))?) };
    let cu_dev_attr: CuDeviceGetAttribute =
        unsafe { std::mem::transmute(GetProcAddress(module, PCSTR(c"cuDeviceGetAttribute".as_ptr().cast()))?) };

    let mut device: c_int = 0;
    let mut name_buf = [0u8; 256];
    if unsafe { cu_init(0) } != 0
        || unsafe { cu_dev_get(&mut device, 0) } != 0
        || unsafe { cu_dev_name(name_buf.as_mut_ptr().cast(), 256, device) } != 0
    {
        return None;
    }
    let mut major: c_int = 0;
    let mut minor: c_int = 0;
    unsafe {
        cu_dev_attr(&mut major, COMPUTE_CAPABILITY_MAJOR, device);
        cu_dev_attr(&mut minor, COMPUTE_CAPABILITY_MINOR, device);
    }
    let end = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
    let name = String::from_utf8_lossy(&name_buf[..end]).into_owned();
    Some(HardwareProfile {
        kind: HardwareKind::NvidiaCuda,
        device_name: name,
        gfx_arch: Some(format!("sm_{major}{minor}")),
        npu: None,
        has_npu: false,
        problem: None,
        hip_runtime: None,
        hip_device: None,
    })
}

/// Queries AMD's HIP runtime for the best supported Radeon card (discrete before integrated).
pub fn amd_card(runtime: Option<HipRuntimeSource>, models_dir: Option<&Path>) -> Option<HardwareProfile> {
    let runtime = runtime?;
    let module = load_amd_runtime(runtime, models_dir)?;
    type HipGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> c_int;
    type HipDeviceGetAttr = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
    type HipGetDeviceProps = unsafe extern "C" fn(*mut u8, c_int) -> c_int;

    let get_count: HipGetDeviceCount =
        unsafe { std::mem::transmute(GetProcAddress(module, PCSTR(c"hipGetDeviceCount".as_ptr().cast()))?) };
    let get_attr: HipDeviceGetAttr =
        unsafe { std::mem::transmute(GetProcAddress(module, PCSTR(c"hipDeviceGetAttribute".as_ptr().cast()))?) };
    let get_props: HipGetDeviceProps =
        unsafe { std::mem::transmute(GetProcAddress(module, PCSTR(c"hipGetDevicePropertiesR0600".as_ptr().cast()))?) };

    let mut count: c_int = 0;
    if unsafe { get_count(&mut count) } != 0 || count <= 0 {
        return None;
    }
    let users_list = std::env::var_os("HIP_VISIBLE_DEVICES").is_some();
    let total = if users_list { 1 } else { count as usize };
    let mut devices = Vec::with_capacity(total);
    for dev in 0..total {
        let mut integrated: c_int = 0;
        if unsafe { get_attr(&mut integrated, HIP_ATTR_INTEGRATED, dev as c_int) } != 0 {
            integrated = 0;
        }
        let mut props_aligned = vec![0u64; 512];
        if unsafe { get_props(props_aligned.as_mut_ptr().cast::<u8>(), dev as c_int) } != 0 {
            continue;
        }
        let props = unsafe { std::slice::from_raw_parts(props_aligned.as_ptr().cast::<u8>(), 4096) };
        let (name, chip) = parse_hip_properties(props);
        devices.push(AmdDeviceInfo { index: dev, name, chip, integrated: integrated != 0 });
    }
    select_amd_card(&devices, runtime, users_list)
}

/// Parses `(device_name, gfx_arch)` from a raw `hipDeviceProp_tR0600` struct buffer.
pub fn parse_hip_properties(props: &[u8]) -> (String, String) {
    let name_end = props.iter().position(|&b| b == 0).unwrap_or(props.len().min(256));
    let name = String::from_utf8_lossy(&props[..name_end]).into_owned();
    let chip = props
        .windows(3)
        .position(|w| w == b"gfx")
        .map(|pos| {
            let tail = &props[pos..];
            let end = tail.iter().position(|&b| b == 0 || b == b':').unwrap_or(tail.len());
            String::from_utf8_lossy(&tail[..end]).into_owned()
        })
        .unwrap_or_default();
    (name, chip)
}

/// Raw AMD device descriptor used by [`select_amd_card`].
#[derive(Clone, Debug)]
pub struct AmdDeviceInfo {
    pub index: usize,
    pub name: String,
    pub chip: String,
    pub integrated: bool,
}

/// Picks the first supported AMD device, ordering discrete cards before integrated GPUs unless
/// the user explicitly set `HIP_VISIBLE_DEVICES`.
pub fn select_amd_card(
    devices: &[AmdDeviceInfo],
    runtime: HipRuntimeSource,
    users_list: bool,
) -> Option<HardwareProfile> {
    let mut ordered: Vec<&AmdDeviceInfo> =
        if users_list { devices.iter().take(1).collect() } else { devices.iter().collect() };
    ordered.sort_by_key(|d| d.integrated);
    for dev in ordered {
        if NATIVE_GPU_ARCHS.contains(&dev.chip.as_str()) {
            return Some(HardwareProfile {
                kind: HardwareKind::AmdRocm,
                device_name: dev.name.clone(),
                gfx_arch: Some(dev.chip.clone()),
                npu: None,
                has_npu: false,
                problem: None,
                hip_runtime: Some(runtime.as_str().to_owned()),
                hip_device: (!users_list).then(|| dev.index.to_string()),
            });
        }
    }
    None
}

/// Returns the first supported NVIDIA or AMD card found directly in this process.
pub fn native_card(runtime: Option<HipRuntimeSource>, models_dir: Option<&Path>) -> Option<HardwareProfile> {
    if let Some(nv) = nvidia_card()
        && nv.gfx_arch.as_deref().is_some_and(|a| NATIVE_GPU_ARCHS.contains(&a))
    {
        return Some(nv);
    }
    amd_card(runtime, models_dir).filter(|c| c.gfx_arch.as_deref().is_some_and(|a| NATIVE_GPU_ARCHS.contains(&a)))
}

fn load_amd_runtime(
    runtime: HipRuntimeSource,
    models_dir: Option<&Path>,
) -> Option<windows::Win32::Foundation::HMODULE> {
    let path = hip_runtimes(models_dir).into_iter().find(|(k, _)| *k == runtime)?.1;
    if runtime == HipRuntimeSource::Installed
        && let Some(dir) = path.parent()
        && let Ok(entries) = fs::read_dir(dir)
    {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("amd_comgr") && n.ends_with(".dll"))
            {
                let _ = unsafe { LoadLibraryW(&HSTRING::from(p.as_path())) };
            }
        }
    }
    unsafe { LoadLibraryW(&HSTRING::from(path.as_path())) }.ok()
}

/// Runs native engine self-checks (`npk_load`, `qasr_load`, `nd_load` with `"no model"`) and returns
/// any error messages that did NOT reach `"cannot open"`.
pub fn run_native_self_checks(cuda: bool, models_dir: Option<&Path>) -> Vec<String> {
    let extra_hip = models_dir.map(crate::dll_lookup::downloaded_hip_folder);
    let mut failures = Vec::new();

    for (dll_opt, symbol, is_diar) in [
        (native_parakeet_dll(cuda), c"npk_load", false),
        (native_engine_dll(cuda), c"qasr_load", false),
        (native_diarizer_dll(cuda), c"nd_load", true),
    ] {
        let Some(dll) = dll_opt else { continue };
        let why = probe_engine_dll(&dll, symbol, is_diar, extra_hip.as_deref());
        if !why.contains(NO_MODEL_MARKER) {
            failures.push(why);
        }
    }
    failures
}

fn probe_engine_dll(dll: &Path, symbol: &CStr, is_diar: bool, extra_hip: Option<&Path>) -> String {
    let module = match open_native_dll(dll, extra_hip) {
        Ok(m) => m,
        Err(err) => return err.message,
    };
    let Some(proc) = (unsafe { GetProcAddress(module, PCSTR(symbol.as_ptr().cast())) }) else {
        return format!("missing symbol {}", symbol.to_string_lossy());
    };
    let mut err = [0u8; 1024];
    if is_diar {
        type NdLoad = unsafe extern "C" fn(
            *const c_char,
            *const *const c_char,
            *const u64,
            c_int,
            c_int,
            *mut c_char,
            c_int,
        ) -> *mut c_void;
        let call: NdLoad = unsafe { std::mem::transmute(proc) };
        let name = c"none".as_ptr();
        let size = 0u64;
        let _ = unsafe { call(c"no model".as_ptr(), &name, &size, 1, 1, err.as_mut_ptr().cast(), 1024) };
    } else {
        type BasicLoad = unsafe extern "C" fn(*const c_char, *mut c_char, c_int) -> *mut c_void;
        let call: BasicLoad = unsafe { std::mem::transmute(proc) };
        let _ = unsafe { call(c"no model".as_ptr(), err.as_mut_ptr().cast(), 1024) };
    }
    let end = err.iter().position(|&b| b == 0).unwrap_or(err.len());
    String::from_utf8_lossy(&err[..end]).into_owned()
}

/// Executes the child-process side of a card trial and returns the lines to print.
pub fn try_card_lines<F>(
    runtime: Option<HipRuntimeSource>,
    find_card: impl FnOnce(Option<HipRuntimeSource>) -> Option<HardwareProfile>,
    self_check: F,
) -> Vec<String>
where
    F: FnOnce(bool) -> Vec<String>,
{
    let mut lines = vec![TRIAL_STARTED.to_owned()];
    let card = find_card(runtime);
    if let Some(ref c) = card
        && let Ok(json) = serde_json::to_string(c)
    {
        lines.push(json);
    }
    let wrong = match &card {
        Some(c) if !needs_a_new_process(c) => self_check(c.kind == HardwareKind::NvidiaCuda),
        _ => Vec::new(),
    };
    for msg in &wrong {
        lines.push(msg.escape_default().to_string());
    }
    lines.push(if wrong.is_empty() { TRIAL_PASSED } else { TRIAL_WRONG }.to_owned());
    lines
}

/// Outcome of running an isolated trial child process (`(stdout_stderr_lines, exit_code_or_none_on_timeout)`).
pub type TrialOutput = (Vec<String>, Option<i32>);

/// Spawns a child process with `CREATE_NO_WINDOW`, redirecting stdout/stderr to a temp file so large
/// driver logs never deadlock pipes, and bounds post-kill wait to 1 second on timeout.
pub fn run_child_process(exe: &Path, args: &[String], env: &HashMap<String, String>, timeout: Duration) -> TrialOutput {
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TRIAL_LOG_SEQ: AtomicUsize = AtomicUsize::new(0);
    let seq = TRIAL_LOG_SEQ.fetch_add(1, Ordering::Relaxed);
    let log_path = std::env::temp_dir().join(format!("skryb-card-trial-{}-{seq}.log", std::process::id()));
    let log_file = match fs::OpenOptions::new().create(true).truncate(true).read(true).write(true).open(&log_path) {
        Ok(f) => f,
        Err(err) => return (vec![err.to_string()], None),
    };
    let (stdout_file, stderr_file) = match (log_file.try_clone(), log_file.try_clone()) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            drop(log_file);
            let _ = fs::remove_file(&log_path);
            return (vec![e.to_string()], None);
        }
    };

    let mut cmd = Command::new(exe);
    cmd.args(args)
        .env_clear()
        .envs(env)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .creation_flags(CREATE_NO_WINDOW);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            drop(log_file);
            let _ = fs::remove_file(&log_path);
            return (vec![err.to_string()], None);
        }
    };
    let deadline = Instant::now() + timeout;
    let code = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let kill_deadline = Instant::now() + Duration::from_secs(1);
                    while Instant::now() < kill_deadline {
                        if child.try_wait().ok().flatten().is_some() {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    break None;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => break None,
        }
    };
    let mut log_file = log_file;
    let mut output = String::new();
    let _ = log_file.seek(SeekFrom::Start(0));
    let _ = log_file.read_to_string(&mut output);
    drop(log_file);
    let _ = fs::remove_file(&log_path);
    (output.lines().map(str::to_owned).collect(), code)
}

pub type TrialRunnerFn<'a> = &'a mut dyn FnMut(Option<HipRuntimeSource>, &HashMap<String, String>) -> TrialOutput;
pub type FallbackProbeFn<'a> = &'a mut dyn FnMut(Option<HipRuntimeSource>) -> Option<HardwareProfile>;

/// Injectable environment for running the full multi-runtime trial state machine.
pub struct TrialContext<'a> {
    pub runtimes: Vec<HipRuntimeSource>,
    pub current_env: HashMap<String, String>,
    pub radeon_name: Option<String>,
    pub run_trial: TrialRunnerFn<'a>,
    pub fallback_in_process: FallbackProbeFn<'a>,
}

/// Runs the card trial across available HIP runtimes (skipping up through `after` when given).
pub fn checked_card_with(after: Option<HipRuntimeSource>, ctx: &mut TrialContext<'_>) -> HardwareProfile {
    let to_try: Vec<Option<HipRuntimeSource>> = match after {
        Some(prev) => match ctx.runtimes.iter().position(|&r| r == prev) {
            Some(idx) => ctx.runtimes[idx + 1..].iter().copied().map(Some).collect(),
            None => ctx.runtimes.iter().copied().map(Some).collect(),
        },
        None => {
            if ctx.runtimes.is_empty() {
                vec![None]
            } else {
                ctx.runtimes.iter().copied().map(Some).collect()
            }
        }
    };
    first_that_passes(&to_try, ctx)
}

/// Runs a trial with only the downloaded `"installed"` AMD runtime.
pub fn card_with_amds_runtime_with(ctx: &mut TrialContext<'_>) -> HardwareProfile {
    first_that_passes(&[Some(HipRuntimeSource::Installed)], ctx)
}

fn first_that_passes(runtimes: &[Option<HipRuntimeSource>], ctx: &mut TrialContext<'_>) -> HardwareProfile {
    let mut card: Option<HardwareProfile> = None;
    let mut trouble: Option<String> = None;

    for &runtime in runtimes {
        let (found, err) = run_one_trial(runtime, ctx);
        card = found;
        trouble = err;
        if let Some(ref c) = card
            && (trouble.is_none() || c.kind == HardwareKind::NvidiaCuda)
        {
            break;
        }
    }

    let another_copy_comes = !ctx.runtimes.contains(&HipRuntimeSource::Installed);
    if let Some(ref c) = card
        && (trouble.is_none()
            || (trouble.as_deref() == Some(TRIAL_WRONG) && (c.kind == HardwareKind::NvidiaCuda || !another_copy_comes)))
    {
        return c.clone();
    }
    if let Some(why) = trouble {
        let name = card.as_ref().map_or("graphics card", |c| c.device_name.as_str());
        return failed_card(name, &why);
    }
    match ctx.radeon_name.as_deref() {
        None => HardwareProfile::cpu(None),
        Some(radeon) if another_copy_comes => HardwareProfile::cpu(Some(still_to_come(radeon))),
        Some(radeon) => failed_card(radeon, "was too old"),
    }
}

fn run_one_trial(
    runtime: Option<HipRuntimeSource>,
    ctx: &mut TrialContext<'_>,
) -> (Option<HardwareProfile>, Option<String>) {
    // Strip Skryb-generated `,skryb` lists from the trial env while keeping any user-specified value.
    let base_env: HashMap<String, String> = ctx
        .current_env
        .iter()
        .filter(|(_, v)| !v.ends_with(OURS_SUFFIX))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    let (mut said, mut ended) = (ctx.run_trial)(runtime, &base_env);
    if !said.iter().any(|l| l == TRIAL_STARTED) {
        log::warn!("Could not try the graphics card in a process of its own: {}", said.join(" "));
        return ((ctx.fallback_in_process)(runtime), None);
    }

    let card: Option<HardwareProfile> =
        said.iter().find(|l| l.starts_with('{')).and_then(|l| serde_json::from_str::<HardwareProfile>(l).ok());

    if let Some(ref c) = card
        && needs_a_new_process(c)
        && let Some(ref dev) = c.hip_device
    {
        let mut second_env = base_env;
        second_env.insert("HIP_VISIBLE_DEVICES".to_owned(), dev.clone());
        let (s2, e2) = (ctx.run_trial)(runtime, &second_env);
        said = s2;
        ended = e2;
    }

    if said.iter().any(|l| l == TRIAL_PASSED) {
        return (card, None);
    }
    let trouble = if said.iter().any(|l| l == TRIAL_WRONG) {
        TRIAL_WRONG
    } else if ended.is_none() {
        "stopped responding"
    } else {
        "crashed"
    };
    (card, Some(trouble.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rx_7600(runtime: &str, dev: &str) -> HardwareProfile {
        HardwareProfile {
            kind: HardwareKind::AmdRocm,
            device_name: "AMD Radeon RX 7600".into(),
            gfx_arch: Some("gfx1102".into()),
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: Some(runtime.into()),
            hip_device: Some(dev.into()),
        }
    }

    fn rtx_3060() -> HardwareProfile {
        HardwareProfile {
            kind: HardwareKind::NvidiaCuda,
            device_name: "NVIDIA GeForce RTX 3060".into(),
            gfx_arch: Some("sm_86".into()),
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        }
    }

    #[test]
    fn amd_selection_prefers_discrete_card_strips_xnack_and_respects_user_hip_visible_devices() {
        let mut props = vec![0u8; 4096];
        props[..21].copy_from_slice(b"AMD Radeon RX 5700 XT");
        props[1160..1174].copy_from_slice(b"gfx1010:xnack-");
        assert_eq!(parse_hip_properties(&props), ("AMD Radeon RX 5700 XT".into(), "gfx1010".into()));

        let built_in = AmdDeviceInfo {
            index: 0,
            name: "AMD Radeon 780M Graphics".into(),
            chip: "gfx1103".into(),
            integrated: true,
        };
        let discrete = AmdDeviceInfo {
            index: 1,
            name: "AMD Radeon RX 7600M XT".into(),
            chip: "gfx1102".into(),
            integrated: false,
        };
        let unsupported =
            AmdDeviceInfo { index: 0, name: "AMD Radeon RX 580".into(), chip: "gfx803".into(), integrated: false };

        let pick = select_amd_card(&[built_in.clone(), discrete.clone()], HipRuntimeSource::Driver, false).unwrap();
        assert_eq!((pick.device_name.as_str(), pick.hip_device.as_deref()), ("AMD Radeon RX 7600M XT", Some("1")));

        // User HIP_VISIBLE_DEVICES picks device 0 with hip_device=None.
        let pick_user = select_amd_card(&[built_in.clone(), discrete], HipRuntimeSource::Driver, true).unwrap();
        assert_eq!(
            (pick_user.device_name.as_str(), pick_user.hip_device.as_deref()),
            ("AMD Radeon 780M Graphics", None)
        );

        // Supported iGPU beats unsupported discrete card.
        let igpu = AmdDeviceInfo {
            index: 1,
            name: "AMD Radeon 890M Graphics".into(),
            chip: "gfx1150".into(),
            integrated: true,
        };
        let pick2 = select_amd_card(&[unsupported, igpu], HipRuntimeSource::Driver, false).unwrap();
        assert_eq!((pick2.gfx_arch.as_deref(), pick2.hip_device.as_deref()), (Some("gfx1150"), Some("1")));
    }

    #[test]
    fn trials_fall_back_from_driver_to_installed_and_re_run_nonzero_hip_device() {
        let mut held: Vec<(Option<HipRuntimeSource>, Option<String>)> = Vec::new();
        let card_driver = rx_7600("driver", "0");
        let card_inst = rx_7600("installed", "0");
        let d_json = serde_json::to_string(&card_driver).unwrap();
        let i_json = serde_json::to_string(&card_inst).unwrap();

        let mut runner = |rt: Option<HipRuntimeSource>, env: &HashMap<String, String>| -> TrialOutput {
            held.push((rt, env.get("HIP_VISIBLE_DEVICES").cloned()));
            match rt {
                Some(HipRuntimeSource::Driver) => (vec!["started".into(), d_json.clone()], Some(0xC0000005u32 as i32)),
                Some(HipRuntimeSource::Installed) => (vec!["started".into(), i_json.clone(), "passed".into()], Some(0)),
                None => (vec!["started".into(), "passed".into()], Some(0)),
            }
        };
        let mut fb = |_| None;
        let mut ctx = TrialContext {
            runtimes: vec![HipRuntimeSource::Driver, HipRuntimeSource::Installed],
            current_env: HashMap::from([("HIP_VISIBLE_DEVICES".into(), "1,skryb".into())]),
            radeon_name: None,
            run_trial: &mut runner,
            fallback_in_process: &mut fb,
        };
        let got = checked_card_with(None, &mut ctx);
        assert_eq!(got, card_inst);
        assert_eq!(held, vec![(Some(HipRuntimeSource::Driver), None), (Some(HipRuntimeSource::Installed), None)]);

        // Non-zero hip_device runs a second isolated trial with HIP_VISIBLE_DEVICES=1.
        let mut held2 = Vec::new();
        let second = rx_7600("driver", "1");
        let s_json = serde_json::to_string(&second).unwrap();
        let mut runner2 = |rt: Option<HipRuntimeSource>, env: &HashMap<String, String>| -> TrialOutput {
            held2.push((rt, env.get("HIP_VISIBLE_DEVICES").cloned()));
            (vec!["started".into(), s_json.clone(), "passed".into()], Some(0))
        };
        let mut ctx2 = TrialContext {
            runtimes: vec![HipRuntimeSource::Driver],
            current_env: HashMap::new(),
            radeon_name: None,
            run_trial: &mut runner2,
            fallback_in_process: &mut fb,
        };
        assert_eq!(checked_card_with(None, &mut ctx2), second);
        assert_eq!(
            held2,
            vec![(Some(HipRuntimeSource::Driver), None), (Some(HipRuntimeSource::Driver), Some("1".into()))]
        );
    }

    #[test]
    fn nvidia_tried_once_and_radeon_without_installed_runtime_reports_44_mb_message() {
        let mut count = 0;
        let nv = rtx_3060();
        let nv_json = serde_json::to_string(&nv).unwrap();
        let mut runner = |_rt: Option<HipRuntimeSource>, _env: &HashMap<String, String>| -> TrialOutput {
            count += 1;
            (vec!["started".into(), nv_json.clone(), "gave wrong answers".into()], Some(1))
        };
        let mut fb = |_| None;
        let mut ctx = TrialContext {
            runtimes: vec![HipRuntimeSource::Driver, HipRuntimeSource::Installed],
            current_env: HashMap::new(),
            radeon_name: None,
            run_trial: &mut runner,
            fallback_in_process: &mut fb,
        };
        assert_eq!(checked_card_with(None, &mut ctx).kind, HardwareKind::NvidiaCuda);
        assert_eq!(count, 1);

        // Radeon present in Windows, no installed runtime yet -> 44 MB waiting message.
        let mut runner_none = |_: Option<HipRuntimeSource>, _: &HashMap<String, String>| {
            (vec!["started".into(), "passed".into()], Some(0))
        };
        let mut ctx_wait = TrialContext {
            runtimes: vec![],
            current_env: HashMap::new(),
            radeon_name: Some("AMD Radeon RX 6600".into()),
            run_trial: &mut runner_none,
            fallback_in_process: &mut fb,
        };
        let waiting = checked_card_with(None, &mut ctx_wait);
        assert_eq!(waiting.kind, HardwareKind::Cpu);
        assert_eq!(
            waiting.problem.as_deref(),
            Some("Skryb needs another 44 MB to use your AMD Radeon RX 6600, and gets them when you're online.")
        );

        // With installed runtime already present and still not found -> driver too old.
        let mut ctx_old = TrialContext {
            runtimes: vec![HipRuntimeSource::Installed],
            current_env: HashMap::new(),
            radeon_name: Some("AMD Radeon RX 6600".into()),
            run_trial: &mut runner_none,
            fallback_in_process: &mut fb,
        };
        let old = checked_card_with(None, &mut ctx_old);
        assert!(old.problem.unwrap().contains("driver was too old"));
    }

    #[test]
    fn try_card_lines_emits_started_card_json_and_passed_or_wrong() {
        let card = rx_7600("driver", "0");
        let lines =
            try_card_lines(Some(HipRuntimeSource::Driver), |_| Some(card.clone()), |_| vec!["bad attention".into()]);
        assert_eq!(lines[0], "started");
        assert_eq!(serde_json::from_str::<HardwareProfile>(&lines[1]).unwrap(), card);
        assert_eq!(lines.last().unwrap(), "gave wrong answers");

        // Non-zero hip_device skips self-checks in first child.
        let card1 = rx_7600("driver", "1");
        let lines1 = try_card_lines(Some(HipRuntimeSource::Driver), |_| Some(card1), |_| panic!("should not run"));
        assert_eq!(lines1.last().unwrap(), "passed");
    }

    #[test]
    fn run_child_process_handles_large_output_without_pipe_deadlock() {
        let cmd = std::env::var_os("ComSpec")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("cmd.exe"));
        let env: HashMap<String, String> = std::env::vars().collect();
        // Write >20 KiB to stdout via cmd loop; piped stdout without draining would deadlock Windows' 4 KiB buffer.
        let args = vec![
            "/c".to_owned(),
            "for /L %i in (1,1,300) do @echo 0123456789012345678901234567890123456789012345678901234567890123456789"
                .to_owned(),
        ];
        let (lines, code) = run_child_process(&cmd, &args, &env, Duration::from_secs(10));
        assert_eq!(code, Some(0));
        assert_eq!(lines.len(), 300);
    }
}
