//! Intel device selection, 2-crash Intel GPU guard, portable 63-bit cache blob IDs, and CPU output verification.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::UNIX_EPOCH;

use crate::runtime::{OpenVinoRuntime, PropertyValue};
use crate::{OpenVinoError, Result};

pub const NPU: &str = "NPU";
pub const CPU: &str = "CPU";
const INTEL_VENDOR: &str = "0x8086";
const FEWEST_EXECUTION_UNITS: u32 = 48;
const FURTHEST_APART: f64 = 0.4;

static ACTIVE_MARKS: LazyLock<Mutex<HashSet<PathBuf>>> = LazyLock::new(Default::default);

/// Default NPU runtime properties keeping clock speed up across bursts and ahead of background work.
pub fn npu_config() -> BTreeMap<String, PropertyValue> {
    let mut cfg = BTreeMap::new();
    cfg.insert("NPU_TURBO".to_owned(), PropertyValue::from("YES"));
    cfg.insert("MODEL_PRIORITY".to_owned(), PropertyValue::from("HIGH"));
    cfg
}

/// Identifies Intel graphics devices worth using: discrete cards first, then capable integrated GPUs.
pub fn intel_graphics(runtime: &dyn OpenVinoRuntime) -> (Vec<String>, Vec<String>) {
    let mut cards = Vec::new();
    let mut built_in = Vec::new();
    let Ok(devices) = runtime.available_devices() else {
        return (cards, built_in);
    };
    for device in devices {
        if !device.starts_with("GPU") {
            continue;
        }
        if let Err(err) = classify_gpu(runtime, &device, &mut cards, &mut built_in) {
            log::warn!("Leaving {device} alone, its driver didn't answer: {err}");
        }
    }
    (cards, built_in)
}

fn classify_gpu(
    runtime: &dyn OpenVinoRuntime,
    device: &str,
    cards: &mut Vec<String>,
    built_in: &mut Vec<String>,
) -> Result<()> {
    let arch = runtime.get_device_property(device, "DEVICE_ARCHITECTURE")?;
    if !arch.contains(INTEL_VENDOR) {
        return Ok(());
    }
    let kind = runtime.get_device_property(device, "DEVICE_TYPE")?;
    if kind.contains("DISCRETE") {
        cards.push(device.to_owned());
        return Ok(());
    }
    let units: u32 = runtime
        .get_device_property(device, "GPU_EXECUTION_UNITS_COUNT")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);
    let has_matmul = runtime
        .get_device_property(device, "OPTIMIZATION_CAPABILITIES")
        .map(|s| s.contains("GPU_HW_MATMUL"))
        .unwrap_or(false);
    if units >= FEWEST_EXECUTION_UNITS || has_matmul {
        built_in.push(device.to_owned());
    }
    Ok(())
}

/// Preferred device order for Qwen3-ASR / Jais-ASR: discrete Intel GPU, NPU, integrated Intel GPU, CPU.
pub fn devices_best_first(runtime: &dyn OpenVinoRuntime) -> Vec<String> {
    let (cards, built_in) = intel_graphics(runtime);
    let available = runtime.available_devices().unwrap_or_default();
    let mut order = cards;
    if available.iter().any(|d| d == NPU) {
        order.push(NPU.to_owned());
    }
    order.extend(built_in);
    order.push(CPU.to_owned());
    order
}

/// Strips OpenVINO's device index suffix: `"GPU.1"` becomes `"GPU"`.
pub fn shown(device: &str) -> String {
    device.split('.').next().unwrap_or(device).to_owned()
}

/// User-facing name for an OpenVINO execution device.
pub fn called(device: &str) -> &'static str {
    match device {
        CPU => "processor",
        NPU => NPU,
        _ => "Intel graphics",
    }
}

/// RAII guard refusing an Intel GPU that crashed the process twice in a row on the same version and driver.
pub struct SurvivingGuard {
    marker: Option<PathBuf>,
}

impl SurvivingGuard {
    pub fn enter(device: &str, saved: &Path, app_version: &str, adapter_fingerprint: &str) -> Result<Self> {
        if !device.starts_with("GPU") {
            return Ok(Self { marker: None });
        }
        let unfinished = saved.with_extension("starting");
        let this_start = format!("Skryb {app_version}, {adapter_fingerprint}\n");
        if unfinished.is_file() {
            let content = fs::read_to_string(&unfinished).unwrap_or_default();
            if content.matches(&this_start).count() >= 2 {
                return Err(OpenVinoError::runtime("Skryb closed twice while starting on it."));
            }
        }
        if let Some(parent) = unfinished.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = OpenOptions::new().create(true).append(true).open(&unfinished)?;
        file.write_all(this_start.as_bytes())?;
        file.flush()?;
        if let Ok(mut marks) = ACTIVE_MARKS.lock() {
            marks.insert(unfinished.clone());
        }
        Ok(Self { marker: Some(unfinished) })
    }

    /// Leaves the `.starting` marker on disk (used in tests to simulate an abrupt process crash).
    pub fn abandon_as_crash(mut self) {
        if let Some(path) = self.marker.take()
            && let Ok(mut marks) = ACTIVE_MARKS.lock()
        {
            marks.remove(&path);
        }
    }
}

impl Drop for SurvivingGuard {
    fn drop(&mut self) {
        if let Some(path) = self.marker.take() {
            if let Ok(mut marks) = ACTIVE_MARKS.lock() {
                marks.remove(&path);
            }
            let _ = fs::remove_file(&path);
        }
    }
}

/// Clears in-flight `.starting` markers during graceful shutdown so quitting does not count as a crash.
pub fn clear_active_starting_marks() {
    if let Ok(mut marks) = ACTIVE_MARKS.lock() {
        for path in marks.drain() {
            let _ = fs::remove_file(&path);
        }
    }
}

/// Descriptor of post-read graph modifications included in the portable `CACHE_BLOB_ID` hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphVariant {
    None,
    Int(i64),
    Str(String),
    Cohere { version: i64, rows: i64, all_layers_count: Option<usize> },
}

impl GraphVariant {
    fn py_repr(&self) -> String {
        match self {
            Self::None => "None".to_owned(),
            Self::Int(n) => n.to_string(),
            Self::Str(s) => py_repr_str(s),
            Self::Cohere { version, rows, all_layers_count } => match all_layers_count {
                Some(n) => format!("({version}, {rows}, range(0, {n}))"),
                None => format!("({version}, {rows}, None)"),
            },
        }
    }
}

/// Computes the exact 56-bit (strictly `< 2^63`) BLAKE2b `CACHE_BLOB_ID` matching Python's `saved_as`.
pub fn cache_blob_id(
    graph_name: &str,
    weights_size: u64,
    weights_mtime_ns: u128,
    device: &str,
    changed: &GraphVariant,
    config: &BTreeMap<String, PropertyValue>,
) -> u64 {
    let items: Vec<String> = config
        .iter()
        .map(|(k, v)| {
            let val_repr = match v {
                PropertyValue::Str(s) => py_repr_str(s),
                PropertyValue::Int(n) => n.to_string(),
            };
            format!("({}, {val_repr})", py_repr_str(k))
        })
        .collect();
    let made_from = format!(
        "({}, {weights_size}, {weights_mtime_ns}, {}, {}, [{}])",
        py_repr_str(graph_name),
        py_repr_str(device),
        changed.py_repr(),
        items.join(", "),
    );
    let digest = blake2b_56(made_from.as_bytes());
    let mut padded = [0_u8; 8];
    padded[..7].copy_from_slice(&digest);
    u64::from_le_bytes(padded)
}

/// Builds OpenVINO cache options (`CACHE_DIR`, `CACHE_BLOB_ID`) and the expected `.blob` path.
pub fn saved_as(
    folder: &Path,
    graph: &Path,
    device: &str,
    config: &BTreeMap<String, PropertyValue>,
    changed: &GraphVariant,
) -> Result<(BTreeMap<String, PropertyValue>, PathBuf)> {
    let bin_path = graph.with_extension("bin");
    let meta = fs::metadata(&bin_path)?;
    let size = meta.len();
    let mtime_ns = file_mtime_ns(&bin_path)?;
    let graph_name = graph
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| OpenVinoError::Io(format!("Invalid graph file name: {}", graph.display())))?;
    let id = cache_blob_id(graph_name, size, mtime_ns, device, changed, config);
    let mut out = config.clone();
    out.insert("CACHE_DIR".to_owned(), PropertyValue::from(folder.to_string_lossy().into_owned()));
    out.insert("CACHE_BLOB_ID".to_owned(), PropertyValue::Int(id as i64));
    Ok((out, folder.join(format!("{id}.blob"))))
}

/// Returns whether the compiled blob in `saved` already passed CPU verification without recompilation since.
pub fn compared_before(saved: &Path) -> bool {
    let note = note_beside(saved);
    if !saved.is_file() || !note.is_file() {
        return false;
    }
    let Ok(mtime) = file_mtime_ns(saved) else {
        return false;
    };
    fs::read_to_string(&note).map(|s| s == mtime.to_string()).unwrap_or(false)
}

/// Verifies a compiled device output against the CPU once per compiled blob, caching success in `.compared`.
pub fn trusted<F, C>(saved: &Path, answer: F, on_cpu: C) -> Result<bool>
where
    F: FnOnce() -> Result<(Vec<f32>, Vec<usize>)>,
    C: FnOnce() -> Result<(Vec<f32>, Vec<usize>)>,
{
    if compared_before(saved) {
        return Ok(true);
    }
    let (answered, ans_shape) = answer()?;
    let (expected, exp_shape) = match on_cpu() {
        Ok(res) => res,
        Err(err) => {
            log::warn!("Could not compare {} with the CPU, checking finiteness only: {err}", saved.display());
            return Ok(answered.iter().all(|v| v.is_finite()));
        }
    };
    let agrees = same_output(&answered, &ans_shape, &expected, &exp_shape);
    if agrees
        && saved.is_file()
        && let Ok(mtime) = file_mtime_ns(saved)
    {
        let _ = fs::write(note_beside(saved), mtime.to_string());
    }
    Ok(agrees)
}

fn note_beside(saved: &Path) -> PathBuf {
    saved.with_extension("compared")
}

/// Compares a device's output with the CPU reference using relative L2 spread tolerance.
pub fn same_output(device: &[f32], device_shape: &[usize], cpu: &[f32], cpu_shape: &[usize]) -> bool {
    if device_shape != cpu_shape || device.len() != cpu.len() || cpu.is_empty() {
        return false;
    }
    if !device.iter().all(|v| v.is_finite()) || !cpu.iter().all(|v| v.is_finite()) {
        return false;
    }
    let mean = cpu.iter().map(|&v| v as f64).sum::<f64>() / cpu.len() as f64;
    let diff_sq = device
        .iter()
        .zip(cpu.iter())
        .map(|(&d, &c)| {
            let delta = d as f64 - c as f64;
            delta * delta
        })
        .sum::<f64>();
    let spread_sq = cpu
        .iter()
        .map(|&c| {
            let delta = c as f64 - mean;
            delta * delta
        })
        .sum::<f64>();
    diff_sq.sqrt() < FURTHEST_APART * spread_sq.sqrt()
}

pub(crate) fn file_mtime_ns(path: &Path) -> Result<u128> {
    let modified = fs::metadata(path)?.modified()?;
    Ok(modified.duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0))
}

fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

const BLAKE2B_IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const BLAKE2B_SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; 128], t: u128, last: bool) {
    let mut m = [0_u64; 16];
    for (i, chunk) in block.chunks_exact(8).enumerate() {
        m[i] = u64::from_le_bytes(chunk.try_into().unwrap());
    }
    let mut v = [0_u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&BLAKE2B_IV);
    v[12] ^= t as u64;
    v[13] ^= (t >> 64) as u64;
    if last {
        v[14] = !v[14];
    }

    #[inline(always)]
    fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
        v[d] = (v[d] ^ v[a]).rotate_right(32);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(24);
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
        v[d] = (v[d] ^ v[a]).rotate_right(16);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(63);
    }

    for s in &BLAKE2B_SIGMA {
        g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

fn blake2b_56(input: &[u8]) -> [u8; 7] {
    let mut h = BLAKE2B_IV;
    h[0] ^= 0x0101_0007;
    let mut offset = 0_usize;
    let mut total = 0_u128;
    while input.len().saturating_sub(offset) > 128 {
        let block: &[u8; 128] = input[offset..offset + 128].try_into().unwrap();
        offset += 128;
        total += 128;
        blake2b_compress(&mut h, block, total, false);
    }
    let mut last_block = [0_u8; 128];
    let rem = &input[offset..];
    last_block[..rem.len()].copy_from_slice(rem);
    total += rem.len() as u128;
    blake2b_compress(&mut h, &last_block, total, true);

    let first = h[0].to_le_bytes();
    let mut out = [0_u8; 7];
    out.copy_from_slice(&first[..7]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{ElementType, OvCompiledModel, OvModel, OvTensor};
    use std::sync::Arc;

    struct StubCore {
        devices: Vec<String>,
        props: BTreeMap<(String, String), Result<String>>,
    }

    impl OpenVinoRuntime for StubCore {
        fn available_devices(&self) -> Result<Vec<String>> {
            Ok(self.devices.clone())
        }
        fn get_device_property(&self, device: &str, key: &str) -> Result<String> {
            self.props
                .get(&(device.to_owned(), key.to_owned()))
                .cloned()
                .unwrap_or_else(|| Err(OpenVinoError::runtime("missing property")))
        }
        fn set_device_property(&self, _: &str, _: &BTreeMap<String, PropertyValue>) -> Result<()> {
            Ok(())
        }
        fn read_model(&self, _: &Path) -> Result<Box<dyn OvModel>> {
            Err(OpenVinoError::Unsupported("stub".into()))
        }
        fn read_model_from_memory(&self, _: &str, _: &[u8]) -> Result<Box<dyn OvModel>> {
            Err(OpenVinoError::Unsupported("stub".into()))
        }
        fn compile_model(
            &self,
            _: &dyn OvModel,
            _: &str,
            _: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            Err(OpenVinoError::Unsupported("stub".into()))
        }
        fn compile_model_from_file(
            &self,
            _: &Path,
            _: &str,
            _: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            Err(OpenVinoError::Unsupported("stub".into()))
        }
        fn create_host_tensor(&self, _: &str, _: ElementType, _: &[usize]) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
            Err(OpenVinoError::Unsupported("stub".into()))
        }
    }

    fn gpu_props(
        map: &mut BTreeMap<(String, String), Result<String>>,
        dev: &str,
        vendor: &str,
        kind: &str,
        units: u32,
        matmul: bool,
    ) {
        map.insert(
            (dev.to_owned(), "DEVICE_ARCHITECTURE".to_owned()),
            Ok(format!("GPU: vendor={vendor} arch=v12.71.4")),
        );
        map.insert((dev.to_owned(), "DEVICE_TYPE".to_owned()), Ok(format!("Type.{kind}")));
        map.insert((dev.to_owned(), "GPU_EXECUTION_UNITS_COUNT".to_owned()), Ok(units.to_string()));
        let caps = if matmul { "FP32 FP16 INT8 GPU_HW_MATMUL" } else { "FP32 FP16 INT8" };
        map.insert((dev.to_owned(), "OPTIMIZATION_CAPABILITIES".to_owned()), Ok(caps.to_owned()));
    }

    #[test]
    fn device_order_ranks_discrete_intel_npu_capable_igpu_then_cpu() {
        let mut props = BTreeMap::new();
        gpu_props(&mut props, "GPU.0", "0x8086", "INTEGRATED", 64, true);
        gpu_props(&mut props, "GPU.1", "0x8086", "DISCRETE", 160, true);
        gpu_props(&mut props, "GPU.2", "0x1002", "DISCRETE", 64, false);
        gpu_props(&mut props, "GPU.3", "0x8086", "INTEGRATED", 32, false);
        props.insert(
            ("GPU.4".to_owned(), "DEVICE_ARCHITECTURE".to_owned()),
            Err(OpenVinoError::runtime("CL_INVALID_DEVICE")),
        );

        let core = StubCore {
            devices: vec![
                "CPU".into(),
                "GPU.0".into(),
                "GPU.1".into(),
                "GPU.2".into(),
                "GPU.3".into(),
                "GPU.4".into(),
                "NPU".into(),
            ],
            props,
        };
        assert_eq!(devices_best_first(&core), vec!["GPU.1", "NPU", "GPU.0", "CPU"]);
    }

    #[test]
    fn cache_blob_id_matches_python_reference_vectors_exactly() {
        let mut npu_lat = npu_config();
        npu_lat.insert("PERFORMANCE_HINT".to_owned(), PropertyValue::from("LATENCY"));

        assert_eq!(
            cache_blob_id(
                "parakeet-encoder.xml",
                7000,
                1_700_000_000_000_000_000,
                "NPU",
                &GraphVariant::Int(1024),
                &npu_lat
            ),
            28_507_935_235_623_953
        );
        assert_eq!(
            cache_blob_id(
                "text-decoder-2.xml",
                123_456,
                42,
                "CPU",
                &GraphVariant::Str("scores the last 16".into()),
                &BTreeMap::new()
            ),
            64_456_568_113_960_477
        );
        let mut turbo = BTreeMap::new();
        turbo.insert("NPU_TURBO".to_owned(), PropertyValue::from("YES"));
        assert_eq!(
            cache_blob_id(
                "cohere.bin",
                99_999,
                123_456_789,
                "NPU",
                &GraphVariant::Cohere { version: 1, rows: 64, all_layers_count: None },
                &turbo
            ),
            37_752_189_105_718_595
        );
        assert_eq!(
            cache_blob_id(
                "cohere.bin",
                99_999,
                123_456_789,
                "NPU",
                &GraphVariant::Cohere { version: 1, rows: 64, all_layers_count: Some(24) },
                &turbo
            ),
            24_325_319_555_963_616
        );
        assert_eq!(
            cache_blob_id("diarizer-step-int8-288.xml", 512, 0, "NPU", &GraphVariant::None, &npu_lat),
            45_248_738_901_562_501
        );
    }

    #[test]
    fn surviving_guard_blocks_intel_gpu_after_two_crashes_but_resets_on_new_driver_or_npu() {
        let dir = std::env::temp_dir().join(format!("skryb-ov-surviving-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let saved = dir.join("compiled").join("123.blob");

        SurvivingGuard::enter("GPU", &saved, "0.42.1", "Intel Arc 32.0").unwrap().abandon_as_crash();
        SurvivingGuard::enter("GPU", &saved, "0.42.1", "Intel Arc 32.0").unwrap().abandon_as_crash();

        let err = SurvivingGuard::enter("GPU", &saved, "0.42.1", "Intel Arc 32.0").err().unwrap();
        assert!(err.to_string().contains("closed twice"));

        // Different driver gets two fresh attempts and cleans up on normal drop.
        {
            let _guard = SurvivingGuard::enter("GPU", &saved, "0.42.1", "Intel Arc 33.0").unwrap();
            assert!(saved.with_extension("starting").is_file());
        }
        assert!(!saved.with_extension("starting").exists());

        // NPU is never blocked by GPU crash guards.
        for _ in 0..3 {
            SurvivingGuard::enter("NPU", &saved, "0.42.1", "Intel Arc 32.0").unwrap().abandon_as_crash();
        }
        SurvivingGuard::enter("NPU", &saved, "0.42.1", "Intel Arc 32.0").unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn trusted_writes_compared_marker_once_and_rechecks_when_blob_changes() {
        let dir = std::env::temp_dir().join(format!("skryb-ov-trusted-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let saved = dir.join("123.blob");
        fs::write(&saved, b"compiled-v1").unwrap();

        let right: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.25).collect();
        let wrong: Vec<f32> = right.iter().map(|v| -v).collect();
        let shape = vec![4, 16];

        let mut cpu_calls = 0;
        for _ in 0..3 {
            let ok = trusted(
                &saved,
                || Ok((right.clone(), shape.clone())),
                || {
                    cpu_calls += 1;
                    Ok((right.clone(), shape.clone()))
                },
            )
            .unwrap();
            assert!(ok);
        }
        assert_eq!(cpu_calls, 1);
        assert!(compared_before(&saved));

        // Out-of-memory on CPU check falls back to finiteness without writing a marker.
        let unsaved = dir.join("oom.blob");
        fs::write(&unsaved, b"blob").unwrap();
        assert!(
            trusted(&unsaved, || Ok((right.clone(), shape.clone())), || Err(OpenVinoError::runtime("OOM"))).unwrap()
        );
        assert!(!compared_before(&unsaved));
        assert!(
            !trusted(&unsaved, || Ok((vec![f32::NAN; 64], shape.clone())), || Err(OpenVinoError::runtime("OOM")))
                .unwrap()
        );

        assert!(same_output(&right, &shape, &right, &shape));
        assert!(!same_output(&wrong, &shape, &right, &shape));
        assert!(!same_output(&right[..32], &[2, 16], &right, &shape));
        let _ = fs::remove_dir_all(&dir);
    }
}
