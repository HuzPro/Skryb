//! Nemotron-3 Diarizer OpenVINO IR v11 graph builder and 288 / 544 bucket inference driver.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::Deserialize;

use crate::devices::{CPU, GraphVariant, NPU, npu_config, saved_as, shown};
use crate::graph::{IrGraph, OutputPort, SerializedIr};
use crate::runtime::{ElementType, OpenVinoRuntime, OvCompiledModel, OvInferRequest, PropertyValue, TensorData};
use crate::safetensors::{Safetensors, WeightSource};
use crate::{OpenVinoError, Result, delete_graph, remove_readonly_dir_all};

pub const EXPORT_DIRECTORY_NAME: &str = ".openvino";
pub const CACHE_DIRECTORY_NAME: &str = "compiled";
pub const LEGACY_GRAPH_FILENAME: &str = "diarizer-step.xml";
pub const STEP_ROWS: usize = 544;
pub const STEP_BUCKETS: [usize; 2] = [288, STEP_ROWS];

const STALE_CACHE_DIRECTORY: &str = "compiled-npu";
const TOWER_PREFIX: &str = "model.audio_tower.";

/// File name for a quantized diarizer bucket graph.
pub fn graph_filename(rows: usize) -> String {
    format!("diarizer-step-int8-{rows}.xml")
}

/// NPU compile options for Nemotron-3 Diarizer buckets (`NPU_TURBO`, `MODEL_PRIORITY=HIGH`, `LATENCY`).
pub fn npu_diarizer_config() -> BTreeMap<String, PropertyValue> {
    let mut cfg = npu_config();
    cfg.insert("PERFORMANCE_HINT".to_owned(), PropertyValue::from("LATENCY"));
    cfg
}

#[derive(Clone, Debug, Deserialize)]
pub struct DiarizerConfig {
    pub audio_config: DiarizerAudioConfig,
    pub head_config: DiarizerHeadConfig,
}

#[derive(Clone, Debug, Deserialize)]
pub struct DiarizerAudioConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub rope_parameters: Option<DiarizerRope>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct DiarizerRope {
    pub rope_theta: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct DiarizerHeadConfig {
    pub hidden_size: usize,
    pub num_speakers: usize,
    pub subsampling_factor: usize,
}

impl DiarizerAudioConfig {
    pub fn effective_rope_theta(&self) -> f64 {
        self.rope_parameters.as_ref().map(|r| r.rope_theta).or(self.rope_theta).unwrap_or(10_000.0)
    }
}

/// Builds the Nemotron-3 Diarizer step IR v11 graph for a fixed `rows` bucket (288 or 544).
pub fn build_step(weights: &dyn WeightSource, config: &DiarizerConfig, rows: usize) -> Result<SerializedIr> {
    let audio = &config.audio_config;
    let head = &config.head_config;
    let width = audio.hidden_size;
    let heads = audio.num_attention_heads;
    if heads == 0 || !width.is_multiple_of(heads) {
        return Err(OpenVinoError::graph("Invalid diarizer hidden_size / num_attention_heads"));
    }
    let head_dim = width / heads;
    let factor = head.subsampling_factor;

    let mut g = IrGraph::new("nemotron-diarizer-step");
    let embeds = g.parameter(&[1, rows as i64, width as i64], ElementType::F32, "embeds");
    let valid = g.parameter(&[1], ElementType::I64, "valid");

    let (cos_vals, sin_vals) = diarizer_rope_tables(rows, head_dim, audio.effective_rope_theta());
    let cos = g.constant_f32(&[rows, head_dim], &cos_vals);
    let sin = g.constant_f32(&[rows, head_dim], &sin_vals);

    let row_indices: Vec<i64> = (0..rows as i64).collect();
    let idx_const = g.constant_i64(&[rows], &row_indices);
    let real = g.less(idx_const, valid);
    let keys = g.unsqueeze(real, &[0, 1, 2]);

    let split_heads = |g: &mut IrGraph, t: OutputPort| {
        let r = g.reshape_static(t, &[1, rows as i64, heads as i64, head_dim as i64], false);
        g.transpose(r, &[0, 2, 1, 3])
    };

    let mut x = g.layer_norm(embeds, weights, &format!("{TOWER_PREFIX}input_layer_norm"))?;
    for i in 0..audio.num_hidden_layers {
        let p = format!("{TOWER_PREFIX}layers.{i}.");
        let h = g.layer_norm(x, weights, &format!("{p}layer_norm1"))?;
        let q_proj = g.int8_linear(h, weights, &format!("{p}self_attn.q_proj.weight"))?;
        let k_proj = g.int8_linear(h, weights, &format!("{p}self_attn.k_proj.weight"))?;
        let v_proj = g.int8_linear(h, weights, &format!("{p}self_attn.v_proj.weight"))?;
        let q_h = split_heads(&mut g, q_proj);
        let k_h = split_heads(&mut g, k_proj);
        let q = g.rotate(q_h, cos, sin, head_dim);
        let k = g.rotate(k_h, cos, sin, head_dim);
        let v = split_heads(&mut g, v_proj);
        let o = g.scaled_dot_product_attention(q, k, v, Some(keys), false);
        let o_t = g.transpose(o, &[0, 2, 1, 3]);
        let o_m = g.reshape_static(o_t, &[1, rows as i64, width as i64], false);
        let o_out = int8_linear_bias(&mut g, weights, o_m, &format!("{p}self_attn.o_proj"))?;
        x = g.add(x, o_out);

        let h2 = g.layer_norm(x, weights, &format!("{p}layer_norm2"))?;
        let fc1 = int8_linear_bias(&mut g, weights, h2, &format!("{p}mlp.fc1"))?;
        let act = g.gelu_erf(fc1);
        let fc2 = int8_linear_bias(&mut g, weights, act, &format!("{p}mlp.fc2"))?;
        x = g.add(x, fc2);
    }

    let final_ln = g.layer_norm(x, weights, &format!("{TOWER_PREFIX}layer_norm"))?;
    let proj = g.dense(final_ln, weights, "model.proj", true, false)?;

    // Zero padded rows before the upsampler's conv1d so padding cannot bleed into real frames.
    let real_f32 = g.convert(real, ElementType::F32);
    let real_mask = g.unsqueeze(real_f32, &[0, 2]);
    let masked = g.multiply(proj, real_mask);

    let conv_in = g.transpose(masked, &[0, 2, 1]);
    let (up_w, up_ws) = weights.tensor_f32("model.upsampler.conv.weight")?;
    let (up_b, _) = weights.tensor_f32("model.upsampler.conv.bias")?;
    let up_w_node = g.constant_f32(&up_ws, &up_w);
    let up_b_node = g.constant_f32(&[1, up_b.len(), 1], &up_b);
    let conv_out = g.convolution(conv_in, up_w_node, &[1], &[1], &[1], &[1]);
    let conv_biased = g.add(conv_out, up_b_node);
    let up_t = g.transpose(conv_biased, &[0, 2, 1]);
    let flat = g.reshape_static(up_t, &[(rows * factor) as i64, head.hidden_size as i64], false);

    let r1 = g.relu(flat);
    let dense = g.dense(r1, weights, "classifier.dense", true, false)?;
    let r2 = g.relu(dense);
    let logits = g.dense(r2, weights, "classifier.out_proj", true, false)?;
    g.set_tensor_name(logits, "logits");
    g.result(logits);
    Ok(g.serialize())
}

fn int8_linear_bias(g: &mut IrGraph, weights: &dyn WeightSource, x: OutputPort, name: &str) -> Result<OutputPort> {
    let y = g.int8_linear(x, weights, &format!("{name}.weight"))?;
    let (b_data, b_shape) = weights.tensor_f32(&format!("{name}.bias"))?;
    let b = g.constant_f32(&b_shape, &b_data);
    Ok(g.add(y, b))
}

fn diarizer_rope_tables(rows: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv: Vec<f32> = (0..half).map(|i| (1.0 / theta.powf((2 * i) as f64 / head_dim as f64)) as f32).collect();
    let mut cos = vec![0.0_f32; rows * head_dim];
    let mut sin = vec![0.0_f32; rows * head_dim];
    for r in 0..rows {
        for (i, &rate) in inv.iter().enumerate() {
            let angle = (r as f32) * rate;
            let (s, c) = angle.sin_cos();
            cos[r * head_dim + i] = c;
            cos[r * head_dim + half + i] = c;
            sin[r * head_dim + i] = s;
            sin[r * head_dim + half + i] = s;
        }
    }
    (cos, sin)
}

/// Ensures both 288- and 544-row diarizer IR graphs exist under `snapshot/.openvino`.
pub fn ensure_diarizer_graphs(snapshot: &Path) -> Result<(DiarizerConfig, BTreeMap<usize, PathBuf>)> {
    let config: DiarizerConfig = serde_json::from_str(&std::fs::read_to_string(snapshot.join("config.json"))?)?;
    let files = snapshot.join(EXPORT_DIRECTORY_NAME);
    std::fs::create_dir_all(&files)?;
    let mut paths = BTreeMap::new();
    let mut weights: Option<Safetensors> = None;
    for rows in STEP_BUCKETS {
        let path = files.join(graph_filename(rows));
        if !path.is_file() {
            if weights.is_none() {
                weights = Some(Safetensors::open(&snapshot.join("model.safetensors"))?);
            }
            build_step(weights.as_ref().unwrap(), &config, rows)?.write_to(&path)?;
        }
        paths.insert(rows, path);
    }
    Ok((config, paths))
}

struct DiarizerBucket {
    _compiled: Arc<dyn OvCompiledModel>,
    request: Box<dyn OvInferRequest>,
    embeds_buf: Vec<f32>,
    last_rows: usize,
}

/// Nemotron-3 Diarizer inference driver over 288 and 544 frame buckets with stale tail zeroing.
pub struct OpenVinoDiarizer {
    buckets: Mutex<BTreeMap<usize, DiarizerBucket>>,
    pub device: String,
    pub hidden_size: usize,
    pub subsampling_factor: usize,
    pub num_speakers: usize,
}

impl OpenVinoDiarizer {
    /// Loads compiled diarizer buckets (288 and 544 on NPU, falling back to 544 on CPU).
    pub fn load(
        runtime: &dyn OpenVinoRuntime,
        export_dir: &Path,
        graph_paths: &BTreeMap<usize, PathBuf>,
        hidden_size: usize,
        subsampling_factor: usize,
        num_speakers: usize,
    ) -> Result<Self> {
        let cache_dir = export_dir.join(CACHE_DIRECTORY_NAME);
        let (compiled_map, device) = compile_buckets(runtime, &cache_dir, graph_paths)?;
        let mut buckets = BTreeMap::new();
        for (rows, compiled) in compiled_map {
            let request = compiled.create_infer_request()?;
            buckets.insert(
                rows,
                DiarizerBucket {
                    _compiled: compiled,
                    request,
                    embeds_buf: vec![0.0_f32; rows * hidden_size],
                    last_rows: 0,
                },
            );
        }
        delete_graph(&export_dir.join(LEGACY_GRAPH_FILENAME));
        let _ = remove_readonly_dir_all(&export_dir.join(STALE_CACHE_DIRECTORY));
        Ok(Self { buckets: Mutex::new(buckets), device, hidden_size, subsampling_factor, num_speakers })
    }

    pub fn bucket_sizes(&self) -> Vec<usize> {
        self.buckets.lock().unwrap().keys().copied().collect()
    }

    /// Runs one diarizer step over `step_input [rows, hidden_size]`, picking the smallest bucket `>= rows`.
    pub fn forward(&self, step_input: &[f32], rows: usize) -> Result<(Vec<f32>, usize)> {
        if rows > STEP_ROWS {
            return Err(OpenVinoError::runtime(format!(
                "a diarizer step had {rows} frames, more than the {STEP_ROWS} it was built for"
            )));
        }
        if step_input.len() != rows * self.hidden_size {
            return Err(OpenVinoError::runtime(format!(
                "diarizer step expected {} floats for {rows} rows, got {}",
                rows * self.hidden_size,
                step_input.len()
            )));
        }

        let mut guard = self.buckets.lock().unwrap();
        let bucket_rows = *guard
            .keys()
            .find(|&&size| size >= rows)
            .ok_or_else(|| OpenVinoError::runtime(format!("No diarizer bucket fits {rows} rows")))?;
        let slot = guard.get_mut(&bucket_rows).unwrap();

        let active_floats = rows * self.hidden_size;
        slot.embeds_buf[..active_floats].copy_from_slice(step_input);
        if slot.last_rows > rows {
            slot.embeds_buf[active_floats..slot.last_rows * self.hidden_size].fill(0.0);
        }
        slot.last_rows = rows;

        slot.request
            .set_tensor("embeds", &TensorData::from_f32(vec![1, bucket_rows, self.hidden_size], &slot.embeds_buf))?;
        slot.request.set_tensor("valid", &TensorData::from_i64(vec![1], &[rows as i64]))?;
        slot.request.infer()?;

        let out = slot.request.get_tensor("logits")?;
        let all = out.to_f32()?;
        let out_frames = rows * self.subsampling_factor;
        let keep = (out_frames * self.num_speakers).min(all.len());
        Ok((all[..keep].to_vec(), out_frames))
    }

    pub fn dispose(&self) {
        self.buckets.lock().unwrap().clear();
    }
}

type CompiledBuckets = (BTreeMap<usize, Arc<dyn OvCompiledModel>>, String);

fn compile_buckets(
    runtime: &dyn OpenVinoRuntime,
    cache_dir: &Path,
    graph_paths: &BTreeMap<usize, PathBuf>,
) -> Result<CompiledBuckets> {
    let npu_cfg = npu_diarizer_config();
    let npu_attempt: Result<BTreeMap<usize, Arc<dyn OvCompiledModel>>> = (|| {
        let mut out = BTreeMap::new();
        for (&rows, path) in graph_paths {
            let (opts, _) = saved_as(cache_dir, path, NPU, &npu_cfg, &GraphVariant::None)?;
            let cm = runtime.compile_model_from_file(path, NPU, &opts)?;
            out.insert(rows, cm);
        }
        Ok(out)
    })();

    let compiled = match npu_attempt {
        Ok(map) => map,
        Err(err) => {
            log::warn!("The NPU refused the diarizer; falling back to CPU: {err}");
            let path = graph_paths
                .get(&STEP_ROWS)
                .or_else(|| graph_paths.values().last())
                .ok_or_else(|| OpenVinoError::runtime("No diarizer graph available"))?;
            let cm = runtime.compile_model_from_file(path, CPU, &BTreeMap::new())?;
            let mut map = BTreeMap::new();
            map.insert(STEP_ROWS, cm);
            map
        }
    };

    let reported = compiled
        .values()
        .next()
        .and_then(|cm| cm.get_property("EXECUTION_DEVICES").ok())
        .unwrap_or_else(|| CPU.to_owned());
    Ok((compiled, shown(&reported)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::validate_ir;
    use crate::runtime::{OvModel, OvTensor};
    use crate::safetensors::MemoryWeights;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn tiny_diarizer_fixture() -> (DiarizerConfig, MemoryWeights) {
        let cfg = DiarizerConfig {
            audio_config: DiarizerAudioConfig {
                hidden_size: 32,
                num_hidden_layers: 2,
                num_attention_heads: 4,
                rope_parameters: Some(DiarizerRope { rope_theta: 10_000.0 }),
                rope_theta: None,
            },
            head_config: DiarizerHeadConfig { hidden_size: 16, num_speakers: 4, subsampling_factor: 8 },
        };
        let d = cfg.audio_config.hidden_size;
        let ff = 64;
        let h = cfg.head_config.hidden_size;
        let f = cfg.head_config.subsampling_factor;
        let spk = cfg.head_config.num_speakers;
        let mut w = MemoryWeights::new();
        for ln in ["input_layer_norm", "layer_norm"] {
            w.insert_f32(format!("{TOWER_PREFIX}{ln}.weight"), vec![d], vec![1.0; d]);
            w.insert_f32(format!("{TOWER_PREFIX}{ln}.bias"), vec![d], vec![0.0; d]);
        }
        for i in 0..cfg.audio_config.num_hidden_layers {
            let p = format!("{TOWER_PREFIX}layers.{i}.");
            for ln in ["layer_norm1", "layer_norm2"] {
                w.insert_f32(format!("{p}{ln}.weight"), vec![d], vec![1.0; d]);
                w.insert_f32(format!("{p}{ln}.bias"), vec![d], vec![0.0; d]);
            }
            for proj in ["q_proj", "k_proj", "v_proj"] {
                w.insert_f32(format!("{p}self_attn.{proj}.weight"), vec![d, d], vec![0.02; d * d]);
            }
            w.insert_f32(format!("{p}self_attn.o_proj.weight"), vec![d, d], vec![0.02; d * d]);
            w.insert_f32(format!("{p}self_attn.o_proj.bias"), vec![d], vec![0.0; d]);
            w.insert_f32(format!("{p}mlp.fc1.weight"), vec![ff, d], vec![0.02; ff * d]);
            w.insert_f32(format!("{p}mlp.fc1.bias"), vec![ff], vec![0.0; ff]);
            w.insert_f32(format!("{p}mlp.fc2.weight"), vec![d, ff], vec![0.02; d * ff]);
            w.insert_f32(format!("{p}mlp.fc2.bias"), vec![d], vec![0.0; d]);
        }
        w.insert_f32("model.proj.weight", vec![h, d], vec![0.02; h * d]);
        w.insert_f32("model.proj.bias", vec![h], vec![0.0; h]);
        w.insert_f32("model.upsampler.conv.weight", vec![h * f, h, 3], vec![0.02; h * f * h * 3]);
        w.insert_f32("model.upsampler.conv.bias", vec![h * f], vec![0.0; h * f]);
        w.insert_f32("classifier.dense.weight", vec![h, h], vec![0.02; h * h]);
        w.insert_f32("classifier.dense.bias", vec![h], vec![0.0; h]);
        w.insert_f32("classifier.out_proj.weight", vec![spk, h], vec![0.02; spk * h]);
        w.insert_f32("classifier.out_proj.bias", vec![spk], vec![0.0; spk]);
        (cfg, w)
    }

    #[test]
    fn diarizer_288_and_544_bucket_graphs_validate_cleanly() {
        let (cfg, weights) = tiny_diarizer_fixture();
        for rows in STEP_BUCKETS {
            let ir = build_step(&weights, &cfg, rows).unwrap();
            let info = validate_ir(&ir).unwrap();
            assert_eq!(info.parameters["embeds"], vec![1, rows as i64, 32]);
            assert_eq!(info.parameters["valid"], vec![1]);
            assert!(info.named_outputs.contains("logits"));
            assert_eq!(info.results, 1);
            assert_eq!(info.op_counts.get("Cos").copied().unwrap_or(0), 0);
            assert_eq!(info.op_counts.get("Sin").copied().unwrap_or(0), 0);
            assert_eq!(info.op_counts.get("Split").copied().unwrap_or(0), 0);
            assert!(info.int8_constants >= 12);
        }
    }

    struct MockDiarCompiled {
        device: String,
        bucket_rows: usize,
        calls: Arc<AtomicUsize>,
    }

    impl OvCompiledModel for MockDiarCompiled {
        fn get_property(&self, key: &str) -> Result<String> {
            if key == "EXECUTION_DEVICES" { Ok(self.device.clone()) } else { Ok(String::new()) }
        }
        fn output_names(&self) -> Result<Vec<String>> {
            Ok(vec!["logits".into()])
        }
        fn input_shape(&self, _: &str) -> Result<Vec<usize>> {
            Ok(vec![1, self.bucket_rows, 4])
        }
        fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
            Ok(Box::new(MockDiarReq {
                bucket_rows: self.bucket_rows,
                calls: Arc::clone(&self.calls),
                embeds: None,
                valid: 0,
                logits: TensorData::zeros(ElementType::F32, vec![1, 2]),
            }))
        }
    }

    struct MockDiarReq {
        bucket_rows: usize,
        calls: Arc<AtomicUsize>,
        embeds: Option<TensorData>,
        valid: usize,
        logits: TensorData,
    }

    impl OvInferRequest for MockDiarReq {
        fn set_tensor(&mut self, name: &str, data: &TensorData) -> Result<()> {
            if name == "embeds" {
                self.embeds = Some(data.clone());
            } else if name == "valid" {
                self.valid = data.to_i64()?[0] as usize;
            }
            Ok(())
        }
        fn set_input_tensor_by_index(&mut self, _: usize, _: &TensorData) -> Result<()> {
            Ok(())
        }
        fn set_shared_tensor(&mut self, _: &str, _: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            Ok(())
        }
        fn set_shared_output_tensor(&mut self, _: usize, _: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            Ok(())
        }
        fn get_tensor(&self, _: &str) -> Result<TensorData> {
            Ok(self.logits.clone())
        }
        fn get_output_tensor_by_index(&self, _: usize) -> Result<TensorData> {
            Ok(self.logits.clone())
        }
        fn infer(&mut self) -> Result<()> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let e = self.embeds.as_ref().unwrap();
            let width = e.shape[2];
            let vals = e.to_f32()?;
            for &tail in &vals[self.valid * width..] {
                assert_eq!(tail, 0.0, "stale tail rows must be zeroed");
            }
            let out_rows = self.bucket_rows * 8;
            self.logits = TensorData::from_f32(vec![out_rows, 2], &vec![1.0_f32; out_rows * 2]);
            Ok(())
        }
        fn start_async(&mut self) -> Result<()> {
            self.infer()
        }
        fn wait(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct MockDiarRuntime {
        calls_288: Arc<AtomicUsize>,
        calls_544: Arc<AtomicUsize>,
    }

    impl OpenVinoRuntime for MockDiarRuntime {
        fn available_devices(&self) -> Result<Vec<String>> {
            Ok(vec!["NPU".into(), "CPU".into()])
        }
        fn get_device_property(&self, _: &str, _: &str) -> Result<String> {
            Ok(String::new())
        }
        fn set_device_property(&self, _: &str, _: &BTreeMap<String, PropertyValue>) -> Result<()> {
            Ok(())
        }
        fn read_model(&self, _: &Path) -> Result<Box<dyn OvModel>> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
        fn read_model_from_memory(&self, _: &str, _: &[u8]) -> Result<Box<dyn OvModel>> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
        fn compile_model(
            &self,
            _: &dyn OvModel,
            _: &str,
            _: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
        fn compile_model_from_file(
            &self,
            xml_path: &Path,
            device: &str,
            config: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            assert_eq!(config["NPU_TURBO"], PropertyValue::from("YES"));
            assert_eq!(config["MODEL_PRIORITY"], PropertyValue::from("HIGH"));
            let name = xml_path.file_name().unwrap().to_string_lossy();
            let (rows, counter) = if name.contains("288") {
                (288, Arc::clone(&self.calls_288))
            } else {
                (544, Arc::clone(&self.calls_544))
            };
            Ok(Arc::new(MockDiarCompiled { device: device.to_owned(), bucket_rows: rows, calls: counter }))
        }
        fn create_host_tensor(&self, _: &str, _: ElementType, _: &[usize]) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
    }

    #[test]
    fn diarizer_picks_smallest_fitting_bucket_and_zeros_stale_tail_rows() {
        let dir = std::env::temp_dir().join(format!("skryb-ov-diar-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut paths = BTreeMap::new();
        for rows in STEP_BUCKETS {
            let p = dir.join(graph_filename(rows));
            std::fs::write(&p, "<net/>").unwrap();
            std::fs::write(p.with_extension("bin"), b"w").unwrap();
            paths.insert(rows, p);
        }
        let calls_288 = Arc::new(AtomicUsize::new(0));
        let calls_544 = Arc::new(AtomicUsize::new(0));
        let rt = MockDiarRuntime { calls_288: Arc::clone(&calls_288), calls_544: Arc::clone(&calls_544) };
        let diar = OpenVinoDiarizer::load(&rt, &dir, &paths, 4, 8, 2).unwrap();
        assert_eq!(diar.device, "NPU");
        assert_eq!(diar.bucket_sizes(), vec![288, 544]);

        let (out1, f1) = diar.forward(&vec![1.0; 200 * 4], 200).unwrap();
        let (out2, f2) = diar.forward(&vec![2.0; 50 * 4], 50).unwrap();
        let (out3, f3) = diar.forward(&vec![3.0; 350 * 4], 350).unwrap();
        assert_eq!((f1, out1.len()), (1600, 3200));
        assert_eq!((f2, out2.len()), (400, 800));
        assert_eq!((f3, out3.len()), (2800, 5600));
        assert_eq!(calls_288.load(Ordering::Relaxed), 2);
        assert_eq!(calls_544.load(Ordering::Relaxed), 1);

        // Exceeding 544 rows is cleanly rejected.
        assert!(diar.forward(&vec![0.0; 545 * 4], 545).is_err());

        diar.dispose();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
