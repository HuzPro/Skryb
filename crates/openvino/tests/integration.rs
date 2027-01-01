//! End-to-end integration tests for OpenVINO devices, wheel installation, IR graphs, and all 5 model engines.

use std::any::Any;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use flate2::Compression;
use flate2::write::DeflateEncoder;
use skryb_download::{Archive, ArchiveDownloader, ArchivesJob, Failure, Wanted, sha256_of};
use skryb_openvino::cohere::{CohereCpuBackend, LENGTHS, OpenVinoCohereAdapter};
use skryb_openvino::devices::{
    CPU, GraphVariant, NPU, SurvivingGuard, cache_blob_id, clear_active_starting_marks, compared_before, npu_config,
    same_output, saved_as,
};
use skryb_openvino::diarizer::{LEGACY_GRAPH_FILENAME, OpenVinoDiarizer, STEP_BUCKETS, STEP_ROWS, graph_filename};
use skryb_openvino::files::{RUNTIME_LANDMARK, extract_wheel_dlls};
use skryb_openvino::graph::{IrGraph, validate_ir};
use skryb_openvino::int8_weights::{f16_slice_to_f32, f32_slice_to_f16, f32_to_bf16};
use skryb_openvino::jais::OpenVinoJaisAsrAdapter;
use skryb_openvino::parakeet::{
    BUCKET_FRAMES, CompiledEncoder, FIRST_BUCKET_FRAMES, IR_FILENAME, OpenVinoParakeetAdapter, ParakeetTokenizer,
    cleanup_stale_files, whole_compile_way,
};
use skryb_openvino::qwen::{
    ASR_TEXT_MARK, DraftEngine, NOBODY, OpenVinoQwen3AsrAdapter, QwenPromptStrategy, QwenTokenizer, is_looping,
};
use skryb_openvino::qwen_graph::{DECODER_FILENAME, ENCODER_FILENAME, WINDOW_FRAMES};
use skryb_openvino::runtime::{
    ElementType, MemoryOvTensor, OpenVinoRuntime, OvCompiledModel, OvInferRequest, OvModel, OvTensor, PropertyValue,
    TensorData,
};
use skryb_openvino::safetensors::PackWriter;
use skryb_openvino::tdt::{DURATION_COUNT, OpenVinoTdtDecoder, TdtDecoderBackend, TdtTensors};
use skryb_openvino::{AudioClip, OpenVinoError, Result, SAMPLE_RATE};

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("skryb-ov-int-{tag}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn cache_blob_id_stays_stable_across_folder_move_and_fits_signed_64bit() {
    let dir = temp_dir("move-id");
    let before_dir = dir.join("before");
    fs::create_dir_all(&before_dir).unwrap();
    let graph = before_dir.join("encoder-int8.xml");
    fs::write(&graph, "<net/>").unwrap();
    fs::write(graph.with_extension("bin"), [7_u8; 4096]).unwrap();

    let cfg = npu_config();
    let (opts_before, _) = saved_as(&before_dir.join("compiled"), &graph, NPU, &cfg, &GraphVariant::Int(1024)).unwrap();
    let after_dir = dir.join("renamed-models");
    fs::rename(&before_dir, &after_dir).unwrap();
    let moved = after_dir.join("encoder-int8.xml");
    let (opts_after, _) = saved_as(&after_dir.join("compiled"), &moved, NPU, &cfg, &GraphVariant::Int(1024)).unwrap();
    assert_eq!(opts_before["CACHE_BLOB_ID"], opts_after["CACHE_BLOB_ID"]);

    let mut ids = HashSet::new();
    for frames in 0..5000_i64 {
        let id = cache_blob_id("encoder.xml", 1000, 12345, NPU, &GraphVariant::Int(frames), &BTreeMap::new());
        assert!(id < (1_u64 << 63));
        ids.insert(id);
    }
    assert_eq!(ids.len(), 5000);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn surviving_guard_clears_on_graceful_exit_and_normal_error_resets_crash_count() {
    let dir = temp_dir("surviving-reset");
    let saved = dir.join("compiled").join("42.blob");

    SurvivingGuard::enter("GPU.1", &saved, "0.42.1", "Intel 1.0").unwrap().abandon_as_crash();
    // Returning cleanly (including after a caught Rust error) drops the guard and resets the streak.
    {
        let _g = SurvivingGuard::enter("GPU.1", &saved, "0.42.1", "Intel 1.0").unwrap();
    }
    assert!(!saved.with_extension("starting").exists());

    // One more crash is still allowed, and graceful shutdown clears active markers.
    SurvivingGuard::enter("GPU.1", &saved, "0.42.1", "Intel 1.0").unwrap().abandon_as_crash();
    let _active = SurvivingGuard::enter("GPU.1", &saved, "0.42.1", "Intel 1.0").unwrap();
    clear_active_starting_marks();
    assert!(!saved.with_extension("starting").exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn same_output_accepts_fp16_rounding_and_rejects_corrupted_outputs() {
    let cpu: Vec<f32> = (0..512).map(|i| ((i as f32 * 0.37).sin() * 3.0) + ((i % 7) as f32 - 3.0) * 0.4).collect();
    let shape = vec![32, 16];
    let f16_back = f16_slice_to_f32(&f32_slice_to_f16(&cpu));
    assert!(same_output(&f16_back, &shape, &cpu, &shape));

    let negated: Vec<f32> = cpu.iter().map(|v| -v).collect();
    let doubled: Vec<f32> = cpu.iter().map(|v| v * 2.0).collect();
    let halved: Vec<f32> = cpu.iter().map(|v| v * 0.5).collect();
    let shifted: Vec<f32> = cpu.iter().map(|v| v + 3.0).collect();
    let constant = vec![1.0_f32; cpu.len()];
    let mut with_nan = cpu.clone();
    with_nan[17] = f32::NAN;

    for bad in [&negated, &doubled, &halved, &shifted, &constant, &with_nan] {
        assert!(!same_output(bad, &shape, &cpu, &shape));
    }
    assert!(!same_output(&cpu[..256], &[16, 16], &cpu, &shape));
}

#[test]
fn graph_score_last_rows_only_inserts_tail_slice_before_logits_head() {
    let mut g = IrGraph::new("tail-slice");
    let x = g.parameter(&[1, -1, 16], ElementType::F32, "x");
    let w = g.constant_f32(&[32, 16], &[0.1; 512]);
    let logits = g.matmul(x, w, false, true);
    g.set_tensor_name(logits, "logits");
    g.result(logits);

    g.score_last_rows_only(16).unwrap();
    let ir = g.serialize();
    let info = validate_ir(&ir).unwrap();
    assert_eq!(info.op_counts.get("Slice").copied().unwrap_or(0), 1);
    assert!(info.named_outputs.contains("logits"));
}

#[test]
fn openvino_archives_job_downloads_verifies_and_extracts_dlls_atomically() {
    let dir = temp_dir("job-install");
    let mut zip_bytes = Vec::new();
    let mut cd = Vec::new();
    let entries: &[(&str, &[u8])] = &[
        ("openvino/libs/openvino_c.dll", b"c-runtime"),
        ("openvino/libs/openvino.dll", b"core-runtime"),
        ("openvino/libs/tbb12.dll", b"tbb-runtime"),
        ("openvino/tools/ovc/telemetry.py", b"ignored-python"),
    ];
    for &(name, data) in entries {
        let local_off = zip_bytes.len() as u32;
        let crc = crc32fast::hash(data);
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(data).unwrap();
        let comp = enc.finish().unwrap();
        let nb = name.as_bytes();
        zip_bytes.extend_from_slice(b"PK\x03\x04");
        zip_bytes.extend_from_slice(&20_u16.to_le_bytes());
        zip_bytes.extend_from_slice(&0_u16.to_le_bytes());
        zip_bytes.extend_from_slice(&8_u16.to_le_bytes());
        zip_bytes.extend_from_slice(&0_u32.to_le_bytes());
        zip_bytes.extend_from_slice(&crc.to_le_bytes());
        zip_bytes.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        zip_bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
        zip_bytes.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        zip_bytes.extend_from_slice(&0_u16.to_le_bytes());
        zip_bytes.extend_from_slice(nb);
        zip_bytes.extend_from_slice(&comp);

        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&20_u16.to_le_bytes());
        cd.extend_from_slice(&20_u16.to_le_bytes());
        cd.extend_from_slice(&0_u16.to_le_bytes());
        cd.extend_from_slice(&8_u16.to_le_bytes());
        cd.extend_from_slice(&0_u32.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0_u16.to_le_bytes());
        cd.extend_from_slice(&0_u16.to_le_bytes());
        cd.extend_from_slice(&0_u16.to_le_bytes());
        cd.extend_from_slice(&0_u16.to_le_bytes());
        cd.extend_from_slice(&0_u32.to_le_bytes());
        cd.extend_from_slice(&local_off.to_le_bytes());
        cd.extend_from_slice(nb);
    }
    let cd_off = zip_bytes.len() as u32;
    let cd_sz = cd.len() as u32;
    zip_bytes.extend_from_slice(&cd);
    zip_bytes.extend_from_slice(b"PK\x05\x06");
    zip_bytes.extend_from_slice(&0_u32.to_le_bytes());
    zip_bytes.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    zip_bytes.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    zip_bytes.extend_from_slice(&cd_sz.to_le_bytes());
    zip_bytes.extend_from_slice(&cd_off.to_le_bytes());
    zip_bytes.extend_from_slice(&0_u16.to_le_bytes());

    let src_whl = dir.join("source.whl");
    fs::write(&src_whl, &zip_bytes).unwrap();
    let digest = sha256_of(&src_whl).unwrap();

    struct LocalCopyDownloader(Vec<u8>);
    impl ArchiveDownloader for LocalCopyDownloader {
        fn download(
            &self,
            wanted: &Wanted,
            on_progress: &dyn Fn(u64),
            _stop: &dyn Fn() -> bool,
        ) -> std::result::Result<(), Failure> {
            if let Some(p) = wanted.target.parent() {
                fs::create_dir_all(p).map_err(Failure::Disk)?;
            }
            fs::write(wanted.target, &self.0).map_err(Failure::Disk)?;
            on_progress(self.0.len() as u64);
            Ok(())
        }
    }

    let target = dir.join("openvino").join("libs");
    let job = ArchivesJob::new(
        "openvino",
        vec![Archive {
            url: "https://example.invalid/openvino.whl".into(),
            size: zip_bytes.len() as u64,
            sha256: digest,
        }],
        target.clone(),
        RUNTIME_LANDMARK,
        Arc::new(LocalCopyDownloader(zip_bytes)),
    )
    .with_unpacker(|whl, dst| extract_wheel_dlls(whl, dst).map(|_| ()).map_err(|e| Failure::Unfit(e.to_string())));

    assert!(!job.is_done());
    job.run(&|_, _| {}, &|| false).unwrap();
    assert!(job.is_done());
    assert!(target.join("openvino_c.dll").is_file());
    assert!(target.join("openvino.dll").is_file());
    assert!(target.join("tbb12.dll").is_file());
    assert!(!target.join("telemetry.py").exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parakeet_bucket_selection_folded_fallback_and_stale_cleanup() {
    let dir = temp_dir("parakeet-buckets");
    let ir = dir.join(IR_FILENAME);
    fs::write(&ir, "<net/>").unwrap();
    fs::write(ir.with_extension("bin"), b"weights").unwrap();

    // Seed read-only stale caches and replaced IRs.
    for stale in ["compiled", "compiled-int8", "compiled-npu"] {
        let folder = dir.join(stale);
        fs::create_dir_all(&folder).unwrap();
        let blob = folder.join("old.blob");
        fs::write(&blob, b"old").unwrap();
        let mut p = fs::metadata(&blob).unwrap().permissions();
        p.set_readonly(true);
        fs::set_permissions(&blob, p).unwrap();
    }
    fs::write(dir.join("encoder.xml"), b"old").unwrap();
    fs::write(dir.join("encoder.bin"), b"old").unwrap();
    fs::write(dir.join("parakeet-encoder.partial.xml"), b"tmp").unwrap();

    cleanup_stale_files(&dir);
    assert!(!dir.join("compiled").exists());
    assert!(!dir.join("encoder.xml").exists());
    assert!(!dir.join("parakeet-encoder.partial.xml").exists());

    // Verify 512 / 1024 / 2048 bucket routing and overflow refusal.
    struct BucketModel {
        bucket: usize,
        seen: Arc<Mutex<Vec<(usize, usize)>>>,
    }
    impl OvCompiledModel for BucketModel {
        fn get_property(&self, key: &str) -> Result<String> {
            Ok(if key == "EXECUTION_DEVICES" { NPU.into() } else { String::new() })
        }
        fn output_names(&self) -> Result<Vec<String>> {
            Ok(vec!["encoded".into(), "encoded_length".into()])
        }
        fn input_shape(&self, _: &str) -> Result<Vec<usize>> {
            Ok(vec![1, 128, self.bucket])
        }
        fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
            Ok(Box::new(BucketReq { bucket: self.bucket, seen: Arc::clone(&self.seen), len: 0 }))
        }
    }
    struct BucketReq {
        bucket: usize,
        seen: Arc<Mutex<Vec<(usize, usize)>>>,
        len: usize,
    }
    impl OvInferRequest for BucketReq {
        fn set_tensor(&mut self, _: &str, _: &TensorData) -> Result<()> {
            Ok(())
        }
        fn set_input_tensor_by_index(&mut self, idx: usize, data: &TensorData) -> Result<()> {
            if idx == 1 {
                self.len = data.to_i64()?[0] as usize;
            }
            Ok(())
        }
        fn set_shared_tensor(&mut self, _: &str, _: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            Ok(())
        }
        fn set_shared_output_tensor(&mut self, _: usize, _: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            Ok(())
        }
        fn get_tensor(&self, _: &str) -> Result<TensorData> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
        fn get_output_tensor_by_index(&self, idx: usize) -> Result<TensorData> {
            if idx == 0 {
                Ok(TensorData::from_f32(vec![1, self.len / 8 + 1, 4], &vec![1.0; (self.len / 8 + 1) * 4]))
            } else {
                Ok(TensorData::from_i64(vec![1], &[(self.len / 8 + 1) as i64]))
            }
        }
        fn infer(&mut self) -> Result<()> {
            self.seen.lock().unwrap().push((self.bucket, self.len));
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

    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut enc = CompiledEncoder::new(
        FIRST_BUCKET_FRAMES,
        Arc::new(BucketModel { bucket: 1024, seen: Arc::clone(&seen) }),
        NPU.into(),
        whole_compile_way(),
    );
    enc.add(512, Arc::new(BucketModel { bucket: 512, seen: Arc::clone(&seen) }));
    enc.add(2048, Arc::new(BucketModel { bucket: 2048, seen: Arc::clone(&seen) }));

    let mel_buf = vec![0.1_f32; 128 * 2049];
    enc.encode(&mel_buf[..128 * 300], 300).unwrap();
    enc.encode(&mel_buf[..128 * 700], 700).unwrap();
    enc.encode(&mel_buf[..128 * 1500], 1500).unwrap();
    assert!(enc.encode(&mel_buf, 2049).is_err());
    assert_eq!(*seen.lock().unwrap(), vec![(512, 300), (1024, 700), (2048, 1500)]);

    // Verify whole-graph refusal falls back cleanly to folded NPUW_FOLD + NPUW_DQ on NPU.
    struct RefusesWholeRuntime {
        configs: Mutex<Vec<BTreeMap<String, PropertyValue>>>,
    }
    struct StubModel(usize);
    impl OvModel for StubModel {
        fn friendly_name(&self) -> String {
            "parakeet-encoder".into()
        }
        fn clone_model(&self) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(Self(self.0)))
        }
        fn reshape(&mut self, shapes: &BTreeMap<String, Vec<i64>>) -> Result<()> {
            if let Some(d) = shapes.get("features") {
                self.0 = d[2].max(0) as usize;
            }
            Ok(())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }
    struct HonestCompiled(String);
    impl OvCompiledModel for HonestCompiled {
        fn get_property(&self, key: &str) -> Result<String> {
            Ok(if key == "EXECUTION_DEVICES" { self.0.clone() } else { String::new() })
        }
        fn output_names(&self) -> Result<Vec<String>> {
            Ok(vec!["encoded".into(), "encoded_length".into()])
        }
        fn input_shape(&self, _: &str) -> Result<Vec<usize>> {
            Ok(vec![1, 128, 1024])
        }
        fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
            Ok(Box::new(HonestReq { feat: None, len: 0, out: Vec::new() }))
        }
    }
    struct HonestReq {
        feat: Option<TensorData>,
        len: usize,
        out: Vec<f32>,
    }
    impl OvInferRequest for HonestReq {
        fn set_tensor(&mut self, _: &str, _: &TensorData) -> Result<()> {
            Ok(())
        }
        fn set_input_tensor_by_index(&mut self, idx: usize, data: &TensorData) -> Result<()> {
            if idx == 0 {
                self.feat = Some(data.clone());
            } else {
                self.len = data.to_i64()?[0] as usize;
            }
            Ok(())
        }
        fn set_shared_tensor(&mut self, _: &str, _: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            Ok(())
        }
        fn set_shared_output_tensor(&mut self, _: usize, _: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            Ok(())
        }
        fn get_tensor(&self, _: &str) -> Result<TensorData> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
        fn get_output_tensor_by_index(&self, idx: usize) -> Result<TensorData> {
            let n = (self.len.saturating_sub(1)) / 8 + 1;
            if idx == 0 {
                Ok(TensorData::from_f32(vec![1, n, 4], &self.out))
            } else {
                Ok(TensorData::from_i64(vec![1], &[n as i64]))
            }
        }
        fn infer(&mut self) -> Result<()> {
            let f = self.feat.as_ref().unwrap();
            let vals = f.to_f32()?;
            let cap = f.shape[2];
            let n = (self.len.saturating_sub(1)) / 8 + 1;
            self.out.clear();
            for t in 0..n {
                for c in 0..4 {
                    self.out.push(vals[c * cap + (t * 8).min(cap - 1)]);
                }
            }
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
    impl OpenVinoRuntime for RefusesWholeRuntime {
        fn available_devices(&self) -> Result<Vec<String>> {
            Ok(vec![NPU.into(), CPU.into()])
        }
        fn get_device_property(&self, _: &str, _: &str) -> Result<String> {
            Err(OpenVinoError::runtime("none"))
        }
        fn set_device_property(&self, _: &str, _: &BTreeMap<String, PropertyValue>) -> Result<()> {
            Ok(())
        }
        fn read_model(&self, _: &Path) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(StubModel(0)))
        }
        fn read_model_from_memory(&self, _: &str, _: &[u8]) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(StubModel(0)))
        }
        fn compile_model(
            &self,
            _: &dyn OvModel,
            device: &str,
            config: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            self.configs.lock().unwrap().push(config.clone());
            if device == NPU && !config.contains_key("NPUW_FOLD") {
                return Err(OpenVinoError::runtime("whole graph unsupported"));
            }
            if let (Some(PropertyValue::Str(cdir)), Some(PropertyValue::Int(id))) =
                (config.get("CACHE_DIR"), config.get("CACHE_BLOB_ID"))
            {
                let _ = fs::create_dir_all(cdir);
                let _ = fs::write(Path::new(cdir).join(format!("{id}.blob")), b"blob");
            }
            Ok(Arc::new(HonestCompiled(device.to_owned())))
        }
        fn compile_model_from_file(
            &self,
            p: &Path,
            d: &str,
            c: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            let m = self.read_model(p)?;
            self.compile_model(m.as_ref(), d, c)
        }
        fn create_host_tensor(&self, _: &str, _: ElementType, _: &[usize]) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
    }
    struct DummyTok;
    impl ParakeetTokenizer for DummyTok {
        fn decode_ids(&self, _: &[i32]) -> String {
            "ok".into()
        }
        fn pieces(&self) -> Vec<String> {
            vec!["a".into()]
        }
    }
    struct DummyDec;
    impl TdtDecoderBackend for DummyDec {
        fn decode(&self, _: &[f32], _: usize, _: usize) -> Result<Vec<i32>> {
            Ok(vec![0])
        }
    }

    let rt = Arc::new(RefusesWholeRuntime { configs: Mutex::new(Vec::new()) });
    let adapter = OpenVinoParakeetAdapter::new(
        dir.clone(),
        Arc::clone(&rt) as Arc<dyn OpenVinoRuntime>,
        Arc::new(DummyTok),
        Box::new(|export| Ok((export.join(IR_FILENAME), Arc::new(DummyDec)))),
        Box::new(|| None),
    )
    .with_lengths(BUCKET_FRAMES.to_vec());

    adapter.load_model().unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !adapter.npu_settled() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(adapter.encoder_device().as_deref(), Some(NPU));
    assert!(adapter.device_note().is_none());
    let cfgs = rt.configs.lock().unwrap();
    assert!(cfgs.iter().any(|c| c.get("NPUW_FOLD") == Some(&PropertyValue::from("YES"))
        && c.get("NPUW_DQ_FULL") == Some(&PropertyValue::from("YES"))));

    adapter.dispose();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn openvino_tdt_decoder_runs_step_and_score_graphs_on_cpu_config() {
    let h = 4;
    let vocab_plus_blank = 9;
    let mut map = BTreeMap::new();
    map.insert("decoder.embed.weight".into(), (vec![0.1; vocab_plus_blank * h], vec![vocab_plus_blank, h]));
    for l in 0..2 {
        map.insert(format!("decoder.lstm.weight_ih_l{l}"), (vec![0.05; 4 * h * h], vec![4 * h, h]));
        map.insert(format!("decoder.lstm.weight_hh_l{l}"), (vec![0.05; 4 * h * h], vec![4 * h, h]));
        map.insert(format!("decoder.lstm.bias_ih_l{l}"), (vec![0.0; 4 * h], vec![4 * h]));
        map.insert(format!("decoder.lstm.bias_hh_l{l}"), (vec![0.0; 4 * h], vec![4 * h]));
    }
    map.insert("joint.enc.weight".into(), (vec![0.1; h * 6], vec![h, 6]));
    map.insert("joint.enc.bias".into(), (vec![0.0; h], vec![h]));
    map.insert("joint.pred.weight".into(), (vec![0.1; h * h], vec![h, h]));
    map.insert("joint.pred.bias".into(), (vec![0.0; h], vec![h]));
    map.insert(
        "joint.joint_net.2.weight".into(),
        (vec![0.1; (vocab_plus_blank + DURATION_COUNT) * h], vec![vocab_plus_blank + DURATION_COUNT, h]),
    );
    map.insert(
        "joint.joint_net.2.bias".into(),
        (vec![0.0; vocab_plus_blank + DURATION_COUNT], vec![vocab_plus_blank + DURATION_COUNT]),
    );
    let tensors = TdtTensors { tensors: map };

    struct TdtMockModel(String);
    impl OvModel for TdtMockModel {
        fn friendly_name(&self) -> String {
            self.0.clone()
        }
        fn clone_model(&self) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(Self(self.0.clone())))
        }
        fn reshape(&mut self, _: &BTreeMap<String, Vec<i64>>) -> Result<()> {
            Ok(())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }
    struct TdtMockCompiled(String);
    impl OvCompiledModel for TdtMockCompiled {
        fn get_property(&self, _: &str) -> Result<String> {
            Ok(CPU.into())
        }
        fn output_names(&self) -> Result<Vec<String>> {
            Ok(Vec::new())
        }
        fn input_shape(&self, _: &str) -> Result<Vec<usize>> {
            Ok(vec![1, 4])
        }
        fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
            Ok(Box::new(TdtMockReq { is_step: self.0.contains("tdt_step"), frames: 1 }))
        }
    }
    struct TdtMockReq {
        is_step: bool,
        frames: usize,
    }
    impl OvInferRequest for TdtMockReq {
        fn set_tensor(&mut self, _: &str, _: &TensorData) -> Result<()> {
            Ok(())
        }
        fn set_input_tensor_by_index(&mut self, idx: usize, data: &TensorData) -> Result<()> {
            if !self.is_step && idx == 0 {
                self.frames = data.shape[0];
            }
            Ok(())
        }
        fn set_shared_tensor(&mut self, _: &str, _: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            Ok(())
        }
        fn set_shared_output_tensor(&mut self, _: usize, _: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            Ok(())
        }
        fn get_tensor(&self, _: &str) -> Result<TensorData> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
        fn get_output_tensor_by_index(&self, idx: usize) -> Result<TensorData> {
            if self.is_step {
                Ok(TensorData::from_f32(vec![1, 4], &[0.5; 4]))
            } else if idx == 0 {
                Ok(TensorData::from_i32(vec![self.frames, 1], &vec![2_i32; self.frames]))
            } else {
                Ok(TensorData::from_i32(vec![self.frames, 1], &vec![1_i32; self.frames]))
            }
        }
        fn infer(&mut self) -> Result<()> {
            Ok(())
        }
        fn start_async(&mut self) -> Result<()> {
            Ok(())
        }
        fn wait(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<()> {
            Ok(())
        }
    }
    struct TdtMockRuntime {
        seen_cfgs: Mutex<Vec<BTreeMap<String, PropertyValue>>>,
    }
    impl OpenVinoRuntime for TdtMockRuntime {
        fn available_devices(&self) -> Result<Vec<String>> {
            Ok(vec![CPU.into()])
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
        fn read_model_from_memory(&self, xml: &str, _: &[u8]) -> Result<Box<dyn OvModel>> {
            let name = if xml.contains("tdt_step") { "tdt_step" } else { "tdt_score" };
            Ok(Box::new(TdtMockModel(name.into())))
        }
        fn compile_model(
            &self,
            model: &dyn OvModel,
            device: &str,
            config: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            assert_eq!(device, CPU);
            self.seen_cfgs.lock().unwrap().push(config.clone());
            Ok(Arc::new(TdtMockCompiled(model.friendly_name())))
        }
        fn compile_model_from_file(
            &self,
            _: &Path,
            _: &str,
            _: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
        fn create_host_tensor(&self, _: &str, _: ElementType, _: &[usize]) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
    }

    let rt = TdtMockRuntime { seen_cfgs: Mutex::new(Vec::new()) };
    let dec = OpenVinoTdtDecoder::new(&rt, &tensors, true).unwrap();
    let toks = dec.decode(&[0.1; 3 * 6], 3, 6).unwrap();
    assert_eq!(toks, vec![2, 2, 2]);
    let cfgs = rt.seen_cfgs.lock().unwrap();
    assert_eq!(cfgs.len(), 2);
    for cfg in cfgs.iter() {
        assert_eq!(cfg["INFERENCE_NUM_THREADS"], PropertyValue::Int(2));
        assert_eq!(cfg["INFERENCE_PRECISION_HINT"], PropertyValue::from("f32"));
        assert_eq!(cfg["DYNAMIC_QUANTIZATION_GROUP_SIZE"], PropertyValue::Int(0));
    }
}

#[test]
fn cohere_adapter_rejects_misbehaving_npu_and_skips_recheck_on_warm_start() {
    let dir = temp_dir("cohere-wrong-warm");
    let pack = dir.join("cohere.bin");
    {
        let mut w = PackWriter::new();
        let width = 64_usize;
        let ones_w = vec![1.0_f32; width];
        let ones_2w = vec![1.0_f32; 2 * width];
        let ones_3w = vec![1.0_f32; 3 * width];
        let zeros_w = vec![0.0_f32; width];
        let zeros_2w = vec![0.0_f32; 2 * width];
        let ones_ww = vec![1_i8; width * width];
        let ones_2ww = vec![1_i8; 2 * width * width];
        let ones_3ww = vec![1_i8; 3 * width * width];
        let eps_bits = (1e-6_f32 * 64.0 * 64.0).to_bits() as i32;
        w.tensor_i32("config", &[1, 64, 4, 4, 64, 16, 1, 64, 4, 64, eps_bits]);
        w.tensor_f32("thetas", &[10_000.0, 10_000.0]);
        for ff in ["ff1", "ff2"] {
            w.tensor_f32(format!("A0.{ff}.n"), &ones_w);
            w.packed_matrix(&format!("A0.{ff}.gu"), &ones_2ww, 2 * width, width, &ones_2w, Some(&zeros_2w), true)
                .unwrap();
            w.packed_matrix(&format!("A0.{ff}.down"), &ones_ww, width, width, &ones_w, Some(&zeros_w), false).unwrap();
        }
        w.tensor_f32("A0.att.n", &ones_w);
        w.tensor_f32("A0.att.qn", &[1.0; 16]);
        w.tensor_f32("A0.att.kn", &[1.0; 16]);
        w.packed_matrix("A0.att.in", &ones_3ww, 3 * width, width, &ones_3w, None, false).unwrap();
        w.packed_matrix("A0.att.out", &ones_ww, width, width, &ones_w, Some(&zeros_w), false).unwrap();
        w.tensor_f32("A0.conv.n", &ones_w);
        w.packed_matrix("A0.pw1", &ones_2ww, 2 * width, width, &ones_2w, Some(&zeros_2w), true).unwrap();
        w.tensor_f32("A0.dw.w", &[1.0; 9 * 64]);
        w.tensor_f32("A0.dw.b", &zeros_w);
        w.packed_matrix("A0.pw2", &ones_ww, width, width, &ones_w, Some(&zeros_w), false).unwrap();
        w.write_to(&pack).unwrap();
    }

    struct ScaleRuntime {
        scale: f32,
        infer_calls: Arc<AtomicUsize>,
    }
    struct M;
    impl OvModel for M {
        fn friendly_name(&self) -> String {
            "cohere-layers".into()
        }
        fn clone_model(&self) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(Self))
        }
        fn reshape(&mut self, _: &BTreeMap<String, Vec<i64>>) -> Result<()> {
            Ok(())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }
    struct C(f32, Arc<AtomicUsize>);
    impl OvCompiledModel for C {
        fn get_property(&self, key: &str) -> Result<String> {
            Ok(if key == "EXECUTION_DEVICES" { NPU.into() } else { String::new() })
        }
        fn output_names(&self) -> Result<Vec<String>> {
            Ok(vec!["y".into()])
        }
        fn input_shape(&self, _: &str) -> Result<Vec<usize>> {
            Ok(vec![1, 64, 64])
        }
        fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
            Ok(Box::new(R { scale: self.0, calls: Arc::clone(&self.1), x: None, y: None }))
        }
    }
    struct R {
        scale: f32,
        calls: Arc<AtomicUsize>,
        x: Option<Arc<Mutex<Box<dyn OvTensor>>>>,
        y: Option<Arc<Mutex<Box<dyn OvTensor>>>>,
    }
    impl OvInferRequest for R {
        fn set_tensor(&mut self, _: &str, _: &TensorData) -> Result<()> {
            Ok(())
        }
        fn set_input_tensor_by_index(&mut self, _: usize, _: &TensorData) -> Result<()> {
            Ok(())
        }
        fn set_shared_tensor(&mut self, name: &str, t: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            if name == "x" {
                self.x = Some(t);
            }
            Ok(())
        }
        fn set_shared_output_tensor(&mut self, idx: usize, t: Arc<Mutex<Box<dyn OvTensor>>>) -> Result<()> {
            if idx == 0 {
                self.y = Some(t);
            }
            Ok(())
        }
        fn get_tensor(&self, _: &str) -> Result<TensorData> {
            Err(OpenVinoError::Unsupported("u".into()))
        }
        fn get_output_tensor_by_index(&self, _: usize) -> Result<TensorData> {
            Err(OpenVinoError::Unsupported("u".into()))
        }
        fn infer(&mut self) -> Result<()> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let b = self.x.as_ref().unwrap().lock().unwrap().read_bytes()?;
            let u16s: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            let scaled: Vec<f32> = f16_slice_to_f32(&u16s).into_iter().map(|v| v * self.scale).collect();
            let out: Vec<u8> = f32_slice_to_f16(&scaled).into_iter().flat_map(|v| v.to_le_bytes()).collect();
            self.y.as_ref().unwrap().lock().unwrap().write_bytes(&out)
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
    impl OpenVinoRuntime for ScaleRuntime {
        fn available_devices(&self) -> Result<Vec<String>> {
            Ok(vec![NPU.into(), CPU.into()])
        }
        fn get_device_property(&self, _: &str, _: &str) -> Result<String> {
            Ok(String::new())
        }
        fn set_device_property(&self, _: &str, _: &BTreeMap<String, PropertyValue>) -> Result<()> {
            Ok(())
        }
        fn read_model(&self, _: &Path) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(M))
        }
        fn read_model_from_memory(&self, _: &str, _: &[u8]) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(M))
        }
        fn compile_model(
            &self,
            _: &dyn OvModel,
            _: &str,
            config: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            if let (Some(PropertyValue::Str(d)), Some(PropertyValue::Int(id))) =
                (config.get("CACHE_DIR"), config.get("CACHE_BLOB_ID"))
            {
                let _ = fs::create_dir_all(d);
                let blob = Path::new(d).join(format!("{id}.blob"));
                if !blob.exists() {
                    let _ = fs::write(&blob, b"blob");
                }
            }
            Ok(Arc::new(C(self.scale, Arc::clone(&self.infer_calls))))
        }
        fn compile_model_from_file(
            &self,
            p: &Path,
            d: &str,
            c: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            let m = self.read_model(p)?;
            self.compile_model(m.as_ref(), d, c)
        }
        fn create_host_tensor(
            &self,
            _: &str,
            et: ElementType,
            shape: &[usize],
        ) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
            Ok(MemoryOvTensor::zeros(et, shape.to_vec()))
        }
    }

    struct CpuRef {
        listen_calls: AtomicUsize,
        independent_opens: AtomicUsize,
    }
    struct IndependentCpuRef;
    impl CohereCpuBackend for IndependentCpuRef {
        fn listen(&self, samples: &[f32], _: Option<&AtomicI32>) -> Result<(Vec<f32>, usize)> {
            let mut x = vec![0.0_f32; LENGTHS.last().unwrap() * 64];
            let rows = self.ct_begin(samples, &mut x)?;
            let y: Vec<f32> = x[..rows * 64].iter().map(|v| v * 2.0).collect();
            self.ct_finish(&y, rows)
        }
        fn ct_begin(&self, samples: &[f32], x_out: &mut [f32]) -> Result<usize> {
            let rows = (samples.len() / 1280).min(*LENGTHS.last().unwrap());
            for r in 0..rows {
                for c in 0..64 {
                    x_out[r * 64 + c] = 0.25 + c as f32 * 0.05;
                }
            }
            Ok(rows)
        }
        fn ct_finish(&self, x: &[f32], rows: usize) -> Result<(Vec<f32>, usize)> {
            Ok((x[..rows * 64].to_vec(), rows))
        }
        fn ct_read(&self, _: &[i32], _: usize, rows: usize) -> Result<Vec<f32>> {
            Ok(vec![1.0; rows * 16])
        }
        fn vocabulary_size(&self) -> usize {
            16
        }
        fn output_width(&self) -> usize {
            64
        }
    }
    impl CohereCpuBackend for CpuRef {
        fn listen(&self, samples: &[f32], _: Option<&AtomicI32>) -> Result<(Vec<f32>, usize)> {
            self.listen_calls.fetch_add(1, Ordering::Relaxed);
            IndependentCpuRef.listen(samples, None)
        }
        fn ct_begin(&self, samples: &[f32], x_out: &mut [f32]) -> Result<usize> {
            IndependentCpuRef.ct_begin(samples, x_out)
        }
        fn ct_finish(&self, x: &[f32], rows: usize) -> Result<(Vec<f32>, usize)> {
            IndependentCpuRef.ct_finish(x, rows)
        }
        fn ct_read(&self, tokens: &[i32], _: usize, rows: usize) -> Result<Vec<f32>> {
            assert!(rows > 0 && rows <= tokens.len());
            Ok(vec![1.0; rows * 16])
        }
        fn vocabulary_size(&self) -> usize {
            16
        }
        fn output_width(&self) -> usize {
            64
        }
        fn open_independent(&self) -> Result<Option<Box<dyn CohereCpuBackend>>> {
            self.independent_opens.fetch_add(1, Ordering::Relaxed);
            Ok(Some(Box::new(IndependentCpuRef)))
        }
    }

    // Wrong NPU (scale -2.0 vs CPU +2.0) is rejected and adapter stays on CPU with clear note.
    let cpu = Arc::new(CpuRef { listen_calls: AtomicUsize::new(0), independent_opens: AtomicUsize::new(0) });
    let bad_rt = Arc::new(ScaleRuntime { scale: -2.0, infer_calls: Arc::new(AtomicUsize::new(0)) });
    let bad =
        OpenVinoCohereAdapter::new(bad_rt, Arc::clone(&cpu) as Arc<dyn CohereCpuBackend>, pack.clone(), dir.join("c1"))
            .unwrap()
            .with_lengths(vec![64]);
    bad.start_bring_up();
    bad.wait_for_bring_up();
    assert_eq!(bad.encoder_device(), CPU);
    assert!(bad.device_note().unwrap().contains("Its results were wrong."));
    // Background verification used independent handles without touching the live dictation handle.
    assert_eq!(cpu.listen_calls.load(Ordering::Relaxed), 0);
    assert_eq!(cpu.independent_opens.load(Ordering::Relaxed), 2);
    assert_eq!(bad.read_logits(&[1, 2], 0, 2).unwrap().len(), 32);
    bad.dispose();

    // Warm start after a verified bring-up performs zero comparison passes.
    let cache_dir = dir.join("c2");
    let calls1 = Arc::new(AtomicUsize::new(0));
    let good1 = OpenVinoCohereAdapter::new(
        Arc::new(ScaleRuntime { scale: 2.0, infer_calls: Arc::clone(&calls1) }),
        Arc::clone(&cpu) as Arc<dyn CohereCpuBackend>,
        pack.clone(),
        cache_dir.clone(),
    )
    .unwrap()
    .with_lengths(vec![64]);
    good1.start_bring_up();
    good1.wait_for_bring_up();
    assert_eq!(good1.encoder_device(), NPU);
    assert_eq!(calls1.load(Ordering::Relaxed), 1);
    good1.dispose();

    let calls2 = Arc::new(AtomicUsize::new(0));
    let good2 = OpenVinoCohereAdapter::new(
        Arc::new(ScaleRuntime { scale: 2.0, infer_calls: Arc::clone(&calls2) }),
        Arc::clone(&cpu) as Arc<dyn CohereCpuBackend>,
        pack,
        cache_dir,
    )
    .unwrap()
    .with_lengths(vec![64]);
    good2.start_bring_up();
    good2.wait_for_bring_up();
    assert_eq!(good2.encoder_device(), NPU);
    assert_eq!(calls2.load(Ordering::Relaxed), 0);
    good2.dispose();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn qwen_async_drafter_mid_session_fallback_and_jais_end_to_end() {
    let dir = temp_dir("qwen-jais");
    let enc_p = dir.join(ENCODER_FILENAME);
    fs::write(&enc_p, "<net/>").unwrap();
    fs::write(enc_p.with_extension("bin"), b"weights").unwrap();
    let mut g = IrGraph::new("qwen-text-decoder");
    let x = g.parameter(&[1, -1, 8], ElementType::F32, "inputs_embeds");
    let w = g.constant_f32(&[32, 8], &[0.1; 256]);
    let logits = g.matmul(x, w, false, true);
    g.set_tensor_name(logits, "logits");
    g.result(logits);
    g.serialize().write_to(&dir.join(DECODER_FILENAME)).unwrap();

    assert!(is_looping(&[7; 48], 192));
    assert!(!is_looping(&[1, 2, 3, 4, 5], 192));

    struct JaisTok;
    impl QwenTokenizer for JaisTok {
        fn encode(&self, text: &str) -> Vec<i32> {
            if text == ASR_TEXT_MARK {
                vec![29]
            } else if text == NOBODY {
                vec![28]
            } else {
                vec![1, 2]
            }
        }
        fn decode(&self, ids: &[i32]) -> String {
            if ids.first() == Some(&15) {
                "[IFM-NoTranscript] ignored".into()
            } else {
                "[SA] مَرْحَبًا".into()
            }
        }
    }

    struct MemModel;
    impl OvModel for MemModel {
        fn friendly_name(&self) -> String {
            "qwen-text-decoder".into()
        }
        fn clone_model(&self) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(Self))
        }
        fn reshape(&mut self, _: &BTreeMap<String, Vec<i64>>) -> Result<()> {
            Ok(())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    struct FlipRuntime {
        fail_npu_infer: Arc<AtomicBool>,
        emit_token: Arc<AtomicI32>,
        cpu_sliced_xmls: Arc<Mutex<Vec<String>>>,
    }
    struct Comp {
        is_enc: bool,
        device: String,
        fail: Arc<AtomicBool>,
        tok: Arc<AtomicI32>,
    }
    impl OvCompiledModel for Comp {
        fn get_property(&self, key: &str) -> Result<String> {
            Ok(if key == "EXECUTION_DEVICES" { self.device.clone() } else { String::new() })
        }
        fn output_names(&self) -> Result<Vec<String>> {
            Ok(vec![if self.is_enc { "audio".into() } else { "logits".into() }])
        }
        fn input_shape(&self, _: &str) -> Result<Vec<usize>> {
            Ok(vec![1, 16, WINDOW_FRAMES])
        }
        fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
            Ok(Box::new(Req {
                is_enc: self.is_enc,
                device: self.device.clone(),
                fail: Arc::clone(&self.fail),
                tok: Arc::clone(&self.tok),
                fed: 1,
                step: 0,
                out: TensorData::zeros(ElementType::F32, vec![1]),
            }))
        }
    }
    struct Req {
        is_enc: bool,
        device: String,
        fail: Arc<AtomicBool>,
        tok: Arc<AtomicI32>,
        fed: usize,
        step: usize,
        out: TensorData,
    }
    impl OvInferRequest for Req {
        fn set_tensor(&mut self, name: &str, data: &TensorData) -> Result<()> {
            if name == "position_ids" {
                self.fed = data.to_i64()?.len();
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
            Ok(self.out.clone())
        }
        fn get_output_tensor_by_index(&self, _: usize) -> Result<TensorData> {
            Ok(self.out.clone())
        }
        fn infer(&mut self) -> Result<()> {
            if self.device != CPU && self.fail.load(Ordering::Relaxed) {
                return Err(OpenVinoError::DeviceLost("ZE_RESULT_ERROR_DEVICE_LOST".into()));
            }
            if self.is_enc {
                let v: Vec<f32> = (0..104 * 8).map(|i| (i % 11) as f32 * 0.1).collect();
                self.out = TensorData::from_f32(vec![104, 8], &v);
                return Ok(());
            }
            let mut logits = vec![-5.0_f32; self.fed * 32];
            let chosen = if self.step == 0 { self.tok.load(Ordering::Relaxed) as usize } else { 30 };
            for r in 0..self.fed {
                logits[r * 32 + chosen] = 5.0;
            }
            self.step += 1;
            self.out = TensorData::from_f32(vec![1, self.fed, 32], &logits);
            Ok(())
        }
        fn start_async(&mut self) -> Result<()> {
            self.infer()
        }
        fn wait(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<()> {
            self.step = 0;
            Ok(())
        }
    }
    impl OpenVinoRuntime for FlipRuntime {
        fn available_devices(&self) -> Result<Vec<String>> {
            Ok(vec![NPU.into(), CPU.into()])
        }
        fn get_device_property(&self, _: &str, _: &str) -> Result<String> {
            Ok(String::new())
        }
        fn set_device_property(&self, _: &str, _: &BTreeMap<String, PropertyValue>) -> Result<()> {
            Ok(())
        }
        fn read_model(&self, _: &Path) -> Result<Box<dyn OvModel>> {
            Err(OpenVinoError::Unsupported("u".into()))
        }
        fn read_model_from_memory(&self, xml: &str, bin: &[u8]) -> Result<Box<dyn OvModel>> {
            validate_ir(&skryb_openvino::graph::SerializedIr {
                name: "dec".into(),
                xml: xml.to_owned(),
                bin: bin.to_vec(),
            })?;
            self.cpu_sliced_xmls.lock().unwrap().push(xml.to_owned());
            Ok(Box::new(MemModel))
        }
        fn compile_model(
            &self,
            _: &dyn OvModel,
            device: &str,
            cfg: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            if let (Some(PropertyValue::Str(d)), Some(PropertyValue::Int(id))) =
                (cfg.get("CACHE_DIR"), cfg.get("CACHE_BLOB_ID"))
            {
                let _ = fs::create_dir_all(d);
                let _ = fs::write(Path::new(d).join(format!("{id}.blob")), b"blob");
            }
            Ok(Arc::new(Comp {
                is_enc: false,
                device: device.to_owned(),
                fail: Arc::clone(&self.fail_npu_infer),
                tok: Arc::clone(&self.emit_token),
            }))
        }
        fn compile_model_from_file(
            &self,
            p: &Path,
            device: &str,
            cfg: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            if let (Some(PropertyValue::Str(d)), Some(PropertyValue::Int(id))) =
                (cfg.get("CACHE_DIR"), cfg.get("CACHE_BLOB_ID"))
            {
                let _ = fs::create_dir_all(d);
                let _ = fs::write(Path::new(d).join(format!("{id}.blob")), b"blob");
            }
            let is_enc = p.file_name().unwrap().to_string_lossy().contains("audio");
            Ok(Arc::new(Comp {
                is_enc,
                device: device.to_owned(),
                fail: Arc::clone(&self.fail_npu_infer),
                tok: Arc::clone(&self.emit_token),
            }))
        }
        fn create_host_tensor(&self, _: &str, _: ElementType, _: &[usize]) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
            Err(OpenVinoError::Unsupported("u".into()))
        }
    }

    struct AsyncDrafter {
        loaded: AtomicBool,
        disposed: AtomicBool,
    }
    impl DraftEngine for AsyncDrafter {
        fn load_model(&self) -> Result<()> {
            self.loaded.store(true, Ordering::Release);
            Ok(())
        }
        fn transcribe_text(&self, _: &AudioClip) -> Result<String> {
            Ok("draft".into())
        }
        fn dispose(&self) {
            self.disposed.store(true, Ordering::Release);
        }
    }

    let fail = Arc::new(AtomicBool::new(false));
    let tok = Arc::new(AtomicI32::new(12));
    let cpu_sliced_xmls = Arc::new(Mutex::new(Vec::new()));
    let rt = Arc::new(FlipRuntime {
        fail_npu_infer: Arc::clone(&fail),
        emit_token: Arc::clone(&tok),
        cpu_sliced_xmls: Arc::clone(&cpu_sliced_xmls),
    });
    let emb: Vec<u16> = (0..32 * 8).map(|i| f32_to_bf16((i % 5) as f32 * 0.1)).collect();

    // Test Jais-ASR end-to-end (decision tag + Arabic vowel strip + IFM-NoTranscript -> empty).
    let jais = OpenVinoJaisAsrAdapter::new(
        dir.clone(),
        8,
        emb.clone(),
        vec![30],
        true,
        Arc::clone(&rt) as Arc<dyn OpenVinoRuntime>,
        Arc::new(JaisTok),
    )
    .with_crash_identity("0.43.0", "driver-1");
    jais.load_model().unwrap();
    let clip = AudioClip::new(vec![0.1; SAMPLE_RATE], SAMPLE_RATE);
    assert_eq!(jais.transcribe(&clip).unwrap().text, "مرحبا");
    tok.store(15, Ordering::Relaxed);
    assert_eq!(jais.transcribe(&clip).unwrap().text, "");
    jais.dispose();

    // Test Qwen async drafter load on NPU and automatic disposal on mid-session CPU fallback.
    tok.store(12, Ordering::Relaxed);
    let drafter = Arc::new(AsyncDrafter { loaded: AtomicBool::new(false), disposed: AtomicBool::new(false) });
    let qwen = OpenVinoQwen3AsrAdapter::new(
        "Qwen3-ASR",
        dir.clone(),
        "en",
        8,
        emb,
        vec![30],
        rt,
        Arc::new(JaisTok),
        Arc::new(QwenPromptStrategy),
        Some(Arc::clone(&drafter) as Arc<dyn DraftEngine>),
    )
    .with_crash_identity("0.43.0", "driver-1");
    qwen.load_model().unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !qwen.has_drafter() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(drafter.loaded.load(Ordering::Acquire));

    fail.store(true, Ordering::Relaxed);
    let recovered = qwen.transcribe(&clip).unwrap();
    assert!(!recovered.text.is_empty());
    assert_eq!(qwen.encoder_device().as_deref(), Some(CPU));
    assert!(qwen.device_note().unwrap().contains("stopped working"));
    assert!(drafter.disposed.load(Ordering::Acquire));
    assert!(!qwen.has_drafter());
    // CPU decoder fallback compiled the tail-sliced IR.
    assert!(cpu_sliced_xmls.lock().unwrap().iter().all(|xml| xml.contains("type=\"Slice\"")));
    assert!(!cpu_sliced_xmls.lock().unwrap().is_empty());

    qwen.dispose();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn diarizer_falls_back_to_cpu_bucket_544_and_removes_legacy_files() {
    let dir = temp_dir("diar-cpu-fallback");
    let mut paths = BTreeMap::new();
    for rows in STEP_BUCKETS {
        let p = dir.join(graph_filename(rows));
        fs::write(&p, "<net/>").unwrap();
        fs::write(p.with_extension("bin"), b"w").unwrap();
        paths.insert(rows, p);
    }
    fs::write(dir.join(LEGACY_GRAPH_FILENAME), b"old").unwrap();
    fs::write(dir.join("diarizer-step.bin"), b"old").unwrap();
    fs::create_dir_all(dir.join("compiled-npu")).unwrap();
    fs::write(dir.join("compiled-npu").join("1.blob"), b"old").unwrap();

    struct CpuOnlyDiarRuntime;
    struct CpuComp;
    impl OvCompiledModel for CpuComp {
        fn get_property(&self, key: &str) -> Result<String> {
            Ok(if key == "EXECUTION_DEVICES" { CPU.into() } else { String::new() })
        }
        fn output_names(&self) -> Result<Vec<String>> {
            Ok(vec!["logits".into()])
        }
        fn input_shape(&self, _: &str) -> Result<Vec<usize>> {
            Ok(vec![1, STEP_ROWS, 4])
        }
        fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
            Ok(Box::new(CpuReq))
        }
    }
    struct CpuReq;
    impl OvInferRequest for CpuReq {
        fn set_tensor(&mut self, _: &str, _: &TensorData) -> Result<()> {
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
            Ok(TensorData::from_f32(vec![STEP_ROWS * 8, 2], &vec![0.5; STEP_ROWS * 16]))
        }
        fn get_output_tensor_by_index(&self, _: usize) -> Result<TensorData> {
            Err(OpenVinoError::Unsupported("u".into()))
        }
        fn infer(&mut self) -> Result<()> {
            Ok(())
        }
        fn start_async(&mut self) -> Result<()> {
            Ok(())
        }
        fn wait(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<()> {
            Ok(())
        }
    }
    impl OpenVinoRuntime for CpuOnlyDiarRuntime {
        fn available_devices(&self) -> Result<Vec<String>> {
            Ok(vec![CPU.into()])
        }
        fn get_device_property(&self, _: &str, _: &str) -> Result<String> {
            Ok(String::new())
        }
        fn set_device_property(&self, _: &str, _: &BTreeMap<String, PropertyValue>) -> Result<()> {
            Ok(())
        }
        fn read_model(&self, _: &Path) -> Result<Box<dyn OvModel>> {
            Err(OpenVinoError::Unsupported("u".into()))
        }
        fn read_model_from_memory(&self, _: &str, _: &[u8]) -> Result<Box<dyn OvModel>> {
            Err(OpenVinoError::Unsupported("u".into()))
        }
        fn compile_model(
            &self,
            _: &dyn OvModel,
            _: &str,
            _: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            Err(OpenVinoError::Unsupported("u".into()))
        }
        fn compile_model_from_file(
            &self,
            _: &Path,
            device: &str,
            _: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            if device == NPU {
                return Err(OpenVinoError::runtime("no NPU present"));
            }
            Ok(Arc::new(CpuComp))
        }
        fn create_host_tensor(&self, _: &str, _: ElementType, _: &[usize]) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
            Err(OpenVinoError::Unsupported("u".into()))
        }
    }

    let diar = OpenVinoDiarizer::load(&CpuOnlyDiarRuntime, &dir, &paths, 4, 8, 2).unwrap();
    assert_eq!(diar.device, CPU);
    assert_eq!(diar.bucket_sizes(), vec![STEP_ROWS]);
    assert!(!dir.join(LEGACY_GRAPH_FILENAME).exists());
    assert!(!dir.join("compiled-npu").exists());
    assert!(!compared_before(&dir.join("nonexistent.blob")));

    let (logits, frames) = diar.forward(&[0.1; 100 * 4], 100).unwrap();
    assert_eq!((frames, logits.len()), (800, 1600));
    diar.dispose();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parakeet_compile_length_with_static_ir_eliminates_shapeof_and_range() {
    use skryb_openvino::parakeet::{compile_length_with_static, whole_compile_way};
    use skryb_openvino::parakeet_graph::{ParakeetEncoderConfig, build_encoder};
    use skryb_openvino::safetensors::MemoryWeights;

    let dir = temp_dir("parakeet-static-ir");
    let ir_path = dir.join(IR_FILENAME);
    fs::write(&ir_path, "<net/>").unwrap();
    fs::write(ir_path.with_extension("bin"), b"weights").unwrap();

    let cfg =
        ParakeetEncoderConfig { width: 16, heads: 2, layers: 1, n_mels: 8, conv_channels: 8, longest_positions: 32 };
    let mut w = MemoryWeights::new();
    let c = cfg.conv_channels;
    let d = cfg.width;
    let ff = d * 2;
    w.insert_f32("encoder.subsampling.layers.0.weight", vec![c, 1, 3, 3], vec![0.05; c * 9]);
    w.insert_f32("encoder.subsampling.layers.0.bias", vec![c], vec![0.0; c]);
    for &(dw, pw) in &[(2, 3), (5, 6)] {
        w.insert_f32(format!("encoder.subsampling.layers.{dw}.weight"), vec![c, 1, 3, 3], vec![0.05; c * 9]);
        w.insert_f32(format!("encoder.subsampling.layers.{dw}.bias"), vec![c], vec![0.0; c]);
        w.insert_f32(format!("encoder.subsampling.layers.{pw}.weight"), vec![c, c, 1, 1], vec![0.02; c * c]);
        w.insert_f32(format!("encoder.subsampling.layers.{pw}.bias"), vec![c], vec![0.0; c]);
    }
    let flat = c * cfg.n_mels / 8;
    w.insert_f32("encoder.subsampling.linear.weight", vec![d, flat], vec![0.01; d * flat]);
    w.insert_f32("encoder.subsampling.linear.bias", vec![d], vec![0.0; d]);
    let p = "encoder.layers.0.";
    for ln in ["norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"] {
        w.insert_f32(format!("{p}{ln}.weight"), vec![d], vec![1.0; d]);
        w.insert_f32(format!("{p}{ln}.bias"), vec![d], vec![0.0; d]);
    }
    for ff_name in ["feed_forward1", "feed_forward2"] {
        w.insert_f32(format!("{p}{ff_name}.linear1.weight"), vec![ff, d], vec![0.02; ff * d]);
        w.insert_f32(format!("{p}{ff_name}.linear2.weight"), vec![d, ff], vec![0.02; d * ff]);
    }
    for proj in ["q_proj", "k_proj", "v_proj", "o_proj", "relative_k_proj"] {
        w.insert_f32(format!("{p}self_attn.{proj}.weight"), vec![d, d], vec![0.02; d * d]);
    }
    w.insert_f32(format!("{p}self_attn.bias_u"), vec![cfg.heads, d / cfg.heads], vec![0.0; d]);
    w.insert_f32(format!("{p}self_attn.bias_v"), vec![cfg.heads, d / cfg.heads], vec![0.0; d]);
    w.insert_f32(format!("{p}conv.pointwise_conv1.weight"), vec![2 * d, d, 1], vec![0.02; 2 * d * d]);
    w.insert_f32(format!("{p}conv.depthwise_conv.weight"), vec![d, 1, 9], vec![0.05; d * 9]);
    w.insert_f32(format!("{p}conv.pointwise_conv2.weight"), vec![d, d, 1], vec![0.02; d * d]);
    w.insert_f32(format!("{p}conv.norm.weight"), vec![d], vec![1.0; d]);
    w.insert_f32(format!("{p}conv.norm.bias"), vec![d], vec![0.0; d]);
    w.insert_f32(format!("{p}conv.norm.running_mean"), vec![d], vec![0.0; d]);
    w.insert_f32(format!("{p}conv.norm.running_var"), vec![d], vec![1.0; d]);

    struct StaticCaptureRuntime {
        seen_xmls: Mutex<Vec<String>>,
    }
    struct M;
    impl OvModel for M {
        fn friendly_name(&self) -> String {
            "parakeet-encoder".into()
        }
        fn clone_model(&self) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(Self))
        }
        fn reshape(&mut self, _: &BTreeMap<String, Vec<i64>>) -> Result<()> {
            panic!("static per-length compile must not reshape the dynamic model");
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }
    struct C;
    impl OvCompiledModel for C {
        fn get_property(&self, _: &str) -> Result<String> {
            Ok(NPU.into())
        }
        fn output_names(&self) -> Result<Vec<String>> {
            Ok(vec!["encoded".into(), "encoded_length".into()])
        }
        fn input_shape(&self, _: &str) -> Result<Vec<usize>> {
            Ok(vec![1, 8, 64])
        }
        fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
            Ok(Box::new(R))
        }
    }
    struct R;
    impl OvInferRequest for R {
        fn set_tensor(&mut self, _: &str, _: &TensorData) -> Result<()> {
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
            Err(OpenVinoError::Unsupported("u".into()))
        }
        fn get_output_tensor_by_index(&self, idx: usize) -> Result<TensorData> {
            if idx == 0 {
                let vals: Vec<f32> = (0..32).map(|i| i as f32 * 0.1 - 1.5).collect();
                Ok(TensorData::from_f32(vec![1, 8, 4], &vals))
            } else {
                Ok(TensorData::from_i64(vec![1], &[8]))
            }
        }
        fn infer(&mut self) -> Result<()> {
            Ok(())
        }
        fn start_async(&mut self) -> Result<()> {
            Ok(())
        }
        fn wait(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<()> {
            Ok(())
        }
    }
    impl OpenVinoRuntime for StaticCaptureRuntime {
        fn available_devices(&self) -> Result<Vec<String>> {
            Ok(vec![NPU.into(), CPU.into()])
        }
        fn get_device_property(&self, _: &str, _: &str) -> Result<String> {
            Ok(String::new())
        }
        fn set_device_property(&self, _: &str, _: &BTreeMap<String, PropertyValue>) -> Result<()> {
            Ok(())
        }
        fn read_model(&self, _: &Path) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(M))
        }
        fn read_model_from_memory(&self, xml: &str, bin: &[u8]) -> Result<Box<dyn OvModel>> {
            let summary = validate_ir(&skryb_openvino::graph::SerializedIr {
                name: "parakeet-static".into(),
                xml: xml.to_owned(),
                bin: bin.to_vec(),
            })?;
            assert_eq!(summary.op_counts.get("ShapeOf").copied().unwrap_or(0), 0);
            assert_eq!(summary.op_counts.get("Range").copied().unwrap_or(0), 0);
            assert_eq!(summary.parameters["features"], vec![1, 8, 64]);
            assert!(xml.contains("type=\"Const\""));
            assert!(!xml.contains("type=\"Constant\""));
            self.seen_xmls.lock().unwrap().push(xml.to_owned());
            Ok(Box::new(M))
        }
        fn compile_model(
            &self,
            _: &dyn OvModel,
            _: &str,
            _: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            Ok(Arc::new(C))
        }
        fn compile_model_from_file(
            &self,
            _: &Path,
            _: &str,
            _: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            Ok(Arc::new(C))
        }
        fn create_host_tensor(&self, _: &str, _: ElementType, _: &[usize]) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
            Err(OpenVinoError::Unsupported("u".into()))
        }
    }

    let weights = Arc::new(w);
    let builder: skryb_openvino::parakeet::StaticIrBuilder =
        Arc::new(move |frames| build_encoder(weights.as_ref(), cfg, Some(frames)));
    let rt = StaticCaptureRuntime { seen_xmls: Mutex::new(Vec::new()) };
    compile_length_with_static(
        &rt,
        &M,
        &ir_path,
        &dir.join("compiled"),
        NPU,
        64,
        &whole_compile_way(),
        true,
        "0.43.0",
        "fp",
        Some(&builder),
    )
    .unwrap();
    assert_eq!(rt.seen_xmls.lock().unwrap().len(), 1);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn crafted_zip_bomb_zip64_and_safetensors_traversal_are_rejected() {
    use skryb_openvino::safetensors::{Safetensors, open_checkpoint};

    let dir = temp_dir("security-checks");

    // 1. Safetensors header exceeding 100 MiB is rejected before allocating.
    let huge_hdr = dir.join("huge.safetensors");
    let over_cap: u64 = 101 * 1024 * 1024;
    fs::write(&huge_hdr, over_cap.to_le_bytes()).unwrap();
    assert!(Safetensors::open(&huge_hdr).is_err());

    // 2. Sharded safetensors index path traversal is rejected.
    for bad_shard in ["../escape.safetensors", "C:\\Windows\\system.safetensors", "sub/a.safetensors"] {
        let snap = dir.join("snap");
        let _ = fs::remove_dir_all(&snap);
        fs::create_dir_all(&snap).unwrap();
        let idx = serde_json::json!({ "weight_map": { "w": bad_shard } });
        fs::write(snap.join("model.safetensors.index.json"), idx.to_string()).unwrap();
        assert!(open_checkpoint(&snap).is_err(), "expected rejection for shard {bad_shard}");
    }

    // 3. ZIP bomb claiming small uncompressed size but inflating past limit is rejected.
    let build_crafted_zip = |declared_uncomp: u32, payload: &[u8], zip64_count: bool, trailing: &[u8]| -> Vec<u8> {
        let name = b"openvino/libs/openvino_c.dll";
        let crc = crc32fast::hash(payload);
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::best());
        enc.write_all(payload).unwrap();
        let comp = enc.finish().unwrap();

        let mut z = Vec::new();
        z.extend_from_slice(b"PK\x03\x04");
        z.extend_from_slice(&20_u16.to_le_bytes());
        z.extend_from_slice(&0_u16.to_le_bytes());
        z.extend_from_slice(&8_u16.to_le_bytes());
        z.extend_from_slice(&0_u32.to_le_bytes());
        z.extend_from_slice(&crc.to_le_bytes());
        z.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        z.extend_from_slice(&declared_uncomp.to_le_bytes());
        z.extend_from_slice(&(name.len() as u16).to_le_bytes());
        z.extend_from_slice(&0_u16.to_le_bytes());
        z.extend_from_slice(name);
        z.extend_from_slice(&comp);

        let cd_off = z.len() as u32;
        let mut cd = Vec::new();
        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&20_u16.to_le_bytes());
        cd.extend_from_slice(&20_u16.to_le_bytes());
        cd.extend_from_slice(&0_u16.to_le_bytes());
        cd.extend_from_slice(&8_u16.to_le_bytes());
        cd.extend_from_slice(&0_u32.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        cd.extend_from_slice(&declared_uncomp.to_le_bytes());
        cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0_u16.to_le_bytes());
        cd.extend_from_slice(&0_u16.to_le_bytes());
        cd.extend_from_slice(&0_u16.to_le_bytes());
        cd.extend_from_slice(&0_u16.to_le_bytes());
        cd.extend_from_slice(&0_u32.to_le_bytes());
        cd.extend_from_slice(&0_u32.to_le_bytes());
        cd.extend_from_slice(name);

        let cd_sz = cd.len() as u32;
        z.extend_from_slice(&cd);
        z.extend_from_slice(b"PK\x05\x06");
        z.extend_from_slice(&0_u32.to_le_bytes());
        let cnt: u16 = if zip64_count { u16::MAX } else { 1 };
        z.extend_from_slice(&cnt.to_le_bytes());
        z.extend_from_slice(&cnt.to_le_bytes());
        z.extend_from_slice(&cd_sz.to_le_bytes());
        z.extend_from_slice(&cd_off.to_le_bytes());
        z.extend_from_slice(&0_u16.to_le_bytes());
        z.extend_from_slice(trailing);
        z
    };

    let bomb_path = dir.join("bomb.whl");
    fs::write(&bomb_path, build_crafted_zip(16, &[b'A'; 4096], false, &[])).unwrap();
    assert!(extract_wheel_dlls(&bomb_path, &dir.join("out1")).is_err());

    let giant_path = dir.join("giant.whl");
    fs::write(&giant_path, build_crafted_zip(300 * 1024 * 1024, b"tiny", false, &[])).unwrap();
    assert!(extract_wheel_dlls(&giant_path, &dir.join("out2")).is_err());

    let zip64_path = dir.join("zip64.whl");
    fs::write(&zip64_path, build_crafted_zip(4, b"tiny", true, &[])).unwrap();
    assert!(extract_wheel_dlls(&zip64_path, &dir.join("out3")).is_err());

    let trailing_path = dir.join("trailing.whl");
    fs::write(&trailing_path, build_crafted_zip(4, b"tiny", false, b"junk")).unwrap();
    assert!(extract_wheel_dlls(&trailing_path, &dir.join("out4")).is_err());

    let _ = fs::remove_dir_all(&dir);
}
