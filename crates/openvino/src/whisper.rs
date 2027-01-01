//! OpenVINO Whisper large-v3 turbo runner: NPUW folded encoder on NPU and stateful int8 decoder on CPU.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::devices::{CPU, GraphVariant, NPU, npu_config, saved_as, shown};
use crate::graph::rewrite_ir_score_last_rows_only;
use crate::int8_weights::widen_bf16;
use crate::runtime::{OpenVinoRuntime, OvCompiledModel, OvInferRequest, PropertyValue, TensorData};
use crate::whisper_features::log_mel_spectrogram_with_bins;
use crate::whisper_graph::{DECODER_FILENAME, ENCODER_FILENAME, WINDOW_FRAMES};
use crate::{OpenVinoError, Result, remove_readonly_dir_all};

pub const EXPORT_DIRECTORY_NAME: &str = ".openvino";
pub const CACHE_DIRECTORY_NAME: &str = "compiled";
const STALE_CACHE_DIRECTORY: &str = "compiled-npu";

/// NPUW folded + dynamic quantization config for Whisper's 32-layer encoder on NPU.
pub fn whisper_npu_encoder_config() -> BTreeMap<String, PropertyValue> {
    let mut cfg = npu_config();
    cfg.insert("PERFORMANCE_HINT".to_owned(), PropertyValue::from("LATENCY"));
    cfg.insert("NPU_USE_NPUW".to_owned(), PropertyValue::from("YES"));
    cfg.insert("NPUW_FOLD".to_owned(), PropertyValue::from("YES"));
    cfg.insert("NPUW_DQ".to_owned(), PropertyValue::from("YES"));
    cfg
}

/// CPU decoder config using all cores (`ANY_CORE`) instead of OpenVINO's default 2-core pick.
pub fn whisper_cpu_decoder_config(threads: usize) -> BTreeMap<String, PropertyValue> {
    let mut cfg = BTreeMap::new();
    cfg.insert("PERFORMANCE_HINT".to_owned(), PropertyValue::from("LATENCY"));
    cfg.insert("INFERENCE_NUM_THREADS".to_owned(), PropertyValue::Int(threads.max(1) as i64));
    cfg.insert("SCHEDULING_CORE_TYPE".to_owned(), PropertyValue::from("ANY_CORE"));
    cfg
}

struct LoadedWhisper {
    encoder: Arc<dyn OvCompiledModel>,
    encoder_req: Box<dyn OvInferRequest>,
    decoder_req: Box<dyn OvInferRequest>,
    encoder_device: String,
    cross_names: Vec<String>,
}

/// Greedy Whisper decoder over one 30-second window with NPU encoder and CPU stateful decoder.
pub struct OpenVinoWhisper {
    files_dir: PathBuf,
    d_model: usize,
    num_mel_bins: usize,
    eos_token_id: i32,
    max_target_positions: usize,
    embedding_bf16: Vec<u16>,
    suppressed_tokens: HashSet<i32>,
    begin_suppress_tokens: Vec<i32>,
    cpu_threads: usize,
    runtime: Arc<dyn OpenVinoRuntime>,
    loaded: Mutex<Option<LoadedWhisper>>,
}

impl OpenVinoWhisper {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        files_dir: PathBuf,
        d_model: usize,
        num_mel_bins: usize,
        eos_token_id: i32,
        max_target_positions: usize,
        embedding_bf16: Vec<u16>,
        suppressed_tokens: Vec<i32>,
        begin_suppress_tokens: Vec<i32>,
        runtime: Arc<dyn OpenVinoRuntime>,
    ) -> Self {
        let cpu_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        Self {
            files_dir,
            d_model,
            num_mel_bins,
            eos_token_id,
            max_target_positions,
            embedding_bf16,
            suppressed_tokens: suppressed_tokens.into_iter().collect(),
            begin_suppress_tokens,
            cpu_threads,
            runtime,
            loaded: Mutex::new(None),
        }
    }

    pub fn load(&self) -> Result<()> {
        let enc_path = self.files_dir.join(ENCODER_FILENAME);
        let dec_path = self.files_dir.join(DECODER_FILENAME);
        let cache_dir = self.files_dir.join(CACHE_DIRECTORY_NAME);

        let encoder = match saved_as(&cache_dir, &enc_path, NPU, &whisper_npu_encoder_config(), &GraphVariant::None)
            .and_then(|(opts, _)| self.runtime.compile_model_from_file(&enc_path, NPU, &opts))
        {
            Ok(cm) => cm,
            Err(err) => {
                log::warn!("The NPU refused Whisper's encoder; falling back to CPU: {err}");
                self.runtime.compile_model_from_file(&enc_path, CPU, &BTreeMap::new())?
            }
        };
        let reported = encoder.get_property("EXECUTION_DEVICES").unwrap_or_else(|_| CPU.to_owned());
        let encoder_device = shown(&reported);
        let cross_names = encoder.output_names()?;
        let encoder_req = encoder.create_infer_request()?;

        let dec_cfg = whisper_cpu_decoder_config(self.cpu_threads);
        let dec_xml = std::fs::read_to_string(&dec_path)?;
        let dec_bin = std::fs::read(dec_path.with_extension("bin"))?;
        let sliced = rewrite_ir_score_last_rows_only(&dec_xml, &dec_bin, 1)?;
        let dec_model = self.runtime.read_model_from_memory(&sliced.xml, &sliced.bin)?;
        let decoder = self.runtime.compile_model(dec_model.as_ref(), CPU, &dec_cfg)?;
        let decoder_req = decoder.create_infer_request()?;

        let _ = remove_readonly_dir_all(&self.files_dir.join(STALE_CACHE_DIRECTORY));
        *self.loaded.lock().unwrap() =
            Some(LoadedWhisper { encoder, encoder_req, decoder_req, encoder_device, cross_names });
        Ok(())
    }

    pub fn encoder_device(&self) -> Option<String> {
        self.loaded.lock().unwrap().as_ref().map(|l| l.encoder_device.clone())
    }

    pub fn begin_suppress_tokens(&self) -> &[i32] {
        &self.begin_suppress_tokens
    }

    /// Computes a 30-second log10-mel spectrogram from 16 kHz `samples` and runs greedy decoding.
    pub fn generate(&self, samples: &[f32], prompt: &[i32], begin_suppress: &[i32]) -> Result<Vec<i32>> {
        let mel = log_mel_spectrogram_with_bins(samples, self.num_mel_bins);
        self.generate_from_mel(&mel, prompt, begin_suppress)
    }

    /// Runs greedy decoding for a `[num_mel_bins, 3000]` log-mel spectrogram given `prompt` token IDs.
    pub fn generate_from_mel(&self, mel: &[f32], prompt: &[i32], begin_suppress: &[i32]) -> Result<Vec<i32>> {
        let mut guard = self.loaded.lock().unwrap();
        let loaded = guard.as_mut().ok_or_else(|| OpenVinoError::runtime("Whisper model is not loaded."))?;
        let _keep_enc_alive = &loaded.encoder;
        let expected_mel = self.num_mel_bins * WINDOW_FRAMES;
        if mel.len() != expected_mel {
            return Err(OpenVinoError::runtime(format!(
                "Whisper mel spectrogram expected {expected_mel} floats, got {}",
                mel.len()
            )));
        }

        loaded.encoder_req.set_tensor("mel", &TensorData::from_f32(vec![1, self.num_mel_bins, WINDOW_FRAMES], mel))?;
        loaded.encoder_req.infer()?;

        loaded.decoder_req.reset_state()?;
        for name in &loaded.cross_names {
            let tensor = loaded.encoder_req.get_tensor(name)?;
            loaded.decoder_req.set_tensor(name, &tensor)?;
        }

        let mut logits = self.decoder_step(&mut *loaded.decoder_req, prompt, 0)?;
        for &tok in begin_suppress {
            if let Some(slot) = logits.get_mut(tok as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }

        let mut tokens = Vec::new();
        let limit = self.max_target_positions.saturating_sub(prompt.len() + 1);
        loop {
            for &sup in &self.suppressed_tokens {
                if let Some(slot) = logits.get_mut(sup as usize) {
                    *slot = f32::NEG_INFINITY;
                }
            }
            let token = argmax(&logits);
            if token == self.eos_token_id || tokens.len() >= limit {
                return Ok(tokens);
            }
            tokens.push(token);
            let pos = prompt.len() + tokens.len() - 1;
            logits = self.decoder_step(&mut *loaded.decoder_req, &[token], pos)?;
        }
    }

    fn decoder_step(&self, req: &mut dyn OvInferRequest, ids: &[i32], start_pos: usize) -> Result<Vec<f32>> {
        let vocab_rows = self.embedding_bf16.len() / self.d_model;
        let mut embeds = Vec::with_capacity(ids.len() * self.d_model);
        for &id in ids {
            let row = (id.max(0) as usize).min(vocab_rows.saturating_sub(1));
            let slice = &self.embedding_bf16[row * self.d_model..(row + 1) * self.d_model];
            embeds.extend_from_slice(&widen_bf16(slice));
        }
        let pos: Vec<i64> = (start_pos as i64..(start_pos + ids.len()) as i64).collect();
        req.set_tensor("inputs_embeds", &TensorData::from_f32(vec![1, ids.len(), self.d_model], &embeds))?;
        req.set_tensor("position_ids", &TensorData::from_i64(vec![1, ids.len()], &pos))?;
        req.infer()?;
        let out = req.get_tensor("logits")?;
        let vocab = *out.shape.last().unwrap_or(&1);
        let all = out.to_f32()?;
        Ok(all[all.len().saturating_sub(vocab)..].to_vec())
    }

    pub fn dispose(&self) {
        *self.loaded.lock().unwrap() = None;
    }
}

fn argmax(values: &[f32]) -> i32 {
    let mut best_i = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::int8_weights::f32_to_bf16;
    use crate::runtime::{ElementType, OvModel, OvTensor};
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockWhisperCompiled {
        is_encoder: bool,
        device: String,
        vocab: usize,
        eos: i32,
        resets: Arc<AtomicUsize>,
    }

    impl OvCompiledModel for MockWhisperCompiled {
        fn get_property(&self, key: &str) -> Result<String> {
            if key == "EXECUTION_DEVICES" { Ok(self.device.clone()) } else { Ok(String::new()) }
        }
        fn output_names(&self) -> Result<Vec<String>> {
            if self.is_encoder { Ok(vec!["cross_k.0".into(), "cross_v.0".into()]) } else { Ok(vec!["logits".into()]) }
        }
        fn input_shape(&self, _: &str) -> Result<Vec<usize>> {
            Ok(vec![1, 16, WINDOW_FRAMES])
        }
        fn create_infer_request(&self) -> Result<Box<dyn OvInferRequest>> {
            Ok(Box::new(MockWhisperReq {
                is_encoder: self.is_encoder,
                vocab: self.vocab,
                eos: self.eos,
                resets: Arc::clone(&self.resets),
                step: 0,
                tensors: BTreeMap::new(),
            }))
        }
    }

    struct MockWhisperReq {
        is_encoder: bool,
        vocab: usize,
        eos: i32,
        resets: Arc<AtomicUsize>,
        step: usize,
        tensors: BTreeMap<String, TensorData>,
    }

    impl OvInferRequest for MockWhisperReq {
        fn set_tensor(&mut self, name: &str, data: &TensorData) -> Result<()> {
            self.tensors.insert(name.to_owned(), data.clone());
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
        fn get_tensor(&self, name: &str) -> Result<TensorData> {
            self.tensors.get(name).cloned().ok_or_else(|| OpenVinoError::runtime(format!("missing tensor {name}")))
        }
        fn get_output_tensor_by_index(&self, _: usize) -> Result<TensorData> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
        fn infer(&mut self) -> Result<()> {
            if self.is_encoder {
                let dummy = TensorData::from_f32(vec![1, 2, 4, 4], &[0.5; 32]);
                self.tensors.insert("cross_k.0".into(), dummy.clone());
                self.tensors.insert("cross_v.0".into(), dummy);
                return Ok(());
            }
            assert!(self.tensors.contains_key("cross_k.0"));
            assert!(self.tensors.contains_key("cross_v.0"));
            // Prefer suppressed token 5 and begin-suppressed token 10 on step 0, falling back to token 20, then 21, then eos.
            let mut logits = vec![-10.0_f32; self.vocab];
            match self.step {
                0 => {
                    logits[5] = 9.0; // globally suppressed
                    logits[10] = 8.0; // begin-suppressed
                    logits[20] = 7.0; // allowed!
                }
                1 => {
                    logits[5] = 9.0; // globally suppressed
                    logits[21] = 6.0; // allowed!
                }
                _ => {
                    logits[self.eos as usize] = 10.0;
                }
            }
            self.step += 1;
            self.tensors.insert("logits".into(), TensorData::from_f32(vec![1, 1, self.vocab], &logits));
            Ok(())
        }
        fn start_async(&mut self) -> Result<()> {
            self.infer()
        }
        fn wait(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<()> {
            self.resets.fetch_add(1, Ordering::Relaxed);
            self.step = 0;
            Ok(())
        }
    }

    struct MockWhisperMemModel;
    impl OvModel for MockWhisperMemModel {
        fn friendly_name(&self) -> String {
            "whisper-decoder".into()
        }
        fn clone_model(&self) -> Result<Box<dyn OvModel>> {
            Ok(Box::new(Self))
        }
        fn reshape(&mut self, _: &BTreeMap<String, Vec<i64>>) -> Result<()> {
            Ok(())
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    struct MockWhisperRuntime {
        refuse_npu: bool,
        resets: Arc<AtomicUsize>,
        seen_decoder_cfg: Mutex<BTreeMap<String, PropertyValue>>,
        seen_decoder_xml: Mutex<Option<String>>,
    }

    impl OpenVinoRuntime for MockWhisperRuntime {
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
        fn read_model_from_memory(&self, xml: &str, bin: &[u8]) -> Result<Box<dyn OvModel>> {
            crate::graph::validate_ir(&crate::graph::SerializedIr {
                name: "whisper-dec".into(),
                xml: xml.to_owned(),
                bin: bin.to_vec(),
            })?;
            *self.seen_decoder_xml.lock().unwrap() = Some(xml.to_owned());
            Ok(Box::new(MockWhisperMemModel))
        }
        fn compile_model(
            &self,
            _: &dyn OvModel,
            device: &str,
            config: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            *self.seen_decoder_cfg.lock().unwrap() = config.clone();
            Ok(Arc::new(MockWhisperCompiled {
                is_encoder: false,
                device: device.to_owned(),
                vocab: 32,
                eos: 31,
                resets: Arc::clone(&self.resets),
            }))
        }
        fn compile_model_from_file(
            &self,
            xml_path: &Path,
            device: &str,
            _config: &BTreeMap<String, PropertyValue>,
        ) -> Result<Arc<dyn OvCompiledModel>> {
            let is_encoder = xml_path.file_name().unwrap_or_default().to_string_lossy().contains("encoder");
            if is_encoder && device == NPU && self.refuse_npu {
                return Err(OpenVinoError::runtime("NPU refused Whisper encoder"));
            }
            Ok(Arc::new(MockWhisperCompiled {
                is_encoder,
                device: device.to_owned(),
                vocab: 32,
                eos: 31,
                resets: Arc::clone(&self.resets),
            }))
        }
        fn create_host_tensor(&self, _: &str, _: ElementType, _: &[usize]) -> Result<Arc<Mutex<Box<dyn OvTensor>>>> {
            Err(OpenVinoError::Unsupported("unused".into()))
        }
    }

    #[test]
    fn whisper_enforces_suppression_masks_and_falls_back_to_cpu_when_npu_refuses() {
        let dir = std::env::temp_dir().join(format!("skryb-ov-wh-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let enc_p = dir.join(ENCODER_FILENAME);
        std::fs::write(&enc_p, "<net/>").unwrap();
        std::fs::write(enc_p.with_extension("bin"), b"w").unwrap();
        let mut g = crate::graph::IrGraph::new("whisper-decoder");
        let x = g.parameter(&[1, -1, 8], ElementType::F32, "inputs_embeds");
        let w = g.constant_f32(&[32, 8], &[0.1; 256]);
        let logits = g.matmul(x, w, false, true);
        g.set_tensor_name(logits, "logits");
        g.result(logits);
        g.serialize().write_to(&dir.join(DECODER_FILENAME)).unwrap();

        let resets = Arc::new(AtomicUsize::new(0));
        let rt = Arc::new(MockWhisperRuntime {
            refuse_npu: true,
            resets: Arc::clone(&resets),
            seen_decoder_cfg: Mutex::new(BTreeMap::new()),
            seen_decoder_xml: Mutex::new(None),
        });
        let emb: Vec<u16> = (0..32 * 8).map(|i| f32_to_bf16(i as f32 * 0.01)).collect();
        let whisper = OpenVinoWhisper::new(
            dir.clone(),
            8,
            16,
            31,
            64,
            emb,
            vec![5],
            vec![10, 31],
            Arc::clone(&rt) as Arc<dyn OpenVinoRuntime>,
        );
        whisper.load().unwrap();
        assert_eq!(whisper.encoder_device().as_deref(), Some("CPU"));
        let dec_cfg = rt.seen_decoder_cfg.lock().unwrap();
        assert_eq!(dec_cfg["SCHEDULING_CORE_TYPE"], PropertyValue::from("ANY_CORE"));
        assert!(dec_cfg.contains_key("INFERENCE_NUM_THREADS"));
        let dec_xml = rt.seen_decoder_xml.lock().unwrap().clone().unwrap();
        assert!(dec_xml.contains("type=\"Slice\""));
        assert!(dec_xml.contains("type=\"Const\""));

        let samples = vec![0.1_f32; 8_000];
        let tokens = whisper.generate(&samples, &[1, 2, 3], whisper.begin_suppress_tokens()).unwrap();
        assert_eq!(tokens, vec![20, 21]);
        assert_eq!(resets.load(Ordering::Relaxed), 1);

        whisper.dispose();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
