//! Integration tests covering end-to-end streaming pipelines, Parakeet, and native Nemotron.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use flate2::Compression;
use flate2::write::DeflateEncoder;
use serde_json::json;
use skryb_streaming::{
    AudioChunker, AudioRecorder, AudioSegment, CausalLogMel, FastConformerConfig, LiveStreamingController,
    LogMelConfig, NemoArchive, NemotronModel, NemotronStreamingEngine, PARAKEET_FRAME_SECONDS, ParakeetDecodeOutput,
    ParakeetFrameDecoder, ParakeetStreamingConfig, ParakeetStreamingEngine, PyTorchZipCheckpoint, Result, SAMPLE_RATE,
    StreamCompletion, StreamingEngine, StreamingError, TextOutputHandler, TokenFrame, parse_pytorch_pickle,
};
use skryb_text::Pipeline;

type FrameCallback = Box<dyn Fn(Vec<f32>) + Send + Sync>;

struct ChannelRecorder {
    on_frame: Mutex<Option<FrameCallback>>,
    recorded: Mutex<Vec<f32>>,
}

impl ChannelRecorder {
    fn new() -> Self {
        Self { on_frame: Mutex::new(None), recorded: Mutex::new(Vec::new()) }
    }

    fn feed_frame(&self, frame: Vec<f32>) {
        self.recorded.lock().unwrap().extend_from_slice(&frame);
        if let Some(cb) = self.on_frame.lock().unwrap().as_ref() {
            cb(frame);
        }
    }
}

impl AudioRecorder for ChannelRecorder {
    fn start_recording(&self, on_frame: FrameCallback) -> Result<()> {
        self.recorded.lock().unwrap().clear();
        *self.on_frame.lock().unwrap() = Some(on_frame);
        Ok(())
    }

    fn stop_recording(&self) -> Result<Option<AudioSegment>> {
        *self.on_frame.lock().unwrap() = None;
        let samples = self.recorded.lock().unwrap().clone();
        Ok(Some(AudioSegment::new(samples, SAMPLE_RATE)))
    }
}

#[derive(Default)]
struct OutputCollector {
    chunks: Mutex<Vec<String>>,
}

impl OutputCollector {
    fn joined(&self) -> String {
        self.chunks.lock().unwrap().concat()
    }
}

impl TextOutputHandler for OutputCollector {
    fn output(&self, text: &str) {
        self.chunks.lock().unwrap().push(text.to_owned());
    }
}

struct RampTokenDecoder;

impl ParakeetFrameDecoder for RampTokenDecoder {
    fn decode(&self, audio: &[f32], sample_rate: usize) -> Result<ParakeetDecodeOutput> {
        const WORD_SECONDS: f64 = 10.0 * PARAKEET_FRAME_SECONDS;
        let abs_start = audio[0].round() as i64;
        let start_sec = abs_start as f64 / sample_rate as f64;
        let end_sec = (abs_start + audio.len() as i64) as f64 / sample_rate as f64;
        let mut tokens = Vec::new();
        let mut k = (start_sec / WORD_SECONDS - 1e-9).ceil() as i64;
        while ((k + 1) as f64) * WORD_SECONDS <= end_sec + 1e-9 {
            let word = if k == 0 { "slash".to_owned() } else { format!("part{k}") };
            let rel_end = ((k + 1) as f64) * WORD_SECONDS - start_sec;
            let frame = ((rel_end / PARAKEET_FRAME_SECONDS).round() as usize).saturating_sub(1);
            tokens.push(TokenFrame::new(format!("\u{2581}{word}"), frame, frame + 1));
            k += 1;
        }
        Ok(ParakeetDecodeOutput::tokens(tokens))
    }
}

#[test]
fn parakeet_token_frames_flow_through_controller_and_streaming_pipeline() {
    let dictionary = json!({
        "version": 2,
        "options": { "remove_fillers": true },
        "rules": [
            {
                "type": "literal",
                "spoken": ["slash "],
                "replacement": "/",
                "enabled": true
            }
        ]
    });
    let pipeline = Pipeline::new(&dictionary, &serde_json::Value::Null).streaming();
    let recorder = Arc::new(ChannelRecorder::new());
    let output = Arc::new(OutputCollector::default());
    let controller = LiveStreamingController::new(recorder.clone(), output.clone()).with_pipeline(pipeline);

    let config = ParakeetStreamingConfig { cadence_seconds: 0.6, max_window_seconds: 2.0, ..Default::default() };
    let engine = ParakeetStreamingEngine::from_loaded(Arc::new(RampTokenDecoder), config);
    controller.set_engine(Some(Box::new(engine)));

    let completion: Arc<Mutex<Option<StreamCompletion>>> = Arc::new(Mutex::new(None));
    let sink = Arc::clone(&completion);
    controller.start(Box::new(move |c| *sink.lock().unwrap() = Some(c))).unwrap();

    let total_samples = (3.2 * SAMPLE_RATE as f64) as usize;
    let ramp: Vec<f32> = (0..total_samples).map(|i| i as f32).collect();
    let mut chunker = AudioChunker::for_seconds(0.1);
    for slice in ramp.chunks(731) {
        for frame in chunker.push(slice) {
            recorder.feed_frame(frame);
        }
    }
    if let Some(tail) = chunker.flush() {
        recorder.feed_frame(tail);
    }
    controller.stop();

    let guard = completion.lock().unwrap();
    let done = guard.as_ref().unwrap();
    assert!(done.error.is_none());
    assert!(!done.secret);
    assert_eq!(done.result.as_ref().unwrap().text, "slash part1 part2 part3");
    assert_eq!(output.joined(), "/part1 part2 part3");
}

#[test]
fn protocol4_pickle_with_stack_global_frame_memoize_build_and_strided_deflated_zip() {
    let mut pkl = Vec::new();
    // PROTO 4 + FRAME
    pkl.push(0x80);
    pkl.push(4);
    pkl.push(0x95);
    let frame_len_pos = pkl.len();
    pkl.extend_from_slice(&0u64.to_le_bytes());
    let frame_start = pkl.len();

    let push_short_str = |buf: &mut Vec<u8>, s: &str| {
        buf.push(0x8c);
        buf.push(s.len() as u8);
        buf.extend_from_slice(s.as_bytes());
    };

    // OrderedDict() via STACK_GLOBAL + MEMOIZE
    push_short_str(&mut pkl, "collections");
    push_short_str(&mut pkl, "OrderedDict");
    pkl.push(0x93); // STACK_GLOBAL
    pkl.push(0x94); // MEMOIZE -> memo[0]
    pkl.push(b')');
    pkl.push(b'R');
    pkl.push(0x94); // memo[1] = root dict

    push_short_str(&mut pkl, "weight");
    // _rebuild_parameter(_rebuild_tensor_v2(...), False, OrderedDict())
    push_short_str(&mut pkl, "torch._utils");
    push_short_str(&mut pkl, "_rebuild_parameter");
    pkl.push(0x93);

    push_short_str(&mut pkl, "torch._utils");
    push_short_str(&mut pkl, "_rebuild_tensor_v2");
    pkl.push(0x93);
    pkl.push(b'(');
    // Persistent storage tuple: ("storage", torch.FloatStorage, "0", "cpu", 7)
    pkl.push(b'(');
    push_short_str(&mut pkl, "storage");
    push_short_str(&mut pkl, "torch");
    push_short_str(&mut pkl, "FloatStorage");
    pkl.push(0x93);
    push_short_str(&mut pkl, "0");
    push_short_str(&mut pkl, "cpu");
    pkl.push(b'K');
    pkl.push(7);
    pkl.push(b't');
    pkl.push(b'Q');
    // storage_offset = 1
    pkl.push(b'K');
    pkl.push(1);
    // shape = (2, 3) via TUPLE2
    pkl.push(b'K');
    pkl.push(2);
    pkl.push(b'K');
    pkl.push(3);
    pkl.push(0x86);
    // transposed strides = (1, 2) via TUPLE2
    pkl.push(b'K');
    pkl.push(1);
    pkl.push(b'K');
    pkl.push(2);
    pkl.push(0x86);
    // requires_grad = False
    pkl.push(0x89);
    // backward_hooks = OrderedDict() via BINGET memo[0]
    pkl.push(b'h');
    pkl.push(0);
    pkl.push(b')');
    pkl.push(b'R');
    pkl.push(b't');
    pkl.push(b'R');

    // Finish _rebuild_parameter args (tensor, False, OrderedDict()) via TUPLE3
    pkl.push(0x89);
    pkl.push(b'h');
    pkl.push(0);
    pkl.push(b')');
    pkl.push(b'R');
    pkl.push(0x87);
    pkl.push(b'R');

    // SETITEM into root dict
    pkl.push(b's');

    // Attach _metadata via BUILD
    pkl.push(b'}');
    push_short_str(&mut pkl, "_metadata");
    pkl.push(b'}');
    pkl.push(b's');
    pkl.push(b'b');

    pkl.push(b'.');

    let frame_len = (pkl.len() - frame_start) as u64;
    pkl[frame_len_pos..frame_len_pos + 8].copy_from_slice(&frame_len.to_le_bytes());

    let parsed = parse_pytorch_pickle(&pkl).unwrap();
    assert_eq!(parsed["weight"].shape, vec![2, 3]);
    assert_eq!(parsed["weight"].strides, vec![1, 2]);
    assert_eq!(parsed["weight"].storage_offset, 1);

    // Storage has 7 f32s: [99.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0].
    // With offset=1, shape=[2,3], strides=[1,2]:
    // row 0: [s[1], s[3], s[5]] = [1.0, 3.0, 5.0]
    // row 1: [s[2], s[4], s[6]] = [2.0, 4.0, 6.0]
    let storage: Vec<u8> = [99.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let zip = build_deflated_zip(&[("model/data.pkl", &pkl), ("model/data/0", &storage)]);

    let mut ckpt = PyTorchZipCheckpoint::from_bytes(zip).unwrap();
    let tensor = ckpt.read_tensor_f32("weight").unwrap();
    assert_eq!(tensor.shape, vec![2, 3]);
    assert_eq!(tensor.data, vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
}

#[test]
fn deflated_zip_rejects_corrupted_crc32() {
    let zip = build_deflated_zip(&[("archive/data.pkl", b"\x80\x02}.")]);
    let mut bad = zip.clone();
    // Flip a byte in the CRC-32 field inside the central directory.
    let eocd = bad.len() - 22;
    let cd_offset = u32::from_le_bytes([bad[eocd + 16], bad[eocd + 17], bad[eocd + 18], bad[eocd + 19]]) as usize;
    bad[cd_offset + 16] ^= 0xff;
    let err = PyTorchZipCheckpoint::from_bytes(bad).err().expect("corrupt CRC must fail");
    assert!(matches!(err, StreamingError::Archive(_)));
}

#[test]
fn nemo_archive_opens_from_disk_with_pax_header_and_rejects_symlinks() {
    let temp = std::env::temp_dir().join(format!("skryb_streaming_test_{}.nemo", std::process::id()));
    let symlink_tar = build_tar_with_type("evil_link", b"target", b'2');
    assert!(NemoArchive::from_bytes(&symlink_tar).is_err());

    let pkl = build_empty_dict_ckpt();
    let vocab = b"<unk>\t0\n\xe2\x96\x81ok\t-1\n";
    let pax_tar = build_pax_tar(&[
        ("subdir/model_config.yaml", b"sample_rate: 16000\nencoder:\n  d_model: 12\n"),
        ("subdir/tokenizer.vocab", vocab),
        ("subdir/model_weights.ckpt", &pkl),
    ]);
    std::fs::write(&temp, &pax_tar).unwrap();

    let archive = NemoArchive::open(&temp).unwrap();
    assert_eq!(archive.config().d_model, 12);
    assert_eq!(archive.vocab().decode_ids(&[1]), "ok");
    let _ = std::fs::remove_file(&temp);
}

#[test]
fn gzipped_nemo_from_disk_spools_checkpoint_and_cleans_up_temp_file() {
    use flate2::write::GzEncoder;

    let temp = std::env::temp_dir().join(format!("skryb_streaming_gz_test_{}.nemo", std::process::id()));
    let pkl = build_empty_dict_ckpt();
    let vocab = b"<unk>\t0\n\xe2\x96\x81hello\t-1\n";
    let yaml = b"preprocessor:\n  window_size: 0.025\n  window_stride: 0.01\nsample_rate: 16000\nencoder:\n  att_context_size:\n  - - 70\n    - 13\n  - - 70\n    - 6\n";
    let raw_tar =
        build_pax_tar(&[("model_config.yaml", yaml), ("tokenizer.vocab", vocab), ("model_weights.ckpt", &pkl)]);
    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    gz.write_all(&raw_tar).unwrap();
    std::fs::write(&temp, gz.finish().unwrap()).unwrap();

    let count_spools = || {
        let prefix = format!("skryb-nemo-{}-", std::process::id());
        std::fs::read_dir(std::env::temp_dir())
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(&prefix))
            .count()
    };
    let before = count_spools();
    {
        let archive = NemoArchive::open(&temp).unwrap();
        assert_eq!((archive.config().att_left, archive.config().att_right), (70, 13));
        assert_eq!(archive.config().win_length, 400);
        assert_eq!(archive.config().hop_length, 160);
        assert_eq!(archive.vocab().decode_ids(&[1]), "hello");
    }
    assert_eq!(count_spools(), before);
    let _ = std::fs::remove_file(&temp);
}

#[test]
fn crafted_deflated_zip_with_huge_compressed_size_and_truncated_tar_fail_without_oom() {
    let mut zip = build_deflated_zip(&[("archive/data.pkl", b"\x80\x02}.")]);
    let eocd = zip.len() - 22;
    let cd_offset = u32::from_le_bytes([zip[eocd + 16], zip[eocd + 17], zip[eocd + 18], zip[eocd + 19]]) as usize;
    // Set compressed_size in the central directory to u32::MAX - 1 (non-ZIP64 sentinel).
    zip[cd_offset + 20..cd_offset + 24].copy_from_slice(&(u32::MAX - 1).to_le_bytes());
    assert!(matches!(PyTorchZipCheckpoint::from_bytes(zip).err().unwrap(), StreamingError::Archive(_)));

    // Truncated tar claiming a 32 MiB config on a 512-byte buffer must reject immediately.
    let mut huge_hdr = build_tar_block("model_config.yaml", 32 * 1024 * 1024, b'0').to_vec();
    huge_hdr.extend_from_slice(b"short");
    assert!(NemoArchive::from_bytes(&huge_hdr).is_err());
}

#[test]
fn mel_and_nemotron_engine_lifecycle_smoke() {
    let mel = CausalLogMel::new(LogMelConfig::default());
    let spec = mel.extract(&vec![0.01f32; 3200]);
    assert_eq!(spec.n_mels, 128);
    assert!(spec.n_frames > 0);
    assert!(spec.data.iter().all(|v| v.is_finite()));

    let mut engine =
        NemotronStreamingEngine::from_loader(|| Err(StreamingError::Model("synthetic failure".to_owned())));
    assert!(!engine.is_model_loaded());
    assert!(engine.load_model().is_err());
    assert!(!engine.is_model_loaded());

    // Verify default config dimensions match Nemotron 0.6B spec.
    let cfg = FastConformerConfig::default();
    assert_eq!(cfg.d_model, 1024);
    assert_eq!(cfg.n_layers, 24);
    assert_eq!(cfg.att_left, 70);
    assert_eq!(cfg.att_right, 13);
    assert_eq!(cfg.subsampled_freq(), 17);

    let flag = Arc::new(AtomicBool::new(false));
    let _ = NemotronModel::from_nemo_bytes(b"not a tar archive").unwrap_err();
    assert!(!flag.load(Ordering::Relaxed));
}

fn build_deflated_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut zip = Vec::new();
    let mut cd = Vec::new();
    for &(name, data) in entries {
        let lfh_offset = zip.len() as u32;
        let crc = crc32fast::hash(data);
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(data).unwrap();
        let comp = enc.finish().unwrap();
        let name_bytes = name.as_bytes();

        zip.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&8u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(name_bytes);
        zip.extend_from_slice(&comp);

        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&8u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&lfh_offset.to_le_bytes());
        cd.extend_from_slice(name_bytes);
    }

    let cd_offset = zip.len() as u32;
    let cd_size = cd.len() as u32;
    zip.extend_from_slice(&cd);
    zip.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    zip.extend_from_slice(&cd_size.to_le_bytes());
    zip.extend_from_slice(&cd_offset.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip
}

fn build_empty_dict_ckpt() -> Vec<u8> {
    build_deflated_zip(&[("archive/data.pkl", b"\x80\x02}.")])
}

fn build_tar_block(name: &str, size: usize, typeflag: u8) -> [u8; 512] {
    let mut hdr = [0u8; 512];
    let nb = name.as_bytes();
    hdr[..nb.len().min(100)].copy_from_slice(&nb[..nb.len().min(100)]);
    hdr[100..107].copy_from_slice(b"0000644");
    hdr[124..135].copy_from_slice(format!("{size:011o}").as_bytes());
    hdr[156] = typeflag;
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");
    hdr[148..156].fill(b' ');
    let sum: u32 = hdr.iter().map(|&b| b as u32).sum();
    hdr[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    hdr
}

fn build_tar_with_type(name: &str, data: &[u8], typeflag: u8) -> Vec<u8> {
    let mut tar = Vec::new();
    tar.extend_from_slice(&build_tar_block(name, data.len(), typeflag));
    tar.extend_from_slice(data);
    let rem = data.len() % 512;
    if rem != 0 {
        tar.resize(tar.len() + (512 - rem), 0);
    }
    tar.resize(tar.len() + 1024, 0);
    tar
}

fn build_pax_tar(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut tar = Vec::new();
    for &(path, data) in entries {
        let body = format!("path={path}\n");
        let mut total = body.len() + 2;
        loop {
            let candidate = format!("{total} {body}");
            if candidate.len() == total {
                break;
            }
            total = candidate.len();
        }
        let rec = format!("{total} {body}");
        let pax_bytes = rec.as_bytes();
        tar.extend_from_slice(&build_tar_block("PaxHeader", pax_bytes.len(), b'x'));
        tar.extend_from_slice(pax_bytes);
        let prem = pax_bytes.len() % 512;
        if prem != 0 {
            tar.resize(tar.len() + (512 - prem), 0);
        }

        tar.extend_from_slice(&build_tar_block("placeholder", data.len(), b'0'));
        tar.extend_from_slice(data);
        let rem = data.len() % 512;
        if rem != 0 {
            tar.resize(tar.len() + (512 - rem), 0);
        }
    }
    tar.resize(tar.len() + 1024, 0);
    tar
}
