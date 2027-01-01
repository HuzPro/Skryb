//! Opt-in Nemotron-3 Diarization comparison on real GPU and CPU against reference labels.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::Value;
use skryb_listen::Labeller;
use skryb_listen::cpu_diarizer::CpuDiarizer;
use skryb_listen::diarization::NativeDiarizer;

fn load_wav_mono_16k(path: &Path) -> Vec<f32> {
    let data = fs::read(path).expect("read wav");
    assert!(data.len() > 44 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE");
    let mut pos = 12;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if id == b"data" {
            let end = (pos + size).min(data.len());
            return data[pos..end].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect();
        }
        pos += size + (size & 1);
    }
    panic!("wav had no data chunk");
}

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("set {key}")))
}

#[test]
#[ignore = "requires real Nemotron-3-Diarization weights, nd.dll, nd_cpu_avx2.dll, and reference JSON"]
fn diarizer_gpu_and_cpu_match_reference_two_speaker_labels() {
    let raw = fs::read_to_string(env_path("SKRYB_REF_JSON")).expect("read reference JSON");
    let reference: Value = serde_json::from_str(&raw).expect("parse reference JSON");
    let expected: Vec<i32> = reference["diarizer_gpu"]["labels"]
        .as_array()
        .expect("labels array")
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();

    let snapshot = env_path("SKRYB_DIARIZER_SNAPSHOT");
    let dlls = env_path("SKRYB_ENGINES_DIR");
    let packs = env_path("SKRYB_PARITY_PACKS");
    fs::create_dir_all(&packs).expect("create packs dir");
    let audio = load_wav_mono_16k(&env_path("SKRYB_TWO_SPEAKER_WAV"));

    // 1. AMD GPU nd.dll exact comparison against Python NativeDiarizer
    let mut gpu = NativeDiarizer::open(&snapshot, &dlls.join("nd.dll"), true).expect("open GPU diarizer");
    let t0 = Instant::now();
    let gpu_labels = gpu.push(&audio, true).expect("GPU diarize");
    let gpu_s = t0.elapsed().as_secs_f64();
    gpu.dispose();

    assert_eq!(gpu_labels.len(), expected.len(), "frame count mismatch");
    let exact_matches = gpu_labels.iter().zip(&expected).filter(|(a, b)| a == b).count();
    let gpu_agreement = exact_matches as f64 / expected.len() as f64;
    eprintln!(
        "Rust GPU diarizer ({gpu_s:.3}s): {exact_matches}/{} frames exact match ({:.2}%)",
        expected.len(),
        gpu_agreement * 100.0
    );
    assert!(gpu_agreement >= 0.99, "GPU diarizer frame agreement too low: {gpu_agreement:.4}");

    // 2. CPU nd_cpu_avx2.dll comparison on same two-speaker recording
    let pack_path = packs.join("diarizer-cpu.bin");
    let mut cpu =
        CpuDiarizer::open(&snapshot, &dlls.join("nd_cpu_avx2.dll"), true, Some(&pack_path)).expect("open CPU diarizer");
    let t0 = Instant::now();
    let cpu_labels = cpu.push(&audio, true).expect("CPU diarize");
    let cpu_s = t0.elapsed().as_secs_f64();
    cpu.dispose();

    assert_eq!(cpu_labels.len(), expected.len(), "CPU frame count mismatch");
    let cpu_matches = cpu_labels.iter().zip(&expected).filter(|(a, b)| a == b).count();
    let cpu_agreement = cpu_matches as f64 / expected.len() as f64;
    eprintln!(
        "Rust CPU diarizer ({cpu_s:.3}s): {cpu_matches}/{} frames match GPU reference ({:.2}%)",
        expected.len(),
        cpu_agreement * 100.0
    );
    assert!(cpu_agreement >= 0.95, "CPU diarizer frame agreement too low: {cpu_agreement:.4}");
}
