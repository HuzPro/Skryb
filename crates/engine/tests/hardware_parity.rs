//! Opt-in hardware verification comparing native GPU/CPU engines and packers against reference JSON.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::Value;
use skryb_engine::cpu_cohere::CpuCohereAdapter;
use skryb_engine::cpu_parakeet::{CpuParakeetAdapter, engine_threads};
use skryb_engine::cpu_qwen3_asr::CpuQwen3AsrAdapter;
use skryb_engine::dll_lookup::HipRuntimeSource;
use skryb_engine::driver_hardware_detector::native_card;
use skryb_engine::native_cohere::NativeCohereAdapter;
use skryb_engine::native_jais_asr::NativeJaisAsrAdapter;
use skryb_engine::native_parakeet::NativeParakeetAdapter;
use skryb_engine::qasr::Library;
use skryb_engine::qwen::{Qwen, SoFar};
use skryb_engine::speech_engine::{SpeechEngine, TranscribeOptions};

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

fn find_snapshot(models_dir: &Path, folder: &str) -> PathBuf {
    let snaps = models_dir.join(folder).join("snapshots");
    fs::read_dir(&snaps)
        .unwrap_or_else(|e| panic!("missing {}: {e}", snaps.display()))
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.is_dir())
        .unwrap_or_else(|| panic!("no snapshot under {}", snaps.display()))
}

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("set {key}")))
}

fn load_reference() -> Value {
    let raw = fs::read_to_string(env_path("SKRYB_REF_JSON")).expect("read reference JSON");
    serde_json::from_str(&raw).expect("parse reference JSON")
}

#[test]
#[ignore = "requires real AMD GPU, cached models, prebuilt DLLs, and reference JSON"]
fn live_hardware_detection_matches_reference() {
    let reference = load_reference();
    let expected = &reference["hardware"];
    let found = native_card(Some(HipRuntimeSource::Driver), None).expect("expected live AMD GPU");
    eprintln!("Rust live hardware probe: {found:?}");
    assert_eq!(found.kind.as_str(), expected["kind"].as_str().unwrap());
    assert_eq!(found.device_name, expected["device_name"].as_str().unwrap());
    assert_eq!(found.gfx_arch.as_deref(), expected["gfx_arch"].as_str());
}

#[test]
#[ignore = "requires real AMD GPU, cached models, prebuilt DLLs, and reference JSON"]
fn gpu_and_prepacked_cpu_engines_match_reference_transcripts() {
    let reference = load_reference();
    let models = env_path("SKRYB_MODELS_DIR");
    let dlls = env_path("SKRYB_ENGINES_DIR");
    let audio = load_wav_mono_16k(&env_path("SKRYB_TEST_WAV"));
    let opts = TranscribeOptions { language: Some("en"), ..TranscribeOptions::default() };

    let qasr_dll = dlls.join("qasr.dll");
    let npk_dll = dlls.join("npk.dll");
    let ct_cpu_dll = dlls.join("ct_cpu_avx2.dll");

    // 1. Qwen3-ASR 1.7B GPU
    {
        let snap = find_snapshot(&models, "models--Qwen--Qwen3-ASR-1.7B-hf");
        let lib = Library::open(&qasr_dll).expect("open qasr.dll");
        let eng = Qwen::load(lib, &snap, true, None).expect("load Qwen GPU");
        let t0 = Instant::now();
        let res = eng.transcribe(&audio, None, Some("en"), &SoFar::default()).expect("transcribe Qwen GPU");
        let expected = reference["qwen3_gpu"]["text"].as_str().unwrap();
        eprintln!("qwen3_gpu ({:.3}s): {:?}", t0.elapsed().as_secs_f64(), res.text);
        assert_eq!(res.text, expected, "Qwen3-ASR GPU mismatch");
    }

    // 2. Cohere Transcribe 2.0 Nano GPU & CPU
    {
        let snap = find_snapshot(&models, "models--CohereLabs--cohere-transcribe-2.0-nano");
        let eng = NativeCohereAdapter::load(&qasr_dll, &snap, Some("en".into()), 8, false, None)
            .expect("load Cohere Nano GPU");
        let t0 = Instant::now();
        let res = eng.transcribe(&audio, &opts).expect("transcribe Cohere Nano GPU");
        let expected = reference["cohere_nano_gpu"]["text"].as_str().unwrap();
        eprintln!("cohere_nano_gpu ({:.3}s): {:?}", t0.elapsed().as_secs_f64(), res.text);
        assert_eq!(res.text, expected, "Cohere Nano GPU mismatch");
        eng.dispose();

        let cpu = CpuCohereAdapter::load(&ct_cpu_dll, &snap, Some("en".into()), engine_threads(), None)
            .expect("load Cohere Nano CPU");
        let t0 = Instant::now();
        let res = cpu.transcribe(&audio, &opts).expect("transcribe Cohere Nano CPU");
        let expected = reference["cohere_nano_cpu"]["text"].as_str().unwrap();
        eprintln!("cohere_nano_cpu ({:.3}s): {:?}", t0.elapsed().as_secs_f64(), res.text);
        assert_eq!(res.text, expected, "Cohere Nano CPU mismatch");
        cpu.dispose();
    }

    // 3. Cohere Transcribe 2.0 GPU & CPU
    {
        let snap = find_snapshot(&models, "models--CohereLabs--cohere-transcribe-2.0");
        let eng = NativeCohereAdapter::load(&qasr_dll, &snap, Some("en".into()), 8, false, None)
            .expect("load Cohere 2.0 GPU");
        let t0 = Instant::now();
        let res = eng.transcribe(&audio, &opts).expect("transcribe Cohere 2.0 GPU");
        let expected = reference["cohere_2_gpu"]["text"].as_str().unwrap();
        eprintln!("cohere_2_gpu ({:.3}s): {:?}", t0.elapsed().as_secs_f64(), res.text);
        assert_eq!(res.text, expected, "Cohere 2.0 GPU mismatch");
        eng.dispose();

        let cpu = CpuCohereAdapter::load(&ct_cpu_dll, &snap, Some("en".into()), engine_threads(), None)
            .expect("load Cohere 2.0 CPU");
        let t0 = Instant::now();
        let res = cpu.transcribe(&audio, &opts).expect("transcribe Cohere 2.0 CPU");
        let expected = reference["cohere_2_cpu"]["text"].as_str().unwrap();
        eprintln!("cohere_2_cpu ({:.3}s): {:?}", t0.elapsed().as_secs_f64(), res.text);
        assert_eq!(res.text, expected, "Cohere 2.0 CPU mismatch");
        cpu.dispose();
    }

    // 4. Parakeet Ultra GPU
    {
        let snap = find_snapshot(&models, "models--moondream--parakeet-ultra");
        let eng = NativeParakeetAdapter::new(snap, Some(npk_dll.clone()), false);
        eng.load_model().expect("load Parakeet Ultra GPU");
        let t0 = Instant::now();
        let res = eng.transcribe(&audio, &opts).expect("transcribe Parakeet Ultra GPU");
        let expected = reference["parakeet_ultra_gpu"]["text"].as_str().unwrap();
        eprintln!("parakeet_ultra_gpu ({:.3}s): {:?}", t0.elapsed().as_secs_f64(), res.text);
        assert_eq!(res.text, expected, "Parakeet Ultra GPU mismatch");
        eng.dispose();
    }

    // 5. Phonon 2.5 English GPU
    {
        let snap = find_snapshot(&models, "models--FermionResearch--Phonon-2.5-English");
        let eng = NativeParakeetAdapter::new(snap, Some(npk_dll), false);
        eng.load_model().expect("load Phonon 2.5 GPU");
        let t0 = Instant::now();
        let res = eng.transcribe(&audio, &opts).expect("transcribe Phonon 2.5 GPU");
        let expected = reference["phonon_gpu"]["text"].as_str().unwrap();
        eprintln!("phonon_gpu ({:.3}s): {:?}", t0.elapsed().as_secs_f64(), res.text);
        assert_eq!(res.text, expected, "Phonon 2.5 GPU mismatch");
        eng.dispose();
    }

    // 6. Jais-ASR GPU
    {
        let snap = find_snapshot(&models, "models--IFM--Jais-ASR");
        let eng = NativeJaisAsrAdapter::new(snap, Some(qasr_dll), false, true);
        eng.load_model().expect("load Jais-ASR GPU");
        let t0 = Instant::now();
        let res = eng.transcribe(&audio, &opts).expect("transcribe Jais-ASR GPU");
        let expected = reference["jais_gpu"]["text"].as_str().unwrap();
        eprintln!("jais_gpu ({:.3}s): {:?}", t0.elapsed().as_secs_f64(), res.text);
        assert_eq!(res.text, expected, "Jais-ASR GPU mismatch");
        eng.dispose();
    }
}

#[test]
#[ignore = "packs real snapshots into SKRYB_PARITY_PACKS and runs CPU engines end-to-end"]
fn rust_packers_and_cpu_engines_match_reference_transcripts() {
    let reference = load_reference();
    let models = env_path("SKRYB_MODELS_DIR");
    let dlls = env_path("SKRYB_ENGINES_DIR");
    let packs = env_path("SKRYB_PARITY_PACKS");
    fs::create_dir_all(&packs).expect("create packs dir");
    let audio = load_wav_mono_16k(&env_path("SKRYB_TEST_WAV"));
    let opts = TranscribeOptions { language: Some("en"), ..TranscribeOptions::default() };

    // 1. Fresh Rust Cohere Nano pack -> CPU inference
    {
        let snap = find_snapshot(&models, "models--CohereLabs--cohere-transcribe-2.0-nano");
        let out_pack = packs.join("cohere-nano-rust.bin");
        let t_pack = Instant::now();
        let cpu = CpuCohereAdapter::load_at(
            &dlls.join("ct_cpu_avx2.dll"),
            &snap,
            out_pack,
            Some("en".into()),
            engine_threads(),
            None,
        )
        .expect("pack and load Cohere Nano CPU");
        let pack_load_s = t_pack.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let res = cpu.transcribe(&audio, &opts).expect("transcribe Rust-packed Cohere Nano CPU");
        let expected = reference["cohere_nano_cpu"]["text"].as_str().unwrap();
        eprintln!(
            "rust_packed cohere_nano_cpu (pack+load {:.2}s, infer {:.3}s): {:?}",
            pack_load_s,
            t0.elapsed().as_secs_f64(),
            res.text
        );
        assert_eq!(res.text, expected, "Rust-packed Cohere Nano CPU mismatch");
        cpu.dispose();
    }

    // 2. Fresh Rust Parakeet Ultra CPU pack -> CPU inference
    {
        let snap = find_snapshot(&models, "models--moondream--parakeet-ultra");
        let out_pack = packs.join("parakeet-ultra-cpu.bin");
        let t_pack = Instant::now();
        let cpu = CpuParakeetAdapter::with_dll(snap, dlls.join("npk_cpu_avx2.dll")).with_packed_path(out_pack);
        cpu.load_model().expect("pack and load Parakeet Ultra CPU");
        let pack_load_s = t_pack.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let res = cpu.transcribe(&audio, &opts).expect("transcribe Parakeet Ultra CPU");
        let expected = reference["parakeet_ultra_gpu"]["text"].as_str().unwrap();
        eprintln!(
            "rust_packed parakeet_ultra_cpu (pack+load {:.2}s, infer {:.3}s): {:?}",
            pack_load_s,
            t0.elapsed().as_secs_f64(),
            res.text
        );
        assert_eq!(res.text, expected, "Parakeet Ultra CPU mismatch");
        cpu.dispose();
    }

    // 3. Fresh Rust Phonon 2.5 CPU pack (from .bps.tar.zst) -> CPU inference
    {
        let snap = find_snapshot(&models, "models--FermionResearch--Phonon-2.5-English");
        let out_pack = packs.join("phonon-2.5-cpu.bin");
        let t_pack = Instant::now();
        let cpu = CpuParakeetAdapter::with_dll(snap, dlls.join("npk_cpu_avx2.dll")).with_packed_path(out_pack);
        cpu.load_model().expect("pack and load Phonon 2.5 CPU");
        let pack_load_s = t_pack.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let res = cpu.transcribe(&audio, &opts).expect("transcribe Phonon 2.5 CPU");
        let expected = reference["phonon_gpu"]["text"].as_str().unwrap();
        eprintln!(
            "rust_packed phonon_cpu (pack+load {:.2}s, infer {:.3}s): {:?}",
            pack_load_s,
            t0.elapsed().as_secs_f64(),
            res.text
        );
        assert_eq!(res.text, expected, "Phonon 2.5 CPU mismatch");
        cpu.dispose();
    }

    // 4. Fresh Rust Qwen3-ASR CPU pack -> CPU inference
    {
        let snap = find_snapshot(&models, "models--Qwen--Qwen3-ASR-1.7B-hf");
        let out_pack = packs.join("qwen3-asr-cpu.bin");
        let t_pack = Instant::now();
        let cpu =
            CpuQwen3AsrAdapter::new(snap, "en", Some(dlls.join("qasr_cpu_avx2.dll")), None).with_packed_path(out_pack);
        cpu.load_model().expect("pack and load Qwen3-ASR CPU");
        let pack_load_s = t_pack.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let res = cpu.transcribe(&audio, &opts).expect("transcribe Qwen3-ASR CPU");
        let expected = reference["qwen3_cpu"]["text"].as_str().unwrap();
        eprintln!(
            "rust_packed qwen3_cpu (pack+load {:.2}s, infer {:.3}s): {:?}",
            pack_load_s,
            t0.elapsed().as_secs_f64(),
            res.text
        );
        assert_eq!(res.text, expected, "Qwen3-ASR CPU mismatch");
        cpu.dispose();
    }
}
