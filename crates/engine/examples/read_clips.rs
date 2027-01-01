//! Reads recordings and prints one JSON line for each, to compare with another build of the engine.
//! `read_clips <qasr.dll> <model snapshot> <list of 16 kHz mono 16-bit WAV files> [names hint]`

use std::path::Path;
use std::time::Instant;

use skryb_engine::qasr::Library;
use skryb_engine::qwen::{Qwen, SoFar};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dll, snapshot, list, hint @ ..] = args.as_slice() else { return Err("see the top of this file".into()) };
    let started = Instant::now();
    let qwen = Qwen::load(Library::open(Path::new(dll))?, Path::new(snapshot), true, None)?;
    eprintln!("open and load: {:.3}s", started.elapsed().as_secs_f64());
    let hint = hint.first().map(String::as_str);
    let started = Instant::now();
    qwen.warm_prompt(hint, Some("en"))?;
    eprintln!("tokenizer and prompt: {:.3}s", started.elapsed().as_secs_f64());
    for file in std::fs::read_to_string(list)?.lines() {
        let samples = samples(&std::fs::read(file)?).ok_or("not a 16 kHz mono 16-bit WAV file")?;
        let started = Instant::now();
        let read = qwen.transcribe(&samples, hint, Some("en"), &SoFar::default())?;
        let seconds = started.elapsed().as_secs_f64();
        println!(
            "{}",
            serde_json::json!({"file": file, "text": read.text, "odds": read.question_probability, "seconds": seconds})
        );
    }
    Ok(())
}

fn samples(wav: &[u8]) -> Option<Vec<f32>> {
    let mut at = 12;
    let mut is_ours = false;
    while at + 8 <= wav.len() {
        let size = u32::from_le_bytes(wav[at + 4..at + 8].try_into().ok()?) as usize;
        let body = wav.get(at + 8..(at + 8 + size).min(wav.len()))?;
        match &wav[at..at + 4] {
            b"fmt " => is_ours = body.get(..8)? == [1, 0, 1, 0, 0x80, 0x3e, 0, 0] && body.get(14..16)? == [16, 0],
            b"data" if is_ours => {
                let sample = |b: &[u8]| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0;
                return Some(body.chunks_exact(2).map(sample).collect());
            }
            _ => {}
        }
        at += 8 + size + size % 2;
    }
    None
}
