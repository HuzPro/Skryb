//! Starts the pinned llama.cpp server with its real model and translates Arabic lines. It never downloads either.
//!
//! `SKRYB_TRANSLATION_MODELS` is the models folder they are in, `SKRYB_TRANSLATION_CARD` the name of an AMD card (the
//! processor translates without it) and `SKRYB_TRANSLATION_OUT` the file that gets every line's English and gloss.

use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use serde_json::json;
use skryb_translate::models::{HardwareKind, HardwareProfile};
use skryb_translate::{Downloads, InstallJob, TranslationService};

const LINES: [&str; 4] = [
    "مرحبا بالجميع",
    "نبدأ الاجتماع غدا في الساعة العاشرة صباحا",
    "هل يمكنك إرسال التقرير إلى المدير؟",
    "شكرا جزيلا على مساعدتكم",
];

struct NoDownloads;

impl Downloads for NoDownloads {
    fn enqueue(&self, _job: InstallJob) {
        panic!("the server and model have to be there already");
    }

    fn others_to_come(&self, _job_id: &str) -> u64 {
        0
    }
}

#[test]
#[ignore = "needs the real llama.cpp server and translation model on disk"]
fn the_pinned_server_and_model_translate_arabic_lines() {
    let folder = PathBuf::from(std::env::var_os("SKRYB_TRANSLATION_MODELS").expect("set SKRYB_TRANSLATION_MODELS"));
    let card = std::env::var("SKRYB_TRANSLATION_CARD").ok();
    let hardware = HardwareProfile {
        kind: if card.is_some() { HardwareKind::Amd } else { HardwareKind::Cpu },
        device_name: card.clone().unwrap_or_default(),
        npu: None,
    };
    let service = TranslationService::new(
        folder.clone(),
        folder.join("translation-server.log"),
        move || hardware.clone(),
        Arc::new(NoDownloads),
    );
    assert!(service.installed(), "the server and model have to be in {}", folder.display());

    let started = Instant::now();
    let first = service.annotate(LINES[0]).expect("the server starts and answers");
    let first_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let mut answers = vec![first];
    answers.extend(LINES[1..].iter().map(|line| service.annotate(line).expect("a translated line")));
    let rest_seconds = started.elapsed().as_secs_f64();
    for answer in &answers {
        assert!(answer.english.chars().any(|letter| letter.is_ascii_alphabetic()), "{:?}", answer.english);
        assert!(!answer.words.is_empty());
    }

    let (tell, told) = mpsc::channel();
    service.submit(LINES[1], Box::new(move |answer| drop(tell.send(answer))));
    assert_eq!(told.recv_timeout(Duration::from_secs(60)).unwrap(), answers[1]);

    let view = service.view();
    assert_eq!(view.device.as_deref(), Some(if card.is_some() { "GPU" } else { "CPU" }));
    assert_eq!(view.device_name, card);
    assert_eq!(view.error, None);
    service.dispose();

    let lines: Vec<_> = LINES
        .iter()
        .zip(&answers)
        .map(|(line, answer)| json!({ "line": line, "english": answer.english, "words": answer.words }))
        .collect();
    let report =
        json!({ "device": view.device, "first_seconds": first_seconds, "rest_seconds": rest_seconds, "lines": lines });
    if let Some(out) = std::env::var_os("SKRYB_TRANSLATION_OUT") {
        std::fs::write(out, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    }
    println!("{report}");
}
