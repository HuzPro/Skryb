mod coach_api;
mod prompt_and_provider;
mod secrets;
mod session_and_coordinator;

use std::fs;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use serde_json::json;

use crate::util::TRANSCRIPT_JSON;

/// Write a minimal saved meeting `transcript.json` in `folder`.
pub(super) fn write_meeting_transcript(folder: &Path, started: &str, entries: &[(&str, i64, f64, f64, &str)]) {
    fs::create_dir_all(folder).unwrap();
    let rows: Vec<_> = entries
        .iter()
        .enumerate()
        .map(|(idx, (track, speaker, start, end, text))| {
            json!({
                "id": idx as i64,
                "track": track,
                "speaker": speaker,
                "start": start,
                "end": end,
                "text": text,
                "english": "",
                "words": [],
                "heard": "",
                "edited": false,
                "speaker_key": ""
            })
        })
        .collect();
    let data = json!({
        "started": started,
        "names": {},
        "entries": rows
    });
    fs::write(folder.join(TRANSCRIPT_JSON), serde_json::to_string_pretty(&data).unwrap()).unwrap();
}

struct TestLogger {
    records: Mutex<Vec<String>>,
}

impl log::Log for TestLogger {
    fn enabled(&self, _metadata: &log::Metadata) -> bool {
        true
    }

    fn log(&self, record: &log::Record) {
        if let Ok(mut guard) = self.records.lock() {
            guard.push(format!("{}", record.args()));
        }
    }

    fn flush(&self) {}
}

static LOGGER: OnceLock<&'static TestLogger> = OnceLock::new();

pub(super) fn install_test_logger() -> &'static Mutex<Vec<String>> {
    let logger = LOGGER.get_or_init(|| {
        let leaked: &'static TestLogger = Box::leak(Box::new(TestLogger { records: Mutex::new(Vec::new()) }));
        let _ = log::set_logger(leaked);
        log::set_max_level(log::LevelFilter::Warn);
        leaked
    });
    &logger.records
}
