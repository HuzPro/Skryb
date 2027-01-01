//! Logs of one JSON object a line.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::sync::Mutex;

use serde::Serialize;

use crate::files::{patiently, put_on_disk, with_added};
use crate::unpoisoned;

const LINE_END: &[u8] = b"\r\n";

/// Deleting history rewrites the log a dictation may be about to be added to.
static WRITING: Mutex<()> = Mutex::new(());

pub(crate) fn encoded(event: &impl Serialize, line_end: &[u8]) -> io::Result<Vec<u8>> {
    let mut line = serde_json::to_vec(event)?;
    line.extend(line_end);
    Ok(line)
}

/// Add every event in one write, so that they land together or not at all.
pub(crate) fn append<T: Serialize>(path: &Path, events: &[T]) -> io::Result<()> {
    let mut lines = Vec::new();
    for event in events {
        lines.extend(encoded(event, LINE_END)?);
    }
    if lines.is_empty() {
        return Ok(());
    }
    let _writing = unpoisoned(&WRITING);
    patiently(|| File::options().append(true).create(true).open(path))?.write_all(&lines)
}

/// Replace the file with what `edit` makes of its lines, each with its end, whole or not at all.
pub(crate) fn rewrite(path: &Path, edit: impl FnOnce(Vec<&[u8]>) -> io::Result<Vec<u8>>) -> io::Result<()> {
    let _writing = unpoisoned(&WRITING);
    let content = fs::read(path)?;
    let edited = edit(content.split_inclusive(|byte| *byte == b'\n').collect())?;
    let staged = with_added(path, ".tmp");
    let replaced = File::create(&staged)
        .and_then(|mut file| {
            file.write_all(&edited)?;
            put_on_disk(&file);
            Ok(())
        })
        .and_then(|()| patiently(|| fs::rename(&staged, path)));
    if replaced.is_err() {
        let _ = fs::remove_file(&staged);
    }
    replaced
}
