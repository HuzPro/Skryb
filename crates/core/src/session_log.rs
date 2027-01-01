//! `session.log`: what the program says while it runs, written on a thread of its own because a busy disk can take
//! seconds for one line.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::time::Duration;

use log::{Level, LevelFilter, Log, Metadata, Record};

use crate::files::with_added;
use crate::time::Stamp;

const LARGEST: u64 = 1_000_000;
const OLDER_FILES: usize = 3;
/// How long the end waits for the last lines: not for a disk that has stopped answering.
const LAST_LINES: Duration = Duration::from_secs(1);

enum Message {
    Line(String),
    Written(SyncSender<()>),
}

struct SessionLog {
    lines: Sender<Message>,
}

struct Writer {
    path: PathBuf,
    file: File,
    size: u64,
}

/// Write what is logged from here on into the session's `folder`. `log::logger().flush()` waits for the last lines.
pub fn start(folder: &Path) -> io::Result<()> {
    let mut writer = Writer::open(folder.join("session.log"))?;
    let (lines, received) = mpsc::channel();
    std::thread::Builder::new().name("session-log".into()).spawn(move || writer.run(&received))?;
    log::set_boxed_logger(Box::new(SessionLog { lines })).map_err(io::Error::other)?;
    log::set_max_level(LevelFilter::Debug);
    Ok(())
}

impl Log for SessionLog {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.target().starts_with("skryb") || metadata.level() <= Level::Warn
    }

    fn log(&self, record: &Record) {
        if self.enabled(record.metadata()) {
            let _ = self.lines.send(Message::Line(line(record, Stamp::now())));
        }
    }

    fn flush(&self) {
        let (written, is_written) = mpsc::sync_channel(1);
        if self.lines.send(Message::Written(written)).is_ok() {
            let _ = is_written.recv_timeout(LAST_LINES);
        }
    }
}

fn line(record: &Record, now: Stamp) -> String {
    let level = match record.level() {
        Level::Error => "ERROR",
        Level::Warn => "WARNING",
        Level::Info => "INFO",
        Level::Debug | Level::Trace => "DEBUG",
    };
    let part = record.target().replace("::", ".");
    let millis = now.micros().rem_euclid(1_000_000) / 1000;
    format!("{},{millis:03} [{level:<5}] {part}: {}\r\n", now.local().for_the_log(), record.args())
}

impl Writer {
    fn open(path: PathBuf) -> io::Result<Self> {
        let file = File::options().append(true).create(true).open(&path)?;
        let size = file.metadata()?.len();
        Ok(Self { path, file, size })
    }

    fn run(&mut self, messages: &Receiver<Message>) {
        for message in messages {
            match message {
                Message::Line(line) => {
                    let _ = self.write(&line);
                }
                Message::Written(written) => {
                    let _ = written.send(());
                }
            }
        }
    }

    fn write(&mut self, line: &str) -> io::Result<()> {
        if self.size > 0 && self.size + line.len() as u64 >= LARGEST {
            self.start_another()?;
        }
        self.file.write_all(line.as_bytes())?;
        self.size += line.len() as u64;
        Ok(())
    }

    /// The full file becomes `session.log.1`, that `.2`, and so on. A file Windows won't rename while it is open stays.
    fn start_another(&mut self) -> io::Result<()> {
        let older = |number: usize| with_added(&self.path, &format!(".{number}"));
        for number in (1..OLDER_FILES).rev() {
            let _ = fs::rename(older(number), older(number + 1));
        }
        // An open file can be renamed: Rust opens files shared for deletion.
        fs::rename(&self.path, older(1))?;
        *self = Self::open(self.path.clone())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::testing::Scratch;

    #[test]
    fn a_full_log_starts_another_and_the_oldest_goes() {
        let folder = Scratch::new();
        let mut writer = Writer::open(folder.join("session.log")).unwrap();
        for number in 0..5 {
            writer.write(&format!("{number}\r\n")).unwrap();
            writer.write(&"x".repeat(LARGEST as usize - 5)).unwrap();
        }
        let first = |name: &str| fs::read_to_string(folder.join(name)).unwrap().chars().next();
        assert_eq!(first("session.log"), Some('4'));
        assert_eq!((first("session.log.1"), first("session.log.3")), (Some('3'), Some('1')));
        assert!(!folder.join("session.log.4").exists());
    }

    #[test]
    fn a_line_says_when_how_serious_and_where_from() {
        let now = Stamp::parse_iso("2026-09-20T08:00:01.250000Z").unwrap();
        let mut record = Record::builder();
        record.level(Level::Info).target("skryb_core::history");
        let written = line(&record.args(format_args!("Pruned 3.")).build(), now);
        assert!(written.ends_with(",250 [INFO ] skryb_core.history: Pruned 3.\r\n"), "{written}");
        assert_eq!(written.find(" [INFO ]"), Some(23));
    }
}
