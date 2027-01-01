//! A recording on disk while somebody still talks, so that a crash can't take what they said.
//!
//! Each dictation gets a file of 16-bit samples in the folder "unfinished", readable however far it got. It goes as
//! soon as the text is there. One that is still there at the next start goes into history.

use std::fs::{self, File};
use std::io::{self, Write};
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use windows::Win32::Foundation::ERROR_SHARING_VIOLATION;
use windows::Win32::Storage::FileSystem::{FILE_SHARE_READ, FILE_SHARE_WRITE};

use crate::audio::{Sound, as_pcm};
use crate::files::{delete_patiently, patiently, put_on_disk};
use crate::time::Stamp;
use crate::unpoisoned;

const FOLDER: &str = "unfinished";
const RATE: u32 = 16000;
/// A crash takes at most this much.
const PIECE: Duration = Duration::from_secs(5);
/// A shorter one is somebody brushing the shortcut.
const LEAST_SECONDS: f64 = 0.5;
/// Three steps of a 16-bit sample: below that the microphone surely sent nothing.
const NO_SOUND: f32 = 1e-4;

type Ask = Box<dyn Fn() -> bool + Send>;

/// One recording, put on disk by a thread of its own as it grows, so that nobody waits for the disk.
pub struct UnfinishedRecording {
    path: PathBuf,
    shared: Arc<Shared>,
}

struct Shared {
    now: Mutex<Now>,
    changed: Condvar,
}

struct Now {
    new: Vec<i16>,
    /// Whether what comes is still written.
    is_writing: bool,
    is_ended: bool,
    /// Whether it is known what becomes of the file.
    is_settled: bool,
    is_needed: bool,
    /// Whether the text turned out to be there after all, which can be after the file was left for the next start.
    is_discarded: bool,
    /// Whether the caret was in a password box at recording start or end.
    was_secret: bool,
    /// Whether the start/end password-box check has completed and will not change anymore.
    looked: bool,
    /// Total PCM samples written to disk so far.
    samples_written: usize,
}

struct Writer {
    path: PathBuf,
    secret: Ask,
    wanted: Ask,
    piece: Duration,
    file: Option<File>,
}

impl UnfinishedRecording {
    /// A recording that starts now, in the history folder `root`, by the start of Skryb called `session`.
    ///
    /// Nothing is kept of what goes into a password box: `secret` is asked at the start and again at the end, as the
    /// box can be another one by then. Once `wanted` says that dictations aren't saved, the file goes too.
    pub fn start(
        root: &Path,
        session: &str,
        secret: impl Fn() -> bool + Send + 'static,
        wanted: impl Fn() -> bool + Send + 'static,
    ) -> Self {
        let path = root.join(FOLDER).join(format!("{session}-{}.pcm", Stamp::now().compact_micros()));
        Self::write_to(path, Box::new(secret), Box::new(wanted), PIECE)
    }

    fn write_to(path: PathBuf, secret: Ask, wanted: Ask, piece: Duration) -> Self {
        let is_writing = wanted();
        let now = Now {
            new: Vec::new(),
            is_writing,
            is_ended: false,
            is_settled: false,
            is_needed: true,
            is_discarded: false,
            was_secret: false,
            looked: !is_writing,
            samples_written: 0,
        };
        let shared = Arc::new(Shared { now: Mutex::new(now), changed: Condvar::new() });
        if is_writing {
            let path = path.clone();
            let (writing, mut writer) = (Arc::clone(&shared), Writer { path, secret, wanted, piece, file: None });
            let thread = std::thread::Builder::new().name("unfinished-recording".into());
            if thread.spawn(move || writer.run(&writing)).is_err() {
                let mut guard = unpoisoned(&shared.now);
                guard.is_writing = false;
                guard.looked = true;
                shared.changed.notify_all();
            }
        }
        Self { path, shared }
    }

    /// The next samples from the microphone. They are only noted here.
    pub fn feed(&self, samples: &[f32]) {
        let mut now = unpoisoned(&self.shared.now);
        if now.is_writing {
            now.new.extend(samples.iter().map(|sample| as_pcm(*sample)));
        }
    }

    /// The recording is over, so the rest of it goes on disk now. The text is still to come.
    pub fn end(&self) {
        self.tell(|now| now.is_ended = true);
    }

    /// Whether the caret was in a password box at recording start or end; waits for the end check when `wait` is true.
    pub fn was_secret(&self, wait: bool) -> bool {
        let now = unpoisoned(&self.shared.now);
        let now = if wait && now.is_ended && !now.looked {
            self.shared
                .changed
                .wait_while(now, |now| !now.looked && now.is_writing)
                .unwrap_or_else(PoisonError::into_inner)
        } else {
            now
        };
        now.was_secret
    }

    /// The text is there, or nobody wants it. The file goes even when it was left for the next start already: that one
    /// would offer a dictation that is typed.
    pub fn discard(&self) {
        let mut is_left = false;
        self.tell(|now| {
            is_left = !now.is_writing && now.is_needed && now.samples_written > 0;
            now.is_needed = false;
            now.is_discarded = true;
            now.is_ended = true;
            now.is_settled = true;
        });
        if is_left {
            delete_left(&self.path);
        }
    }

    /// Skryb closes, so the next start finds the file. Waits up to `longest` until the rest is in it.
    ///
    /// Returns whether the file stayed on disk and has at least `LEAST_SECONDS` of audio.
    pub fn leave(&self, longest: Duration) -> bool {
        self.tell(|now| {
            now.is_ended = true;
            now.is_settled = true;
        });
        let now = unpoisoned(&self.shared.now);
        let (now, _) = self
            .shared
            .changed
            .wait_timeout_while(now, longest, |now| now.is_writing)
            .unwrap_or_else(PoisonError::into_inner);
        !now.is_writing && now.is_needed && (now.samples_written as f64) >= LEAST_SECONDS * f64::from(RATE)
    }

    fn tell(&self, change: impl FnOnce(&mut Now)) {
        change(&mut unpoisoned(&self.shared.now));
        self.shared.changed.notify_all();
    }
}

impl Drop for UnfinishedRecording {
    /// Without a word on what becomes of the file, it stays for the next start.
    fn drop(&mut self) {
        self.tell(|now| {
            now.is_ended = true;
            now.is_settled = true;
        });
    }
}

fn delete_left(path: &Path) {
    if let Err(error) = delete_patiently(path) {
        log::warn!("Couldn't delete {}: {error}", path.display());
    }
}

impl Writer {
    fn run(&mut self, shared: &Shared) {
        let is_needed = self.write_until_settled(shared).unwrap_or_else(|error| {
            log::warn!("Couldn't put a recording on disk while it goes on, so it is only in memory: {error}");
            false
        });
        if self.file.take().is_some() && !is_needed {
            delete_left(&self.path);
        }
        let needs_final_look = {
            let mut now = unpoisoned(&shared.now);
            now.is_needed = is_needed;
            now.new = Vec::new();
            !now.looked
        };
        if needs_final_look {
            let now = unpoisoned(&shared.now);
            drop(shared.changed.wait_while(now, |now| !now.is_ended).unwrap_or_else(PoisonError::into_inner));
            self.check_secret(shared, true);
        }
        let is_left_for_nothing = {
            let mut now = unpoisoned(&shared.now);
            now.is_writing = false;
            now.looked = true;
            now.is_needed = is_needed && !now.is_discarded;
            shared.changed.notify_all();
            is_needed && now.is_discarded
        };
        if is_left_for_nothing {
            delete_left(&self.path);
        }
    }

    fn check_secret(&self, shared: &Shared, over: bool) -> bool {
        let is_secret = (self.secret)();
        let mut now = unpoisoned(&shared.now);
        if is_secret {
            now.was_secret = true;
        }
        if over || is_secret {
            now.looked = true;
            shared.changed.notify_all();
        }
        now.was_secret
    }

    /// Returns whether the file is still needed.
    fn write_until_settled(&mut self, shared: &Shared) -> io::Result<bool> {
        if self.check_secret(shared, false) {
            return Ok(false);
        }
        loop {
            let (new, is_over, is_needed) = {
                let now = unpoisoned(&shared.now);
                let waited = shared.changed.wait_timeout_while(now, self.piece, |now| !now.is_ended);
                let mut now = waited.unwrap_or_else(PoisonError::into_inner).0;
                (std::mem::take(&mut now.new), now.is_ended, now.is_needed)
            };
            if !is_needed || !(self.wanted)() || (is_over && self.check_secret(shared, true)) {
                return Ok(false);
            }
            self.append(shared, &new)?;
            if is_over {
                break;
            }
        }
        let now = unpoisoned(&shared.now);
        let now = shared.changed.wait_while(now, |now| !now.is_settled).unwrap_or_else(PoisonError::into_inner);
        Ok(now.is_needed)
    }

    fn append(&mut self, shared: &Shared, samples: &[i16]) -> io::Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let file = match &mut self.file {
            Some(file) => file,
            None => {
                if let Some(folder) = self.path.parent() {
                    fs::create_dir_all(folder)?;
                }
                // While this is open nobody can move or delete the file, not even another Skryb with the same history.
                let mut options = File::options();
                options.write(true).create_new(true).share_mode((FILE_SHARE_READ | FILE_SHARE_WRITE).0);
                self.file.insert(options.open(&self.path)?)
            }
        };
        file.write_all(&samples.iter().flat_map(|sample| sample.to_le_bytes()).collect::<Vec<u8>>())?;
        put_on_disk(file);
        unpoisoned(&shared.now).samples_written += samples.len();
        Ok(())
    }
}

/// Move what earlier starts of Skryb than `session` left behind into history with `save`, which returns the file each
/// is in then. Returns where the newest one is now and how many seconds it has.
pub(crate) fn bring_back(
    root: &Path,
    session: &str,
    save: impl Fn(Sound, Stamp) -> Option<PathBuf>,
) -> Option<(PathBuf, f64)> {
    let mut newest = None;
    for path in files(root) {
        if path.file_name().is_some_and(|name| name.to_string_lossy().starts_with(session)) {
            continue;
        }
        match into_history(&path, &save) {
            Ok(saved) => newest = saved.or(newest),
            Err(error) => log::warn!("{} stays where it is until the next start: {error}", path.display()),
        }
    }
    newest
}

fn into_history(path: &Path, save: &impl Fn(Sound, Stamp) -> Option<PathBuf>) -> io::Result<Option<(PathBuf, f64)>> {
    patiently(|| fs::rename(path, path))?; // refused while another Skryb still writes the file
    let samples: Vec<f32> = fs::read(path)?
        .chunks_exact(2)
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32768.0)
        .collect();
    let sound = Sound { samples: &samples, rate: RATE };
    if sound.seconds() < LEAST_SECONDS || sound.peak() < NO_SOUND {
        delete_patiently(path)?;
        return Ok(None);
    }
    let Some(saved) = save(sound, fs::metadata(path)?.modified()?.into()) else { return Ok(None) };
    // On the disk itself before the only other one goes.
    put_on_disk(&patiently(|| File::options().read(true).write(true).open(&saved))?);
    delete_patiently(path)?;
    Ok(Some((saved, sound.seconds())))
}

/// Delete what was left behind, all of it or what is from before then. One still being written goes at its end.
pub(crate) fn delete(root: &Path, before: Option<Stamp>) {
    for path in files(root) {
        let is_old = |before| fs::metadata(&path)?.modified().map(|modified| Stamp::from(modified) < before);
        let deleted = match before.map_or(Ok(true), is_old) {
            Ok(true) => fs::remove_file(&path),
            Ok(false) => Ok(()),
            Err(error) => Err(error),
        };
        match deleted {
            Err(error) if error.raw_os_error() == Some(ERROR_SHARING_VIOLATION.0.cast_signed()) => {}
            Err(error) => log::warn!("Couldn't delete {}: {error}", path.display()),
            Ok(()) => {}
        }
    }
}

fn files(root: &Path) -> Vec<PathBuf> {
    let folder = fs::read_dir(root.join(FOLDER)).into_iter().flatten().flatten();
    let mut files: Vec<PathBuf> =
        folder.map(|file| file.path()).filter(|path| path.extension().is_some_and(|ending| ending == "pcm")).collect();
    files.sort_unstable();
    files
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::files::testing::Scratch;

    const SOON: Duration = Duration::from_millis(5);
    const LONG: Duration = Duration::from_secs(10);

    fn never() -> Ask {
        Box::new(|| false)
    }

    fn always() -> Ask {
        Box::new(|| true)
    }

    fn samples_in(path: &Path) -> usize {
        fs::metadata(path).map_or(0, |file| file.len() as usize / 2)
    }

    fn wait_for(what: impl Fn() -> bool) {
        for _ in 0..1000 {
            if what() {
                return;
            }
            std::thread::sleep(SOON);
        }
        panic!("it never came");
    }

    #[test]
    fn a_recording_grows_on_disk_while_it_goes_on_and_goes_once_its_text_is_there() {
        let root = Scratch::new();
        let path = root.join(FOLDER).join("a.pcm");
        let recording = UnfinishedRecording::write_to(path.clone(), never(), always(), SOON);
        recording.feed(&[0.5; 1600]);
        wait_for(|| samples_in(&path) == 1600);
        recording.feed(&[0.25; 800]);
        recording.end();
        wait_for(|| samples_in(&path) == 2400);
        recording.discard();
        wait_for(|| !path.exists());
    }

    #[test]
    fn nobody_takes_or_deletes_a_recording_that_still_grows() {
        let root = Scratch::new();
        let path = root.join(FOLDER).join("a.pcm");
        let recording = UnfinishedRecording::write_to(path.clone(), never(), always(), SOON);
        recording.feed(&[0.5; 16000]);
        wait_for(|| samples_in(&path) == 16000);
        // Another Skryb starts, somebody deletes the history there, and another program tries it too.
        assert_eq!(bring_back(&root, "another", |_, _| panic!("it is not over")), None);
        delete(&root, None);
        assert!(fs::remove_file(&path).is_err());
        assert_eq!(fs::read(&path).unwrap().len(), 32000, "it can be read all the same");
        recording.feed(&[0.5; 1600]);
        assert!(recording.leave(LONG));
        assert_eq!(samples_in(&path), 17600);
        recording.discard();
        assert!(!path.exists());
    }

    #[test]
    fn a_recording_that_is_left_when_skryb_closes_has_all_of_it() {
        let root = Scratch::new();
        let path = root.join(FOLDER).join("a.pcm");
        let recording = UnfinishedRecording::write_to(path.clone(), never(), always(), LONG);
        recording.feed(&[0.5; 1600]);
        assert!(!recording.leave(LONG), "less than 0.5s should report not saved for recovery");
        assert_eq!(samples_in(&path), 1600);
        recording.feed(&[0.5; 1600]);
        assert_eq!(unpoisoned(&recording.shared.now).new.len(), 0);

        let path2 = root.join(FOLDER).join("b.pcm");
        let long_rec = UnfinishedRecording::write_to(path2.clone(), never(), always(), LONG);
        long_rec.feed(&[0.5; 10_000]);
        assert!(long_rec.leave(LONG), "at least 0.5s should report saved");
        assert_eq!(samples_in(&path2), 10_000);
    }

    #[test]
    fn a_text_that_comes_after_skryb_left_the_file_takes_it_along() {
        let root = Scratch::new();
        for n in 0..50 {
            let path = root.join(FOLDER).join(format!("{n}.pcm"));
            let recording = Arc::new(UnfinishedRecording::write_to(path.clone(), never(), always(), LONG));
            recording.feed(&[0.5; 10_000]);
            // The text comes once the file is left, and in the middle of that.
            if n % 2 == 0 {
                assert!(recording.leave(LONG));
                assert!(path.exists());
                recording.discard();
            } else {
                let leaving = Arc::clone(&recording);
                let left = std::thread::spawn(move || leaving.leave(LONG));
                recording.discard();
                left.join().unwrap();
            }
            wait_for(|| !path.exists() && !unpoisoned(&recording.shared.now).is_writing);
            assert!(!path.exists());
        }
        assert_eq!(files(&root).len(), 0);
    }

    #[test]
    fn was_secret_reports_start_or_end_password_box_even_when_disk_fails() {
        let root = Scratch::new();
        let path = root.join(FOLDER).join("start-secret.pcm");
        let start_secret = UnfinishedRecording::write_to(path.clone(), always(), always(), LONG);
        start_secret.end();
        assert!(start_secret.was_secret(true));
        assert!(!start_secret.leave(LONG));

        // End becomes secret after start was public, even on a broken disk path.
        fs::write(root.join("blocked"), "file").unwrap();
        let end_secret_flag = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&end_secret_flag);
        let rec = UnfinishedRecording::write_to(
            root.join("blocked").join("end-secret.pcm"),
            Box::new(move || flag.load(Ordering::Acquire)),
            always(),
            SOON,
        );
        rec.feed(&[0.5; 1600]);
        wait_for(|| !unpoisoned(&rec.shared.now).is_needed);
        end_secret_flag.store(true, Ordering::Release);
        rec.end();
        assert!(rec.was_secret(true));
        assert!(!rec.leave(LONG));
    }

    #[test]
    fn nothing_stays_of_what_goes_into_a_password_box_or_once_dictations_are_not_saved() {
        let root = Scratch::new();
        let path = root.join(FOLDER).join("a.pcm");
        let secret = UnfinishedRecording::write_to(path.clone(), always(), always(), SOON);
        secret.feed(&[0.5; 1600]);
        secret.leave(LONG);
        assert!(!path.exists());
        for turns_secret in [true, false] {
            let changed = Arc::new(AtomicBool::new(false));
            let (a, b) = (Arc::clone(&changed), Arc::clone(&changed));
            let recording = UnfinishedRecording::write_to(
                path.clone(),
                Box::new(move || turns_secret && a.load(Ordering::Relaxed)),
                Box::new(move || turns_secret || !b.load(Ordering::Relaxed)),
                SOON,
            );
            recording.feed(&[0.5; 1600]);
            wait_for(|| path.exists());
            changed.store(true, Ordering::Relaxed);
            recording.leave(LONG);
            assert!(!path.exists());
        }
        let unwanted = UnfinishedRecording::write_to(path.clone(), never(), never(), SOON);
        unwanted.feed(&[0.5; 1600]);
        unwanted.leave(LONG);
        assert!(!path.exists());
    }

    #[test]
    fn a_disk_that_takes_nothing_does_not_stop_the_dictation() {
        let root = Scratch::new();
        fs::write(root.join(FOLDER), "a file where the folder belongs").unwrap();
        let recording = UnfinishedRecording::write_to(root.join(FOLDER).join("a.pcm"), never(), always(), SOON);
        recording.feed(&[0.5; 1600]);
        recording.leave(LONG);
        assert!(!unpoisoned(&recording.shared.now).is_writing);
    }

    #[test]
    fn what_earlier_starts_left_goes_into_history_but_not_a_tap_silence_or_this_starts_own() {
        let root = Scratch::new();
        let folder = root.join(FOLDER);
        fs::create_dir_all(&folder).unwrap();
        let said = |samples: usize, value: i16| -> Vec<u8> { value.to_le_bytes().repeat(samples) };
        fs::write(folder.join("1-old.pcm"), said(16000, 900)).unwrap();
        fs::write(folder.join("2-newer.pcm"), [said(24000, 900), vec![7]].concat()).unwrap();
        fs::write(folder.join("3-tap.pcm"), said(7999, 900)).unwrap();
        fs::write(folder.join("4-silent.pcm"), said(16000, 3)).unwrap();
        fs::write(folder.join("5-refused.pcm"), said(32000, 900)).unwrap();
        fs::write(folder.join("now-a.pcm"), said(16000, 900)).unwrap();
        let newest = bring_back(&root, "now", |sound, _| {
            let path = root.join(format!("{}.flac", sound.samples.len()));
            (sound.samples.len() != 32000).then(|| {
                crate::audio::save_flac(&path, sound).unwrap();
                path
            })
        });
        assert_eq!(newest, Some((root.join("24000.flac"), 1.5)));
        let left: Vec<_> = files(&root).iter().map(|path| path.file_name().unwrap().to_owned()).collect();
        assert_eq!(left, ["5-refused.pcm", "now-a.pcm"]);
        delete(&root, Some(Stamp::from_micros(0)));
        assert_eq!(files(&root).len(), 2);
        delete(&root, None);
        assert_eq!(files(&root).len(), 0);
    }
}
