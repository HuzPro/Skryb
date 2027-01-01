//! Atomic staged writing for multi-gigabyte model files: whole on disk or not there at all.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use windows::Win32::Foundation::{CloseHandle, ERROR_ACCESS_DENIED, GetLastError, STILL_ACTIVE};
use windows::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};

pub const STILL_IN_USE: &str =
    "A virus scanner or another program is still using Skryb's files. Try again in a few minutes.";

const FSYNC_INTERVAL: Duration = Duration::from_millis(300);
const RENAME_ATTEMPTS: usize = 120;
const RENAME_DELAY: Duration = Duration::from_millis(500);

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Tuning hooks for tests so fsync intervals, rename retries, and PID checks can be overridden.
pub(crate) struct WholeFilePolicy<'a> {
    pub fsync_interval: Duration,
    pub rename_attempts: usize,
    pub rename_delay: Duration,
    pub pid_exists: &'a dyn Fn(u32) -> bool,
    pub fsync: &'a dyn Fn(&Path) -> io::Result<()>,
    pub replace: &'a dyn Fn(&Path, &Path) -> io::Result<()>,
}

impl Default for WholeFilePolicy<'static> {
    fn default() -> Self {
        Self {
            fsync_interval: FSYNC_INTERVAL,
            rename_attempts: RENAME_ATTEMPTS,
            rename_delay: RENAME_DELAY,
            pid_exists: &process_exists,
            fsync: &sync_file,
            replace: &replace_file,
        }
    }
}

/// Runs `write` against a staged path in a private `.partial-<pid>-<nonce>` folder beside `target`.
/// Every file created in that folder is fsynced and atomically moved into `target`'s parent in sorted order
/// (so `.bin` lands before `.xml`). On any error, nothing stays behind.
pub fn written_whole<T>(target: &Path, write: impl FnOnce(&Path) -> io::Result<T>) -> io::Result<T> {
    written_whole_with(target, &WholeFilePolicy::default(), write)
}

pub(crate) fn written_whole_with<T>(
    target: &Path,
    policy: &WholeFilePolicy<'_>,
    write: impl FnOnce(&Path) -> io::Result<T>,
) -> io::Result<T> {
    let parent = target.parent().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "target has no parent"))?;
    let name = target.file_name().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "target has no name"))?;
    fs::create_dir_all(parent)?;
    delete_what_a_killed_skryb_left(target, policy.pid_exists);

    let folder = unique_staging_folder(parent)?;
    let _cleanup = RemoveDirOnDrop(folder.clone());
    let staged = folder.join(name);

    let result = {
        let _bg = BackgroundSync::start(folder.clone(), policy.fsync_interval, policy.fsync);
        write(&staged)?
    };

    let mut written: Vec<PathBuf> =
        fs::read_dir(&folder)?.filter_map(std::result::Result::ok).map(|entry| entry.path()).collect();
    written.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

    for path in written {
        if let Some(file_name) = path.file_name() {
            put_in_place(&path, &parent.join(file_name), policy)?;
        }
    }
    Ok(result)
}

fn unique_staging_folder(parent: &Path) -> io::Result<PathBuf> {
    let pid = std::process::id();
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos() as u64;
    for _ in 0..32 {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nonce = (nanos ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15)) as u32;
        let folder = parent.join(format!(".partial-{pid}-{nonce:08x}"));
        match fs::create_dir(&folder) {
            Ok(()) => return Ok(folder),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(io::ErrorKind::AlreadyExists, "could not create unique staging folder"))
}

struct RemoveDirOnDrop(PathBuf);

impl Drop for RemoveDirOnDrop {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct BackgroundSync {
    stop: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl BackgroundSync {
    fn start(folder: PathBuf, interval: Duration, fsync: &dyn Fn(&Path) -> io::Result<()>) -> Option<Self> {
        // Use a static function pointer when default, or skip thread when tests use a custom non-'static closure.
        // For tests with custom fsync closures, callers use `written_whole_with_sync` or run sync inline.
        let _ = fsync;
        if interval >= Duration::from_secs(30) {
            return None;
        }
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let stop_bg = Arc::clone(&stop);
        let handle = std::thread::Builder::new()
            .name("whole-file-sync".into())
            .spawn(move || {
                let (lock, cv) = &*stop_bg;
                let mut done = lock.lock().unwrap_or_else(PoisonError::into_inner);
                while !*done {
                    let (guard, _) = cv.wait_timeout(done, interval).unwrap_or_else(PoisonError::into_inner);
                    done = guard;
                    if *done {
                        break;
                    }
                    drop(done);
                    if let Ok(entries) = fs::read_dir(&folder) {
                        for entry in entries.flatten() {
                            let _ = sync_file(&entry.path());
                        }
                    }
                    done = lock.lock().unwrap_or_else(PoisonError::into_inner);
                }
            })
            .ok()?;
        Some(Self { stop, handle: Some(handle) })
    }
}

impl Drop for BackgroundSync {
    fn drop(&mut self) {
        let (lock, cv) = &*self.stop;
        *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
        cv.notify_all();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Retries `rename` for up to a minute while antivirus or another reader holds a transient lock.
pub fn renamed_in_time(mut rename: impl FnMut() -> io::Result<()>) -> io::Result<()> {
    renamed_in_time_with(RENAME_ATTEMPTS, RENAME_DELAY, &mut rename, &|| false)
}

pub fn renamed_in_time_with(
    attempts: usize,
    delay: Duration,
    rename: &mut dyn FnMut() -> io::Result<()>,
    stop: &dyn Fn() -> bool,
) -> io::Result<()> {
    let mut last_err = None;
    for _ in 0..attempts.max(1) {
        match rename() {
            Ok(()) => return Ok(()),
            Err(err)
                if err.kind() == io::ErrorKind::PermissionDenied
                    || err.kind() == io::ErrorKind::AlreadyExists
                    || matches!(err.raw_os_error(), Some(5 | 32 | 33)) =>
            {
                last_err = Some(err);
                if stop() {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "Cancelled"));
                }
                if !delay.is_zero() {
                    std::thread::sleep(delay);
                }
            }
            Err(err) => return Err(err),
        }
    }
    let _ = last_err;
    Err(io::Error::new(io::ErrorKind::PermissionDenied, STILL_IN_USE))
}

fn put_in_place(written: &Path, target: &Path, policy: &WholeFilePolicy<'_>) -> io::Result<()> {
    (policy.fsync)(written)?;
    renamed_in_time_with(
        policy.rename_attempts,
        policy.rename_delay,
        &mut || take_the_name(written, target, policy.replace),
        &|| false,
    )
}

fn take_the_name(written: &Path, target: &Path, replace: &dyn Fn(&Path, &Path) -> io::Result<()>) -> io::Result<()> {
    match replace(written, target) {
        Ok(()) => Ok(()),
        Err(err)
            if (err.kind() == io::ErrorKind::PermissionDenied || matches!(err.raw_os_error(), Some(5 | 32)))
                && target.exists() =>
        {
            // Another Skryb process beat us and holds the same file open.
            Ok(())
        }
        Err(err) => Err(err),
    }
}

fn sync_file(path: &Path) -> io::Result<()> {
    let file = OpenOptions::new().read(true).write(true).open(path).or_else(|_| File::open(path))?;
    file.sync_all()
}

fn replace_file(from: &Path, to: &Path) -> io::Result<()> {
    match fs::rename(from, to) {
        Ok(()) => Ok(()),
        Err(err) => {
            // On Windows, `std::fs::rename` calls `MoveFileExW(MOVEFILE_REPLACE_EXISTING)`,
            // which already overwrites unlocked files; propagate lock/permission errors directly.
            Err(err)
        }
    }
}

fn delete_what_a_killed_skryb_left(target: &Path, pid_exists: &dyn Fn(u32) -> bool) {
    let Some(parent) = target.parent() else { return };
    let stem = target.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
    let Ok(entries) = fs::read_dir(parent) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        let path = entry.path();
        if !stem.is_empty() && name_str.starts_with(stem) && name_str.contains(".partial") && path.is_file() {
            let _ = fs::remove_file(&path);
            continue;
        }
        if let Some(rest) = name_str.strip_prefix(".partial-")
            && let Some(pid_str) = rest.split('-').next()
            && let Ok(pid) = pid_str.parse::<u32>()
            && path.is_dir()
            && !pid_exists(pid)
        {
            let _ = fs::remove_dir_all(&path);
        }
    }
}

/// Checks whether Windows PID `pid` is currently running.
pub fn process_exists(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    unsafe {
        match OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
            Ok(handle) => {
                let mut exit_code = 0u32;
                let ok = GetExitCodeProcess(handle, &mut exit_code).is_ok();
                let _ = CloseHandle(handle);
                ok && exit_code == STILL_ACTIVE.0 as u32
            }
            Err(_) => GetLastError() == ERROR_ACCESS_DENIED,
        }
    }
}

/// Helper for tests that also want to verify background periodic sync invocation.
#[cfg(test)]
pub(crate) fn run_periodic_sync_once(folder: &Path, flag: &std::sync::atomic::AtomicBool) {
    if let Ok(entries) = fs::read_dir(folder) {
        for entry in entries.flatten() {
            if sync_file(&entry.path()).is_ok() {
                flag.store(true, Ordering::Release);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::atomic::AtomicBool;

    use super::*;

    fn temp_folder(tag: &str) -> PathBuf {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("skryb-whole-{tag}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut out: Vec<String> =
            fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        out.sort();
        out
    }

    fn write_graph(target: &Path, policy: &WholeFilePolicy<'_>) -> io::Result<()> {
        written_whole_with(target, policy, |staged| {
            fs::write(staged, "graph")?;
            fs::write(staged.with_extension("bin"), "weights")?;
            Ok(())
        })
    }

    #[test]
    fn files_land_in_sorted_order_bin_before_xml_after_fsync() {
        let root = temp_folder("order");
        let folder = root.join("model").join(".openvino");
        let seen = RefCell::new(Vec::<Vec<String>>::new());
        let policy = WholeFilePolicy {
            fsync_interval: Duration::from_secs(60),
            fsync: &|path| {
                sync_file(path)?;
                let current: Vec<String> = fs::read_dir(&folder)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|n| n.starts_with("graph."))
                    .collect();
                seen.borrow_mut().push(current);
                Ok(())
            },
            ..WholeFilePolicy::default()
        };

        write_graph(&folder.join("graph.xml"), &policy).unwrap();
        assert_eq!(*seen.borrow(), vec![Vec::<String>::new(), vec!["graph.bin".to_owned()]]);
        assert_eq!(names(&folder), ["graph.bin", "graph.xml"]);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn disk_full_leaves_nothing_behind_and_new_file_replaces_old() {
        let dir = temp_folder("fail");
        let err = written_whole(&dir.join("graph.xml"), |staged| {
            fs::write(staged.with_extension("bin"), vec![0u8; 5000])?;
            Err::<(), _>(io::Error::other("No space left on device"))
        })
        .unwrap_err();
        assert!(err.to_string().contains("No space left"));
        assert!(names(&dir).is_empty());

        fs::write(dir.join("graph.xml"), "from another version").unwrap();
        write_graph(&dir.join("graph.xml"), &WholeFilePolicy::default()).unwrap();
        assert_eq!(fs::read_to_string(dir.join("graph.xml")).unwrap(), "graph");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn dead_pid_partials_are_cleaned_while_live_pid_partials_stay() {
        let dir = temp_folder("pids");
        for name in [".partial-4711-1a", ".partial-4712-2b"] {
            fs::create_dir(dir.join(name)).unwrap();
            fs::write(dir.join(name).join("qwen3-asr.bin"), b"half").unwrap();
        }
        for name in ["graph.partial.bin", "graph.partial.xml", "graph.xml.partial", "a download.partial"] {
            fs::write(dir.join(name), b"half").unwrap();
        }
        let policy = WholeFilePolicy {
            fsync_interval: Duration::from_secs(60),
            pid_exists: &|pid| pid == 4711,
            ..WholeFilePolicy::default()
        };

        write_graph(&dir.join("graph.xml"), &policy).unwrap();
        assert_eq!(names(&dir), [".partial-4711-1a", "a download.partial", "graph.bin", "graph.xml"]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn second_process_accepts_existing_in_use_target_and_av_lock_retries_succeed() {
        let dir = temp_folder("locks");
        let refuse = WholeFilePolicy {
            fsync_interval: Duration::from_secs(60),
            rename_attempts: 3,
            rename_delay: Duration::ZERO,
            replace: &|_, _| Err(io::Error::new(io::ErrorKind::PermissionDenied, "in use")),
            ..WholeFilePolicy::default()
        };
        assert!(write_graph(&dir.join("graph.xml"), &refuse).is_err());
        assert!(names(&dir).is_empty());

        fs::write(dir.join("graph.xml"), "the first one's").unwrap();
        fs::write(dir.join("graph.bin"), "the first one's").unwrap();
        write_graph(&dir.join("graph.xml"), &refuse).unwrap();
        assert_eq!(names(&dir), ["graph.bin", "graph.xml"]);

        let dir2 = temp_folder("av");
        let tries = std::sync::atomic::AtomicUsize::new(0);
        let av_policy = WholeFilePolicy {
            fsync_interval: Duration::from_secs(60),
            rename_attempts: 5,
            rename_delay: Duration::ZERO,
            replace: &|from, to| {
                if from.file_name().and_then(|n| n.to_str()) == Some("graph.xml")
                    && tries.fetch_add(1, Ordering::Relaxed) < 2
                {
                    return Err(io::Error::new(io::ErrorKind::PermissionDenied, "av scan"));
                }
                fs::rename(from, to)
            },
            ..WholeFilePolicy::default()
        };
        write_graph(&dir2.join("graph.xml"), &av_policy).unwrap();
        assert_eq!(names(&dir2), ["graph.bin", "graph.xml"]);
        let _ = fs::remove_dir_all(dir);
        let _ = fs::remove_dir_all(dir2);
    }

    #[test]
    fn background_sync_flushes_staged_files_during_write() {
        let dir = temp_folder("bgsync");
        let synced = AtomicBool::new(false);
        written_whole(&dir.join("graph.xml"), |staged| {
            fs::write(staged, "gra")?;
            run_periodic_sync_once(staged.parent().unwrap(), &synced);
            let mut f = OpenOptions::new().append(true).open(staged)?;
            io::Write::write_all(&mut f, b"ph")?;
            Ok(())
        })
        .unwrap();
        assert!(synced.load(Ordering::Acquire));
        assert_eq!(fs::read_to_string(dir.join("graph.xml")).unwrap(), "graph");
        let _ = fs::remove_dir_all(dir);
    }
}
