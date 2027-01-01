//! The versions of Skryb in the folder it is installed in, and which of them starts.
//!
//! [`skryb_place`] says what lies where. An update changes no file of the Skryb that is there. Setup unpacks the new one
//! beside it and has it take over once it has shown that it can run. Each step of that puts one file in the place of
//! another, which has happened or hasn't, whenever the PC goes off. The version before stays until the new one is up.
//!
//! Up to 0.35 all of Skryb was in `{app}\python`, a Python with everything in it. That folder is the version before then.
//! Setup also took any folder that was typed, with whatever was in it: a "python" there can be somebody's own, or have
//! their scripts in it. So only what is Skryb's is deleted, by name.

use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, SystemTime};

use skryb_place::{HOST, IN_A_TERMINAL, PROGRAMS, SKRYB};
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, FILE_APPEND_DATA, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAGS_AND_ATTRIBUTES, FILE_SHARE_DELETE,
    FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
};
use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};
use windows::Win32::System::Threading::{
    GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN, THREAD_MODE_BACKGROUND_END,
};
use windows::core::{PCWSTR, s, w};

pub const STARTS_FILE: &str = "starts.txt";
pub const TRIED_MARKER: &str = "tried";
pub const WORKS_MARKER: &str = "works";
pub const DELETED_PREFIX: &str = "skryb-deleted-";
pub const FORGOTTEN_AFTER: Duration = Duration::from_secs(24 * 3600);
/// The two programs as a version brings them.
pub const NEW_SKRYB: &str = r"programs\Skryb.exe";
pub const NEW_IN_A_TERMINAL: &str = r"programs\skryb-cli.exe";
/// What of Skryb was in its Python up to 0.35. It goes last, as it says that the rest is Skryb's too.
const SKRYB_OF_035: &str = r"Lib\site-packages\skryb\__init__.py";
const PYTHONS_OWN: &str = "python312.dll";
/// A file that is there while the ones below may be.
const THE_REST_IS_THERE: &str = r"tools\release\notices.py";
/// What setups up to 0.35 left in `{app}`, for the uninstaller as well. A folder goes only when it's empty.
pub const LEFT_BY_SETUPS_UP_TO_035: [&str; 25] = [
    r"wheels\is-*.tmp",
    r"requirements\is-*.tmp",
    r"tools\release\is-*.tmp",
    r"python\Scripts\*.exe",
    r"python\Scripts\.empty",
    r"python\Scripts",
    r"wheels\skryb-*.whl",
    "wheels",
    r"requirements\requirements-amd.txt",
    r"requirements\requirements-cpu.txt",
    r"requirements\requirements-nvidia.txt",
    r"requirements\requirements-all.txt",
    r"requirements\requirements.txt",
    "requirements",
    "installed.ini",
    "LICENSE.txt",
    "NOTICE.txt",
    "THIRD-PARTY-NOTICES.txt",
    r"tools\release\__pycache__\*.cpython-312.pyc",
    r"tools\release\__pycache__",
    r"tools\release\__init__.py",
    r"tools\release\startup_file.py",
    THE_REST_IS_THERE,
    r"tools\release",
    "tools",
];
/// And what is in the Python they brought.
pub const PYTHON_UP_TO_035: [&str; 18] = [
    "DLLs",
    "Lib",
    "include",
    "libs",
    "share",
    "tcl",
    "LICENSE.txt",
    "python.exe",
    "python.pdb",
    "python3.dll",
    "python3.pdb",
    PYTHONS_OWN,
    "python312.pdb",
    "python312.zip",
    "pythonw.exe",
    "pythonw.pdb",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
];
/// Ten seconds for a virus scanner, or for a window that is closing.
const TRIES: u32 = 40;
const BETWEEN_TRIES: Duration = Duration::from_millis(250);

const FLUSH_FLAGS_NO_SYNC: u32 = 0x2;
const FLUSH_BATCH_SIZE: usize = 64;

type NtFlushBuffersFileExFn = unsafe extern "system" fn(HANDLE, u32, *mut c_void, u32, *mut [usize; 2]) -> i32;

static NT_FLUSH: OnceLock<Option<NtFlushBuffersFileExFn>> = OnceLock::new();

fn nt_flush_buffers_ex() -> Option<NtFlushBuffersFileExFn> {
    *NT_FLUSH.get_or_init(|| unsafe {
        let module = GetModuleHandleW(w!("ntdll.dll")).or_else(|_| LoadLibraryW(w!("ntdll.dll"))).ok()?;
        let proc = GetProcAddress(module, s!("NtFlushBuffersFileEx"))?;
        Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, NtFlushBuffersFileExFn>(proc))
    })
}

/// Whether there is a version of Skryb in `folder`.
pub fn is_version_folder(folder: &Path) -> bool {
    folder.join(HOST).is_file()
}

/// Reads up to two version folder names from `{app}\starts.txt`.
pub fn read_starts(app: &Path) -> Vec<String> {
    let Ok(text) = fs::read_to_string(app.join(STARTS_FILE)) else {
        return Vec::new();
    };
    text.split_whitespace().take(2).map(str::to_owned).collect()
}

/// Writes `text` to `path` atomically with `sync_all` durability before rename.
pub fn write_whole_durable(path: &Path, text: &str) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut tmp_name = path.file_name().unwrap_or_default().to_os_string();
    tmp_name.push(".tmp");
    let tmp = path.with_file_name(tmp_name);
    let result = (|| -> io::Result<()> {
        let mut file = File::create(&tmp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Has every start from now on run `new_version`, and go back to the version that works today if it never comes up.
pub fn take_over(new_version: &Path) -> io::Result<()> {
    let (Some(app), Some(new_name)) = (new_version.parent(), new_version.file_name().and_then(|name| name.to_str()))
    else {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "that isn't the folder of a version"));
    };
    let python = app.join(PROGRAMS);
    let was_started_before = python.join(SKRYB).exists();
    if was_started_before && !app.join(STARTS_FILE).exists() && !has_035(app) {
        // A setup up to 0.35 was ended halfway. By these two, which came late, what it left is known for Skryb's.
        fs::create_dir_all(python.join(SKRYB_OF_035).parent().unwrap_or(&python))?;
        fs::create_dir_all(app.join(THE_REST_IS_THERE).parent().unwrap_or(app))?;
        File::create(app.join(THE_REST_IS_THERE))?;
    }
    let before = working_version(app);
    let lines: String =
        [new_name, &before].iter().filter(|name| !name.is_empty()).map(|name| format!("{name}\n")).collect();
    write_whole_durable(&app.join(STARTS_FILE), &lines)?;
    fs::create_dir_all(&python)?;
    // Skryb.exe last: before it, a shortcut still starts all of 0.35.
    let placed = put_in_place(&new_version.join(NEW_IN_A_TERMINAL), &python.join(IN_A_TERMINAL), true)
        .and_then(|()| put_in_place(&new_version.join(NEW_SKRYB), &python.join(SKRYB), false));
    match placed {
        // A Skryb.exe from an update before runs this version too. The one of 0.35 runs only itself.
        Err(error) if before != PROGRAMS && python.join(SKRYB).exists() => {
            log::warn!("Skryb's programs stay those from an update before: {error}");
            Ok(())
        }
        placed => placed,
    }
}

/// Replaces the program `target` unless it is the same already, which Windows refuses while it runs.
///
/// One that `may_be_away` for a moment gets another name first, which Windows allows: an agent can have it running for days.
fn put_in_place(source: &Path, target: &Path, may_be_away: bool) -> io::Result<()> {
    if is_same(source, target) {
        return Ok(());
    }
    let program = fs::read(source)?;
    let staged = target.with_extension("exe.new");
    let mut file = File::create(&staged)?;
    file.write_all(&program)?;
    file.sync_all()?;
    drop(file);
    let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_nanos();
    let away = target.with_extension(format!("exe.{now}.old"));
    let is_away = may_be_away && fs::rename(target, &away).is_ok();
    let mut tries = 1;
    while let Err(error) = fs::rename(&staged, target) {
        if tries == TRIES {
            if is_away {
                let _ = fs::rename(&away, target);
            }
            let _ = fs::remove_file(&staged);
            return Err(error);
        }
        tries += 1;
        std::thread::sleep(BETWEEN_TRIES);
    }
    Ok(())
}

fn is_same(one: &Path, other: &Path) -> bool {
    fs::read(one).is_ok_and(|one| fs::read(other).is_ok_and(|other| one == other))
}

/// What exists for as long as `version` comes up, so that a start meanwhile doesn't take it for one that failed.
pub fn coming_up_name(version: &str) -> String {
    format!(r"Local\Skryb-coming-up-{version}")
}

/// Marks `version` as healthy once it has started (`works` file), locking it in for future boots.
pub fn it_works(version: &Path) {
    if is_version_folder(version) {
        let _ = File::create(version.join(WORKS_MARKER)).and_then(|file| file.sync_all());
    }
}

/// Returns the version number of an update that failed to come up and caused rollback to `version`, or empty string.
pub fn did_not_come_up(version: &Path) -> String {
    let Some(app) = version.parent() else {
        return String::new();
    };
    let Some(version_name) = version.file_name().and_then(|n| n.to_str()) else {
        return String::new();
    };
    let starts = read_starts(app);
    if starts.len() < 2 || starts[1] != version_name {
        return String::new();
    }
    let update = app.join(&starts[0]);
    if update.join(TRIED_MARKER).exists() && !update.join(WORKS_MARKER).exists() {
        three_part_version(&starts[0])
    } else {
        String::new()
    }
}

/// Flushes every file under `folder` to disk via `NtFlushBuffersFileEx` without following junctions.
pub fn flush_tree_to_disk(folder: &Path) -> io::Result<()> {
    if !folder.is_dir() {
        return Ok(());
    }
    let files = collect_regular_files(folder)?;
    if files.is_empty() {
        return Ok(());
    }
    let queue = Arc::new(Mutex::new(files.into_iter()));
    let workers = std::thread::available_parallelism().map(usize::from).unwrap_or(4).clamp(2, 8);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let queue = Arc::clone(&queue);
            scope.spawn(move || {
                loop {
                    let batch: Vec<PathBuf> = {
                        let mut guard = queue.lock().unwrap_or_else(PoisonError::into_inner);
                        guard.by_ref().take(FLUSH_BATCH_SIZE).collect()
                    };
                    if batch.is_empty() {
                        return;
                    }
                    for path in batch {
                        if let Err(error) = flush_file_no_sync(&path) {
                            log::warn!("A power cut could still empty {}: {error}", path.display());
                        }
                    }
                }
            });
        }
    });
    Ok(())
}

/// Flushes a single file's page cache using `NtFlushBuffersFileEx(FLUSH_FLAGS_NO_SYNC)`.
/// Opened with `FILE_APPEND_DATA` so loaded binaries and DLLs still flush cleanly.
pub fn flush_file_no_sync(path: &Path) -> io::Result<()> {
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // SAFETY: `wide` is NUL-terminated and outlives the call.
    let handle = unsafe {
        CreateFileW(
            PCWSTR(wide.as_ptr()),
            FILE_APPEND_DATA.0,
            share,
            None,
            OPEN_EXISTING,
            FILE_FLAGS_AND_ATTRIBUTES(0),
            None,
        )
    }?;
    let result = match nt_flush_buffers_ex() {
        Some(flush) => {
            let mut io_status = [0usize; 2];
            // SAFETY: `handle` is open and `io_status` is writable.
            let status = unsafe { flush(handle, FLUSH_FLAGS_NO_SYNC, std::ptr::null_mut(), 0, &mut io_status) };
            if status == 0 {
                Ok(())
            } else {
                Err(io::Error::other(format!("NtFlushBuffersFileEx returned {:#x}", status as u32)))
            }
        }
        None => Ok(()),
    };
    // SAFETY: `handle` was opened by `CreateFileW` above.
    let _ = unsafe { CloseHandle(handle) };
    result
}

/// Deletes superseded versions and interrupted-setup leftovers, and says whether `version` is active and marked working.
/// Before that nothing goes, as an older one may have to come back.
pub fn tidy_up(version: &Path) -> bool {
    tidy_up_with_age(version, FORGOTTEN_AFTER)
}

/// Like `tidy_up`, with a custom threshold for abandoned version directories.
pub fn tidy_up_with_age(version: &Path, forgotten_after: Duration) -> bool {
    let (Some(app), Some(version_name)) = (version.parent(), version.file_name().and_then(|n| n.to_str())) else {
        return false;
    };
    let starts = read_starts(app);
    if starts.first().map(String::as_str) != Some(version_name) || !version.join(WORKS_MARKER).exists() {
        return false;
    }
    let _priority = BackgroundPriority::enter();
    if starts.len() > 1 {
        let _ = write_whole_durable(&app.join(STARTS_FILE), &format!("{version_name}\n"));
    }
    let Ok(entries) = fs::read_dir(app) else { return false };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let path = entry.path();
        if is_reparse_point(&path) || !path.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_deleted_leftover = name.starts_with(DELETED_PREFIX);
        let is_superseded = name != PROGRAMS && starts[1..].contains(&name);
        let is_abandoned = is_version_name(&name)
            && is_version_folder(&path)
            && path != version
            && entry
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|modified| now.duration_since(modified).ok())
                .is_some_and(|age| age > forgotten_after);
        if is_deleted_leftover || is_superseded || is_abandoned {
            delete_at_once(&path);
        }
    }
    if is_same(&version.join(NEW_SKRYB), &app.join(PROGRAMS).join(SKRYB)) {
        // Or else its own setup is putting 0.35 back there.
        delete_035(app);
    }
    true
}

/// What is left of the Skryb up to 0.35, and the programs that updates have put aside.
fn delete_035(app: &Path) {
    let python = app.join(PROGRAMS);
    if has_035(app) {
        let _ = fs::remove_file(python.join(PYTHONS_OWN));
        if python.join(PYTHONS_OWN).exists() {
            log::info!("An older Skryb in {} is still in use, so it stays for now.", python.display());
            return;
        }
        let itself = python.join(SKRYB_OF_035);
        for name in PYTHON_UP_TO_035 {
            delete_all_but(&itself, &python.join(name));
        }
        // At the next start the rest is known for Skryb's as well, if this one ends here.
        delete_at_once(&python.join("Lib"));
    }
    for name in [r"python\Skryb.exe.*", r"python\skryb-cli.exe.*", r"python\skryb-deleted-*", r"python\is-*.tmp"] {
        for left in matching(app, name) {
            if left.is_dir() { remove_tree_no_follow(&left) } else { drop(fs::remove_file(&left)) }
        }
    }
    if app.join(THE_REST_IS_THERE).exists() {
        for name in LEFT_BY_SETUPS_UP_TO_035 {
            for left in matching(app, name) {
                let _ = if left.is_dir() { fs::remove_dir(&left) } else { fs::remove_file(&left) };
            }
        }
    }
    if !python.join("python.exe").exists() {
        // Versions from 0.36 on had it there for setups up to 0.35 to find them by.
        let _ = fs::remove_file(python.join("python3.dll"));
    }
}

/// Or else the "python" in there is somebody's own.
fn has_035(app: &Path) -> bool {
    app.join(PROGRAMS).join(SKRYB_OF_035).parent().is_some_and(Path::is_dir)
}

fn delete_all_but(kept: &Path, entry: &Path) {
    if entry == kept {
        return;
    }
    if kept.starts_with(entry) {
        for child in fs::read_dir(entry).into_iter().flatten().flatten() {
            delete_all_but(kept, &child.path());
        }
    } else if entry.is_dir() && !is_reparse_point(entry) {
        delete_at_once(entry);
    } else {
        let _ = fs::remove_file(entry).or_else(|_| fs::remove_dir(entry));
    }
}

/// What is in `app` under `name`, whose last part can have one `*` in it.
fn matching(app: &Path, name: &str) -> Vec<PathBuf> {
    let path = app.join(name);
    let (Some(folder), Some((start, end))) =
        (path.parent(), name.rsplit('\\').next().and_then(|last| last.split_once('*')))
    else {
        return Vec::from_iter(path.exists().then_some(path));
    };
    let is_one = |name: &str| name.len() >= start.len() + end.len() && name.starts_with(start) && name.ends_with(end);
    let entries = fs::read_dir(folder).into_iter().flatten().flatten();
    entries.filter(|entry| entry.file_name().to_str().is_some_and(is_one)).map(|entry| entry.path()).collect()
}

/// The version to go back to, or "" where Skryb is installed for the first time.
fn working_version(app: &Path) -> String {
    let python = app.join(PROGRAMS);
    let listed: Vec<String> = read_starts(app).into_iter().filter(|name| is_version_folder(&app.join(name))).collect();
    let mut works: Vec<String> =
        listed.iter().filter(|name| app.join(name).join(WORKS_MARKER).exists()).cloned().collect();
    if ["pythonw.exe", SKRYB_OF_035].iter().all(|name| python.join(name).is_file()) {
        // It starts itself, and not what is listed, where its own Setup was run again to go back to it.
        let starts_itself = !listed.iter().any(|name| is_same(&python.join(SKRYB), &app.join(name).join(NEW_SKRYB)));
        works.insert(if starts_itself { 0 } else { works.len() }, PROGRAMS.to_owned());
    }
    works.into_iter().chain(listed).next().unwrap_or_default()
}

fn three_part_version(folder_name: &str) -> String {
    folder_name.split('.').take(3).collect::<Vec<_>>().join(".")
}

fn is_version_name(name: &str) -> bool {
    let parts: Vec<&str> = name.split('.').collect();
    (parts.len() == 3 || parts.len() == 4)
        && parts.iter().all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
}

fn is_reparse_point(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else { return false };
    is_link_reparse(path, &meta)
}

fn is_link_reparse(path: &Path, meta: &fs::Metadata) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows::Win32::Storage::FileSystem::{FindClose, FindFirstFileW, WIN32_FIND_DATAW};
    use windows::core::PCWSTR;
    const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
    const IO_REPARSE_TAG_SYMLINK: u32 = 0xA000_000C;

    if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT.0) == 0 {
        return false;
    }
    if meta.file_type().is_symlink() {
        return true;
    }
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    while wide.len() > 1 && (wide[wide.len() - 1] == b'\\' as u16 || wide[wide.len() - 1] == b'/' as u16) {
        if wide.len() == 3 && wide[1] == b':' as u16 {
            break;
        }
        wide.pop();
    }
    wide.push(0);
    let mut data = WIN32_FIND_DATAW::default();
    let Ok(handle) = (unsafe { FindFirstFileW(PCWSTR(wide.as_ptr()), &mut data) }) else { return true };
    if handle == INVALID_HANDLE_VALUE {
        return true;
    }
    let _ = unsafe { FindClose(handle) };
    matches!(data.dwReserved0, IO_REPARSE_TAG_MOUNT_POINT | IO_REPARSE_TAG_SYMLINK)
}

fn collect_regular_files(root: &Path) -> io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else { continue };
            if is_link_reparse(&path, &meta) {
                continue;
            }
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                files.push(path);
            }
        }
    }
    Ok(files)
}

/// Renames `folder` under `skryb-deleted-` first so a power cut or file lock never leaves a half-deleted version.
fn delete_at_once(folder: &Path) {
    let name = folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let doomed = if name.starts_with(DELETED_PREFIX) {
        folder.to_path_buf()
    } else {
        let renamed = folder.with_file_name(format!("{DELETED_PREFIX}{name}"));
        match fs::rename(folder, &renamed) {
            Ok(()) => renamed,
            Err(_) => {
                log::info!("An older Skryb in {} is still in use, so it stays for now.", folder.display());
                return;
            }
        }
    };
    remove_tree_no_follow(&doomed);
}

fn remove_tree_no_follow(path: &Path) {
    if is_reparse_point(path) {
        let _ = fs::remove_dir(path).or_else(|_| fs::remove_file(path));
        return;
    }
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let child = entry.path();
            if is_reparse_point(&child) {
                let _ = fs::remove_dir(&child).or_else(|_| fs::remove_file(&child));
            } else if child.is_dir() {
                remove_tree_no_follow(&child);
            } else {
                let _ = fs::remove_file(&child);
            }
        }
    }
    let _ = fs::remove_dir(path);
}

struct BackgroundPriority(bool);

impl BackgroundPriority {
    fn enter() -> Self {
        // SAFETY: setting background priority on the current thread is always safe.
        let entered = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN) }.is_ok();
        Self(entered)
    }
}

impl Drop for BackgroundPriority {
    fn drop(&mut self) {
        if self.0 {
            // SAFETY: paired with `THREAD_MODE_BACKGROUND_BEGIN` on the same thread.
            let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END) };
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::windows::fs::OpenOptionsExt;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let folder = std::env::temp_dir().join(format!(
                "skryb-versions-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&folder).unwrap();
            Self(folder)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn unpacked(app: &Path, name: &str) -> PathBuf {
        let dir = app.join(name);
        fs::create_dir_all(dir.join("programs")).unwrap();
        fs::write(dir.join(HOST), format!("MZ {name}")).unwrap();
        for program in [NEW_SKRYB, NEW_IN_A_TERMINAL] {
            fs::write(dir.join(program), format!("MZ {program} of {name}")).unwrap();
        }
        dir
    }

    /// What a setup up to 0.35 leaves, with something of the user's beside it.
    fn of_035(app: &Path) {
        let files = [
            r"python\Skryb.exe",
            r"python\skryb-cli.exe",
            r"python\pythonw.exe",
            r"python\python.exe",
            r"python\python3.dll",
            r"python\python312.dll",
            r"python\DLLs\_ssl.pyd",
            r"python\Lib\os.py",
            r"python\Lib\site-packages\skryb\__init__.py",
            r"python\Lib\site-packages\skryb\tray\app.py",
            r"python\Lib\site-packages\torch\lib\torch_cpu.dll",
            r"python\Scripts\uvicorn.exe",
            r"tools\release\notices.py",
            r"wheels\skryb-0.35.0-py3-none-any.whl",
            "installed.ini",
            "unins000.exe",
            r"python\my script.py",
            r"wheels\mine.whl",
        ];
        for name in files {
            fs::create_dir_all(app.join(name).parent().unwrap()).unwrap();
            fs::write(app.join(name), format!("0.35 {name}")).unwrap();
        }
    }

    /// As the launcher does before it starts one.
    fn mark_tried(version: &Path) {
        File::create(version.join(TRIED_MARKER)).unwrap();
    }

    fn text(path: &Path) -> String {
        fs::read_to_string(path).unwrap()
    }

    /// A program that runs until it is killed, as an agent's server does.
    fn running(program: &Path) -> std::process::Child {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let ping = PathBuf::from(std::env::var_os("SystemRoot").unwrap()).join("System32").join("PING.EXE");
        fs::copy(ping, program).unwrap();
        std::process::Command::new(program)
            .args(["-n", "60", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .unwrap()
    }

    fn program(app: &Path, name: &str) -> String {
        text(&app.join(PROGRAMS).join(name))
    }

    #[test]
    fn the_skryb_of_035_stays_whole_until_the_one_that_took_over_works_and_then_only_what_is_skrybs_goes() {
        let dir = Scratch::new();
        let app = dir.0.join("Skryb");
        of_035(&app);
        let broken = unpacked(&app, "0.43.0");
        take_over(&broken).unwrap();
        assert_eq!(read_starts(&app), ["0.43.0", PROGRAMS]);
        assert_eq!(program(&app, SKRYB), format!("MZ {NEW_SKRYB} of 0.43.0"));
        assert_eq!(program(&app, IN_A_TERMINAL), format!("MZ {NEW_IN_A_TERMINAL} of 0.43.0"));
        assert!(!tidy_up(&broken));
        assert!(app.join(r"python\pythonw.exe").is_file(), "the new one hasn't come up yet");

        // It never comes up, so the next update still goes back to that one.
        mark_tried(&broken);
        let works = unpacked(&app, "0.43.1");
        take_over(&works).unwrap();
        assert_eq!(read_starts(&app), ["0.43.1", PROGRAMS]);

        it_works(&works);
        assert!(tidy_up(&works));
        assert_eq!(read_starts(&app), ["0.43.1"]);
        let mut left: Vec<String> = collect_regular_files(&app)
            .unwrap()
            .iter()
            .map(|file| file.strip_prefix(&app).unwrap().to_str().unwrap().to_owned())
            .filter(|name| !name.starts_with("0.43"))
            .collect();
        left.sort();
        let kept = [r"python\Skryb.exe", r"python\my script.py", r"python\skryb-cli.exe", "starts.txt", "unins000.exe"];
        assert_eq!(left, [&kept[..], &[r"wheels\mine.whl"]].concat());
        assert!(!app.join(r"python\Lib").exists() && !app.join("tools").exists());
    }

    #[test]
    fn an_old_skryb_that_an_agent_still_uses_stays_whole() {
        let dir = Scratch::new();
        let app = dir.0.join("Skryb");
        of_035(&app);
        let version = unpacked(&app, "0.43.0");
        take_over(&version).unwrap();
        it_works(&version);
        let used =
            File::options().read(true).share_mode(FILE_SHARE_READ.0).open(app.join(r"python\python312.dll")).unwrap();
        tidy_up(&version);
        assert!(app.join(r"python\Lib\site-packages\torch\lib\torch_cpu.dll").is_file());
        drop(used);
        tidy_up(&version);
        assert!(!app.join(r"python\Lib").exists());
    }

    #[test]
    fn whoever_put_035_back_by_hand_gets_that_one_back_and_not_the_one_before() {
        let dir = Scratch::new();
        let app = dir.0.join("Skryb");
        let v1 = unpacked(&app, "0.43.0");
        take_over(&v1).unwrap();
        it_works(&v1);
        of_035(&app);
        tidy_up(&v1);
        assert!(app.join(r"python\pythonw.exe").is_file(), "it is in use");
        take_over(&unpacked(&app, "0.43.1")).unwrap();
        assert_eq!(read_starts(&app), ["0.43.1", PROGRAMS]);
    }

    #[test]
    fn a_python_of_somebodys_own_stays() {
        let dir = Scratch::new();
        let app = dir.0.join("Skryb");
        let own = [r"python\python.exe", r"python\python3.dll", r"python\Lib\os.py", "LICENSE.txt"];
        for name in own {
            fs::create_dir_all(app.join(name).parent().unwrap()).unwrap();
            fs::write(app.join(name), "mine").unwrap();
        }
        let version = unpacked(&app, "0.43.0");
        take_over(&version).unwrap();
        assert_eq!(read_starts(&app), ["0.43.0"]);
        it_works(&version);
        tidy_up(&version);
        assert!(own.iter().all(|name| app.join(name).is_file()));
    }

    #[test]
    fn what_a_setup_up_to_035_left_halfway_is_known_for_skrybs() {
        let dir = Scratch::new();
        let app = dir.0.join("Skryb");
        for name in [r"python\Skryb.exe", r"python\python312.dll", r"python\Lib\os.py", "LICENSE.txt"] {
            fs::create_dir_all(app.join(name).parent().unwrap()).unwrap();
            fs::write(app.join(name), "half").unwrap();
        }
        let version = unpacked(&app, "0.43.0");
        take_over(&version).unwrap();
        it_works(&version);
        tidy_up(&version);
        assert!(!app.join(r"python\Lib").exists() && !app.join("LICENSE.txt").exists());
    }

    #[test]
    fn an_update_ends_no_agent_and_leaves_programs_that_are_the_same_alone() {
        let dir = Scratch::new();
        let app = dir.0.join("Skryb");
        let v1 = unpacked(&app, "0.43.0");
        take_over(&v1).unwrap();
        it_works(&v1);
        let changed = |name: &str| fs::metadata(app.join(PROGRAMS).join(name)).unwrap().modified().unwrap();
        let before = [changed(SKRYB), changed(IN_A_TERMINAL)];
        std::thread::sleep(Duration::from_millis(20));
        let same = unpacked(&app, "0.43.1");
        for program in [NEW_SKRYB, NEW_IN_A_TERMINAL] {
            fs::copy(v1.join(program), same.join(program)).unwrap();
        }
        take_over(&same).unwrap();
        assert_eq!([changed(SKRYB), changed(IN_A_TERMINAL)], before);
        it_works(&same);

        let mut agent = running(&app.join(PROGRAMS).join(IN_A_TERMINAL));
        let v3 = unpacked(&app, "0.44.0");
        let taken_over = take_over(&v3);
        it_works(&v3);
        tidy_up(&v3);
        let still_runs = agent.try_wait().unwrap().is_none();
        let aside = || matching(&app, r"python\skryb-cli.exe.*").len();
        let left = aside();
        agent.kill().unwrap();
        agent.wait().unwrap();
        taken_over.unwrap();
        assert!(still_runs);
        assert_eq!(left, 1, "the one that runs can't be deleted yet");
        assert_eq!(program(&app, IN_A_TERMINAL), format!("MZ {NEW_IN_A_TERMINAL} of 0.44.0"));
        assert_eq!(read_starts(&app), ["0.44.0"]);
        tidy_up(&v3);
        assert_eq!(aside(), 0);
    }

    #[test]
    fn a_program_that_cannot_be_replaced_goes_on_running_the_new_version() {
        let dir = Scratch::new();
        let app = dir.0.join("Skryb");
        let v1 = unpacked(&app, "0.36.0");
        take_over(&v1).unwrap();
        it_works(&v1);
        let v2 = unpacked(&app, "0.37.0");
        let staged = app.join(PROGRAMS).join("skryb-cli.exe.new");
        fs::write(&staged, "").unwrap();
        // A virus scanner looks into the new one for longer than anybody waits.
        let mut options = File::options();
        let looks = options.read(true).share_mode((FILE_SHARE_READ | FILE_SHARE_WRITE).0).open(&staged).unwrap();
        let taken_over = take_over(&v2);
        drop(looks);
        assert_eq!(program(&app, IN_A_TERMINAL), format!("MZ {NEW_IN_A_TERMINAL} of 0.36.0"));
        taken_over.unwrap();
        assert_eq!(read_starts(&app), ["0.37.0", "0.36.0"]);
    }

    #[test]
    fn take_over_and_rollback_track_working_and_failed_versions() {
        let dir = Scratch::new();
        let app = dir.0.join("Skryb");
        fs::create_dir_all(&app).unwrap();

        let v1 = unpacked(&app, "0.36.0");
        take_over(&v1).unwrap();
        assert_eq!(read_starts(&app), ["0.36.0"]);
        it_works(&v1);

        let v2 = unpacked(&app, "0.37.0.2");
        take_over(&v2).unwrap();
        assert_eq!(read_starts(&app), ["0.37.0.2", "0.36.0"]);
        assert_eq!(did_not_come_up(&v1), "");

        // v2 was tried by launcher and crashed before calling it_works.
        mark_tried(&v2);
        assert_eq!(did_not_come_up(&v1), "0.37.0");
        assert_eq!(did_not_come_up(&v2), "");

        // Next update still falls back to v1 (working), never broken v2.
        let v3 = unpacked(&app, "0.37.1");
        take_over(&v3).unwrap();
        assert_eq!(read_starts(&app), ["0.37.1", "0.36.0"]);

        // Once v3 works, tidy_up removes v1 and leaves only v3 in starts.txt.
        it_works(&v3);
        tidy_up(&v3);
        assert_eq!(read_starts(&app), ["0.37.1"]);
        assert!(!v1.exists());
    }

    #[test]
    fn tidy_up_cleans_power_cut_leftovers_without_touching_foreign_folders() {
        let dir = Scratch::new();
        let app = dir.0.join("Skryb");
        let v1 = unpacked(&app, "0.36.0");
        take_over(&v1).unwrap();
        it_works(&v1);

        // Interrupted deletion leftover and an abandoned version folder.
        let deleted = app.join("skryb-deleted-0.35.9");
        fs::create_dir_all(&deleted).unwrap();
        fs::write(deleted.join("half.dll"), b"x").unwrap();
        let abandoned = unpacked(&app, "0.37.0");
        // Foreign version folder without skryb_host.dll (e.g., Node.js 20.1.0).
        let foreign = app.join("20.1.0");
        fs::create_dir_all(&foreign).unwrap();
        fs::write(foreign.join("node.exe"), b"MZ").unwrap();

        std::thread::sleep(Duration::from_millis(20));
        tidy_up_with_age(&v1, Duration::from_millis(1));
        assert!(!deleted.exists());
        assert!(!abandoned.exists());
        assert!(foreign.join("node.exe").is_file());
        assert!(v1.join(HOST).is_file());
    }

    #[test]
    fn nt_flush_buffers_file_ex_flushes_nested_tree_including_loaded_dll() {
        let dir = Scratch::new();
        let root = dir.0.join("0.38.0");
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::write(root.join("skryb.exe"), b"MZ test").unwrap();
        fs::write(root.join("sub").join("data.bin"), b"payload").unwrap();

        // Also flush a copy of a system DLL while loaded in this process.
        let system_root = std::env::var("SYSTEMROOT").unwrap_or_else(|_| r"C:\Windows".into());
        let src_dll = PathBuf::from(system_root).join("System32").join("version.dll");
        let dst_dll = root.join("version_copy.dll");
        fs::copy(&src_dll, &dst_dll).unwrap();
        let wide: Vec<u16> = dst_dll.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let loaded = unsafe { LoadLibraryW(PCWSTR(wide.as_ptr())) }.unwrap();
        let flushed = flush_file_no_sync(&dst_dll);
        let _ = unsafe { windows::Win32::Foundation::FreeLibrary(loaded) };
        flushed.unwrap();

        flush_tree_to_disk(&root).unwrap();
    }
}
