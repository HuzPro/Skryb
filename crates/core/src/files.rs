//! Small files somebody would miss: the settings, the words and the names.

use std::borrow::Cow;
use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;
use windows::Win32::Foundation::INVALID_HANDLE_VALUE;
use windows::Win32::Storage::FileSystem::{FindClose, FindFirstFileW, WIN32_FIND_DATAW};
use windows::core::PCWSTR;

use crate::time::Stamp;

const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
const IO_REPARSE_TAG_SYMLINK: u32 = 0xA000_000C;

/// Whether a Windows reparse tag identifies a filesystem link (symlink or directory junction) rather than
/// transparent file metadata such as OneDrive cloud placeholders (`0x9000_001A` etc.).
pub fn is_link_reparse_tag(tag: u32) -> bool {
    matches!(tag, IO_REPARSE_TAG_MOUNT_POINT | IO_REPARSE_TAG_SYMLINK)
}

/// Whether `path` is a symlink or NTFS junction. Ordinary OneDrive cloud-backed files (which carry non-link
/// reparse tags) return `false`. Fails closed (returns `true`) if the reparse tag cannot be read.
pub fn is_symlink_or_junction(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| is_symlink_or_junction_with_meta(path, &meta))
}

/// Same as [`is_symlink_or_junction`] when `symlink_metadata(path)` has already been queried.
pub fn is_symlink_or_junction_with_meta(path: &Path, meta: &fs::Metadata) -> bool {
    if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) == 0 {
        return false;
    }
    if meta.file_type().is_symlink() {
        return true;
    }
    read_reparse_tag(path).is_none_or(is_link_reparse_tag)
}

fn read_reparse_tag(path: &Path) -> Option<u32> {
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    // Trim trailing path separators so FindFirstFileW inspects the entry itself rather than its contents.
    while wide.len() > 1 && (wide[wide.len() - 1] == b'\\' as u16 || wide[wide.len() - 1] == b'/' as u16) {
        if wide.len() == 3 && wide[1] == b':' as u16 {
            break;
        }
        wide.pop();
    }
    wide.push(0);
    let mut data = WIN32_FIND_DATAW::default();
    // SAFETY: `wide` is NUL-terminated and `data` is valid for writes; handle is closed before returning.
    let handle = unsafe { FindFirstFileW(PCWSTR(wide.as_ptr()), &mut data) }.ok()?;
    if handle == INVALID_HANDLE_VALUE {
        return None;
    }
    // SAFETY: valid handle returned by FindFirstFileW above.
    let _ = unsafe { FindClose(handle) };
    Some(data.dwReserved0)
}

const ATTEMPTS: usize = 20;
const RETRY: Duration = Duration::from_millis(50);

/// Why a file gave nothing.
#[derive(Debug)]
pub enum ReadError {
    /// It can't be opened just now. It may be fine, so nothing may be saved over it.
    Closed(io::Error),
    /// It opened, and makes no sense.
    Damaged(String),
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Closed(error) => error.fmt(f),
            Self::Damaged(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for ReadError {}

impl From<io::Error> for ReadError {
    fn from(error: io::Error) -> Self {
        Self::Closed(error)
    }
}

/// Write `text` to `path`, which holds all of it or what it had before, even if the power goes halfway.
/// Its lines end the way Windows ends them.
pub fn write_whole(path: &Path, text: &str) -> io::Result<()> {
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    let staged = with_added(path, ".tmp");
    let written = write_to_the_disk_itself(&staged, with_windows_lines(text).as_bytes())
        .and_then(|()| patiently(|| fs::rename(&staged, path)));
    if written.is_err() {
        let _ = fs::remove_file(&staged);
    }
    written
}

pub(crate) fn with_windows_lines(text: &str) -> String {
    text.replace('\n', "\r\n")
}

pub(crate) fn write_to_the_disk_itself(path: &Path, content: &[u8]) -> io::Result<()> {
    let mut file = File::create(path)?;
    file.write_all(content)?;
    put_on_disk(&file);
    Ok(())
}

/// Wait until the disk itself has `file`. Otherwise a power cut can leave its name with only zeros under it.
/// A drive that can't promise it still has the text.
pub(crate) fn put_on_disk(file: &File) {
    let _ = file.sync_all();
}

pub(crate) fn with_added(path: &Path, ending: &str) -> PathBuf {
    let mut name = OsString::from(path);
    name.push(ending);
    name.into()
}

pub(crate) fn delete_patiently(path: &Path) -> io::Result<()> {
    match patiently(|| fs::remove_file(path)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        done => done,
    }
}

/// Try `step` for a second: Windows refuses a file while a virus scanner has it open.
pub(crate) fn patiently<T>(mut step: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    for _ in 1..ATTEMPTS {
        match step() {
            Err(error) if is_refused(&error) => std::thread::sleep(RETRY),
            done => return done,
        }
    }
    step()
}

fn is_refused(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::PermissionDenied || matches!(error.raw_os_error(), Some(32 | 33))
}

/// The JSON object in `path`, in whichever encoding an editor saved it.
pub fn read_object(path: &Path) -> Result<serde_json::Map<String, Value>, ReadError> {
    object_in(&patiently(|| fs::read(path))?)
}

/// The same, but gives up at once on a file that a program has open.
pub fn read_object_now(path: &Path) -> Result<serde_json::Map<String, Value>, ReadError> {
    object_in(&fs::read(path)?)
}

/// One of the lists of words that people also edit by hand. A letter that can't be read is replaced, as an old editor
/// saves the file in an encoding of its own, and the other words still count.
pub fn read_words(path: &Path) -> Result<serde_json::Map<String, Value>, ReadError> {
    words_in(&patiently(|| fs::read(path))?)
}

/// The same, but gives up at once on a file that a program has open.
pub fn read_words_now(path: &Path) -> Result<serde_json::Map<String, Value>, ReadError> {
    words_in(&fs::read(path)?)
}

fn words_in(bytes: &[u8]) -> Result<serde_json::Map<String, Value>, ReadError> {
    parsed(&decoded(bytes).unwrap_or_else(|| String::from_utf8_lossy(bytes)))
}

fn object_in(bytes: &[u8]) -> Result<serde_json::Map<String, Value>, ReadError> {
    parsed(&decoded(bytes).ok_or_else(|| ReadError::Damaged("it is not text".into()))?)
}

fn parsed(text: &str) -> Result<serde_json::Map<String, Value>, ReadError> {
    match serde_json::from_str(text) {
        Ok(Value::Object(object)) => Ok(object),
        Ok(_) => Err(ReadError::Damaged("it is not a JSON object".into())),
        Err(error) => Err(ReadError::Damaged(error.to_string())),
    }
}

fn decoded(bytes: &[u8]) -> Option<Cow<'_, str>> {
    let utf16 = |bytes: &[u8], unit: fn([u8; 2]) -> u16| {
        let units: Vec<u16> = bytes.chunks_exact(2).map(|pair| unit([pair[0], pair[1]])).collect();
        String::from_utf16(&units).ok().map(Cow::Owned)
    };
    match bytes {
        [0xEF, 0xBB, 0xBF, rest @ ..] => std::str::from_utf8(rest).ok().map(Cow::Borrowed),
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        [_, 0, ..] => utf16(bytes, u16::from_le_bytes),
        [0, _, ..] => utf16(bytes, u16::from_be_bytes),
        _ => std::str::from_utf8(bytes).ok().map(Cow::Borrowed),
    }
}

/// What `read` finds in `path`, where something is about to be saved, or the default without such a file.
///
/// A file it can't make sense of is put aside, so that it isn't overwritten.
pub(crate) fn read_before_saving<T: Default>(
    path: &Path,
    read: impl Fn(&Path) -> Result<T, ReadError>,
) -> io::Result<T> {
    match read(path) {
        Ok(found) => Ok(found),
        Err(ReadError::Closed(error)) if error.kind() == io::ErrorKind::NotFound => Ok(T::default()),
        Err(ReadError::Closed(error)) => Err(error),
        Err(ReadError::Damaged(why)) => {
            let aside = put_aside(path)?;
            log::warn!("{} can't be read, so it is kept as {}: {why}", path.display(), aside.display());
            Ok(T::default())
        }
    }
}

/// Rename a file that can't be read, so that nothing overwrites it. Returns what it is called now.
pub fn put_aside(path: &Path) -> io::Result<PathBuf> {
    let part = |part: Option<&std::ffi::OsStr>| part.unwrap_or_default().to_string_lossy().into_owned();
    let ending = path.extension().map(|ending| format!(".{}", ending.to_string_lossy())).unwrap_or_default();
    let now = Stamp::now().local().for_a_file_name();
    let aside = path.with_file_name(format!("{}-{now}{ending}", part(path.file_stem())));
    patiently(|| fs::rename(path, &aside))?;
    Ok(aside)
}

#[cfg(test)]
pub(crate) mod testing {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A folder of its own for one test, gone afterwards.
    pub struct Scratch(PathBuf);

    impl Scratch {
        pub fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let name = format!("skryb-core-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
            let folder = std::env::temp_dir().join(name);
            std::fs::create_dir_all(&folder).unwrap();
            Self(folder)
        }
    }

    impl std::ops::Deref for Scratch {
        type Target = Path;
        fn deref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::windows::fs::OpenOptionsExt;

    use super::testing::Scratch;
    use super::*;

    #[test]
    fn settings_an_editor_saved_in_its_own_encoding_are_read_as_before() {
        let folder = Scratch::new();
        let path = folder.join("config.json");
        let text = r#"{"name": "Größe ✓ 東京"}"#;
        let units: Vec<u16> = text.encode_utf16().collect();
        let little: Vec<u8> = units.iter().flat_map(|unit| unit.to_le_bytes()).collect();
        let big: Vec<u8> = units.iter().flat_map(|unit| unit.to_be_bytes()).collect();
        for bytes in [
            text.as_bytes().to_vec(),
            [b"\xEF\xBB\xBF", text.as_bytes()].concat(),
            [&b"\xFF\xFE"[..], &little].concat(),
            [&b"\xFE\xFF"[..], &big].concat(),
            little,
            big,
        ] {
            fs::write(&path, bytes).unwrap();
            assert_eq!(read_object(&path).unwrap()["name"], "Größe ✓ 東京");
        }
    }

    #[test]
    fn a_save_waits_for_a_program_that_has_the_file_open_for_a_moment() {
        let folder = Scratch::new();
        let path = folder.join("dictionary.json");
        fs::write(&path, "old").unwrap();
        let held = File::options().read(true).share_mode(0).open(&path).unwrap();
        let other = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            drop(held);
        });
        write_whole(&path, "new ✓").unwrap();
        other.join().unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "new ✓");
        assert_eq!(fs::read_dir(&*folder).unwrap().count(), 1);
    }

    #[test]
    fn a_save_gives_up_on_a_file_that_can_never_be_replaced_and_leaves_it_as_it_was() {
        let folder = Scratch::new();
        let path = folder.join("people.json");
        fs::write(&path, "old").unwrap();
        let held = File::options().read(true).share_mode(1).open(&path).unwrap();
        assert!(write_whole(&path, "new").is_err());
        drop(held);
        assert_eq!(fs::read_to_string(&path).unwrap(), "old");
        assert_eq!(fs::read_dir(&*folder).unwrap().count(), 1);
    }

    #[test]
    fn a_file_that_makes_no_sense_is_kept_beside_the_new_one() {
        let folder = Scratch::new();
        let path = folder.join("people.json");
        fs::write(&path, "{half").unwrap();
        let read = |path: &Path| read_object(path).map(|object| object.len());
        assert_eq!(read_before_saving(&path, read).unwrap(), 0);
        assert!(!path.exists());
        let kept: Vec<_> = fs::read_dir(&*folder).unwrap().flatten().collect();
        assert_eq!(kept.len(), 1);
        assert!(kept[0].file_name().to_string_lossy().starts_with("people-20"));
        assert_eq!(fs::read_to_string(kept[0].path()).unwrap(), "{half");
        assert_eq!(read_before_saving(&path, read).unwrap(), 0);
    }
}
