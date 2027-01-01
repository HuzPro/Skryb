//! The font the pill writes in: Segoe UI Semibold, or the nearest thing this Windows has.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use skrifa::FontRef;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Storage::FileSystem::{
    CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_GENERIC_READ, FILE_SHARE_READ, GetFileSizeEx, OPEN_EXISTING,
};
use windows::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY};
use windows::core::{HSTRING, Owned};

const NAMES: [&str; 6] = ["seguisb.ttf", "segoeui.ttf", "arial.ttf", "tahoma.ttf", "calibri.ttf", "verdana.ttf"];

/// None only if no TrueType font at all can be opened from Windows' font folders.
pub fn windows_font() -> Option<FontRef<'static>> {
    static FONT: OnceLock<Option<FontRef<'static>>> = OnceLock::new();
    FONT.get_or_init(find).clone()
}

fn find() -> Option<FontRef<'static>> {
    let folders = [("WINDIR", "Fonts"), ("LOCALAPPDATA", r"Microsoft\Windows\Fonts")];
    let folders: Vec<PathBuf> =
        folders.iter().filter_map(|(root, fonts)| Some(Path::new(&std::env::var_os(root)?).join(fonts))).collect();
    let opened = NAMES
        .iter()
        .find_map(|name| {
            folders.iter().map(|folder| folder.join(name)).filter(|path| path.is_file()).find_map(|path| open(&path))
        })
        .or_else(|| {
            folders.iter().find_map(|folder| {
                std::fs::read_dir(folder).ok()?.flatten().map(|e| e.path()).find_map(|path| {
                    let is_ttf =
                        path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("ttf"));
                    (is_ttf && path.is_file()).then(|| open(&path)).flatten()
                })
            })
        });
    if opened.is_none() {
        log::warn!("None of the fonts the pill can write in could be opened.");
    }
    opened
}

fn open(path: &Path) -> Option<FontRef<'static>> {
    let bytes =
        map(path).inspect_err(|error| log::warn!("Opening the font {} failed: {error}", path.display())).ok()?;
    FontRef::new(bytes).inspect_err(|error| log::warn!("The font {} can't be read: {error}", path.display())).ok()
}

/// The file's bytes, shared with every other program that has it open and read as they are needed.
fn map(path: &Path) -> windows::core::Result<&'static [u8]> {
    // SAFETY: the view is never unmapped, and Windows keeps a mapped file from being cut short,
    // so its bytes stay readable for as long as the process runs.
    unsafe {
        let file: Owned<HANDLE> = Owned::new(CreateFileW(
            &HSTRING::from(path),
            FILE_GENERIC_READ.0,
            FILE_SHARE_READ,
            None,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            None,
        )?);
        let mut size = 0;
        GetFileSizeEx(*file, &mut size)?;
        let mapping = Owned::new(CreateFileMappingW(*file, None, PAGE_READONLY, 0, 0, None)?);
        let view = MapViewOfFile(*mapping, FILE_MAP_READ, 0, 0, 0);
        if view.Value.is_null() {
            return Err(windows::core::Error::from_thread());
        }
        Ok(std::slice::from_raw_parts(view.Value.cast(), size as usize))
    }
}
