//! Keeps the tray icon on the taskbar when the program Skryb runs as changes.
//!
//! Windows 11 remembers for each program file whether its icon sits on the taskbar or in the overflow
//! menu, so a new program's icon would drop back into the menu. Windows 10 keeps this elsewhere, in a
//! form that can't be edited.

use std::path::{Path, PathBuf};

use log::{info, warn};
use windows::Win32::System::Registry::{
    HKEY, HKEY_CURRENT_USER, KEY_READ, REG_DWORD, RegCloseKey, RegEnumKeyExW, RegOpenKeyExW, RegSetKeyValueW,
};
use windows::core::{PCWSTR, PWSTR, Result};

use crate::win::{from_wide, registry_number, registry_text, wide};

const SETTINGS: &str = r"Control Panel\NotifyIconSettings";

/// What Windows remembers about one tray icon.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Placed {
    key: String,
    program: String,
    id: Option<u32>,
    /// 1 on the taskbar, 0 in the menu, nothing while the user has never moved it.
    promoted: Option<u32>,
}

/// Puts the icon of `program` on the taskbar if it was there as the programs `before`, the newest first. An icon the
/// user has already placed either way is left alone. Explorer acts on it at once.
///
/// Returns whether Windows knows the icon yet. It does once it has been shown.
pub fn keep_shown(before: &[PathBuf], program: &Path) -> bool {
    let placed = match read() {
        Ok(placed) => placed,
        Err(error) => {
            warn!("Could not keep the tray icon's place on the taskbar: {error}");
            return false;
        }
    };
    for key in icons_to_show(&placed, before, program) {
        match show(key) {
            Ok(()) => info!("Kept the tray icon on the taskbar."),
            Err(error) => warn!("Could not keep the tray icon's place on the taskbar: {error}"),
        }
    }
    placed.iter().any(|icon| is_same_file(&icon.program, program))
}

fn icons_to_show<'a>(placed: &'a [Placed], before: &[PathBuf], program: &Path) -> Vec<&'a str> {
    let place_as = |id, program: &Path| {
        placed.iter().find_map(|icon| icon.promoted.filter(|_| icon.id == id && is_same_file(&icon.program, program)))
    };
    let was_shown = |id| before.iter().find_map(|before| place_as(id, before)) == Some(1);
    placed
        .iter()
        .filter(|icon| icon.promoted.is_none() && is_same_file(&icon.program, program) && was_shown(icon.id))
        .map(|icon| &*icon.key)
        .collect()
}

fn is_same_file(one: &str, other: &Path) -> bool {
    let plain = |path: &str| path.replace('/', "\\").to_lowercase();
    !one.is_empty() && plain(one) == plain(&other.to_string_lossy())
}

fn read() -> Result<Vec<Placed>> {
    let path = wide(SETTINGS);
    let mut icons = HKEY::default();
    // SAFETY: the path outlives the call; the key is closed below.
    unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, PCWSTR(path.as_ptr()), None, KEY_READ, &mut icons) }.ok()?;
    let placed = (0..).map_while(|index| subkey(icons, index)).map(|key| {
        let path = format!(r"{SETTINGS}\{key}");
        Placed {
            program: registry_text(HKEY_CURRENT_USER, &path, "ExecutablePath").unwrap_or_default(),
            id: registry_number(HKEY_CURRENT_USER, &path, "UID"),
            promoted: registry_number(HKEY_CURRENT_USER, &path, "IsPromoted"),
            key,
        }
    });
    let placed = placed.collect();
    // SAFETY: opened above.
    let _ = unsafe { RegCloseKey(icons) };
    Ok(placed)
}

fn subkey(parent: HKEY, index: u32) -> Option<String> {
    let mut name = [0u16; 256];
    let mut length = name.len() as u32;
    // SAFETY: `length` is the size of `name`.
    unsafe { RegEnumKeyExW(parent, index, Some(PWSTR(name.as_mut_ptr())), &mut length, None, None, None, None) }
        .ok()
        .ok()?;
    Some(from_wide(&name))
}

fn show(key: &str) -> Result<()> {
    let (path, name, shown) = (wide(&format!(r"{SETTINGS}\{key}")), wide("IsPromoted"), 1u32);
    // SAFETY: a DWORD is the four bytes given.
    unsafe {
        RegSetKeyValueW(
            HKEY_CURRENT_USER,
            PCWSTR(path.as_ptr()),
            PCWSTR(name.as_ptr()),
            REG_DWORD.0,
            Some((&raw const shown).cast()),
            4,
        )
    }
    .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const OLD: &str = r"C:\Apps\Old\pythonw.exe";
    const NEW: &str = r"C:\Apps\New\Skryb.exe";

    fn icon(key: &str, program: &str, id: Option<u32>, promoted: Option<u32>) -> Placed {
        Placed { key: key.into(), program: program.into(), id, promoted }
    }

    #[test]
    fn an_icon_that_was_shown_stays_shown_as_the_new_program() {
        let placed = [
            icon("1", &OLD.to_uppercase(), Some(1), Some(1)),
            icon("2", "c:/apps/new/skryb.exe", Some(1), None),
            icon("3", NEW, Some(2), None),
            icon("4", r"C:\Apps\Other.exe", Some(1), None),
        ];
        assert_eq!(icons_to_show(&placed, &[OLD.into()], NEW.as_ref()), ["2"]);
    }

    #[test]
    fn an_icon_the_user_has_placed_is_left_where_it_is() {
        for promoted in [Some(0), Some(1)] {
            let placed = [icon("1", OLD, Some(1), Some(1)), icon("2", NEW, Some(1), promoted)];
            assert!(icons_to_show(&placed, &[OLD.into()], NEW.as_ref()).is_empty());
        }
        let hidden = [icon("1", OLD, Some(1), Some(0)), icon("2", NEW, Some(1), None)];
        assert!(icons_to_show(&hidden, &[OLD.into()], NEW.as_ref()).is_empty());
    }

    #[test]
    fn of_two_programs_before_the_newer_one_that_was_placed_counts() {
        const OLDEST: &str = r"C:\Apps\Oldest\skryb.exe";
        let before = [OLD.into(), OLDEST.into()];
        for (newer, shown) in [(Some(0), false), (Some(1), true), (None, true)] {
            let placed =
                [icon("1", OLDEST, Some(1), Some(1)), icon("2", OLD, Some(1), newer), icon("3", NEW, Some(1), None)];
            assert_eq!(!icons_to_show(&placed, &before, NEW.as_ref()).is_empty(), shown, "{newer:?}");
        }
    }
}
