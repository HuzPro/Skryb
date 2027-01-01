//! Characters by their Unicode name, for `\N{DEGREE SIGN}` in a pattern.
//!
//! Windows knows the names itself. A list of them in here would take 130 KB.

use std::ffi::{CString, c_char, c_int};
use std::sync::LazyLock;

use windows::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
use windows::core::{h, s};

/// The second names that Unicode gives some characters, which Windows leaves out: "NBSP", and all of the names that
/// control characters have. Those of the variation selectors, "VS1" to "VS256", are worked out.
const ALIASES: &str = include_str!("aliases.txt");

/// ICU's `u_charFromName`.
type CharFromName = unsafe extern "C" fn(choice: c_int, name: *const c_char, error: *mut c_int) -> i32;
/// `U_UNICODE_CHAR_NAME`.
const REAL_NAME: c_int = 0;

static CHAR_FROM_NAME: LazyLock<Option<CharFromName>> = LazyLock::new(|| {
    // Its home since Windows 10 1903, and the one before that.
    [h!("icu.dll"), h!("icuuc.dll")].into_iter().find_map(|dll| {
        // SAFETY: a DLL of Windows, which stays loaded, and a function with exactly this shape in its documentation.
        unsafe {
            let dll = LoadLibraryExW(dll, None, LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?;
            let found = GetProcAddress(dll, s!("u_charFromName"))?;
            Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, CharFromName>(found))
        }
    })
});

/// In capitals or not, but otherwise spelled exactly as Unicode does.
pub fn char_named(name: &str) -> Option<char> {
    real_name(name).or_else(|| alias(&name.to_ascii_uppercase()))
}

fn real_name(name: &str) -> Option<char> {
    let (find, name) = ((*CHAR_FROM_NAME)?, CString::new(name).ok()?);
    let mut error = 0;
    // SAFETY: the name ends in a zero, and `error` is there to be written to.
    let found = unsafe { find(REAL_NAME, name.as_ptr(), &mut error) };
    (error <= 0).then(|| char::from_u32(found.cast_unsigned())).flatten()
}

fn alias(name: &str) -> Option<char> {
    let code = match name.strip_prefix("VS").filter(|number| !number.starts_with(['0', '+'])) {
        Some(number) => match number.parse().ok()? {
            number @ 1..=16 => 0xFE00 + number - 1,
            number @ 17..=256 => 0xE0100 + number - 17,
            _ => return None,
        },
        None => {
            let mut lines = ALIASES.lines().filter_map(|line| line.split_once(' '));
            let (code, _) = lines.find(|(_, known)| *known == name)?;
            u32::from_str_radix(code, 16).ok()?
        }
    };
    char::from_u32(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn characters_are_found_by_their_names_and_second_names() {
        for (name, c) in [
            ("DEGREE SIGN", '°'),
            ("degree sign", '°'),
            ("ARABIC LETTER BEH", 'ب'),
            ("GRINNING FACE", '😀'),
            ("HANGUL SYLLABLE GA", '가'),
            ("CJK UNIFIED IDEOGRAPH-4E00", '一'),
            ("NO-BREAK SPACE", '\u{a0}'),
            ("nbsp", '\u{a0}'),
            ("LINE FEED", '\n'),
            ("NULL", '\0'),
            ("VS1", '\u{fe00}'),
            ("VS16", '\u{fe0f}'),
            ("VS17", '\u{e0100}'),
            ("VS256", '\u{e01ef}'),
        ] {
            assert_eq!(char_named(name), Some(c), "{name}");
        }
        for unknown in [
            "",
            "NOPE",
            "DEGREE SIGN ",
            "DEGREE-SIGN",
            "U+00B0",
            "KEYCAP DIGIT ONE",
            "VS0",
            "VS01",
            "VS257",
            "°",
            "A\0",
        ] {
            assert_eq!(char_named(unknown), None, "{unknown}");
        }
    }

    #[test]
    fn the_list_of_second_names_is_whole() {
        let aliases = ALIASES.lines().filter_map(|line| line.split_once(' '));
        assert_eq!(aliases.filter(|(_, name)| alias(name).is_some()).count(), 217);
    }
}
