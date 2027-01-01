//! Reads Windows display adapter names, PCI device IDs, and driver versions without loading any GPU driver.

use std::collections::BTreeSet;

use windows::Win32::Graphics::Gdi::{DISPLAY_DEVICEW, EnumDisplayDevicesW};
use windows::Win32::System::Registry::{
    HKEY, HKEY_LOCAL_MACHINE, KEY_READ, REG_SZ, REG_VALUE_TYPE, RegCloseKey, RegOpenKeyExW, RegQueryValueExW,
};
use windows::core::{HSTRING, PCWSTR};

/// Display adapters' names and driver versions, each once, sorted and joined with `|`.
/// Empty when adapters cannot be read.
pub fn display_adapter_fingerprint() -> String {
    let entries: Vec<(String, String)> = adapters()
        .into_iter()
        .map(|(name, _ids, key)| {
            let version = driver_version(&key);
            (name, version)
        })
        .collect();
    fingerprint_from_entries(&entries)
}

/// Formats `(name, driver_version)` pairs into the deduplicated sorted `|`-joined fingerprint.
pub fn fingerprint_from_entries(entries: &[(String, String)]) -> String {
    let unique: BTreeSet<String> = entries
        .iter()
        .map(
            |(name, ver)| {
                if ver.is_empty() { name.trim().to_owned() } else { format!("{} {}", name.trim(), ver.trim()) }
            },
        )
        .filter(|s| !s.is_empty())
        .collect();
    unique.into_iter().collect::<Vec<_>>().join("|")
}

/// Each display adapter's name and PCI ID string (`PCI\VEN_1002&DEV_73FF&SUBSYS_...`), once per output.
pub fn display_adapters() -> Vec<(String, String)> {
    adapters().into_iter().map(|(name, ids, _key)| (name, ids)).collect()
}

fn adapters() -> Vec<(String, String, String)> {
    let mut found = Vec::new();
    let mut index = 0u32;
    loop {
        let mut dev = DISPLAY_DEVICEW { cb: std::mem::size_of::<DISPLAY_DEVICEW>() as u32, ..Default::default() };
        let ok = unsafe { EnumDisplayDevicesW(PCWSTR::null(), index, &mut dev, 0) };
        if !ok.as_bool() {
            break;
        }
        let name = utf16_z(&dev.DeviceString);
        if !name.is_empty() {
            found.push((name, utf16_z(&dev.DeviceID), utf16_z(&dev.DeviceKey)));
        }
        index += 1;
    }
    found
}

fn driver_version(device_key: &str) -> String {
    let subkey = strip_prefix_ignore_ascii_case(device_key, r"\Registry\Machine\").unwrap_or(device_key);
    if subkey.is_empty() {
        return String::new();
    }
    let wide_sub = HSTRING::from(subkey);
    let mut hkey = HKEY::default();
    if unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, PCWSTR(wide_sub.as_ptr()), Some(0), KEY_READ, &mut hkey) }.is_err() {
        return String::new();
    }
    let value_name = HSTRING::from("DriverVersion");
    let mut kind = REG_VALUE_TYPE::default();
    let mut bytes = 0u32;
    let queried =
        unsafe { RegQueryValueExW(hkey, PCWSTR(value_name.as_ptr()), None, Some(&mut kind), None, Some(&mut bytes)) };
    let result = if queried.is_ok() && kind == REG_SZ && bytes >= 2 {
        let mut buf = vec![0u16; (bytes as usize).div_ceil(2)];
        let ok = unsafe {
            RegQueryValueExW(
                hkey,
                PCWSTR(value_name.as_ptr()),
                None,
                Some(&mut kind),
                Some(buf.as_mut_ptr().cast::<u8>()),
                Some(&mut bytes),
            )
        };
        if ok.is_ok() { utf16_z(&buf) } else { String::new() }
    } else {
        String::new()
    };
    let _ = unsafe { RegCloseKey(hkey) };
    result
}

fn strip_prefix_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn utf16_z(buf: &[u16]) -> String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_sorts_deduplicates_and_formats_driver_versions() {
        let fp = fingerprint_from_entries(&[
            ("AMD Radeon RX 9060 XT".into(), "32.0.1".into()),
            ("AMD Radeon RX 9060 XT".into(), "32.0.1".into()),
            ("AMD Radeon(TM) Graphics".into(), "".into()),
            ("".into(), "".into()),
        ]);
        assert_eq!(fp, "AMD Radeon RX 9060 XT 32.0.1|AMD Radeon(TM) Graphics");
        assert_eq!(fingerprint_from_entries(&[]), "");
    }
}
