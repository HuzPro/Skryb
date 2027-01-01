//! Detects Intel NPUs from Windows' PCI enumeration registry without loading drivers or OpenVINO.

use std::sync::OnceLock;

use windows::Win32::System::Registry::{HKEY, HKEY_LOCAL_MACHINE, KEY_READ, RegCloseKey, RegEnumKeyExW, RegOpenKeyExW};
use windows::core::{HSTRING, PCWSTR, PWSTR};

/// PCI device IDs of NPUs that Skryb has been tuned and measured on (Wildcat Lake NPU 5).
pub const TUNED_NPU_DEVICE_IDS: &[&str] = &["FD3E"];

/// All Intel NPU PCI device IDs (Meteor, Arrow, Lunar, Panther, Wildcat, and Nova Lake).
pub const NPU_DEVICE_IDS: &[&str] = &["7D1D", "AD1D", "643E", "B03E", "FD3E", "D71D"];

const PCI_KEY: &str = r"SYSTEM\CurrentControlSet\Enum\PCI";
const INTEL_VENDOR: &str = "VEN_8086&DEV_";

static CACHED_TUNED: OnceLock<Option<String>> = OnceLock::new();
static CACHED_HAS: OnceLock<bool> = OnceLock::new();

/// Returns the PCI device ID of a tuned Intel NPU in this PC (e.g. `"FD3E"`), or `None`.
pub fn tuned_intel_npu() -> Option<String> {
    CACHED_TUNED.get_or_init(|| tuned_npu_from_ids(&intel_pci_device_ids())).clone()
}

/// Returns whether this PC has any known Intel NPU (tuned or untuned).
pub fn has_intel_npu() -> bool {
    *CACHED_HAS.get_or_init(|| has_npu_from_ids(&intel_pci_device_ids()))
}

pub fn tuned_npu_from_ids(device_ids: &[String]) -> Option<String> {
    device_ids
        .iter()
        .find(|id| TUNED_NPU_DEVICE_IDS.iter().any(|&known| known.eq_ignore_ascii_case(id)))
        .map(|s| s.to_ascii_uppercase())
}

pub fn has_npu_from_ids(device_ids: &[String]) -> bool {
    device_ids.iter().any(|id| NPU_DEVICE_IDS.iter().any(|&known| known.eq_ignore_ascii_case(id)))
}

/// Extracts the 4-hex-digit device ID from an Intel PCI key name like `VEN_8086&DEV_FD3E&SUBSYS_...`.
pub fn parse_intel_pci_device_id(key_name: &str) -> Option<String> {
    let upper = key_name.to_ascii_uppercase();
    let rest = upper.strip_prefix(INTEL_VENDOR)?;
    (rest.len() >= 4).then(|| rest[..4].to_owned())
}

fn intel_pci_device_ids() -> Vec<String> {
    let mut ids = Vec::new();
    let wide = HSTRING::from(PCI_KEY);
    let mut hkey = HKEY::default();
    if unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, PCWSTR(wide.as_ptr()), Some(0), KEY_READ, &mut hkey) }.is_err() {
        return ids;
    }
    let mut index = 0u32;
    let mut name_buf = [0u16; 256];
    loop {
        let mut len = name_buf.len() as u32;
        let rc =
            unsafe { RegEnumKeyExW(hkey, index, Some(PWSTR(name_buf.as_mut_ptr())), &mut len, None, None, None, None) };
        if rc.is_err() {
            break;
        }
        let name = String::from_utf16_lossy(&name_buf[..len as usize]);
        if let Some(dev) = parse_intel_pci_device_id(&name) {
            ids.push(dev);
        }
        index += 1;
    }
    let _ = unsafe { RegCloseKey(hkey) };
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_intel_pci_device_ids_and_distinguishes_tuned_vs_any_npu() {
        assert_eq!(parse_intel_pci_device_id("VEN_8086&DEV_fd3e&SUBSYS_1234"), Some("FD3E".into()));
        assert_eq!(parse_intel_pci_device_id("VEN_1002&DEV_7590&SUBSYS_1234"), None);

        let tuned_ids = vec!["4680".into(), "FD3E".into()];
        assert_eq!(tuned_npu_from_ids(&tuned_ids).as_deref(), Some("FD3E"));
        assert!(has_npu_from_ids(&tuned_ids));

        let untuned_ids = vec!["7D1D".into()];
        assert_eq!(tuned_npu_from_ids(&untuned_ids), None);
        assert!(has_npu_from_ids(&untuned_ids));

        assert!(!has_npu_from_ids(&["4680".into()]));
    }
}
