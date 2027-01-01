//! The microphones Windows has, named the way the settings file and the menus name them.
//!
//! The settings file holds the names the wave API uses, which end after 31 characters, so those stay
//! the names here and the full ones are labels.

use std::collections::HashMap;

use windows::Win32::Devices::FunctionDiscovery::PKEY_Device_FriendlyName;
use windows::Win32::Media::Audio::{
    DEVICE_STATE_ACTIVE, HWAVEIN, IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator, WAVEINCAPSW, eCapture, eConsole,
    waveInGetDevCapsW, waveInGetNumDevs, waveInMessage,
};
use windows::Win32::System::Com::{CLSCTX_ALL, CoCreateInstance, CoTaskMemFree, STGM_READ};
use windows::Win32::System::Registry::HKEY_LOCAL_MACHINE;
use windows::core::{HSTRING, PWSTR, Result};

use crate::win::{from_wide, join_com, registry_text};

/// Stands for whatever microphone Windows uses.
pub const SYSTEM_DEFAULT: &str = "";
pub const DEFAULT_LABEL: &str = "Windows default";

const DRV_QUERYFUNCTIONINSTANCEID: u32 = 0x0811;
const DRV_QUERYFUNCTIONINSTANCEIDSIZE: u32 = 0x0812;
const WINDOWS_MICROPHONES: &str = r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture";
/// PKEY_Device_EnumeratorName as the registry spells it.
const CONNECTED_THROUGH: &str = "{a45c254e-df1c-4efd-8020-67d146a850e0},24";

/// One connected microphone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputDevice {
    /// What the settings file calls it.
    pub name: String,
    /// The name in full.
    pub label: String,
    /// Windows' own id for it.
    pub endpoint: String,
}

/// One connected microphone with its default/Bluetooth flags resolved in a single WinMM + COM pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedMicrophone {
    pub name: String,
    pub label: String,
    pub is_default: bool,
    pub is_bluetooth: bool,
}

/// Lists every offered microphone in a single WinMM + COM scan (avoiding repeated scans per device).
pub fn list_microphones() -> Vec<ListedMicrophone> {
    let inputs = wave_inputs();
    if inputs.is_empty() {
        return Vec::new();
    }
    let (default_ep, full_ep_names) = match enumerator() {
        Ok(en) => {
            let def = unsafe { en.GetDefaultAudioEndpoint(eCapture, eConsole).ok().and_then(|d| id_of(&d).ok()) };
            let names = unsafe {
                en.EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE)
                    .ok()
                    .and_then(|devs| {
                        let count = devs.GetCount().ok()?;
                        Some((0..count).filter_map(|i| friendly_name(&devs.Item(i).ok()?).ok()).collect())
                    })
                    .unwrap_or_default()
            };
            (def, names)
        }
        Err(_) => (None, Vec::new()),
    };
    let (names, endpoints): (Vec<_>, Vec<_>) = inputs.into_iter().unzip();
    let labels = full_names(&names, &full_ep_names);
    let default_name = default_ep
        .as_deref()
        .and_then(|ep| names.iter().zip(&endpoints).find(|(_, e)| e.as_str() == ep).map(|(n, _)| n.clone()));
    let mut seen = std::collections::HashSet::with_capacity(names.len());
    let mut out = Vec::with_capacity(names.len());
    for ((name, label), endpoint) in names.into_iter().zip(labels).zip(endpoints) {
        if !name.is_empty() && seen.insert(name.clone()) {
            let is_default = default_name.as_deref() == Some(name.as_str());
            let is_bluetooth = is_on_bluetooth(&endpoint);
            out.push(ListedMicrophone { name, label, is_default, is_bluetooth });
        }
    }
    out
}

/// Every connected microphone, in the order Windows' wave API lists them.
pub fn connected() -> Vec<InputDevice> {
    let (names, endpoints): (Vec<_>, Vec<_>) = wave_inputs().into_iter().unzip();
    let labels = full_names(&names, &endpoint_names().unwrap_or_default());
    names
        .into_iter()
        .zip(labels)
        .zip(endpoints)
        .map(|((name, label), endpoint)| InputDevice { name, label, endpoint })
        .collect()
}

/// The name of the microphone Windows uses right now.
pub fn default_microphone() -> Option<String> {
    let default = default_endpoint()?;
    wave_inputs().into_iter().find(|(_, endpoint)| *endpoint == default).map(|(name, _)| name)
}

/// `name` in full; for the default, the microphone that is right now.
pub fn label_of(name: &str) -> String {
    let default = if name == SYSTEM_DEFAULT { default_endpoint() } else { None };
    connected()
        .into_iter()
        .find(|device| match &default {
            Some(endpoint) => device.endpoint == *endpoint,
            None => name != SYSTEM_DEFAULT && device.name == name,
        })
        .map(|device| device.label)
        .unwrap_or_else(|| if name == SYSTEM_DEFAULT { DEFAULT_LABEL.into() } else { name.into() })
}

/// Whether the microphone called `name` is on Bluetooth, which carries its sound the way a phone call does.
pub fn is_bluetooth(name: &str) -> bool {
    endpoint_of(name).is_some_and(|endpoint| is_on_bluetooth(&endpoint))
}

pub(crate) fn is_on_bluetooth(endpoint: &str) -> bool {
    let id = endpoint.rsplit('.').next().unwrap_or_default();
    registry_text(HKEY_LOCAL_MACHINE, &format!(r"{WINDOWS_MICROPHONES}\{id}\Properties"), CONNECTED_THROUGH)
        .is_some_and(|through| through.starts_with("BTH"))
}

pub(crate) fn has_none() -> bool {
    // SAFETY: only counts.
    unsafe { waveInGetNumDevs() == 0 }
}

pub(crate) fn enumerator() -> Result<IMMDeviceEnumerator> {
    join_com();
    // SAFETY: COM is joined above.
    unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }
}

/// Windows' id for the microphone called `name`, or for its default one.
pub fn endpoint_of(name: &str) -> Option<String> {
    if name == SYSTEM_DEFAULT {
        return default_endpoint();
    }
    wave_inputs().into_iter().find(|(listed, _)| listed == name).map(|(_, endpoint)| endpoint)
}

fn default_endpoint() -> Option<String> {
    // SAFETY: plain COM calls on an object made here.
    unsafe {
        let device = enumerator().ok()?.GetDefaultAudioEndpoint(eCapture, eConsole).ok()?;
        id_of(&device).ok()
    }
}

pub(crate) fn id_of(device: &IMMDevice) -> Result<String> {
    // SAFETY: GetId hands over a string that `take_text` frees.
    unsafe { device.GetId().map(|text| take_text(text)) }
}

/// Reads a string Windows allocated, and frees it.
///
/// # Safety
/// `text` is a terminated string from CoTaskMemAlloc that nobody else frees.
unsafe fn take_text(text: PWSTR) -> String {
    // SAFETY: the caller's promise.
    unsafe {
        let owned = String::from_utf16_lossy(text.as_wide());
        CoTaskMemFree(Some(text.0.cast()));
        owned
    }
}

/// The wave API's names and the endpoint behind each. Windows cuts them at 31 characters, also right after a space.
fn wave_inputs() -> Vec<(String, String)> {
    // SAFETY: each call gets a buffer of the size it is told.
    unsafe {
        (0..waveInGetNumDevs() as usize)
            .filter_map(|number| {
                let mut caps = WAVEINCAPSW::default();
                let size = size_of::<WAVEINCAPSW>() as u32;
                if waveInGetDevCapsW(number, &mut caps, size) != 0 {
                    return None;
                }
                let name = caps.szPname;
                Some((from_wide(&name).trim().to_owned(), wave_endpoint(number)))
            })
            .collect()
    }
}

/// # Safety
/// `number` is below `waveInGetNumDevs`.
unsafe fn wave_endpoint(number: usize) -> String {
    let device = Some(HWAVEIN(number as *mut _));
    let mut bytes = 0usize;
    let answer = Some((&raw mut bytes) as usize);
    // SAFETY: Windows writes one size, then at most that many bytes.
    unsafe {
        waveInMessage(device, DRV_QUERYFUNCTIONINSTANCEIDSIZE, answer, None);
        let mut endpoint = vec![0u16; bytes / 2];
        let buffer = Some(endpoint.as_mut_ptr() as usize);
        waveInMessage(device, DRV_QUERYFUNCTIONINSTANCEID, buffer, Some(bytes));
        from_wide(&endpoint)
    }
}

fn endpoint_names() -> Result<Vec<String>> {
    // SAFETY: plain COM calls on objects made here.
    unsafe {
        let devices = enumerator()?.EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE)?;
        Ok((0..devices.GetCount()?).filter_map(|index| friendly_name(&devices.Item(index).ok()?).ok()).collect())
    }
}

fn friendly_name(device: &IMMDevice) -> Result<String> {
    // SAFETY: plain COM calls.
    unsafe {
        let properties = device.OpenPropertyStore(STGM_READ)?;
        Ok(properties.GetValue(&PKEY_Device_FriendlyName)?.to_string().trim().to_owned())
    }
}

pub(crate) fn open_endpoint(enumerator: &IMMDeviceEnumerator, endpoint: Option<&str>) -> Result<IMMDevice> {
    // SAFETY: plain COM calls.
    unsafe {
        match endpoint {
            Some(id) => enumerator.GetDevice(&HSTRING::from(id)),
            None => enumerator.GetDefaultAudioEndpoint(eCapture, eConsole),
        }
    }
}

/// Each name as the user would recognise it: the longest full name that starts with it.
pub fn full_names(names: &[String], inputs: &[String]) -> Vec<String> {
    names
        .iter()
        .map(|name| {
            let mut longest: Option<&String> = None;
            for full in inputs.iter().filter(|full| full.starts_with(name.as_str())) {
                if longest.is_none_or(|best| full.chars().count() > best.chars().count()) {
                    longest = Some(full);
                }
            }
            longest.unwrap_or(name).clone()
        })
        .collect()
}

/// The connected microphone that comes first in `preferred`, by its name or its full label.
pub fn preferred_microphone<'a>(preferred: &[String], devices: &'a [InputDevice]) -> Option<&'a InputDevice> {
    if preferred.is_empty() {
        return None;
    }
    let mut by_either: HashMap<&str, &InputDevice> = HashMap::new();
    for device in devices.iter().filter(|device| !device.name.is_empty()) {
        by_either.entry(&device.name).or_insert(device);
        by_either.entry(&device.label).or_insert(device);
    }
    preferred.iter().find_map(|wish| {
        by_either
            .get(wish.as_str())
            .copied()
            .or_else(|| devices.iter().find(|device| may_be_cut(&device.name) && wish.starts_with(&device.name)))
    })
}

/// Whether the wave API may have cut this name, which it does after 31 characters or the space before them.
/// Other parts of Windows sometimes know such a microphone by a longer name than its label.
fn may_be_cut(name: &str) -> bool {
    name.encode_utf16().count() >= 30
}

/// What the next recording opens: the first connected preferred microphone, else the chosen one if
/// connected, else Windows' default.
pub fn microphone_in_use<'a>(preferred: &[String], chosen: &'a str, devices: &'a [InputDevice]) -> &'a str {
    if let Some(wanted) = preferred_microphone(preferred, devices) {
        return &wanted.name;
    }
    if devices.iter().any(|device| device.name == chosen) { chosen } else { SYSTEM_DEFAULT }
}

/// Ordered, deduplicated Windows endpoint ids for a meeting microphone: the microphone in use
/// (first connected preferred, else chosen if connected, else default), followed by Windows' default
/// as fallback if the primary refuses.
pub fn meeting_microphone_endpoints_from(
    preferred: &[String],
    chosen: &str,
    devices: &[InputDevice],
    default_endpoint: Option<&str>,
) -> Vec<String> {
    let in_use = microphone_in_use(preferred, chosen, devices);
    let primary = if in_use == SYSTEM_DEFAULT {
        default_endpoint.map(str::to_owned)
    } else {
        devices.iter().find(|device| device.name == in_use).map(|device| device.endpoint.clone())
    };
    let mut ids = Vec::with_capacity(2);
    if let Some(id) = primary
        && !id.is_empty()
    {
        ids.push(id);
    }
    let fallback = default_endpoint.unwrap_or_default();
    if !fallback.is_empty() {
        if !ids.iter().any(|existing| existing == fallback) {
            ids.push(fallback.to_owned());
        }
    } else if ids.is_empty() {
        // Empty string tells Capture to open Windows' default endpoint directly.
        ids.push(String::new());
    }
    ids
}

/// Resolves the live meeting microphone endpoint ids from Windows' currently connected devices.
pub fn meeting_microphone_endpoints(preferred: &[String], chosen: &str) -> Vec<String> {
    let devices = connected();
    let default = default_endpoint();
    meeting_microphone_endpoints_from(preferred, chosen, &devices, default.as_deref())
}

/// The hardware part of a name: "Norda PD300X" for "Microphone (Norda PD300X)".
///
/// Windows names most microphones for the kind of endpoint first and the hardware second, in
/// brackets that a cut-short name may never close.
pub fn short_microphone_name(name: &str) -> &str {
    let hardware =
        name.split_once(" (").map_or("", |(_, hardware)| hardware.strip_suffix(')').unwrap_or(hardware).trim());
    if hardware.is_empty() { name.trim() } else { hardware }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUT: &str = "Microphone (Norda PD300X Microp";
    const FULL: &str = "Microphone (Norda PD300X Microphone)";
    const GERMAN: &str = "Mikrofon (Gerät für Café ✓)";
    const JABRA: &str = "Headset (Jabra Evolve 20 MS Ste";
    const JABRA_FULL: &str = "Headset (Jabra Evolve 20 MS Stereo)";

    fn owned(names: &[&str]) -> Vec<String> {
        names.iter().map(|&name| name.into()).collect()
    }

    fn device(name: &str, label: &str) -> InputDevice {
        InputDevice { name: name.into(), label: label.into(), endpoint: format!("{{{label}}}") }
    }

    fn crowd() -> Vec<InputDevice> {
        let mut devices: Vec<_> = (0..1000)
            .map(|index| {
                let full = format!("Microphone {} (Generic USB Audio Device)", index % 400);
                device(&full[..31], &full)
            })
            .collect();
        devices.extend([device("", ""), device(GERMAN, GERMAN), device(CUT, FULL), device(JABRA, JABRA_FULL)]);
        devices
    }

    #[test]
    fn a_name_the_wave_api_cut_short_reads_in_full() {
        let names = owned(&[CUT, GERMAN, "Unplugged USB Mic"]);
        let inputs = owned(&[GERMAN, FULL, CUT, "Microphone (DroidCam Audio)"]);
        assert_eq!(full_names(&names, &inputs), [FULL, GERMAN, "Unplugged USB Mic"]);
    }

    #[test]
    fn the_first_connected_one_in_the_list_wins_by_its_full_name_or_its_cut_one() {
        let devices = crowd();
        let find = |wishes: &[&str]| preferred_microphone(&owned(wishes), &devices).map(|found| found.name.clone());
        assert_eq!(find(&["Unplugged USB Mic", JABRA_FULL, FULL]).as_deref(), Some(JABRA));
        assert_eq!(find(&[CUT]).as_deref(), Some(CUT));
        assert_eq!(find(&["  ", GERMAN]).as_deref(), Some(GERMAN));
        assert_eq!(find(&["Microphone (Norda", ""]), None);
        assert_eq!(find(&["Mikrofon (Gerät für Café ✓) 2"]), None);
        assert_eq!(find(&["Headset (Jabra Evolve 20 MS Stereo Wave)"]).as_deref(), Some(JABRA));
        assert_eq!(find(&[]), None);
    }

    #[test]
    fn duplicate_microphones_resolve_to_the_first_of_them() {
        let mut devices = vec![device(CUT, FULL), device(CUT, FULL)];
        devices[1].endpoint = "second".into();
        let found = preferred_microphone(&owned(&[FULL]), &devices).expect("connected");
        assert_eq!(found.endpoint, devices[0].endpoint);
    }

    #[test]
    fn the_next_recording_uses_a_preference_then_the_chosen_one_then_the_default() {
        let devices = [device(CUT, FULL), device(GERMAN, GERMAN)];
        assert_eq!(microphone_in_use(&owned(&[GERMAN]), CUT, &devices), GERMAN);
        assert_eq!(microphone_in_use(&owned(&[JABRA]), CUT, &devices), CUT);
        assert_eq!(microphone_in_use(&[], JABRA, &devices), SYSTEM_DEFAULT);
        assert_eq!(microphone_in_use(&[], SYSTEM_DEFAULT, &[]), SYSTEM_DEFAULT);
    }

    #[test]
    fn meeting_microphones_return_endpoint_ids_in_preferred_chosen_default_order() {
        let mut mic_a = device(CUT, FULL);
        mic_a.endpoint = "{0.0.1.00000000}.{aaaa}".into();
        let mut mic_b = device(GERMAN, GERMAN);
        mic_b.endpoint = "{0.0.1.00000000}.{bbbb}".into();
        let devices = [mic_a.clone(), mic_b.clone()];
        let default_ep = "{0.0.1.00000000}.{dddd}";

        // Preferred beats chosen, returns Windows endpoint ID (never the wave name), then default fallback.
        assert_eq!(
            meeting_microphone_endpoints_from(&owned(&[GERMAN]), CUT, &devices, Some(default_ep)),
            vec![mic_b.endpoint.clone(), default_ep.to_owned()]
        );
        // When preferred is unplugged, chosen wins by endpoint ID, then default fallback.
        assert_eq!(
            meeting_microphone_endpoints_from(&owned(&[JABRA]), CUT, &devices, Some(default_ep)),
            vec![mic_a.endpoint.clone(), default_ep.to_owned()]
        );
        // Deduplicates when chosen is already the Windows default endpoint.
        assert_eq!(
            meeting_microphone_endpoints_from(&[], CUT, &devices, Some(&mic_a.endpoint)),
            vec![mic_a.endpoint.clone()]
        );
        // Falls back to default endpoint when neither preferred nor chosen is connected.
        assert_eq!(
            meeting_microphone_endpoints_from(&owned(&[JABRA]), "Unplugged", &devices, Some(default_ep)),
            vec![default_ep.to_owned()]
        );
        // When Windows reports no default endpoint id, emits "" so Capture still tries default.
        assert_eq!(meeting_microphone_endpoints_from(&[], "", &[], None), vec![String::new()]);
    }

    #[test]
    fn a_short_name_keeps_the_part_that_names_the_hardware() {
        for (name, short) in [
            ("Microphone (Norda PD300X)", "Norda PD300X"),
            (CUT, "Norda PD300X Microp"),
            ("Microphone Array (Realtek(R) Audio)", "Realtek(R) Audio"),
            ("Blue Yeti", "Blue Yeti"),
            ("  Blue Yeti ", "Blue Yeti"),
            ("Microphone ()", "Microphone ()"),
            ("", ""),
        ] {
            assert_eq!(short_microphone_name(name), short, "{name:?}");
        }
    }
}
