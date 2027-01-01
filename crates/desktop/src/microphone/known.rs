//! Windows' list of microphones, asked for again only once something about it has changed. Asking takes a few
//! milliseconds, which a recording would otherwise begin with.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use log::debug;
use windows::Win32::Foundation::PROPERTYKEY;
use windows::Win32::Media::Audio::{
    DEVICE_STATE, EDataFlow, ERole, IMMDeviceEnumerator, IMMNotificationClient, IMMNotificationClient_Impl,
};
use windows::core::{PCWSTR, Result, implement};

use super::devices::{InputDevice, connected, enumerator};

pub(super) struct KnownDevices {
    enumerator: IMMDeviceEnumerator,
    /// None where Windows won't tell about changes, so nothing is remembered.
    teller: Option<IMMNotificationClient>,
    changes: Arc<AtomicU32>,
    known: Option<(u32, Arc<[InputDevice]>)>,
}

impl KnownDevices {
    pub(super) fn new() -> Result<Self> {
        let enumerator = enumerator()?;
        let changes = Arc::new(AtomicU32::new(0));
        let teller: IMMNotificationClient = Counter(Arc::clone(&changes)).into();
        // SAFETY: the client is kept until `drop` takes it off again.
        let is_told = unsafe { enumerator.RegisterEndpointNotificationCallback(&teller) }
            .inspect_err(|error| debug!("Windows doesn't tell about microphones: {error}"))
            .is_ok();
        Ok(Self { enumerator, teller: is_told.then_some(teller), changes, known: None })
    }

    pub(super) fn enumerator(&self) -> &IMMDeviceEnumerator {
        &self.enumerator
    }

    pub(super) fn connected(&mut self) -> Arc<[InputDevice]> {
        // Read before asking, so that a change meanwhile makes the next one ask again.
        let changes = self.changes.load(Ordering::Acquire);
        if let Some((then, devices)) = &self.known
            && *then == changes
        {
            return Arc::clone(devices);
        }
        let devices: Arc<[InputDevice]> = connected().into();
        self.known = self.teller.is_some().then(|| (changes, Arc::clone(&devices)));
        devices
    }

    pub(super) fn forget(&mut self) {
        self.known = None;
    }
}

impl Drop for KnownDevices {
    fn drop(&mut self) {
        if let Some(teller) = &self.teller {
            // SAFETY: the client `new` registered.
            let _ = unsafe { self.enumerator.UnregisterEndpointNotificationCallback(teller) };
        }
    }
}

#[implement(IMMNotificationClient)]
struct Counter(Arc<AtomicU32>);

impl Counter {
    fn count(&self) -> Result<()> {
        self.0.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }
}

impl IMMNotificationClient_Impl for Counter_Impl {
    fn OnDeviceStateChanged(&self, _: &PCWSTR, _: DEVICE_STATE) -> Result<()> {
        self.count()
    }

    fn OnDeviceAdded(&self, _: &PCWSTR) -> Result<()> {
        self.count()
    }

    fn OnDeviceRemoved(&self, _: &PCWSTR) -> Result<()> {
        self.count()
    }

    fn OnDefaultDeviceChanged(&self, _: EDataFlow, _: ERole, _: &PCWSTR) -> Result<()> {
        self.count()
    }

    fn OnPropertyValueChanged(&self, _: &PCWSTR, _: &PROPERTYKEY) -> Result<()> {
        self.count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_is_asked_for_again_after_a_change() {
        let mut devices = KnownDevices::new().expect("Windows' list");
        let first = devices.connected();
        devices.teller.as_ref().expect("Windows tells about changes");
        assert!(Arc::ptr_eq(&first, &devices.connected()));
        devices.changes.fetch_add(1, Ordering::AcqRel);
        assert!(!Arc::ptr_eq(&first, &devices.connected()));
    }
}
