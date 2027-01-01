//! The sound of one microphone as Windows hands it over.

use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
    AUDCLNT_STREAMFLAGS_EVENTCALLBACK, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, IAudioCaptureClient, IAudioClient,
    IMMDevice, IMMDeviceEnumerator, WAVEFORMATEX, WAVEFORMATEXTENSIBLE,
};
use windows::Win32::Media::Multimedia::{KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, WAVE_FORMAT_IEEE_FLOAT};
use windows::Win32::System::Com::{CLSCTX_ALL, CoTaskMemFree};
use windows::core::Result as WindowsResult;

use super::capture::float_mono;
use super::devices::{id_of, open_endpoint};
use crate::win::Event;

/// How far a listener may fall behind before sound is lost, in 100 ns steps.
const BUFFER: i64 = 10_000_000;
/// Full volume is 1, and a sound can go a little past it.
const NO_SOUND_IS_LOUDER: f32 = 10.0;

/// The average of the channels, with silence for each sample that is no sound: not a number,
/// infinite or absurdly large. One of them from a driver would leave a whole dictation without words.
fn mix(frames: &[f32], channels: usize, mono: &mut Vec<f32>) {
    let sound = |sample: f32| {
        if sample.abs() <= NO_SOUND_IS_LOUDER { sample } else { 0.0 }
    };
    mono.clear();
    match channels {
        1 => mono.extend(frames.iter().map(|&sample| sound(sample))),
        _ => mono.extend(
            frames
                .chunks_exact(channels)
                .map(|frame| frame.iter().map(|&sample| sound(sample)).sum::<f32>() / channels as f32),
        ),
    }
}

/// A microphone Windows has.
pub(super) struct Device {
    device: IMMDevice,
    /// Windows' own id for it.
    pub(super) endpoint: String,
}

impl Device {
    /// The one with that id, or Windows' default.
    pub(super) fn find(enumerator: &IMMDeviceEnumerator, endpoint: Option<&str>) -> WindowsResult<Self> {
        let device = open_endpoint(enumerator, endpoint)?;
        Ok(Self { endpoint: id_of(&device)?, device })
    }
}

pub(super) struct Stream {
    client: IAudioClient,
    capture: IAudioCaptureClient,
    pub(super) ready: Event,
    channels: usize,
    pub(super) rate: u32,
    mono: Vec<f32>,
}

impl Stream {
    /// Gets the device ready. Its sound comes from `start` on.
    pub(super) fn open(device: &Device) -> WindowsResult<Self> {
        // SAFETY: the format Windows hands over is read, passed back and freed once.
        unsafe {
            let client: IAudioClient = device.device.Activate(CLSCTX_ALL, None)?;
            let mix = client.GetMixFormat()?;
            let opened = Self::open_as(client, mix);
            CoTaskMemFree(Some(mix.cast()));
            opened
        }
    }

    /// # Safety
    /// `mix` is the format `client` gave.
    unsafe fn open_as(client: IAudioClient, mix: *const WAVEFORMATEX) -> WindowsResult<Self> {
        let ready = Event::new()?;
        let ours = float_mono();
        // SAFETY: the caller's promise, and `ours` outlives the call.
        unsafe {
            let (format, convert) = if is_float(mix) {
                (mix, 0)
            } else {
                (&raw const ours, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY)
            };
            client.Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                AUDCLNT_STREAMFLAGS_EVENTCALLBACK | convert,
                BUFFER,
                0,
                format,
                None,
            )?;
            client.SetEventHandle(ready.handle())?;
            let capture = client.GetService()?;
            Ok(Self {
                client,
                capture,
                ready,
                channels: usize::from((*format).nChannels).max(1),
                rate: (*format).nSamplesPerSec,
                mono: Vec::new(),
            })
        }
    }

    pub(super) fn start(&mut self) -> WindowsResult<()> {
        // SAFETY: a plain call on an open client.
        unsafe { self.client.Start() }
    }

    /// Ends the sound and forgets what wasn't read of it. It can start again.
    pub(super) fn pause(&mut self) -> WindowsResult<()> {
        // SAFETY: plain calls on an open client, which has to stand still for the second.
        unsafe { self.client.Stop().and_then(|()| self.client.Reset()) }
    }

    pub(super) fn read(&mut self, mut heard: impl FnMut(&[f32])) -> WindowsResult<()> {
        // SAFETY: Windows lends `frames` frames of `channels` floats until ReleaseBuffer.
        unsafe {
            while self.capture.GetNextPacketSize()? > 0 {
                let (mut data, mut frames, mut flags) = (std::ptr::null_mut(), 0u32, 0u32);
                self.capture.GetBuffer(&mut data, &mut frames, &mut flags, None, None)?;
                let frames_heard = frames as usize;
                if flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 || data.is_null() {
                    self.mono.clear();
                    self.mono.resize(frames_heard, 0.0);
                } else {
                    let samples = std::slice::from_raw_parts(data.cast(), frames_heard * self.channels);
                    mix(samples, self.channels, &mut self.mono);
                }
                self.capture.ReleaseBuffer(frames)?;
                heard(&self.mono);
            }
        }
        Ok(())
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: stopping an audio client is always allowed.
        let _ = unsafe { self.client.Stop() };
    }
}

/// # Safety
/// `format` points at a format and whatever its `cbSize` says follows it.
unsafe fn is_float(format: *const WAVEFORMATEX) -> bool {
    // SAFETY: the caller's promise; the longer form is only read when its tag says so.
    unsafe {
        let (tag, bits) = ((*format).wFormatTag, (*format).wBitsPerSample);
        let extensible = u32::from(tag) == windows::Win32::Media::KernelStreaming::WAVE_FORMAT_EXTENSIBLE
            && usize::from((*format).cbSize) >= size_of::<WAVEFORMATEXTENSIBLE>() - size_of::<WAVEFORMATEX>();
        let float = if extensible {
            let kind = (*format.cast::<WAVEFORMATEXTENSIBLE>()).SubFormat;
            kind == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
        } else {
            u32::from(tag) == WAVE_FORMAT_IEEE_FLOAT
        };
        float && bits == 32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sample_that_is_no_sound_becomes_silence_and_the_rest_is_kept() {
        let mut mono = Vec::new();
        mix(&[0.5, f32::NAN, f32::INFINITY, -1e30, -0.25, 1.2], 1, &mut mono);
        assert_eq!(mono, [0.5, 0.0, 0.0, 0.0, -0.25, 1.2]);
        mix(&[0.5, 0.25, f32::NAN, 0.5, 0.0, -1.0, 9.0], 2, &mut mono);
        assert_eq!(mono, [0.375, 0.25, -0.5]);
    }
}
