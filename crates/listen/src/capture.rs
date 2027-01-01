//! Dual WASAPI meeting capture: speaker loopback (`them`) and optional microphone (`me`),
//! both resampled into 16 kHz mono float32 tracks aligned to the wall clock.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use log::{info, warn};
use windows::Win32::Devices::FunctionDiscovery::PKEY_Device_FriendlyName;
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Media::Audio::Endpoints::IAudioMeterInformation;
use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_E_DEVICE_IN_USE, AUDCLNT_E_UNSUPPORTED_FORMAT, AUDCLNT_SHAREMODE_SHARED,
    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_LOOPBACK, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
    AudioSessionStateActive, DEVICE_STATE_ACTIVE, EDataFlow, IAudioCaptureClient, IAudioClient, IAudioSessionControl2,
    IAudioSessionManager2, IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator, WAVEFORMATEX, WAVEFORMATEXTENSIBLE,
    eCapture, eCommunications, eConsole, eRender, waveInGetNumDevs,
};
use windows::Win32::Media::KernelStreaming::WAVE_FORMAT_EXTENSIBLE;
use windows::Win32::Media::Multimedia::{KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, WAVE_FORMAT_IEEE_FLOAT};
use windows::Win32::System::Com::StructuredStorage::PROPVARIANT;
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, STGM_READ,
};
use windows::Win32::System::Registry::{HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
use windows::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};
use windows::core::{HSTRING, Interface, PCWSTR, Result as WinResult};

use crate::error::{ListenError, Result};
use crate::resample::{RATE, Resampler};

const GAP_SAMPLES: i64 = (0.2 * RATE as f64) as i64;
const MARGIN_SAMPLES: i64 = (0.05 * RATE as f64) as i64;
const POLL_SECONDS: f64 = 2.0;
const STALL_SECONDS: f64 = 5.0;
const ASLEEP_SECONDS: f64 = 600.0;
const AUDIBLE_PEAK: f32 = 0.01;
const NO_SOUND_IS_LOUDER: f32 = 10.0;
const WASAPI_BUFFER_100NS: i64 = 10_000_000;
const PRIVACY_SWITCHES: &str =
    r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone";

pub type Clock = Arc<dyn Fn() -> f64 + Send + Sync>;

/// Monotonic wall clock in seconds from an arbitrary origin.
pub fn monotonic_clock() -> Clock {
    let origin = Instant::now();
    Arc::new(move || origin.elapsed().as_secs_f64())
}

#[inline]
fn sanitize_sample(sample: f32) -> f32 {
    if sample.abs() <= NO_SOUND_IS_LOUDER { sample } else { 0.0 }
}

struct QueuedBlock {
    arrived: f64,
    rate: u32,
    channels: usize,
    samples: Vec<f32>,
}

struct TrackInner {
    blocks: VecDeque<QueuedBlock>,
    t0: f64,
    awake_at: f64,
    emitted: i64,
    resampler: Option<Resampler>,
    last_block_at: f64,
}

/// One 16 kHz mono stream whose sample `N` aligns to `N / 16000` seconds after [`Track::start`].
///
/// WASAPI loopback emits no packets while nothing plays, so [`Track::read`] pads gaps longer than
/// 200 ms with silence while skipping sleep intervals longer than 10 minutes.
pub struct Track {
    clock: Clock,
    inner: Mutex<TrackInner>,
}

impl Default for Track {
    fn default() -> Self {
        Self::new()
    }
}

impl Track {
    pub fn new() -> Self {
        Self::with_clock(monotonic_clock())
    }

    pub fn with_clock(clock: Clock) -> Self {
        Self {
            clock,
            inner: Mutex::new(TrackInner {
                blocks: VecDeque::new(),
                t0: 0.0,
                awake_at: 0.0,
                emitted: 0,
                resampler: None,
                last_block_at: 0.0,
            }),
        }
    }

    pub fn start(&self) {
        let now = (self.clock)();
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.blocks.clear();
        inner.t0 = now;
        inner.awake_at = now;
        inner.last_block_at = now;
        inner.emitted = 0;
        inner.resampler = None;
    }

    pub fn last_block_at(&self) -> f64 {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner).last_block_at
    }

    /// Enqueue interleaved float32 samples from an audio capture callback or thread.
    pub fn feed(&self, samples: Vec<f32>, rate: u32, channels: usize) {
        let now = (self.clock)();
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.last_block_at = now;
        inner.blocks.push_back(QueuedBlock { arrived: now, rate, channels: channels.max(1), samples });
    }

    /// Drain queued audio, downmix and resample to 16 kHz mono, and pad wall-clock silence gaps.
    pub fn read(&self) -> Vec<f32> {
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let inner = &mut *guard;
        let mut out = Vec::new();
        while let Some(block) = inner.blocks.pop_front() {
            let mono = downmix_mono(&block.samples, block.channels);
            let samples = resample_block(&mut inner.resampler, &mono, block.rate);
            let pos = position_of(&mut inner.t0, &mut inner.awake_at, block.arrived);
            pad_to(&mut inner.emitted, pos - samples.len() as i64, &mut out);
            inner.emitted += samples.len() as i64;
            out.extend_from_slice(&samples);
        }
        let now = (self.clock)();
        let pos = position_of(&mut inner.t0, &mut inner.awake_at, now);
        pad_to(&mut inner.emitted, pos - MARGIN_SAMPLES, &mut out);
        out
    }
}

fn downmix_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.iter().map(|&s| sanitize_sample(s)).collect();
    }
    let scale = 1.0 / channels as f32;
    interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().map(|&s| sanitize_sample(s)).sum::<f32>() * scale)
        .collect()
}

fn resample_block(slot: &mut Option<Resampler>, mono: &[f32], rate: u32) -> Vec<f32> {
    let mut out = Vec::new();
    let needs_new = slot.as_ref().is_none_or(|r| r.rate() != rate);
    if needs_new {
        if let Some(prev) = slot.as_mut() {
            out.extend(prev.flush());
        }
        *slot = Some(Resampler::new(rate));
    }
    if let Some(resampler) = slot.as_mut() {
        resampler.push(mono, &mut out);
    }
    out
}

fn position_of(t0: &mut f64, awake_at: &mut f64, t: f64) -> i64 {
    if t - *awake_at > ASLEEP_SECONDS {
        *t0 += t - *awake_at;
    }
    *awake_at = t;
    ((t - *t0) * f64::from(RATE)) as i64
}

fn pad_to(emitted: &mut i64, position: i64, out: &mut Vec<f32>) {
    let gap = position - *emitted;
    if gap > GAP_SAMPLES {
        out.resize(out.len() + gap as usize, 0.0);
        *emitted = position;
    }
}

/// Choose the output device to record: stay on `current` while busy, else prefer `communications`,
/// then `default`, then any busy device, else keep `current` or `default`.
pub fn pick_output<'a>(
    busy: &'a [String],
    current: Option<&'a str>,
    communications: Option<&'a str>,
    default: Option<&'a str>,
) -> Option<&'a str> {
    if let Some(cur) = current
        && busy.iter().any(|name| name == cur)
    {
        return Some(cur);
    }
    for candidate in [communications, default].into_iter().flatten() {
        if busy.iter().any(|name| name == candidate) {
            return Some(candidate);
        }
    }
    if let Some(first) = busy.first() {
        return Some(first.as_str());
    }
    current.or(default)
}

/// Snapshot of active Windows audio render endpoints.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OutputState {
    pub busy: Vec<String>,
    pub communications: Option<String>,
    pub default: Option<String>,
    pub connected: Vec<String>,
}

/// Reasons opening or querying an audio device can fail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaptureError {
    DeviceInUse,
    UnsupportedFormat,
    NoMicrophone,
    BlockedByWindows,
    Other(String),
}

impl CaptureError {
    pub fn explain_microphone(&self, blocked_by_windows: bool, has_no_microphone: bool) -> &'static str {
        if blocked_by_windows || matches!(self, Self::BlockedByWindows) {
            return "Windows is blocking the microphone for Skryb.";
        }
        if has_no_microphone || matches!(self, Self::NoMicrophone) {
            return "No microphone found.";
        }
        match self {
            Self::DeviceInUse => "Another app is using the microphone.",
            Self::UnsupportedFormat => "Skryb can't use this microphone's format. Set it to 48000 Hz in Windows.",
            _ => "Couldn't open the microphone.",
        }
    }
}

/// One live audio capture stream (either loopback or microphone).
pub trait AudioStream: Send {
    fn start(&mut self) -> std::result::Result<(), CaptureError>;
    fn is_active(&self) -> bool;
    fn stop_and_close(&mut self);
}

/// Platform audio backend injected into [`Capture`] so tests never touch real audio devices.
pub trait AudioBackend: Send {
    fn output_state(&mut self) -> std::result::Result<OutputState, CaptureError>;
    fn peak(&mut self, output_name: &str) -> f32;
    fn open_loopback(
        &mut self,
        output_name: Option<&str>,
        track: Arc<Track>,
    ) -> std::result::Result<(Box<dyn AudioStream>, String), CaptureError>;
    fn open_microphone(
        &mut self,
        mic_id: Option<&str>,
        track: Arc<Track>,
    ) -> std::result::Result<Box<dyn AudioStream>, CaptureError>;
    fn explain_mic_error(&mut self, error: &CaptureError) -> String;
    fn shutdown(&mut self) {}
}

struct CaptureState {
    backend: Box<dyn AudioBackend>,
    output_name: Option<String>,
    warning: Option<String>,
    loopback: Option<Box<dyn AudioStream>>,
    mic: Option<Box<dyn AudioStream>>,
    mic_id: Option<String>,
    candidate: Option<String>,
}

/// Records speaker loopback (`them`) and an optional microphone (`me`), automatically following
/// the active meeting output device and hot-plugged microphones.
pub struct Capture {
    pub them: Arc<Track>,
    pub me: Arc<Track>,
    clock: Clock,
    poll_interval: Duration,
    microphones: Arc<dyn Fn() -> Vec<String> + Send + Sync>,
    state: Arc<Mutex<CaptureState>>,
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    watcher: Mutex<Option<JoinHandle<()>>>,
}

impl Capture {
    /// Create a live capture using native Windows Core Audio / WASAPI.
    ///
    /// Pass `record_microphone = false` (or return an empty list from `microphones`) to record
    /// loopback audio only.
    pub fn new(microphones: impl Fn() -> Vec<String> + Send + Sync + 'static, record_microphone: bool) -> Self {
        let provider: Arc<dyn Fn() -> Vec<String> + Send + Sync> =
            if record_microphone { Arc::new(microphones) } else { Arc::new(Vec::new) };
        Self::with_backend(
            provider,
            Box::new(WindowsAudioBackend::new()),
            monotonic_clock(),
            Duration::from_secs_f64(POLL_SECONDS),
        )
    }

    /// Create a capture with a custom backend and clock (for tests).
    pub fn with_backend(
        microphones: Arc<dyn Fn() -> Vec<String> + Send + Sync>,
        backend: Box<dyn AudioBackend>,
        clock: Clock,
        poll_interval: Duration,
    ) -> Self {
        Self {
            them: Arc::new(Track::with_clock(Arc::clone(&clock))),
            me: Arc::new(Track::with_clock(Arc::clone(&clock))),
            clock,
            poll_interval,
            microphones,
            state: Arc::new(Mutex::new(CaptureState {
                backend,
                output_name: None,
                warning: None,
                loopback: None,
                mic: None,
                mic_id: None,
                candidate: None,
            })),
            stop_signal: Arc::new((Mutex::new(false), Condvar::new())),
            watcher: Mutex::new(None),
        }
    }

    pub fn output_name(&self) -> Option<String> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).output_name.clone()
    }

    pub fn warning(&self) -> Option<String> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).warning.clone()
    }

    pub fn take_warning(&self) -> Option<String> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).warning.take()
    }

    pub fn start(&self) -> Result<()> {
        self.them.start();
        self.me.start();
        {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if let Err(err) = open_first_loopback(&mut state, Arc::clone(&self.them)) {
                state.backend.shutdown();
                warn!("Could not open initial meeting loopback: {err:?}");
                return Err(ListenError::Runtime(
                    "Skryb couldn't find any sound output to record. Check your sound settings in Windows.".into(),
                ));
            }
            if let Err(err) = open_mic(&mut state, &(self.microphones)(), Arc::clone(&self.me)) {
                let reason = state.backend.explain_mic_error(&err);
                state.warning = Some(format!("{reason} Only what your PC plays is being recorded."));
            }
        }
        *self.stop_signal.0.lock().unwrap_or_else(PoisonError::into_inner) = false;
        let stop_signal = Arc::clone(&self.stop_signal);
        let state = Arc::clone(&self.state);
        let them = Arc::clone(&self.them);
        let me = Arc::clone(&self.me);
        let clock = Arc::clone(&self.clock);
        let microphones = Arc::clone(&self.microphones);
        let poll_interval = self.poll_interval;
        let handle = thread::Builder::new()
            .name("meeting-capture-watch".into())
            .spawn(move || {
                let _com = ComGuard::new();
                loop {
                    let (lock, cv) = &*stop_signal;
                    let stopped = lock.lock().unwrap_or_else(PoisonError::into_inner);
                    if *stopped {
                        break;
                    }
                    let (stopped, _) = cv.wait_timeout(stopped, poll_interval).unwrap_or_else(PoisonError::into_inner);
                    if *stopped {
                        break;
                    }
                    drop(stopped);
                    let wanted_mics = (microphones)();
                    let mut guard = state.lock().unwrap_or_else(PoisonError::into_inner);
                    follow_meeting_output(&mut guard, &them, &clock);
                    follow_microphones(&mut guard, &wanted_mics, Arc::clone(&me));
                }
            })
            .map_err(|e| ListenError::Runtime(format!("Could not start capture watcher thread: {e}")))?;
        *self.watcher.lock().unwrap_or_else(PoisonError::into_inner) = Some(handle);
        Ok(())
    }

    /// Run one full poll cycle (output switching, stall detection, and microphone hot-plug recovery).
    pub fn check_streams(&self) {
        let wanted_mics = (self.microphones)();
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        follow_meeting_output(&mut state, &self.them, &self.clock);
        follow_microphones(&mut state, &wanted_mics, Arc::clone(&self.me));
    }

    pub fn stop(&self) {
        {
            let (lock, cv) = &*self.stop_signal;
            let mut stopped = lock.lock().unwrap_or_else(PoisonError::into_inner);
            *stopped = true;
            cv.notify_all();
        }
        if let Some(handle) = self.watcher.lock().unwrap_or_else(PoisonError::into_inner).take() {
            let _ = handle.join();
        }
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        close_stream(&mut state.loopback);
        close_stream(&mut state.mic);
        state.mic_id = None;
        state.backend.shutdown();
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.stop();
    }
}

fn close_stream(slot: &mut Option<Box<dyn AudioStream>>) {
    if let Some(mut stream) = slot.take() {
        stream.stop_and_close();
    }
}

fn open_first_loopback(state: &mut CaptureState, track: Arc<Track>) -> std::result::Result<(), CaptureError> {
    let output = state.backend.output_state()?;
    let wanted =
        pick_output(&output.busy, None, output.communications.as_deref(), output.default.as_deref()).map(str::to_owned);
    open_loopback(state, wanted.as_deref(), track)
}

fn open_loopback(
    state: &mut CaptureState,
    output_name: Option<&str>,
    track: Arc<Track>,
) -> std::result::Result<(), CaptureError> {
    close_stream(&mut state.loopback);
    let (mut stream, actual_name) = state.backend.open_loopback(output_name, track)?;
    stream.start()?;
    state.loopback = Some(stream);
    state.output_name = Some(actual_name.clone());
    info!("Meeting speakers: {actual_name}");
    Ok(())
}

fn open_mic(state: &mut CaptureState, wanted: &[String], track: Arc<Track>) -> std::result::Result<(), CaptureError> {
    if wanted.is_empty() {
        return Ok(());
    }
    let mut refusal = None;
    for mic_id in wanted {
        let same_and_active = state.mic_id.as_deref() == Some(mic_id.as_str())
            && state.mic.as_ref().is_some_and(|stream| stream.is_active());
        if same_and_active {
            return Ok(());
        }
        let target = if mic_id.is_empty() { None } else { Some(mic_id.as_str()) };
        match state.backend.open_microphone(target, Arc::clone(&track)) {
            Ok(mut new_mic) => {
                // Close the old microphone only after the replacement opens cleanly.
                close_stream(&mut state.mic);
                if let Err(err) = new_mic.start() {
                    new_mic.stop_and_close();
                    refusal = Some(err);
                    continue;
                }
                state.mic = Some(new_mic);
                state.mic_id = Some(mic_id.clone());
                info!("Meeting microphone: {mic_id}");
                return Ok(());
            }
            Err(err) => {
                refusal = Some(err);
            }
        }
    }
    if let Some(err) = refusal { Err(err) } else { Ok(()) }
}

fn follow_microphones(state: &mut CaptureState, wanted: &[String], track: Arc<Track>) {
    let first = state.mic_id.is_none();
    let _ = open_mic(state, wanted, track);
    if first && state.mic_id.is_some() {
        state.warning = Some("Your microphone works now, so it's being recorded too.".into());
    }
}

fn follow_meeting_output(state: &mut CaptureState, them: &Arc<Track>, clock: &Clock) {
    let output = match state.backend.output_state() {
        Ok(state) => state,
        Err(err) => {
            warn!("Checking meeting output devices failed: {err:?}");
            return;
        }
    };
    let current =
        state.output_name.as_deref().filter(|name| output.connected.iter().any(|connected| connected == name));
    let wanted = pick_output(&output.busy, current, output.communications.as_deref(), output.default.as_deref())
        .map(str::to_owned);

    let loopback_alive = state.loopback.as_ref().is_some_and(|stream| stream.is_active());
    if !loopback_alive {
        warn!("The speaker stream stopped; reopening it on {wanted:?}.");
        let _ = open_loopback(state, wanted.as_deref(), Arc::clone(them));
        state.candidate = None;
        return;
    }

    if wanted != state.output_name {
        if state.candidate == wanted {
            let _ = open_loopback(state, wanted.as_deref(), Arc::clone(them));
            state.candidate = None;
        } else {
            state.candidate = wanted;
        }
        return;
    }
    state.candidate = None;

    if let Some(name) = state.output_name.clone() {
        let silent_for = (clock)() - them.last_block_at();
        if silent_for > STALL_SECONDS && state.backend.peak(&name) > AUDIBLE_PEAK {
            let msg = format!("The sound from {name} stopped coming through, so Skryb reconnected to it.");
            warn!("{msg}");
            state.warning = Some(msg);
            let _ = open_loopback(state, Some(&name), Arc::clone(them));
        }
    }
}

struct ComGuard(bool);

impl ComGuard {
    fn new() -> Self {
        // SAFETY: joins MTA if the current thread has not initialized COM yet.
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        Self(hr.is_ok())
    }
}

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.0 {
            // SAFETY: balanced with the matching CoInitializeEx on this thread.
            unsafe { CoUninitialize() };
        }
    }
}

/// Trait abstracting a device property store so tests verify only `PKEY_Device_FriendlyName` (pid 14) is read.
pub trait DevicePropertyReader {
    fn get_friendly_name(&self, pid: u32) -> std::result::Result<String, String>;
}

/// Reads only `PKEY_Device_FriendlyName` (pid 14) without enumerating the ~70 device properties.
pub fn read_friendly_name_only(reader: &dyn DevicePropertyReader) -> Option<String> {
    reader.get_friendly_name(PKEY_Device_FriendlyName.pid).ok()
}

/// Native Windows WASAPI loopback and microphone backend.
pub struct WindowsAudioBackend;

impl Default for WindowsAudioBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsAudioBackend {
    pub fn new() -> Self {
        Self
    }
}

impl AudioBackend for WindowsAudioBackend {
    fn output_state(&mut self) -> std::result::Result<OutputState, CaptureError> {
        let _com = ComGuard::new();
        query_output_state().map_err(|e| CaptureError::Other(e.to_string()))
    }

    fn peak(&mut self, output_name: &str) -> f32 {
        let _com = ComGuard::new();
        query_peak(output_name).unwrap_or(0.0)
    }

    fn open_loopback(
        &mut self,
        output_name: Option<&str>,
        track: Arc<Track>,
    ) -> std::result::Result<(Box<dyn AudioStream>, String), CaptureError> {
        let _com = ComGuard::new();
        let (device, actual_name) = find_render_device(output_name).map_err(map_win_error)?;
        let stream = WasapiStream::open(device, true, track).map_err(map_win_error)?;
        Ok((Box::new(stream), actual_name))
    }

    fn open_microphone(
        &mut self,
        mic_id: Option<&str>,
        track: Arc<Track>,
    ) -> std::result::Result<Box<dyn AudioStream>, CaptureError> {
        let _com = ComGuard::new();
        let device = find_capture_device(mic_id).map_err(map_win_error)?;
        let stream = WasapiStream::open(device, false, track).map_err(map_win_error)?;
        Ok(Box::new(stream))
    }

    fn explain_mic_error(&mut self, error: &CaptureError) -> String {
        error.explain_microphone(is_blocked_by_windows(), has_no_microphone()).to_owned()
    }
}

fn map_win_error(err: windows::core::Error) -> CaptureError {
    match err.code() {
        AUDCLNT_E_DEVICE_IN_USE => CaptureError::DeviceInUse,
        AUDCLNT_E_UNSUPPORTED_FORMAT => CaptureError::UnsupportedFormat,
        _ => CaptureError::Other(err.to_string()),
    }
}

/// Whether Windows' microphone privacy settings block desktop apps from recording.
// From handy-recorder (https://github.com/handy-computer/handy-recorder, MIT,
// Copyright (c) 2026 handy-computer; see THIRD-PARTY.txt).
pub fn is_blocked_by_windows() -> bool {
    let for_desktop_apps = format!(r"{PRIVACY_SWITCHES}\NonPackaged");
    [
        (HKEY_LOCAL_MACHINE, PRIVACY_SWITCHES),
        (HKEY_CURRENT_USER, PRIVACY_SWITCHES),
        (HKEY_CURRENT_USER, &for_desktop_apps),
    ]
    .into_iter()
    .any(|(root, path)| registry_text(root, path, "Value").as_deref() == Some("Deny"))
}

fn has_no_microphone() -> bool {
    // SAFETY: queries count of capture endpoints without opening any device.
    unsafe { waveInGetNumDevs() == 0 }
}

fn registry_text(root: HKEY, path: &str, name: &str) -> Option<String> {
    let path: Vec<u16> = path.encode_utf16().chain([0]).collect();
    let name: Vec<u16> = name.encode_utf16().chain([0]).collect();
    let mut buffer = [0u16; 512];
    let mut size = size_of_val(&buffer) as u32;
    // SAFETY: buffer size matches bytes passed to RegGetValueW.
    unsafe {
        RegGetValueW(
            root,
            PCWSTR(path.as_ptr()),
            PCWSTR(name.as_ptr()),
            RRF_RT_REG_SZ,
            None,
            Some(buffer.as_mut_ptr().cast()),
            Some(&mut size),
        )
    }
    .ok()
    .ok()?;
    let end = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..end]))
}

fn enumerator() -> WinResult<IMMDeviceEnumerator> {
    // SAFETY: caller holds a ComGuard on this thread.
    unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }
}

fn device_friendly_name(device: &IMMDevice) -> Option<String> {
    // SAFETY: reads ONLY PKEY_Device_FriendlyName (pid 14), avoiding enumerating all properties.
    unsafe {
        let store = device.OpenPropertyStore(STGM_READ).ok()?;
        let value: PROPVARIANT = store.GetValue(&PKEY_Device_FriendlyName).ok()?;
        let text = value.to_string();
        let trimmed = text.trim();
        if trimmed.is_empty() { None } else { Some(trimmed.to_owned()) }
    }
}

fn active_devices(enumerator: &IMMDeviceEnumerator, flow: EDataFlow) -> WinResult<Vec<(IMMDevice, Option<String>)>> {
    // SAFETY: enumerating active endpoints from an open IMMDeviceEnumerator.
    unsafe {
        let collection = enumerator.EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE)?;
        let count = collection.GetCount()?;
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            if let Ok(device) = collection.Item(i) {
                let name = device_friendly_name(&device);
                out.push((device, name));
            }
        }
        Ok(out)
    }
}

fn query_output_state() -> WinResult<OutputState> {
    let enumerator = enumerator()?;
    let own_pid = std::process::id();
    let devices = active_devices(&enumerator, eRender)?;
    let mut busy = Vec::new();
    let mut connected = Vec::new();
    for (device, name) in devices {
        let Some(name) = name else { continue };
        connected.push(name.clone());
        if device_has_other_active_session(&device, own_pid) {
            busy.push(name);
        }
    }
    // SAFETY: plain COM calls on enumerator.
    let communications = unsafe { enumerator.GetDefaultAudioEndpoint(eRender, eCommunications).ok() }
        .and_then(|dev| device_friendly_name(&dev));
    let default = unsafe { enumerator.GetDefaultAudioEndpoint(eRender, eConsole).ok() }
        .and_then(|dev| device_friendly_name(&dev));
    Ok(OutputState { busy, communications, default, connected })
}

fn device_has_other_active_session(device: &IMMDevice, own_pid: u32) -> bool {
    // SAFETY: activates IAudioSessionManager2 and inspects active session PIDs.
    unsafe {
        let Ok(manager) = device.Activate::<IAudioSessionManager2>(CLSCTX_ALL, None) else {
            return false;
        };
        let Ok(sessions) = manager.GetSessionEnumerator() else {
            return false;
        };
        let Ok(count) = sessions.GetCount() else {
            return false;
        };
        for i in 0..count {
            let Ok(control) = sessions.GetSession(i) else { continue };
            let Ok(session) = control.cast::<IAudioSessionControl2>() else { continue };
            if session.GetState().ok() == Some(AudioSessionStateActive)
                && session.GetProcessId().ok().is_some_and(|pid| pid != own_pid)
            {
                return true;
            }
        }
        false
    }
}

fn query_peak(output_name: &str) -> WinResult<f32> {
    let enumerator = enumerator()?;
    for (device, name) in active_devices(&enumerator, eRender)? {
        if name.as_deref() == Some(output_name) {
            // SAFETY: activates IAudioMeterInformation on the matched render endpoint.
            unsafe {
                let meter: IAudioMeterInformation = device.Activate(CLSCTX_ALL, None)?;
                return meter.GetPeakValue();
            }
        }
    }
    Ok(0.0)
}

fn find_render_device(output_name: Option<&str>) -> WinResult<(IMMDevice, String)> {
    let enumerator = enumerator()?;
    if let Some(wanted) = output_name {
        for (device, name) in active_devices(&enumerator, eRender)? {
            if name.as_deref() == Some(wanted) {
                return Ok((device, wanted.to_owned()));
            }
        }
    }
    // SAFETY: falls back to the Windows console render default.
    let device = unsafe { enumerator.GetDefaultAudioEndpoint(eRender, eConsole)? };
    let name = device_friendly_name(&device).unwrap_or_default();
    Ok((device, name))
}

fn find_capture_device(mic_id: Option<&str>) -> WinResult<IMMDevice> {
    let enumerator = enumerator()?;
    // SAFETY: opens by Windows endpoint ID or opens the default capture endpoint when `None`/empty.
    unsafe {
        if let Some(id) = mic_id.filter(|id| !id.is_empty()) {
            return enumerator.GetDevice(&HSTRING::from(id)).inspect_err(|err| {
                warn!("Wanted meeting microphone endpoint {id:?} was not found: {err}");
            });
        }
        enumerator.GetDefaultAudioEndpoint(eCapture, eConsole)
    }
}

struct SendHandle(HANDLE);
// SAFETY: Win32 event handles can be signaled and closed across threads.
unsafe impl Send for SendHandle {}
unsafe impl Sync for SendHandle {}

impl Drop for SendHandle {
    fn drop(&mut self) {
        // SAFETY: closed once on drop.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

struct WasapiStream {
    active: Arc<AtomicBool>,
    stop_event: Arc<SendHandle>,
    worker: Option<JoinHandle<()>>,
    /// Prepared device & track kept until [`AudioStream::start`] launches the capture loop.
    pending: Option<(String, bool, Arc<Track>)>,
}

impl WasapiStream {
    fn open(device: IMMDevice, loopback: bool, track: Arc<Track>) -> WinResult<Self> {
        // Verify the endpoint can initialize an IAudioClient right now so refusal happens before swapping.
        let endpoint_id = device_id(&device)?;
        // SAFETY: validates activation and format initialization before returning.
        unsafe {
            let (client, _capture, _rate, _channels) = init_wasapi_client(&device, loopback)?;
            drop(client);
        }
        // SAFETY: creates a manual-reset stop event.
        let stop_handle = unsafe { CreateEventW(None, true, false, None)? };
        Ok(Self {
            active: Arc::new(AtomicBool::new(false)),
            stop_event: Arc::new(SendHandle(stop_handle)),
            worker: None,
            pending: Some((endpoint_id, loopback, track)),
        })
    }
}

impl AudioStream for WasapiStream {
    fn start(&mut self) -> std::result::Result<(), CaptureError> {
        let Some((endpoint_id, loopback, track)) = self.pending.take() else {
            return Ok(());
        };
        let active = Arc::clone(&self.active);
        let stop_event = Arc::clone(&self.stop_event);
        let (tx, rx) = std::sync::mpsc::sync_channel::<std::result::Result<(), CaptureError>>(1);
        let handle = thread::Builder::new()
            .name(if loopback { "meeting-loopback".into() } else { "meeting-mic".into() })
            .spawn(move || {
                let _com = ComGuard::new();
                let open_res = (|| -> WinResult<(IAudioClient, IAudioCaptureClient, u32, usize)> {
                    let enumerator = enumerator()?;
                    // SAFETY: opens the verified endpoint ID on the capture worker thread.
                    let device = unsafe { enumerator.GetDevice(&HSTRING::from(&endpoint_id))? };
                    unsafe { init_wasapi_client(&device, loopback) }
                })();
                let (client, capture, rate, channels) = match open_res {
                    Ok(ok) => ok,
                    Err(err) => {
                        let _ = tx.send(Err(map_win_error(err)));
                        return;
                    }
                };
                // SAFETY: starts the initialized WASAPI client.
                if let Err(err) = unsafe { client.Start() } {
                    let _ = tx.send(Err(map_win_error(err)));
                    return;
                }
                active.store(true, Ordering::Release);
                let _ = tx.send(Ok(()));
                capture_loop(&capture, rate, channels, &track, stop_event.0);
                active.store(false, Ordering::Release);
                // SAFETY: stopping an open client on exit is always safe.
                let _ = unsafe { client.Stop() };
            })
            .map_err(|e| CaptureError::Other(e.to_string()))?;
        match rx.recv() {
            Ok(Ok(())) => {
                self.worker = Some(handle);
                Ok(())
            }
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(CaptureError::Other("WASAPI worker exited before starting".into()))
            }
        }
    }

    fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    fn stop_and_close(&mut self) {
        self.active.store(false, Ordering::Release);
        // SAFETY: signals the worker's stop event.
        let _ = unsafe { SetEvent(self.stop_event.0) };
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for WasapiStream {
    fn drop(&mut self) {
        self.stop_and_close();
    }
}

fn device_id(device: &IMMDevice) -> WinResult<String> {
    // SAFETY: GetId allocates a CoTaskMem string freed immediately after copying.
    unsafe {
        let raw = device.GetId()?;
        let owned = String::from_utf16_lossy(raw.as_wide());
        CoTaskMemFree(Some(raw.0.cast()));
        Ok(owned)
    }
}

/// # Safety
/// Must be called on a COM-initialized thread with a valid `IMMDevice`.
unsafe fn init_wasapi_client(
    device: &IMMDevice,
    loopback: bool,
) -> WinResult<(IAudioClient, IAudioCaptureClient, u32, usize)> {
    // SAFETY: COM calls on `device` and `client`; `mix` is freed via CoTaskMemFree.
    unsafe {
        let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
        let mix = client.GetMixFormat()?;
        let res = (|| {
            let base_flags = if loopback { AUDCLNT_STREAMFLAGS_LOOPBACK } else { 0 };
            let float_fallback = WAVEFORMATEX {
                wFormatTag: WAVE_FORMAT_IEEE_FLOAT as u16,
                nChannels: 1,
                nSamplesPerSec: RATE,
                nAvgBytesPerSec: RATE * 4,
                nBlockAlign: 4,
                wBitsPerSample: 32,
                cbSize: 0,
            };
            let (format, flags) = if is_float32_format(mix) {
                (mix as *const WAVEFORMATEX, base_flags)
            } else {
                (
                    &raw const float_fallback,
                    base_flags | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                )
            };
            client.Initialize(AUDCLNT_SHAREMODE_SHARED, flags, WASAPI_BUFFER_100NS, 0, format, None)?;
            let capture: IAudioCaptureClient = client.GetService()?;
            let rate = (*format).nSamplesPerSec;
            let channels = usize::from((*format).nChannels).max(1);
            Ok((client, capture, rate, channels))
        })();
        CoTaskMemFree(Some(mix.cast()));
        res
    }
}

/// # Safety
/// `format` must point to a valid `WAVEFORMATEX` returned by WASAPI.
unsafe fn is_float32_format(format: *const WAVEFORMATEX) -> bool {
    // SAFETY: checks format tag and cbSize before casting to WAVEFORMATEXTENSIBLE.
    unsafe {
        let (tag, bits) = ((*format).wFormatTag, (*format).wBitsPerSample);
        let extensible = u32::from(tag) == WAVE_FORMAT_EXTENSIBLE
            && usize::from((*format).cbSize) >= size_of::<WAVEFORMATEXTENSIBLE>() - size_of::<WAVEFORMATEX>();
        let is_float = if extensible {
            let sub = (*format.cast::<WAVEFORMATEXTENSIBLE>()).SubFormat;
            sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
        } else {
            u32::from(tag) == WAVE_FORMAT_IEEE_FLOAT
        };
        is_float && bits == 32
    }
}

fn capture_loop(capture: &IAudioCaptureClient, rate: u32, channels: usize, track: &Track, stop_event: HANDLE) {
    loop {
        // SAFETY: polls stop event with 10 ms granularity and drains all pending WASAPI packets.
        let waited = unsafe { WaitForSingleObject(stop_event, 10) };
        if waited == WAIT_OBJECT_0 {
            break;
        }
        loop {
            let next = match unsafe { capture.GetNextPacketSize() } {
                Ok(n) => n,
                Err(_) => return,
            };
            if next == 0 {
                break;
            }
            let (mut data, mut frames, mut flags) = (std::ptr::null_mut(), 0u32, 0u32);
            if unsafe { capture.GetBuffer(&mut data, &mut frames, &mut flags, None, None) }.is_err() {
                return;
            }
            let count = frames as usize;
            if count > 0
                && let Some(total_samples) = count.checked_mul(channels)
                && let Some(total_bytes) = total_samples.checked_mul(size_of::<f32>())
            {
                let samples = if flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 || data.is_null() {
                    vec![0.0f32; total_samples]
                } else {
                    // SAFETY: Windows guarantees `total_bytes` readable bytes until ReleaseBuffer;
                    // read byte-wise to avoid any f32 alignment assumption on the driver buffer.
                    let bytes = unsafe { std::slice::from_raw_parts(data, total_bytes) };
                    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
                };
                track.feed(samples, rate, channels);
            }
            if unsafe { capture.ReleaseBuffer(frames) }.is_err() {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::f64::consts::PI;

    struct FakeClock {
        now: Mutex<f64>,
    }

    impl FakeClock {
        fn new() -> Arc<Self> {
            Arc::new(Self { now: Mutex::new(1000.0) })
        }

        fn advance(&self, seconds: f64) {
            *self.now.lock().unwrap() += seconds;
        }

        fn as_clock(self: &Arc<Self>) -> Clock {
            let c = Arc::clone(self);
            Arc::new(move || *c.now.lock().unwrap())
        }
    }

    fn stereo_block(rate: u32, seconds: f64, freq: f64) -> Vec<f32> {
        let count = (f64::from(rate) * seconds).round() as usize;
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let sample = (0.5 * (2.0 * PI * freq * i as f64 / f64::from(rate)).sin()) as f32;
            out.push(sample);
            out.push(sample);
        }
        out
    }

    fn play(track: &Track, clock: &FakeClock, rate: u32, seconds: f64) {
        let packets = (seconds / 0.01).round() as usize;
        for _ in 0..packets {
            clock.advance(0.01);
            track.feed(stereo_block(rate, 0.01, 400.0), rate, 2);
        }
    }

    fn peak_hz(audio: &[f32]) -> f64 {
        let n = 1usize << audio.len().ilog2();
        let mut re: Vec<f64> = audio[..n].iter().map(|&x| f64::from(x)).collect();
        let mut im = vec![0.0f64; n];
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = -2.0 * PI / len as f64;
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let angle = step * k as f64;
                    let (wr, wi) = (angle.cos(), angle.sin());
                    let u_r = re[start + k];
                    let u_i = im[start + k];
                    let v_r = re[start + k + half] * wr - im[start + k + half] * wi;
                    let v_i = re[start + k + half] * wi + im[start + k + half] * wr;
                    re[start + k] = u_r + v_r;
                    im[start + k] = u_i + v_i;
                    re[start + k + half] = u_r - v_r;
                    im[start + k + half] = u_i - v_i;
                }
            }
            len <<= 1;
        }
        let (best_k, _) =
            (1..n / 2).map(|k| (k, re[k] * re[k] + im[k] * im[k])).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        best_k as f64 * f64::from(RATE) / n as f64
    }

    #[test]
    fn steady_48k_stereo_becomes_16k_mono_of_the_same_duration() {
        let clock = FakeClock::new();
        let track = Track::with_clock(clock.as_clock());
        track.start();
        play(&track, &clock, 48_000, 10.0);
        let audio = track.read();
        assert!((audio.len() as i64 - 10 * i64::from(RATE)).abs() < (0.05 * f64::from(RATE)) as i64);
        assert!((peak_hz(&audio[RATE as usize..9 * RATE as usize]) - 400.0).abs() < 2.0);
    }

    #[test]
    fn a_silent_gap_in_loopback_is_filled_so_later_audio_stays_on_time() {
        let clock = FakeClock::new();
        let track = Track::with_clock(clock.as_clock());
        track.start();
        play(&track, &clock, 48_000, 3.0);
        let first = track.read();
        clock.advance(7.0);
        play(&track, &clock, 48_000, 2.0);
        let second = track.read();
        let mut total = first;
        total.extend_from_slice(&second);
        assert!((total.len() as i64 - 12 * i64::from(RATE)).abs() < (0.1 * f64::from(RATE)) as i64);
        let gap = &total[(3.2 * f64::from(RATE)) as usize..(9.8 * f64::from(RATE)) as usize];
        assert!(gap.iter().all(|&s| s == 0.0));
        let tail = &total[(10.2 * f64::from(RATE)) as usize..(11.8 * f64::from(RATE)) as usize];
        assert!(tail.iter().map(|s| s.abs()).fold(0.0f32, f32::max) > 0.4);
    }

    #[test]
    fn reading_during_a_long_silence_keeps_the_clock_moving() {
        let clock = FakeClock::new();
        let track = Track::with_clock(clock.as_clock());
        track.start();
        let mut total = 0usize;
        for _ in 0..600 {
            clock.advance(0.1);
            total += track.read().len();
        }
        assert!((total as i64 - 60 * i64::from(RATE)).abs() <= (0.06 * f64::from(RATE)) as i64);
    }

    #[test]
    fn an_hour_in_which_nothing_plays_stays_an_hour_long() {
        let clock = FakeClock::new();
        let track = Track::with_clock(clock.as_clock());
        track.start();
        let mut total = 0usize;
        for _ in 0..3600 {
            clock.advance(1.0);
            total += track.read().len();
        }
        assert!((total as i64 - 3600 * i64::from(RATE)).abs() <= (0.06 * f64::from(RATE)) as i64);
    }

    #[test]
    fn a_meeting_goes_on_where_it_was_after_the_pc_slept() {
        let clock = FakeClock::new();
        let track = Track::with_clock(clock.as_clock());
        track.start();
        play(&track, &clock, 48_000, 3.0);
        let before = track.read();
        play(&track, &clock, 48_000, 0.05);
        clock.advance(20.0 * 60.0);
        play(&track, &clock, 48_000, 2.0);
        let after = track.read();
        let mut total = before;
        total.extend_from_slice(&after);
        assert!((total.len() as i64 - (5.05 * f64::from(RATE)) as i64).abs() < (0.1 * f64::from(RATE)) as i64);
        assert!(after[after.len() - RATE as usize..].iter().map(|s| s.abs()).fold(0.0f32, f32::max) > 0.4);
    }

    #[test]
    fn a_pc_that_sleeps_before_the_first_read_loses_nothing_said_before() {
        let clock = FakeClock::new();
        let track = Track::with_clock(clock.as_clock());
        track.start();
        play(&track, &clock, 48_000, 4.0);
        clock.advance(20.0 * 60.0);
        let audio = track.read();
        assert!((audio.len() as i64 - 4 * i64::from(RATE)).abs() < (0.1 * f64::from(RATE)) as i64);
        assert!(audio[..RATE as usize].iter().map(|s| s.abs()).fold(0.0f32, f32::max) > 0.4);
    }

    #[test]
    fn a_sample_from_the_driver_that_is_no_sound_leaves_the_rest_of_the_meeting_as_it_was() {
        let baseline = {
            let clock = FakeClock::new();
            let track = Track::with_clock(clock.as_clock());
            track.start();
            clock.advance(1.0);
            let mut block = stereo_block(48_000, 1.0, 400.0);
            block[1001] = 0.0;
            track.feed(block, 48_000, 2);
            track.read()
        };
        for broken in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e20, -3e38, 5e4] {
            let clock = FakeClock::new();
            let track = Track::with_clock(clock.as_clock());
            track.start();
            clock.advance(1.0);
            let mut block = stereo_block(48_000, 1.0, 400.0);
            block[1001] = broken;
            track.feed(block, 48_000, 2);
            assert_eq!(track.read(), baseline, "broken={broken:?}");
        }
    }

    #[test]
    fn steady_audio_is_never_padded() {
        let clock = FakeClock::new();
        let track = Track::with_clock(clock.as_clock());
        track.start();
        let mut pieces = Vec::new();
        for _ in 0..300 {
            play(&track, &clock, 48_000, 0.1);
            pieces.extend(track.read());
        }
        let middle = &pieces[RATE as usize..pieces.len() - RATE as usize];
        let mut longest_zero_run = 0usize;
        let mut run = 0usize;
        for &sample in middle {
            if sample == 0.0 {
                run += 1;
                longest_zero_run = longest_zero_run.max(run);
            } else {
                run = 0;
            }
        }
        assert!(longest_zero_run < 10, "longest_zero_run={longest_zero_run}");
    }

    #[test]
    fn a_sample_rate_change_mid_stream_keeps_the_timeline() {
        let clock = FakeClock::new();
        let track = Track::with_clock(clock.as_clock());
        track.start();
        play(&track, &clock, 192_000, 4.0);
        play(&track, &clock, 44_100, 4.0);
        let audio = track.read();
        assert!((audio.len() as i64 - 8 * i64::from(RATE)).abs() < (0.1 * f64::from(RATE)) as i64);
    }

    #[test]
    fn pick_output_follows_priority_rules() {
        let busy = vec!["Headset (Jabra)".into(), "Speakers (Realtek)".into()];
        assert_eq!(
            pick_output(&busy, Some("Headset (Jabra)"), Some("Speakers (Realtek)"), Some("Speakers (Realtek)")),
            Some("Headset (Jabra)")
        );
        let busy2 = vec!["Speakers (Realtek)".into(), "Headset (Jabra)".into()];
        assert_eq!(
            pick_output(&busy2, Some("Monitor (HDMI)"), Some("Headset (Jabra)"), Some("Speakers (Realtek)")),
            Some("Headset (Jabra)")
        );
        let vm = vec!["Voicemeeter Input".into()];
        assert_eq!(pick_output(&vm, None, Some("Headset"), Some("Speakers")), Some("Voicemeeter Input"));
        assert_eq!(pick_output(&[], Some("Speakers"), Some("Headset"), Some("Speakers")), Some("Speakers"));
        assert_eq!(pick_output(&[], None, Some("Headset"), Some("Speakers")), Some("Speakers"));
        assert_eq!(pick_output(&[], None, None, None), None);
    }

    const SPEAKERS: &str = "Lautsprecher (Büro ✓)";
    const HEADPHONES: &str = "Headset (Contoso 40)";
    const DESK: &str = "{0.0.1.00000000}.{desk}";
    const HEADSET: &str = "{0.0.1.00000000}.{headset}";

    struct FakePcState {
        loudspeakers: Vec<String>,
        windows_plays_on: String,
        playing: Vec<String>,
        microphones: Vec<(String, String)>,
        windows_own: String,
        picked: Option<String>,
        refusals: HashMap<String, CaptureError>,
        blocked_by_windows: bool,
        peaks: HashMap<String, f32>,
        active_streams: Vec<(String, Arc<AtomicBool>)>,
        most_recorded: usize,
        record_mic: bool,
    }

    impl FakePcState {
        fn new() -> Arc<Mutex<Self>> {
            Arc::new(Mutex::new(Self {
                loudspeakers: vec![SPEAKERS.into(), HEADPHONES.into()],
                windows_plays_on: SPEAKERS.into(),
                playing: Vec::new(),
                microphones: vec![(DESK.into(), "Mikrofon (Büro ✓)".into()), (HEADSET.into(), HEADPHONES.into())],
                windows_own: DESK.into(),
                picked: None,
                refusals: HashMap::new(),
                blocked_by_windows: false,
                peaks: HashMap::new(),
                active_streams: Vec::new(),
                most_recorded: 0,
                record_mic: true,
            }))
        }

        fn to_record(&self) -> Vec<String> {
            if !self.record_mic {
                return Vec::new();
            }
            let has_mic = |id: &str| self.microphones.iter().any(|(m, _)| m == id);
            let win_own = if self.microphones.is_empty() { String::new() } else { self.windows_own.clone() };
            let first = match &self.picked {
                Some(p) if has_mic(p) => p.clone(),
                _ => win_own.clone(),
            };
            let mut out = Vec::new();
            for item in [first, win_own] {
                if !out.contains(&item) {
                    out.push(item);
                }
            }
            out
        }

        fn recorded(&self) -> Vec<String> {
            let mut list: Vec<String> = self
                .active_streams
                .iter()
                .filter(|(_, flag)| flag.load(Ordering::Acquire))
                .map(|(dev, _)| dev.clone())
                .collect();
            list.sort();
            list
        }

        fn end_streams_of(&mut self, device: &str) {
            for (dev, flag) in &self.active_streams {
                if dev == device {
                    flag.store(false, Ordering::Release);
                }
            }
        }

        fn unplug(&mut self, mic: &str) -> Option<String> {
            self.end_streams_of(mic);
            let pos = self.microphones.iter().position(|(id, _)| id == mic)?;
            Some(self.microphones.remove(pos).1)
        }
    }

    struct FakeStream {
        pc: Arc<Mutex<FakePcState>>,
        active: Arc<AtomicBool>,
    }

    impl AudioStream for FakeStream {
        fn start(&mut self) -> std::result::Result<(), CaptureError> {
            self.active.store(true, Ordering::Release);
            let mut pc = self.pc.lock().unwrap();
            let count = pc.recorded().len();
            pc.most_recorded = pc.most_recorded.max(count);
            Ok(())
        }

        fn is_active(&self) -> bool {
            self.active.load(Ordering::Acquire)
        }

        fn stop_and_close(&mut self) {
            self.active.store(false, Ordering::Release);
        }
    }

    struct FakeBackend {
        pc: Arc<Mutex<FakePcState>>,
    }

    impl AudioBackend for FakeBackend {
        fn output_state(&mut self) -> std::result::Result<OutputState, CaptureError> {
            let pc = self.pc.lock().unwrap();
            Ok(OutputState {
                busy: pc.playing.clone(),
                communications: Some(pc.windows_plays_on.clone()),
                default: Some(pc.windows_plays_on.clone()),
                connected: pc.loudspeakers.clone(),
            })
        }

        fn peak(&mut self, output_name: &str) -> f32 {
            self.pc.lock().unwrap().peaks.get(output_name).copied().unwrap_or(0.0)
        }

        fn open_loopback(
            &mut self,
            output_name: Option<&str>,
            _track: Arc<Track>,
        ) -> std::result::Result<(Box<dyn AudioStream>, String), CaptureError> {
            let mut pc = self.pc.lock().unwrap();
            let target = output_name
                .filter(|name| pc.loudspeakers.iter().any(|l| l == name))
                .map(str::to_owned)
                .unwrap_or_else(|| pc.windows_plays_on.clone());
            if let Some(err) = pc.refusals.get(&target) {
                return Err(err.clone());
            }
            if !pc.loudspeakers.contains(&target) {
                return Err(CaptureError::Other("no loudspeaker".into()));
            }
            let active = Arc::new(AtomicBool::new(false));
            pc.active_streams.push((target.clone(), Arc::clone(&active)));
            Ok((Box::new(FakeStream { pc: Arc::clone(&self.pc), active }), target))
        }

        fn open_microphone(
            &mut self,
            mic_id: Option<&str>,
            _track: Arc<Track>,
        ) -> std::result::Result<Box<dyn AudioStream>, CaptureError> {
            let mut pc = self.pc.lock().unwrap();
            if pc.microphones.is_empty() {
                return Err(CaptureError::NoMicrophone);
            }
            let target = mic_id
                .filter(|id| pc.microphones.iter().any(|(m, _)| m == id))
                .map(str::to_owned)
                .unwrap_or_else(|| pc.windows_own.clone());
            if let Some(err) = pc.refusals.get(&target) {
                return Err(err.clone());
            }
            if !pc.microphones.iter().any(|(m, _)| m == &target) {
                return Err(CaptureError::NoMicrophone);
            }
            let active = Arc::new(AtomicBool::new(false));
            pc.active_streams.push((target, Arc::clone(&active)));
            Ok(Box::new(FakeStream { pc: Arc::clone(&self.pc), active }))
        }

        fn explain_mic_error(&mut self, error: &CaptureError) -> String {
            let pc = self.pc.lock().unwrap();
            error.explain_microphone(pc.blocked_by_windows, pc.microphones.is_empty()).to_owned()
        }
    }

    fn make_capture(pc: &Arc<Mutex<FakePcState>>, clock: &Arc<FakeClock>) -> Capture {
        let pc_provider = Arc::clone(pc);
        let capture = Capture::with_backend(
            Arc::new(move || pc_provider.lock().unwrap().to_record()),
            Box::new(FakeBackend { pc: Arc::clone(pc) }),
            clock.as_clock(),
            Duration::from_secs(3600),
        );
        capture.start().unwrap();
        capture
    }

    #[test]
    fn meeting_opens_speakers_and_mic_without_warning() {
        let pc = FakePcState::new();
        let clock = FakeClock::new();
        let cap = make_capture(&pc, &clock);
        assert_eq!(pc.lock().unwrap().recorded(), sorted(&[SPEAKERS, DESK]));
        assert_eq!(cap.warning(), None);
        cap.stop();
        assert!(pc.lock().unwrap().recorded().is_empty());
        assert!(pc.lock().unwrap().most_recorded <= 2);
    }

    #[test]
    fn busy_or_blocked_microphone_continues_loopback_only_with_warning() {
        let pc = FakePcState::new();
        pc.lock().unwrap().refusals.insert(DESK.into(), CaptureError::DeviceInUse);
        let clock = FakeClock::new();
        let cap = make_capture(&pc, &clock);
        assert_eq!(pc.lock().unwrap().recorded(), vec![SPEAKERS]);
        assert_eq!(
            cap.warning().as_deref(),
            Some("Another app is using the microphone. Only what your PC plays is being recorded.")
        );
        cap.stop();

        let pc2 = FakePcState::new();
        pc2.lock().unwrap().blocked_by_windows = true;
        pc2.lock().unwrap().refusals.insert(DESK.into(), CaptureError::Other("host".into()));
        let cap2 = make_capture(&pc2, &clock);
        assert_eq!(
            cap2.warning().as_deref(),
            Some("Windows is blocking the microphone for Skryb. Only what your PC plays is being recorded.")
        );
        cap2.stop();
    }

    #[test]
    fn no_microphone_at_start_warns_and_recovers_on_hot_plug() {
        let pc = FakePcState::new();
        let headset_name = pc.lock().unwrap().microphones.remove(1).1;
        pc.lock().unwrap().microphones.clear();
        let clock = FakeClock::new();
        let cap = make_capture(&pc, &clock);
        cap.check_streams();
        assert_eq!(cap.warning().as_deref(), Some("No microphone found. Only what your PC plays is being recorded."));
        assert_eq!(pc.lock().unwrap().recorded(), vec![SPEAKERS]);

        {
            let mut g = pc.lock().unwrap();
            g.microphones.push((HEADSET.into(), headset_name));
            g.windows_own = HEADSET.into();
        }
        cap.check_streams();
        assert_eq!(pc.lock().unwrap().recorded(), sorted(&[SPEAKERS, HEADSET]));
        assert_eq!(cap.warning().as_deref(), Some("Your microphone works now, so it's being recorded too."));
        cap.stop();
    }

    #[test]
    fn unplugging_last_microphone_never_cuts_loopback_and_picked_mic_recovers() {
        let pc = FakePcState::new();
        pc.lock().unwrap().picked = Some(HEADSET.into());
        let clock = FakeClock::new();
        let cap = make_capture(&pc, &clock);
        assert_eq!(pc.lock().unwrap().recorded(), sorted(&[SPEAKERS, HEADSET]));

        let name = pc.lock().unwrap().unplug(HEADSET).unwrap();
        cap.check_streams();
        assert_eq!(pc.lock().unwrap().recorded(), sorted(&[SPEAKERS, DESK]));

        pc.lock().unwrap().microphones.push((HEADSET.into(), name));
        cap.check_streams();
        assert_eq!(pc.lock().unwrap().recorded(), sorted(&[SPEAKERS, HEADSET]));

        pc.lock().unwrap().unplug(HEADSET);
        pc.lock().unwrap().unplug(DESK);
        for _ in 0..10 {
            cap.check_streams();
        }
        assert_eq!(pc.lock().unwrap().recorded(), vec![SPEAKERS]);
        cap.stop();
    }

    #[test]
    fn output_switch_requires_two_polls_and_stall_reconnects_with_warning() {
        let pc = FakePcState::new();
        {
            let mut g = pc.lock().unwrap();
            g.loudspeakers = vec![SPEAKERS.into()];
            g.playing = vec![SPEAKERS.into()];
        }
        let clock = FakeClock::new();
        let cap = make_capture(&pc, &clock);
        assert_eq!(cap.output_name().as_deref(), Some(SPEAKERS));

        // New headset starts playing: first poll records candidate only.
        {
            let mut g = pc.lock().unwrap();
            g.loudspeakers = vec![SPEAKERS.into(), HEADPHONES.into()];
            g.playing = vec![HEADPHONES.into()];
        }
        cap.check_streams();
        assert_eq!(cap.output_name().as_deref(), Some(SPEAKERS));
        // Second poll confirms switch.
        cap.check_streams();
        assert_eq!(cap.output_name().as_deref(), Some(HEADPHONES));
        assert_eq!(pc.lock().unwrap().recorded(), sorted(&[HEADPHONES, DESK]));

        // Simulate 6s loopback stall while meter shows audible peak > 0.01.
        clock.advance(6.0);
        pc.lock().unwrap().peaks.insert(HEADPHONES.into(), 0.25);
        cap.check_streams();
        assert_eq!(
            cap.warning().as_deref(),
            Some("The sound from Headset (Contoso 40) stopped coming through, so Skryb reconnected to it.")
        );
        cap.stop();
    }

    #[test]
    fn record_microphone_false_never_opens_a_microphone_and_never_warns() {
        let pc = FakePcState::new();
        pc.lock().unwrap().record_mic = false;
        let clock = FakeClock::new();
        let cap = make_capture(&pc, &clock);
        cap.check_streams();
        assert_eq!(pc.lock().unwrap().recorded(), vec![SPEAKERS]);
        assert_eq!(cap.warning(), None);
        cap.stop();
    }

    #[test]
    fn device_property_reader_only_requests_friendly_name_pid_14() {
        struct SpyReader {
            asked: Mutex<Vec<u32>>,
            name: Option<String>,
        }
        impl DevicePropertyReader for SpyReader {
            fn get_friendly_name(&self, pid: u32) -> std::result::Result<String, String> {
                self.asked.lock().unwrap().push(pid);
                self.name.clone().ok_or_else(|| "Element not found".into())
            }
        }
        let named = SpyReader { asked: Mutex::new(Vec::new()), name: Some(SPEAKERS.into()) };
        let nameless = SpyReader { asked: Mutex::new(Vec::new()), name: None };
        assert_eq!(read_friendly_name_only(&named).as_deref(), Some(SPEAKERS));
        assert_eq!(read_friendly_name_only(&nameless), None);
        assert_eq!(*named.asked.lock().unwrap(), vec![14]);
        assert_eq!(*nameless.asked.lock().unwrap(), vec![14]);
    }

    #[test]
    fn busy_picked_mic_uses_default_without_interrupting_and_switches_when_free() {
        let pc = FakePcState::new();
        {
            let mut g = pc.lock().unwrap();
            g.picked = Some(HEADSET.into());
            g.refusals.insert(HEADSET.into(), CaptureError::DeviceInUse);
        }
        let clock = FakeClock::new();
        let cap = make_capture(&pc, &clock);
        assert_eq!(pc.lock().unwrap().recorded(), sorted(&[SPEAKERS, DESK]));
        assert_eq!(cap.warning(), None);

        let initial_streams = pc.lock().unwrap().active_streams.len();
        for _ in 0..50 {
            cap.check_streams();
        }
        assert_eq!(pc.lock().unwrap().active_streams.len(), initial_streams);

        pc.lock().unwrap().refusals.remove(HEADSET);
        cap.check_streams();
        assert_eq!(pc.lock().unwrap().recorded(), sorted(&[SPEAKERS, HEADSET]));
        cap.stop();
    }

    #[test]
    fn loudspeaker_temporarily_in_use_recovers_without_cutting_microphone() {
        let pc = FakePcState::new();
        let clock = FakeClock::new();
        let cap = make_capture(&pc, &clock);

        {
            let mut g = pc.lock().unwrap();
            g.end_streams_of(SPEAKERS);
            g.refusals.insert(SPEAKERS.into(), CaptureError::DeviceInUse);
        }
        for _ in 0..10 {
            cap.check_streams();
        }
        assert_eq!(pc.lock().unwrap().recorded(), vec![DESK]);

        pc.lock().unwrap().refusals.remove(SPEAKERS);
        cap.check_streams();
        assert_eq!(pc.lock().unwrap().recorded(), sorted(&[SPEAKERS, DESK]));
        cap.stop();
    }

    fn sorted(items: &[&str]) -> Vec<String> {
        let mut out: Vec<String> = items.iter().map(|s| (*s).to_owned()).collect();
        out.sort();
        out
    }
}
