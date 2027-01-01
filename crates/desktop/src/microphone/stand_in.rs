//! A recording played as the microphone, for trying Skryb where there is none, such as in a virtual machine.
//!
//! It is `stand-in.f32` beside the program: 16 kHz mono 32-bit float samples. Silence follows it.
//! An optional `stand-in-mic.json` beside the program can pick another `.f32` file or a fault mode
//! (`normal`, `missing`, `in_use`, `unsupported_format`, `silent`, `muted`, `dropout_then_resume`,
//! `stops_halfway`, `no_sound_ever`) for VM testing of microphone trouble paths.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use skryb_place::Place;
use windows::Win32::Foundation::E_FAIL;
use windows::Win32::Media::Audio::{AUDCLNT_E_DEVICE_IN_USE, AUDCLNT_E_UNSUPPORTED_FORMAT, IMMDeviceEnumerator};
use windows::core::Result as WindowsResult;

use super::resample::SAMPLE_RATE;
use crate::win::Event;

const PACKET: Duration = Duration::from_millis(10);
const ONE_SECOND: usize = SAMPLE_RATE as usize;
const DROPOUT_END: usize = ONE_SECOND + 7 * ONE_SECOND;

#[derive(Clone, Debug, Default)]
struct StandInConfig {
    mode: String,
    audio_file: Option<String>,
    seq: u64,
}

fn read_config() -> StandInConfig {
    let path = Place::here().beside("stand-in-mic.json");
    let Ok(raw) = std::fs::read_to_string(path) else {
        return StandInConfig::default();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return StandInConfig::default();
    };
    StandInConfig {
        mode: val.get("mode").and_then(|v| v.as_str()).unwrap_or("normal").to_owned(),
        audio_file: val.get("audio_file").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(str::to_owned),
        seq: val.get("seq").and_then(|v| v.as_u64()).unwrap_or(0),
    }
}

pub(super) fn stand_in_is_muted() -> bool {
    read_config().mode == "muted"
}

pub(super) struct Device {
    pub(super) endpoint: String,
}

impl Device {
    pub(super) fn find(_: &IMMDeviceEnumerator, _: Option<&str>) -> WindowsResult<Self> {
        let cfg = read_config();
        if cfg.mode == "missing" {
            return Err(E_FAIL.into());
        }
        Ok(Self { endpoint: format!("stand-in-{}-{}", cfg.mode, cfg.seq) })
    }
}

pub(super) struct Stream {
    pub(super) ready: Arc<Event>,
    pub(super) rate: u32,
    mode: String,
    samples: Vec<f32>,
    given: usize,
    started: Instant,
    is_over: Arc<AtomicBool>,
}

impl Stream {
    pub(super) fn open(_: &Device) -> WindowsResult<Self> {
        let cfg = read_config();
        if cfg.mode == "in_use" {
            return Err(AUDCLNT_E_DEVICE_IN_USE.into());
        }
        if cfg.mode == "unsupported_format" {
            return Err(AUDCLNT_E_UNSUPPORTED_FORMAT.into());
        }
        let audio_path = match cfg.audio_file {
            Some(ref custom) => {
                let p = PathBuf::from(custom);
                if p.is_absolute() { p } else { Place::here().beside(custom) }
            }
            None => Place::here().beside("stand-in.f32"),
        };
        let bytes = std::fs::read(audio_path).unwrap_or_default();
        let samples = bytes.chunks_exact(4).map(|four| f32::from_le_bytes([four[0], four[1], four[2], four[3]]));
        Ok(Self {
            ready: Arc::new(Event::new()?),
            rate: SAMPLE_RATE,
            mode: if cfg.mode.is_empty() { "normal".into() } else { cfg.mode },
            samples: samples.collect(),
            given: 0,
            started: Instant::now(),
            is_over: Arc::default(),
        })
    }

    pub(super) fn start(&mut self) -> WindowsResult<()> {
        (self.given, self.started, self.is_over) = (0, Instant::now(), Arc::default());
        let (telling, stopping) = (Arc::clone(&self.ready), Arc::clone(&self.is_over));
        std::thread::spawn(move || {
            while !stopping.load(Ordering::Relaxed) {
                std::thread::sleep(PACKET);
                telling.set();
            }
        });
        Ok(())
    }

    pub(super) fn pause(&mut self) -> WindowsResult<()> {
        self.is_over.store(true, Ordering::Relaxed);
        Ok(())
    }

    pub(super) fn read(&mut self, mut heard: impl FnMut(&[f32])) -> WindowsResult<()> {
        if self.mode == "no_sound_ever" {
            return Ok(());
        }
        let due = (self.started.elapsed().as_secs_f64() * f64::from(self.rate)) as usize;
        if due <= self.given {
            return Ok(());
        }
        let want = due - self.given;
        match self.mode.as_str() {
            "silent" | "muted" => {
                self.given = due;
                heard(&vec![0.0; want]);
            }
            "stops_halfway" => {
                if self.given >= ONE_SECOND {
                    return Err(E_FAIL.into());
                }
                let take_end = due.min(ONE_SECOND);
                let mut packet: Vec<f32> =
                    self.samples.iter().skip(self.given).take(take_end - self.given).copied().collect();
                packet.resize(take_end - self.given, 1e-4);
                self.given = take_end;
                if !packet.is_empty() {
                    heard(&packet);
                }
                if due > ONE_SECOND {
                    return Err(E_FAIL.into());
                }
            }
            "dropout_then_resume" => {
                let mut packet = Vec::with_capacity(want);
                for idx in self.given..due {
                    let s = if idx < ONE_SECOND {
                        self.samples.get(idx).copied().unwrap_or(1e-4)
                    } else if idx < DROPOUT_END {
                        0.0
                    } else {
                        self.samples.get(idx - DROPOUT_END).copied().unwrap_or(1e-4)
                    };
                    packet.push(s);
                }
                self.given = due;
                if !packet.is_empty() {
                    heard(&packet);
                }
            }
            _ => {
                let mut packet: Vec<f32> = self.samples.iter().skip(self.given).take(want).copied().collect();
                packet.resize(want, 1e-4);
                self.given = due;
                if !packet.is_empty() {
                    heard(&packet);
                }
            }
        }
        Ok(())
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let _ = self.pause();
    }
}
