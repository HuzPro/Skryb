//! The level shown beside a microphone while someone picks one.

use super::capture::{Listener, Microphone, Purpose, loudness};
use super::trouble::MicrophoneError;

const METER_FLOOR_DB: f64 = -60.0;
/// The bar moves about 43 times a second.
const BLOCK: usize = 372;

/// Reports how loud a microphone is, from 0 to 1, for as long as it lives.
pub struct LevelMeter {
    microphone: Microphone,
}

impl LevelMeter {
    /// Listens to the microphone called `name` and no other. Unless `keeps_sound`, nothing stays of what it hears.
    pub fn start(
        name: &str,
        keeps_sound: bool,
        mut on_level: impl FnMut(f64) + Send + 'static,
    ) -> Result<Self, MicrophoneError> {
        let microphone = Microphone::made_for(Purpose { block: BLOCK, keeps_sound, takes_another: false })?;
        let listener = Listener {
            on_sound: Box::new(|| {}),
            on_frame: Box::new(move |block| on_level(on_scale(loudness(block)))),
        };
        microphone.start(&[], name, Some(listener))?;
        Ok(Self { microphone })
    }

    /// Everything it heard, if it was to keep that.
    pub fn finish(self) -> Vec<f32> {
        self.microphone.stop(false).unwrap_or_default()
    }
}

/// A root mean square on a decibel scale from 0 (-60 dB or quieter) to 1 (full scale).
pub fn on_scale(rms: f32) -> f64 {
    if !rms.is_finite() || rms <= 0.0 {
        return 0.0;
    }
    (1.0 - 20.0 * f64::from(rms).log10() / METER_FLOOR_DB).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "stand-in")]
    #[test]
    fn a_meter_keeps_nothing_of_what_it_hears_a_take_keeps_all_and_neither_opens_another_microphone() {
        for keeps_sound in [false, true] {
            let (tell, levels) = std::sync::mpsc::channel();
            let on_level = move |level| {
                let _ = tell.send(level);
            };
            let meter = LevelMeter::start("", keeps_sound, on_level).expect("it opens");
            for _ in 0..20 {
                levels.recv_timeout(std::time::Duration::from_secs(5)).expect("a level");
            }
            let kept = meter.finish().len();
            assert_eq!(kept >= 20 * BLOCK, keeps_sound, "{kept} samples kept");
        }
        let gone = LevelMeter::start("Unplugged USB Mic", false, |_| ()).err().expect("no other one will do");
        assert_eq!(gone.message, "This microphone isn't connected.");
    }

    #[test]
    fn a_level_lands_on_a_sixty_decibel_scale() {
        for (rms, expected) in [
            (1.0, 1.0),
            (0.1, 2.0 / 3.0),
            (0.001, 0.0),
            (0.0, 0.0),
            (-1.0, 0.0),
            (3.0, 1.0),
            (f32::NAN, 0.0),
            (f32::INFINITY, 0.0),
        ] {
            assert!((on_scale(rms) - expected).abs() < 1e-6, "{rms}");
        }
    }
}
