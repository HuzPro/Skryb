//! What moves the pill: springs, the voice's loudness over time and the sweep across it.

const STIFFNESS: f64 = 380.0;
/// A little under critical, so the pill lands with one small bounce.
pub const BOUNCY: f64 = 26.0;
/// Never overshoots: a bounce in opacity reads as a flicker.
pub const SMOOTH: f64 = 40.0;
const LONGEST_STEP: f64 = 1.0 / 240.0;

/// A damped spring chasing `target`.
#[derive(Clone, Copy, Debug)]
pub struct Spring {
    pub value: f64,
    pub target: f64,
    velocity: f64,
    damping: f64,
}

impl Spring {
    pub fn new(value: f64, damping: f64) -> Self {
        Spring { value, target: value, velocity: 0.0, damping }
    }

    pub fn step(&mut self, seconds: f64) {
        let steps = (seconds / LONGEST_STEP).ceil().max(1.0);
        let step = seconds / steps;
        for _ in 0..steps as u32 {
            let pull = STIFFNESS * (self.target - self.value);
            self.velocity += (pull - self.damping * self.velocity) * step;
            self.value += self.velocity * step;
        }
        if self.is_within(AT_REST) {
            self.finish();
        }
    }

    /// Be there at once.
    pub fn finish(&mut self) {
        (self.value, self.velocity) = (self.target, 0.0);
    }

    pub fn is_at_rest(&self) -> bool {
        self.is_within(0.0)
    }

    fn is_within(&self, distance: f64) -> bool {
        (self.target - self.value).abs() <= distance && self.velocity.abs() <= distance * 20.0
    }
}

/// Far less than any pixel or shade shows, so stopping there can't be seen.
const AT_REST: f64 = 0.0002;

const FLOOR_START_DB: f64 = -60.0;
const FLOOR_LOWEST_DB: f64 = -75.0;
const FLOOR_RISE_DB_PER_SECOND: f64 = 2.0;
const GATE_ABOVE_FLOOR_DB: f64 = 8.0;
const PEAK_START_DB: f64 = -30.0;
const PEAK_FALL_DB_PER_SECOND: f64 = 4.0;
const SMALLEST_SPAN_DB: f64 = 18.0;
const LEVEL_CURVE: f64 = 0.85;

/// Microphone loudness as 0 to 1 between the room's noise floor and the speaker's recent peak,
/// in decibels. The floor drops at once to anything quieter and creeps up, so pauses between
/// words keep measuring the room; the peak jumps up and falls slowly, so a cough doesn't
/// flatten the next sentence.
struct VoiceLevel {
    floor: f64,
    peak: f64,
}

impl VoiceLevel {
    fn new() -> Self {
        VoiceLevel { floor: FLOOR_START_DB, peak: PEAK_START_DB }
    }

    fn update(&mut self, rms: f64, seconds: f64) -> f64 {
        let rms = if rms.is_finite() { rms } else { 0.0 };
        let db = 20.0 * rms.max(1e-7).log10();
        let seconds = seconds.max(0.0);
        self.floor = db.min(self.floor + FLOOR_RISE_DB_PER_SECOND * seconds).max(FLOOR_LOWEST_DB);
        self.peak = db.max(self.peak - PEAK_FALL_DB_PER_SECOND * seconds);
        let gate = self.floor + GATE_ABOVE_FLOOR_DB;
        let top = self.peak.max(gate + SMALLEST_SPAN_DB);
        ((db - gate) / (top - gate)).clamp(0.0, 1.0).powf(LEVEL_CURVE)
    }
}

const SLICE_SECONDS: f64 = 0.075;
/// Two more than the bars on show: one sliding in on the right, one fading out on the left.
pub const SLICES: usize = 13;
pub type Levels = [f64; SLICES];

/// The voice over the last slices of time, oldest first. The newest is still filling, and the
/// row slides left all the time, so a bar never jumps between slots.
pub struct VoiceHistory {
    voice: VoiceLevel,
    levels: Levels,
    age: f64,
}

impl VoiceHistory {
    pub fn new() -> Self {
        VoiceHistory { voice: VoiceLevel::new(), levels: [0.0; SLICES], age: 0.0 }
    }

    /// Flat bars for a new recording; the learnt loudness stays.
    pub fn clear(&mut self) {
        self.levels = [0.0; SLICES];
        self.age = 0.0;
    }

    pub fn update(&mut self, rms: f64, seconds: f64) {
        let level = self.voice.update(rms, seconds);
        self.age += seconds.max(0.0);
        while self.age >= SLICE_SECONDS {
            self.age -= SLICE_SECONDS;
            self.levels.rotate_left(1);
            self.levels[SLICES - 1] = 0.0;
        }
        let newest = &mut self.levels[SLICES - 1];
        *newest = newest.max(level);
    }

    pub fn levels(&self) -> Levels {
        self.levels
    }

    /// How far the row has slid towards the next slot, 0 to 1.
    pub fn scroll(&self) -> f64 {
        self.age / SLICE_SECONDS
    }
}

const SWEEP_SECONDS: f64 = 0.9;

/// Where the band is `seconds` into transcribing: 0 to 1, easing in and out of each pass.
pub fn shimmer_position(seconds: f64) -> f64 {
    let t = (seconds.max(0.0) / SWEEP_SECONDS) % 1.0;
    t * t * (3.0 - 2.0 * t)
}
