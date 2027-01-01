//! The lines of a file or meeting that Qwen3-ASR will be asked for next. The engine writes eight of them at once, in
//! little more time than one takes.

use std::sync::atomic::{AtomicI32, Ordering};

use crate::qasr::{Begun, Engine};
use crate::qwen::audio_fingerprint;
use crate::{Result, Transcript, long_audio};

type Prompt = (Vec<i32>, Vec<i32>);
/// A line by its length, its sound and what the model is told about it.
pub(crate) type LineKey = (usize, u64);

pub(crate) fn line_key(samples: &[f32], prompt: &Prompt) -> LineKey {
    (samples.len(), audio_fingerprint(samples, prompt))
}

enum Fate {
    Waiting,
    /// The engine has it under this number.
    UnderWay(usize),
    /// The engine can't write it beside others.
    Alone,
    Written(Transcript),
}

struct Line {
    key: LineKey,
    samples: Vec<f32>,
    prompt: Prompt,
    language: Option<String>,
    fate: Fate,
}

#[derive(Default)]
pub(crate) struct Expected {
    lines: Vec<Line>,
    next_number: usize,
}

impl Expected {
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    pub fn has(&self, key: LineKey) -> bool {
        self.lines.iter().any(|line| line.key == key)
    }

    /// Lines that were expected before stay as far as they are. The engine finishes those that no longer are, for nobody.
    pub fn replace(&mut self, next: Vec<(&[f32], Prompt, Option<&str>)>) {
        let mut before = std::mem::take(&mut self.lines);
        for (samples, prompt, language) in next {
            let key = line_key(samples, &prompt);
            if self.has(key) {
                continue;
            }
            let line = match before.iter().position(|line| line.key == key) {
                Some(at) => before.swap_remove(at),
                None => Line {
                    key,
                    samples: samples.to_vec(),
                    prompt,
                    language: language.map(str::to_owned),
                    fate: Fate::Waiting,
                },
            };
            self.lines.push(line);
        }
    }

    /// The engine has lost what was under way.
    pub fn begin_anew(&mut self) {
        for line in &mut self.lines {
            if matches!(line.fate, Fate::UnderWay(_)) {
                line.fate = Fate::Waiting;
            }
        }
    }

    /// Goes on with all lines until the one of `key` is written. `None` when it has to be read by itself or `stop` is set.
    pub fn write(
        &mut self,
        engine: &mut Engine,
        key: LineKey,
        stop: &AtomicI32,
        finished: impl Fn(&Engine, String, Option<&str>) -> Transcript,
    ) -> Result<Option<Transcript>> {
        let written = self.write_on(engine, key, stop, finished);
        if written.is_err() {
            engine.free_lines();
            self.begin_anew();
        }
        written
    }

    fn write_on(
        &mut self,
        engine: &mut Engine,
        key: LineKey,
        stop: &AtomicI32,
        finished: impl Fn(&Engine, String, Option<&str>) -> Transcript,
    ) -> Result<Option<Transcript>> {
        loop {
            self.begin(engine, stop)?;
            match self.lines.iter().find(|line| line.key == key).map(|line| &line.fate) {
                Some(Fate::Written(done)) => return Ok(Some(done.clone())),
                Some(Fate::UnderWay(_)) => {}
                // All places can be taken by lines that nobody expects any more.
                Some(Fate::Waiting) if self.lines.len() > 1 && stop.load(Ordering::Acquire) == 0 => {}
                _ => return Ok(None),
            }
            let Some((number, text)) = engine.next_line(stop)? else { return Ok(None) };
            let ended =
                self.lines.iter_mut().find(|line| matches!(line.fate, Fate::UnderWay(under) if under == number));
            if let Some(line) = ended {
                line.fate = match text {
                    Some(text) => Fate::Written(finished(engine, text, line.language.as_deref())),
                    None => Fate::Alone,
                };
            }
        }
    }

    /// Hands the engine as many lines as it has places for. One alone gains nothing from it.
    fn begin(&mut self, engine: &mut Engine, stop: &AtomicI32) -> Result<()> {
        if self.lines.len() < 2 {
            return Ok(());
        }
        for line in self.lines.iter_mut().filter(|line| matches!(line.fate, Fate::Waiting)) {
            if stop.load(Ordering::Acquire) != 0 {
                break;
            }
            if long_audio::pieces(&line.samples).len() > 1 {
                line.fate = Fate::Alone;
                continue;
            }
            match engine.begin_line(self.next_number, &line.samples, &line.prompt.0, &line.prompt.1)? {
                Begun::Beside => {
                    line.fate = Fate::UnderWay(self.next_number);
                    self.next_number += 1;
                }
                Begun::Full => break,
                Begun::Alone => line.fate = Fate::Alone,
            }
        }
        Ok(())
    }
}
