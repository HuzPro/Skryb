//! The Urdu model on the graphics card. When the card fails in a meeting, the processor writes the line once more and
//! all that follow.

use std::path::{Path, PathBuf};

use skryb_core::models::{HardwareKind, HardwareProfile};
use skryb_engine::dll_lookup::native_engine_dll;
use skryb_engine::native_whisper::{NativeWhisper, WhisperWeights};
use skryb_engine::qasr::Library;
use skryb_urdu::{NativeRomanUrduAsr, RomanUrduBackend, RomanUrduOn, UrduError, WhisperEngine, transcribe_in_windows};

use super::asr::MeetingUrduBackend;

type Load = Box<dyn Fn() -> Result<Box<dyn RomanUrduBackend>, String> + Send>;

struct OnTheCard(NativeWhisper);

impl WhisperEngine for OnTheCard {
    fn listen(&mut self, mel: &[f32]) -> skryb_urdu::Result<()> {
        self.0.listen(mel).map_err(|e| UrduError::Model(e.message))
    }

    fn read(&mut self, tokens: &[u32], start: usize, scores: &mut Vec<f32>) -> skryb_urdu::Result<()> {
        self.0.read(tokens, start, scores).map_err(|e| UrduError::Model(e.message))
    }
}

/// The model on this PC's card. `None` without a card for it, or with one that refuses it or has no room now beside
/// `resting`, the weights of a dictation model that comes back to the card when it is needed.
pub fn load(snapshot: &Path, hardware: &HardwareProfile, resting: Option<&Path>) -> Option<Box<dyn RomanUrduBackend>> {
    if !hardware.native_engine_supports() {
        return None;
    }
    let dll = native_engine_dll(hardware.kind == HardwareKind::Nvidia)?;
    match load_from(&dll, snapshot, resting) {
        Ok(reader) => Some(reader),
        Err(why) => {
            log::warn!("The Urdu model doesn't run on the graphics card, so the processor runs it. {why}");
            None
        }
    }
}

fn load_from(dll: &Path, snapshot: &Path, resting: Option<&Path>) -> Result<Box<dyn RomanUrduBackend>, String> {
    let library = Library::open(dll).map_err(|e| e.message)?;
    let reader = RomanUrduOn::load(snapshot, |file| {
        let models = [Some(file.path.as_path()), resting].into_iter().flatten().collect::<Vec<_>>();
        if !library.has_room_for_files(&models) {
            return Err(UrduError::Model("The card has too little free memory.".to_owned()));
        }
        let weights = WhisperWeights {
            file: &file.path,
            tensors: &file.tensors,
            encoder_layers: file.config.encoder_layers,
            decoder_layers: file.config.decoder_layers,
            vocabulary: file.config.vocab_size,
        };
        NativeWhisper::load(library, &weights).map(OnTheCard).map_err(|e| UrduError::Model(e.message))
    });
    Ok(Box::new(reader.map_err(|e| skryb_core::in_words(&e))?))
}

pub struct CardThenProcessor {
    reader: Box<dyn RomanUrduBackend>,
    /// Loads the model on the processor. `None` once it runs there.
    processor: Option<Load>,
    news: Option<String>,
}

impl CardThenProcessor {
    pub fn new(card: Box<dyn RomanUrduBackend>, snapshot: PathBuf) -> Self {
        Self::with_processor(
            card,
            Box::new(move || {
                let asr = NativeRomanUrduAsr::load(&snapshot).map_err(|e| skryb_core::in_words(&e))?;
                Ok(Box::new(asr))
            }),
        )
    }

    fn with_processor(card: Box<dyn RomanUrduBackend>, processor: Load) -> Self {
        Self { reader: card, processor: Some(processor), news: None }
    }

    fn read(&mut self, audio: &[f32]) -> Result<String, String> {
        transcribe_in_windows(audio, |window, _| self.reader.transcribe(window)).map_err(|e| skryb_core::in_words(&e))
    }
}

impl MeetingUrduBackend for CardThenProcessor {
    fn transcribe_urdu(&mut self, audio: &[f32]) -> Result<String, String> {
        let why = match self.read(audio) {
            Err(why) if self.processor.is_some() => why,
            written => return written,
        };
        log::warn!("The Urdu model failed on the graphics card, so the processor takes over. {why}");
        if let Some(load) = &self.processor {
            self.reader = load()?;
        }
        self.processor = None;
        self.news = Some(format!("Your graphics card couldn't run the Urdu model, so your processor took over. {why}"));
        self.read(audio)
    }

    fn take_news(&mut self) -> Option<String> {
        self.news.take()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// Writes how many samples it got, `good` times.
    struct Reader {
        good: usize,
        name: &'static str,
    }

    impl RomanUrduBackend for Reader {
        fn transcribe(&mut self, samples: &[f32]) -> skryb_urdu::Result<String> {
            if self.good == 0 {
                return Err(UrduError::Model("The card stopped answering.".to_owned()));
            }
            self.good -= 1;
            Ok(format!("{} {}", self.name, samples.len()))
        }
    }

    #[test]
    fn the_processor_writes_the_line_the_card_failed_on_and_all_after_it() {
        let loads = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&loads);
        let mut urdu = CardThenProcessor::with_processor(
            Box::new(Reader { good: 1, name: "card" }),
            Box::new(move || {
                counted.fetch_add(1, Ordering::Relaxed);
                Ok(Box::new(Reader { good: 2, name: "processor" }))
            }),
        );

        assert_eq!(urdu.transcribe_urdu(&[0.1; 16_000]).unwrap(), "card 16000");
        assert_eq!(urdu.take_news(), None);
        assert_eq!(loads.load(Ordering::Relaxed), 0);

        assert_eq!(urdu.transcribe_urdu(&[0.1; 17_000]).unwrap(), "processor 17000");
        assert!(urdu.take_news().is_some_and(|news| news.contains("processor took over")));
        assert_eq!(urdu.transcribe_urdu(&[0.1; 18_000]).unwrap(), "processor 18000");
        assert_eq!(urdu.take_news(), None, "it is told once");
        assert!(urdu.transcribe_urdu(&[0.1; 18_000]).is_err(), "the processor's own errors are told as before");
        assert_eq!(loads.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn an_engine_without_the_urdu_model_leaves_it_to_the_processor() {
        let nowhere = crate::testing::home("urdu-on-card-nowhere");
        assert!(load_from(&nowhere.join("qasr.dll"), &nowhere, None).is_err());
    }

    fn samples(wav: &Path) -> Vec<f32> {
        let bytes = std::fs::read(wav).unwrap();
        let data = bytes.windows(4).position(|w| w == b"data").unwrap() + 8;
        bytes[data..].chunks_exact(2).map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0).collect()
    }

    /// `SKRYB_TEST_WAVS` is a folder of 16 kHz mono recordings of up to 30 s, or one of them. Says how many come out
    /// the same and never what was said.
    #[test]
    #[ignore = "needs the real Urdu model, a graphics card and recordings"]
    fn the_card_writes_what_the_processor_writes() {
        let models = PathBuf::from(std::env::var("APPDATA").unwrap()).join("Skryb").join("models");
        let snapshot = skryb_core::models::ROMAN_URDU.snapshot(&models).expect("the Urdu model is downloaded");
        let dll = native_engine_dll(std::env::var("SKRYB_TEST_CUDA").is_ok()).expect("the engine is built");
        let from = PathBuf::from(std::env::var("SKRYB_TEST_WAVS").unwrap());
        let mut wavs = if from.is_dir() {
            std::fs::read_dir(from).unwrap().map(|e| e.unwrap().path()).collect()
        } else {
            vec![from]
        };
        wavs.retain(|path| path.extension().is_some_and(|e| e == "wav"));
        wavs.sort();

        let started = std::time::Instant::now();
        let mut card = load_from(&dll, &snapshot, None).expect("the model loads on the card");
        eprintln!("load on the card: {:.2} s", started.elapsed().as_secs_f64());
        let started = std::time::Instant::now();
        let mut processor = NativeRomanUrduAsr::load(&snapshot).unwrap();
        eprintln!("load on the processor: {:.2} s", started.elapsed().as_secs_f64());

        let (mut same, mut seconds) = (0, [0.0; 2]);
        for wav in &wavs {
            let audio = samples(wav);
            let started = std::time::Instant::now();
            let on_card = card.transcribe(&audio).unwrap();
            seconds[0] += started.elapsed().as_secs_f64();
            let started = std::time::Instant::now();
            let on_processor = processor.transcribe(&audio).unwrap();
            seconds[1] += started.elapsed().as_secs_f64();
            same += usize::from(on_card == on_processor);
            if on_card != on_processor {
                let words = |text: &str| text.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
                let (a, b) = (words(&on_card), words(&on_processor));
                let apart = a.iter().zip(&b).filter(|(a, b)| a != b).count() + a.len().abs_diff(b.len());
                eprintln!("{} differs in {apart} of {} words", wav.file_name().unwrap().display(), b.len());
            }
        }
        let each = seconds.map(|s| s / wavs.len() as f64);
        eprintln!(
            "{same} of {} the same; {:.3} s each on the card, {:.3} s on the processor",
            wavs.len(),
            each[0],
            each[1]
        );
        assert!(same * 10 >= wavs.len() * 9);
    }
}
