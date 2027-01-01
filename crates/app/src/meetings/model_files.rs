//! Which models a meeting needs for its language and this computer, and what is still missing on disk.

use std::path::PathBuf;

#[cfg(test)]
use serde_json::Value;
use skryb_core::models::{
    DIARIZER, EngineDescriptor, HardwareProfile, MeetingModels as CoreMeetingModels, Model, SMALL_DIARIZER,
    diarizer_for as core_diarizer_for,
};
#[cfg(test)]
use skryb_core::models::{LARGEST_MODEL, ROMAN_URDU};

/// The diarizer file for this PC: full on GPU/NPU/unprobed, small (107 MB) on AVX2+ CPU, None on pre-AVX2 CPU.
pub fn diarizer_for(hardware: Option<&HardwareProfile>, has_cpu_diarizer: bool) -> Option<&'static Model> {
    core_diarizer_for(hardware, has_cpu_diarizer)
}

/// Owned snapshot of meeting model requirements for a given language, dictation model, hardware profile, and disk state.
#[derive(Clone, Debug)]
pub struct MeetingModelFiles {
    pub language: String,
    pub dictation_model: String,
    pub hardware: Option<HardwareProfile>,
    pub has_cpu_diarizer: bool,
    pub models_dir: PathBuf,
    pub descriptors: Vec<EngineDescriptor>,
}

impl MeetingModelFiles {
    pub fn new(
        language: impl Into<String>,
        dictation_model: impl Into<String>,
        hardware: Option<HardwareProfile>,
        has_cpu_diarizer: bool,
        models_dir: PathBuf,
        descriptors: Vec<EngineDescriptor>,
    ) -> Self {
        Self {
            language: language.into(),
            dictation_model: dictation_model.into(),
            hardware,
            has_cpu_diarizer,
            models_dir,
            descriptors,
        }
    }

    fn as_core(&self) -> CoreMeetingModels<'_> {
        CoreMeetingModels {
            language: &self.language,
            dictation_model: &self.dictation_model,
            hardware: self.hardware.as_ref(),
            has_cpu_diarizer: self.has_cpu_diarizer,
            models_dir: &self.models_dir,
            descriptors: &self.descriptors,
        }
    }

    /// Which speech-to-text model writes the lines down for `language` (defaults to `self.language`), optionally
    /// pretending `without` isn't installed.
    pub fn asr_model(&self, language: Option<&str>, dictation_override: &str, without: &str) -> &'static str {
        let lang = language.unwrap_or(&self.language);
        self.as_core().asr_model(lang, dictation_override, without)
    }

    /// Diarizer model for this PC, or `None` on pre-AVX2 CPUs where speaker separation isn't available.
    pub fn diarizer(&self) -> Option<&'static Model> {
        diarizer_for(self.hardware.as_ref(), self.has_cpu_diarizer)
    }

    /// Snapshot directory for the installed diarizer (full or small), if on disk.
    pub fn diarizer_snapshot(&self) -> Option<PathBuf> {
        if let Some(model) = self.diarizer()
            && let Some(snap) = model.snapshot(&self.models_dir)
        {
            return Some(snap);
        }
        DIARIZER.snapshot(&self.models_dir).or_else(|| SMALL_DIARIZER.snapshot(&self.models_dir))
    }

    /// Model names required for a meeting in `language` (defaults to `self.language`).
    #[cfg(test)]
    pub fn needed(&self, language: Option<&str>) -> Vec<&'static str> {
        let lang = language.unwrap_or(&self.language);
        let mut list = Vec::new();
        if let Some(diarizer) = self.diarizer() {
            list.push(diarizer.name);
        }
        list.push(self.asr_model(Some(lang), "", ""));
        if matches!(lang, "ur" | "auto") {
            list.push(ROMAN_URDU.name);
        }
        list
    }

    /// Display labels of models still missing on disk for `language` (defaults to `self.language`).
    pub fn missing(&self, language: Option<&str>) -> Vec<&'static str> {
        self.as_core().missing(language)
    }

    /// Whether every required model for `language` is installed on disk.
    #[cfg(test)]
    pub fn ready(&self, language: Option<&str>) -> bool {
        self.missing(language).is_empty()
    }

    /// Whether deleting `name` would force a meeting to download another speech-to-text model.
    #[cfg(test)]
    pub fn needs(&self, name: &str) -> bool {
        self.as_core().needs(name)
    }

    /// Models to download when the user clicks Download on the Meetings page (including Arabic upgrade offer).
    #[cfg(test)]
    pub fn models_to_download(&self) -> Vec<&'static Model> {
        self.as_core().models_to_download()
    }

    /// `(models_ready, model_views)` matching `MeetingOverview` JSON shape (including `BETTER_IN_ARABIC` upgrade offer).
    #[cfg(test)]
    pub fn overview(&self, download_of: impl Fn(&str) -> Value) -> (bool, Vec<Value>) {
        self.as_core().overview(download_of)
    }

    /// Whether an Arabic meeting currently uses Qwen3-ASR and can be offered a better Cohere model.
    #[cfg(test)]
    pub fn upgrade_offer(&self) -> Option<&'static str> {
        if self.language != "ar" || self.asr_model(Some("ar"), "", "") != LARGEST_MODEL {
            return None;
        }
        let (_, views) = self.overview(|_| Value::Null);
        views.iter().find_map(|view| {
            let desc = view.get("description").and_then(Value::as_str)?;
            if desc.contains("fewer mistakes in Arabic meetings") {
                let name = view.get("name").and_then(Value::as_str)?;
                Model::find_any(name).map(|m| m.name)
            } else {
                None
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use skryb_core::models::{
        COHERE, COHERE_NANO, DIARIZER, HardwareKind, JAIS_ASR, LARGEST_MODEL, ROMAN_URDU, SMALL_DIARIZER,
        descriptors_for,
    };

    use crate::testing::install_stub;

    const EXPECTED_ARABIC_OFFER: &str =
        "In our tests it made a quarter fewer mistakes in Arabic meetings than Qwen3-ASR.";

    use super::*;

    fn amd_hw() -> HardwareProfile {
        HardwareProfile {
            kind: HardwareKind::Amd,
            device_name: "Radeon RX 9060 XT".into(),
            gfx_arch: Some("gfx1200".into()),
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        }
    }

    fn cpu_hw() -> HardwareProfile {
        HardwareProfile {
            kind: HardwareKind::Cpu,
            device_name: "CPU".into(),
            gfx_arch: None,
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        }
    }

    fn npu_hw() -> HardwareProfile {
        HardwareProfile {
            kind: HardwareKind::Cpu,
            device_name: "CPU".into(),
            gfx_arch: None,
            npu: Some("Intel AI Boost".into()),
            has_npu: true,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        }
    }

    fn all_descriptors() -> Vec<EngineDescriptor> {
        descriptors_for(&crate::ENGINES)
    }

    #[test]
    fn diarizer_selection_follows_hardware_and_avx2_capability() {
        assert_eq!(diarizer_for(None, true).map(|m| m.name), Some(DIARIZER.name));
        assert_eq!(diarizer_for(Some(&amd_hw()), false).map(|m| m.name), Some(DIARIZER.name));
        assert_eq!(diarizer_for(Some(&npu_hw()), false).map(|m| m.name), Some(DIARIZER.name));
        assert_eq!(diarizer_for(Some(&cpu_hw()), true).map(|m| m.name), Some(SMALL_DIARIZER.name));
        assert_eq!(diarizer_for(Some(&cpu_hw()), false).map(|m| m.name), None);
    }

    #[test]
    fn shares_cohere_dictation_model_when_installed() {
        let dir = crate::testing::home("mf-share-cohere");
        install_stub(&dir, COHERE);
        install_stub(&dir, LARGEST_MODEL);
        let files = MeetingModelFiles::new("en", COHERE, Some(amd_hw()), true, dir.clone(), all_descriptors());
        assert_eq!(files.asr_model(None, "", ""), COHERE);

        // With Parakeet as dictation model, English falls back to Qwen3-ASR first on the installed ladder.
        let files_qwen =
            MeetingModelFiles::new("en", "parakeet-ultra", Some(amd_hw()), true, dir.clone(), all_descriptors());
        assert_eq!(files_qwen.asr_model(None, "", ""), LARGEST_MODEL);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn arabic_ladder_prefers_cohere_and_offers_upgrade_over_qwen() {
        let dir = crate::testing::home("mf-ar-upgrade");
        install_stub(&dir, DIARIZER.name);
        install_stub(&dir, LARGEST_MODEL);

        let files = MeetingModelFiles::new("ar", LARGEST_MODEL, Some(amd_hw()), true, dir.clone(), all_descriptors());
        assert_eq!(files.asr_model(Some("ar"), "", ""), LARGEST_MODEL);
        assert!(files.ready(Some("ar")));
        let offer = files.upgrade_offer();
        assert!(matches!(offer, Some(COHERE | COHERE_NANO)), "expected Cohere upgrade offer, got {offer:?}");

        let (ready, views) = files.overview(|_| Value::Null);
        assert!(ready);
        let offered_view = views.iter().find(|v| v["name"].as_str() == offer).expect("upgrade offer view");
        assert_eq!(offered_view["description"].as_str(), Some(EXPECTED_ARABIC_OFFER));

        // Download action picks the offered Arabic upgrade when required models are already present.
        let to_dl: Vec<&str> = files.models_to_download().into_iter().map(|m| m.name).collect();
        assert_eq!(to_dl, vec![offer.unwrap()]);

        // Once Jais-ASR is installed, Arabic ladder picks Jais-ASR over Qwen3-ASR.
        install_stub(&dir, JAIS_ASR);
        assert_eq!(files.asr_model(Some("ar"), "", ""), JAIS_ASR);

        // Once Cohere Nano is installed, Arabic ladder picks Cohere Nano over Jais-ASR.
        install_stub(&dir, COHERE_NANO);
        assert_eq!(files.asr_model(Some("ar"), "", ""), COHERE_NANO);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn urdu_and_auto_require_roman_urdu_and_pre_avx2_skips_diarizer() {
        let dir = crate::testing::home("mf-ur-preavx2");
        install_stub(&dir, COHERE_NANO);

        let files = MeetingModelFiles::new("ur", COHERE_NANO, Some(cpu_hw()), false, dir.clone(), all_descriptors());
        assert_eq!(files.diarizer().map(|m| m.name), None);
        assert_eq!(files.needed(Some("ur")), vec![COHERE_NANO, ROMAN_URDU.name]);
        assert_eq!(files.needed(Some("auto")), vec![COHERE_NANO, ROMAN_URDU.name]);
        assert_eq!(files.needed(Some("en")), vec![COHERE_NANO]);
        assert!(!files.ready(Some("ur")));
        assert!(files.ready(Some("en")));

        install_stub(&dir, ROMAN_URDU.name);
        assert!(files.ready(Some("ur")));
        assert!(files.needs(COHERE_NANO));
        install_stub(&dir, LARGEST_MODEL);
        assert!(!files.needs(COHERE_NANO));

        let _ = fs::remove_dir_all(dir);
    }
}
