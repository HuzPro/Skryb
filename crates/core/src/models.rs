//! The speech models, what is on this PC of them, and which engine runs one here.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{Value, json};
use windows::Win32::Globalization::{GetUserDefaultLocaleName, GetUserPreferredUILanguages, MUI_LANGUAGE_NAME};
use windows::core::PWSTR;

use crate::config::Data;
use crate::names::named;
use crate::settings::{LANGUAGES, OFFERED_LANGUAGES, Settings, TranscriptionMode};

pub const DEFAULT_MODEL: &str = "parakeet-ultra";
pub const SMALLEST_MODEL: &str = "phonon-2.5-english";
pub const LARGEST_MODEL: &str = "qwen3-asr-1.7b";
pub const COHERE: &str = "cohere-transcribe-2.0";
pub const COHERE_NANO: &str = "cohere-transcribe-2.0-nano";
pub const JAIS_ASR: &str = "jais-asr";
pub const NEMOTRON_STREAMING: &str = "nemotron-speech-streaming-en-0.6b";

/// The 14 offered dictation language codes, matching the Model page.
pub const OFFERED_LANGUAGE_CODES: [&str; 14] =
    ["en", "ar", "zh", "nl", "fr", "de", "el", "it", "ja", "ko", "pl", "pt", "es", "vi"];

/// Of Parakeet Ultra's 25 languages, the 16 that no other model in the catalog knows.
pub const ONLY_ULTRA_KNOWS: [&str; 16] =
    ["bg", "hr", "cs", "da", "et", "fi", "hu", "lv", "lt", "mt", "ro", "ru", "sk", "sl", "sv", "uk"];

const BETTER_IN_ARABIC: &str = "In our tests it made a quarter fewer mistakes in Arabic meetings than Qwen3-ASR.";

named! {
    pub enum Engine {
        NanoParakeet = "nano_parakeet",
        NemotronStreaming = "nemotron_streaming",
        NativeQwen3Asr = "native_qwen3_asr",
        OpenvinoParakeet = "openvino_parakeet",
        NativeParakeet = "native_parakeet",
        Qwen3Asr = "qwen3_asr",
        OpenvinoQwen3Asr = "openvino_qwen3_asr",
        NativeJaisAsr = "native_jais_asr",
        OpenvinoJaisAsr = "openvino_jais_asr",
        CpuParakeet = "cpu_parakeet",
        CpuQwen3Asr = "cpu_qwen3_asr",
        NativeCohere = "native_cohere",
        CpuCohere = "cpu_cohere",
        OpenvinoCohere = "openvino_cohere",
    }
}

named! {
    pub enum HardwareKind { Nvidia = "nvidia_cuda", Amd = "amd_rocm", Cpu = "cpu" }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hardware {
    pub kind: HardwareKind,
    pub device_name: String,
    /// The card's architecture, such as `gfx1200`.
    pub gfx_arch: Option<String>,
}

/// Full probed hardware description including Intel NPU presence and GPU driver problems.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareProfile {
    pub kind: HardwareKind,
    pub device_name: String,
    pub gfx_arch: Option<String>,
    /// PCI device ID of a tuned Intel NPU, such as `"FD3E"`.
    pub npu: Option<String>,
    /// Whether this PC has any Intel NPU (tuned or untuned).
    pub has_npu: bool,
    /// Why this PC's graphics card is not in use, when trying it crashed or hung.
    pub problem: Option<String>,
    pub hip_runtime: Option<String>,
    pub hip_device: Option<String>,
}

impl From<Hardware> for HardwareProfile {
    fn from(hardware: Hardware) -> Self {
        Self {
            kind: hardware.kind,
            device_name: hardware.device_name,
            gfx_arch: hardware.gfx_arch,
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        }
    }
}

impl From<&Hardware> for HardwareProfile {
    fn from(hardware: &Hardware) -> Self {
        Self::from(hardware.clone())
    }
}

impl HardwareProfile {
    pub fn from_config(data: &Data) -> Option<Self> {
        let kind = HardwareKind::from_name(data.text("hardware.probe.kind")?)?;
        let npu = data.text("hardware.probe.npu").filter(|v| !v.is_empty()).map(str::to_owned);
        let has_npu = npu.is_some() || data.is_on("hardware.probe.has_npu");
        Some(Self {
            kind,
            device_name: data.text("hardware.probe.device_name").unwrap_or_default().to_owned(),
            gfx_arch: data.text("hardware.probe.gfx_arch").filter(|v| !v.is_empty()).map(str::to_owned),
            npu,
            has_npu,
            problem: data.text("hardware.probe.problem").filter(|v| !v.is_empty()).map(str::to_owned),
            hip_runtime: data.text("hardware.probe.hip_runtime").filter(|v| !v.is_empty()).map(str::to_owned),
            hip_device: data.text("hardware.probe.hip_device").filter(|v| !v.is_empty()).map(str::to_owned),
        })
    }

    pub fn to_hardware(&self) -> Hardware {
        Hardware { kind: self.kind, device_name: self.device_name.clone(), gfx_arch: self.gfx_arch.clone() }
    }

    /// Whether the compiled native GPU kernels support this card's architecture.
    pub fn native_engine_supports(&self) -> bool {
        self.kind != HardwareKind::Cpu && is_native_gpu_arch(self.gfx_arch.as_deref())
    }
}

/// Capabilities and availability of one engine backend on this PC.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineDescriptor {
    pub id: Engine,
    pub label: &'static str,
    pub supported_hardware: &'static [HardwareKind],
    pub base_priority: u8,
    pub supports_streaming: bool,
    pub streaming_only: bool,
    pub requires_torch: bool,
    pub supported_gfx: &'static [&'static str],
    pub needs_npu: bool,
    pub available: bool,
    pub comes_along: bool,
    pub last_resort: bool,
}

/// The graphics architectures Skryb's own engines are compiled for.
pub const NATIVE_ARCHS: [&str; 24] = [
    "gfx1010", "gfx1012", "gfx1030", "gfx1031", "gfx1032", "gfx1034", "gfx1035", "gfx1100", "gfx1101", "gfx1102",
    "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1200", "gfx1201", "sm_61", "sm_75", "sm_86", "sm_87",
    "sm_89", "sm_120", "sm_121",
];

const ALL_HARDWARE: [HardwareKind; 3] = [HardwareKind::Nvidia, HardwareKind::Amd, HardwareKind::Cpu];
const GPU_HARDWARE: [HardwareKind; 2] = [HardwareKind::Amd, HardwareKind::Nvidia];
const CPU_HARDWARE: [HardwareKind; 1] = [HardwareKind::Cpu];

pub fn base_arch(gfx_arch: Option<&str>) -> String {
    // The driver reports feature flags after the name: "gfx90a:sramecc+:xnack-".
    gfx_arch.unwrap_or_default().split(':').next().unwrap_or_default().trim().to_ascii_lowercase()
}

pub fn is_native_gpu_arch(gfx_arch: Option<&str>) -> bool {
    let arch = base_arch(gfx_arch);
    !arch.is_empty() && NATIVE_ARCHS.contains(&arch.as_str())
}

pub struct Model {
    pub name: &'static str,
    /// The name people read.
    pub label: &'static str,
    pub size_mb: u32,
    /// Packed weights created alongside the snapshot once downloaded, in MB.
    pub packed_mb: u32,
    pub description: &'static str,
    pub repo: &'static str,
    /// The commit its files have to be of; empty for any.
    pub revision: &'static str,
    /// A single weight file to fetch from a repo that holds multiple forms.
    pub weights: &'static str,
    pub license_id: &'static str,
    pub license_url: &'static str,
    pub tier: Option<&'static str>,
    pub needs: Option<&'static str>,
    /// Languages dictation can be set to with this model; first is the fallback when switching models.
    pub languages: &'static [&'static str],
    /// Shown only to users who already have it downloaded or downloading.
    pub only_if_here: bool,
    pub needs_pytorch: bool,
    compatible_engines: &'static [Engine],
    engine_priorities: &'static [(Engine, u8)],
    npu_engine_priorities: &'static [(Engine, u8)],
    other_npu_engine_priorities: &'static [(Engine, u8)],
}

const PARAKEET_LANGUAGES: [&str; 9] = ["en", "nl", "fr", "de", "el", "it", "pl", "pt", "es"];
const QWEN_LANGUAGES: [&str; 3] = ["en", "ar", "hi"];
const ENGLISH_ONLY: [&str; 1] = ["en"];
const ARABIC_ONLY_LANG: [&str; 1] = ["ar"];

const COHERE_ENGINES: [Engine; 3] = [Engine::NativeCohere, Engine::CpuCohere, Engine::OpenvinoCohere];
const COHERE_PRIORITIES: [(Engine, u8); 3] =
    [(Engine::NativeCohere, 100), (Engine::CpuCohere, 95), (Engine::OpenvinoCohere, 50)];
const COHERE_NPU_PRIORITIES: [(Engine, u8); 1] = [(Engine::OpenvinoCohere, 110)];

/// All 7 dictation models, ordered so the most accurate model in a shared language comes last.
pub static MODELS: [Model; 7] = [
    Model {
        name: NEMOTRON_STREAMING,
        label: "Nemotron Streaming",
        size_mb: 2470,
        packed_mb: 0,
        description: "Writes while you talk. English only.",
        repo: "nvidia/nemotron-speech-streaming-en-0.6b",
        revision: "",
        weights: "nemotron-speech-streaming-en-0.6b.nemo",
        license_id: "",
        license_url: "",
        tier: None,
        needs: None,
        languages: &ENGLISH_ONLY,
        only_if_here: false,
        needs_pytorch: true,
        compatible_engines: &[Engine::NemotronStreaming],
        engine_priorities: &[(Engine::NemotronStreaming, 100)],
        npu_engine_priorities: &[],
        other_npu_engine_priorities: &[],
    },
    Model {
        name: SMALLEST_MODEL,
        label: "Phonon 2.5 English",
        size_mb: 164,
        packed_mb: 0,
        description: "Fast on any PC. English only.",
        repo: "FermionResearch/Phonon-2.5-English",
        revision: "da200358d638886bc96c758c672ad5568828b119",
        weights: "",
        license_id: "",
        license_url: "",
        tier: Some("Small"),
        needs: Some("under 1 GB of memory, and no graphics card"),
        languages: &ENGLISH_ONLY,
        only_if_here: false,
        needs_pytorch: false,
        compatible_engines: &[Engine::NativeParakeet, Engine::OpenvinoParakeet, Engine::CpuParakeet],
        engine_priorities: &[(Engine::NativeParakeet, 120), (Engine::CpuParakeet, 105), (Engine::OpenvinoParakeet, 90)],
        npu_engine_priorities: &[(Engine::OpenvinoParakeet, 110)],
        other_npu_engine_priorities: &[(Engine::OpenvinoParakeet, 102)],
    },
    Model {
        name: DEFAULT_MODEL,
        label: "Parakeet Ultra",
        size_mb: 1260,
        packed_mb: 0,
        description: "Fast, in 25 languages.",
        repo: "moondream/parakeet-ultra",
        revision: "73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b",
        weights: "",
        license_id: "",
        license_url: "",
        tier: None,
        needs: Some("a graphics card with 2 GB free, an Intel NPU, or only the processor and 1 GB of free memory"),
        languages: &PARAKEET_LANGUAGES,
        only_if_here: false,
        needs_pytorch: false,
        compatible_engines: &[
            Engine::NativeParakeet,
            Engine::CpuParakeet,
            Engine::OpenvinoParakeet,
            Engine::NanoParakeet,
        ],
        engine_priorities: &[
            (Engine::NativeParakeet, 120),
            (Engine::CpuParakeet, 115),
            (Engine::OpenvinoParakeet, 110),
            (Engine::NanoParakeet, 100),
        ],
        npu_engine_priorities: &[(Engine::OpenvinoParakeet, 130)],
        other_npu_engine_priorities: &[(Engine::CpuParakeet, 105)],
    },
    Model {
        name: LARGEST_MODEL,
        label: "Qwen3-ASR 1.7B",
        size_mb: 4080,
        packed_mb: 0,
        description: "English and Arabic, and Urdu and Hindi in Latin letters.",
        repo: "Qwen/Qwen3-ASR-1.7B-hf",
        revision: "bcd2b5b7f32b480ab5790554cfa8347f246a14f3",
        weights: "",
        license_id: "",
        license_url: "",
        tier: None,
        needs: Some(
            "a graphics card with 4 GB free. An Intel NPU, or only the processor and 3 GB of free memory, works too but is slower",
        ),
        languages: &QWEN_LANGUAGES,
        only_if_here: false,
        needs_pytorch: false,
        compatible_engines: &[Engine::NativeQwen3Asr, Engine::CpuQwen3Asr, Engine::OpenvinoQwen3Asr, Engine::Qwen3Asr],
        engine_priorities: &[
            (Engine::NativeQwen3Asr, 100),
            (Engine::CpuQwen3Asr, 95),
            (Engine::OpenvinoQwen3Asr, 90),
            (Engine::Qwen3Asr, 50),
        ],
        npu_engine_priorities: &[(Engine::OpenvinoQwen3Asr, 110)],
        other_npu_engine_priorities: &[(Engine::CpuQwen3Asr, 85)],
    },
    Model {
        name: JAIS_ASR,
        label: "Jais-ASR",
        size_mb: 11460,
        packed_mb: 0,
        description: "Arabic in every dialect. English words stay in English.",
        repo: "IFM/Jais-ASR",
        revision: "1323995fa189c479369a3929be0e95039eba5cba",
        weights: "",
        license_id: "",
        license_url: "",
        tier: None,
        needs: Some("a graphics card with 6 GB free, or an Intel NPU"),
        languages: &ARABIC_ONLY_LANG,
        only_if_here: true,
        needs_pytorch: false,
        compatible_engines: &[Engine::NativeJaisAsr, Engine::OpenvinoJaisAsr],
        engine_priorities: &[(Engine::NativeJaisAsr, 100), (Engine::OpenvinoJaisAsr, 90)],
        npu_engine_priorities: &[(Engine::OpenvinoJaisAsr, 110)],
        other_npu_engine_priorities: &[],
    },
    Model {
        name: COHERE_NANO,
        label: "Cohere Transcribe 2.0 Nano",
        size_mb: 916,
        packed_mb: 497,
        description: "Fast on any PC, in 14 languages.",
        repo: "CohereLabs/cohere-transcribe-2.0-nano",
        revision: "d99838e261282b5198596c33d7a106ca66230ff0",
        weights: "",
        license_id: "",
        license_url: "",
        tier: Some("Medium"),
        needs: Some("a graphics card with 1 GB free, an Intel NPU, or only the processor and 1 GB of free memory"),
        languages: &OFFERED_LANGUAGE_CODES,
        only_if_here: false,
        needs_pytorch: false,
        compatible_engines: &COHERE_ENGINES,
        engine_priorities: &COHERE_PRIORITIES,
        npu_engine_priorities: &COHERE_NPU_PRIORITIES,
        other_npu_engine_priorities: &[],
    },
    Model {
        name: COHERE,
        label: "Cohere Transcribe 2.0",
        size_mb: 4299,
        packed_mb: 2243,
        description: "The fewest mistakes in our English tests. Knows 14 languages.",
        repo: "CohereLabs/cohere-transcribe-2.0",
        revision: "e7a14c47621a0b2f905fe22e42f601ac0e218201",
        weights: "",
        license_id: "",
        license_url: "",
        tier: Some("Large"),
        needs: Some("a graphics card with 3 GB free, an Intel NPU, or only the processor and 3 GB of free memory"),
        languages: &OFFERED_LANGUAGE_CODES,
        only_if_here: false,
        needs_pytorch: false,
        compatible_engines: &COHERE_ENGINES,
        engine_priorities: &COHERE_PRIORITIES,
        npu_engine_priorities: &COHERE_NPU_PRIORITIES,
        other_npu_engine_priorities: &[],
    },
];

pub static DIARIZER: Model = Model {
    name: "nemotron-3-diarization",
    label: "Speaker labels",
    size_mb: 397,
    packed_mb: 0,
    description: "Tells up to 8 people apart as they talk.",
    repo: "nvidia/Nemotron-3-Diarization",
    revision: "f667ed73aee57d40cc39428eb768b4fd87a0a29e",
    weights: "",
    license_id: "",
    license_url: "",
    tier: None,
    needs: None,
    languages: &[],
    only_if_here: false,
    needs_pytorch: false,
    compatible_engines: &[],
    engine_priorities: &[],
    npu_engine_priorities: &[],
    other_npu_engine_priorities: &[],
};

pub static SMALL_DIARIZER: Model = Model {
    name: "nemotron-3-diarization-small",
    label: "Speaker labels",
    size_mb: 107,
    packed_mb: 0,
    description: "Tells up to 8 people apart as they talk.",
    repo: "nvidia/Nemotron-3-Diarization",
    revision: "f667ed73aee57d40cc39428eb768b4fd87a0a29e",
    weights: "Nemotron-3-Diarization.q8_0.gguf",
    license_id: "",
    license_url: "",
    tier: None,
    needs: None,
    languages: &[],
    only_if_here: false,
    needs_pytorch: false,
    compatible_engines: &[],
    engine_priorities: &[],
    npu_engine_priorities: &[],
    other_npu_engine_priorities: &[],
};

pub static ROMAN_URDU: Model = Model {
    name: "whisper-hindi2hinglish-apex",
    label: "Roman Urdu speech-to-text",
    size_mb: 1624,
    packed_mb: 0,
    description: "Writes spoken Urdu in Roman letters, and keeps English words in English.",
    repo: "Oriserve/Whisper-Hindi2Hinglish-Apex",
    revision: "f3214eed20b4e4d4144e739982d911f87b9cb223",
    weights: "",
    license_id: "",
    license_url: "",
    tier: None,
    needs: None,
    languages: &[],
    only_if_here: false,
    needs_pytorch: true,
    compatible_engines: &[],
    engine_priorities: &[],
    npu_engine_priorities: &[],
    other_npu_engine_priorities: &[],
};

/// Meeting-only models (diarizers and Roman Urdu speech-to-text).
pub static MEETING_MODELS: [&Model; 3] = [&DIARIZER, &SMALL_DIARIZER, &ROMAN_URDU];

/// One engine that can run a model here.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Candidate {
    pub id: Engine,
    pub label: &'static str,
    pub recommended: bool,
    pub reason: String,
    #[serde(skip)]
    pub score: u8,
    #[serde(skip)]
    pub last_resort: bool,
}

impl Engine {
    pub fn descriptor(self) -> EngineDescriptor {
        match self {
            Self::NanoParakeet => EngineDescriptor {
                id: self,
                label: "PyTorch (slower)",
                supported_hardware: &ALL_HARDWARE,
                base_priority: 90,
                supports_streaming: true,
                streaming_only: false,
                requires_torch: true,
                supported_gfx: &[],
                needs_npu: false,
                available: true,
                comes_along: false,
                last_resort: false,
            },
            Self::NemotronStreaming => EngineDescriptor {
                id: self,
                label: "Graphics card",
                supported_hardware: &GPU_HARDWARE,
                base_priority: 85,
                supports_streaming: true,
                streaming_only: true,
                requires_torch: true,
                supported_gfx: &[],
                needs_npu: false,
                available: true,
                comes_along: false,
                last_resort: false,
            },
            Self::NativeQwen3Asr | Self::NativeParakeet | Self::NativeJaisAsr | Self::NativeCohere => {
                EngineDescriptor {
                    id: self,
                    label: "Graphics card",
                    supported_hardware: &GPU_HARDWARE,
                    base_priority: 95,
                    supports_streaming: false,
                    streaming_only: false,
                    requires_torch: false,
                    supported_gfx: &NATIVE_ARCHS,
                    needs_npu: false,
                    available: true,
                    comes_along: false,
                    last_resort: false,
                }
            }
            Self::CpuParakeet | Self::CpuQwen3Asr | Self::CpuCohere => EngineDescriptor {
                id: self,
                label: "Processor",
                supported_hardware: &CPU_HARDWARE,
                base_priority: 95,
                supports_streaming: false,
                streaming_only: false,
                requires_torch: false,
                supported_gfx: &[],
                needs_npu: false,
                available: true,
                comes_along: false,
                last_resort: false,
            },
            Self::Qwen3Asr => EngineDescriptor {
                id: self,
                label: "PyTorch (slower)",
                supported_hardware: &ALL_HARDWARE,
                base_priority: 50,
                supports_streaming: false,
                streaming_only: false,
                requires_torch: true,
                supported_gfx: &[],
                needs_npu: false,
                available: true,
                comes_along: false,
                last_resort: false,
            },
            Self::OpenvinoParakeet => EngineDescriptor {
                id: self,
                label: "NPU or processor",
                supported_hardware: &CPU_HARDWARE,
                base_priority: 95,
                supports_streaming: false,
                streaming_only: false,
                requires_torch: false,
                supported_gfx: &[],
                needs_npu: false,
                available: true,
                comes_along: false,
                last_resort: false,
            },
            Self::OpenvinoQwen3Asr | Self::OpenvinoJaisAsr => EngineDescriptor {
                id: self,
                label: "NPU or processor",
                supported_hardware: &CPU_HARDWARE,
                base_priority: 90,
                supports_streaming: false,
                streaming_only: false,
                requires_torch: false,
                supported_gfx: &[],
                needs_npu: false,
                available: true,
                comes_along: false,
                last_resort: false,
            },
            Self::OpenvinoCohere => EngineDescriptor {
                id: self,
                label: "NPU",
                supported_hardware: &CPU_HARDWARE,
                base_priority: 50,
                supports_streaming: false,
                streaming_only: false,
                requires_torch: false,
                supported_gfx: &[],
                needs_npu: true,
                available: true,
                comes_along: false,
                last_resort: false,
            },
        }
    }

    pub fn is_openvino(self) -> bool {
        matches!(self, Self::OpenvinoParakeet | Self::OpenvinoQwen3Asr | Self::OpenvinoJaisAsr | Self::OpenvinoCohere)
    }
}

/// Build engine descriptors marking exactly the engines in `available` as present on this PC.
pub fn descriptors_for(available: &[Engine]) -> Vec<EngineDescriptor> {
    available.iter().map(|engine| engine.descriptor()).collect()
}

/// Rank engines that can run `model` on `hardware`, with GPU -> CPU fallback, NPU priorities, and `comes_along`.
pub fn rank_engines(model: &Model, hardware: &HardwareProfile, descriptors: &[EngineDescriptor]) -> Vec<Candidate> {
    let surviving = filter_compatible(model, hardware, descriptors);
    if surviving.is_empty() && hardware.kind != HardwareKind::Cpu {
        let cpu = HardwareProfile { kind: HardwareKind::Cpu, gfx_arch: None, ..hardware.clone() };
        return rank_engines(model, &cpu, descriptors);
    }
    if surviving.is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(&EngineDescriptor, u8)> =
        surviving.into_iter().map(|descriptor| (descriptor, score_engine(model, hardware, descriptor))).collect();
    scored.sort_by(|(_, a), (_, b)| b.cmp(a));
    scored
        .into_iter()
        .enumerate()
        .map(|(index, (descriptor, score))| Candidate {
            id: descriptor.id,
            label: descriptor.label,
            recommended: index == 0,
            reason: if index == 0 { reason_for(hardware, descriptor.id) } else { String::new() },
            score,
            last_resort: descriptor.last_resort,
        })
        .collect()
}

fn filter_compatible<'a>(
    model: &Model,
    hardware: &HardwareProfile,
    descriptors: &'a [EngineDescriptor],
) -> Vec<&'a EngineDescriptor> {
    let arch = base_arch(hardware.gfx_arch.as_deref());
    let fitting: Vec<&EngineDescriptor> = descriptors
        .iter()
        .filter(|d| {
            model.compatible_engines.contains(&d.id)
                && d.supported_hardware.contains(&hardware.kind)
                && (d.supported_gfx.is_empty() || d.supported_gfx.contains(&arch.as_str()))
                && (!d.needs_npu || hardware.npu.is_some())
        })
        .collect();
    let available: Vec<&EngineDescriptor> = fitting.iter().copied().filter(|d| d.available).collect();
    if !available.is_empty() {
        return available;
    }
    fitting.into_iter().filter(|d| d.comes_along).collect()
}

fn score_engine(model: &Model, hardware: &HardwareProfile, descriptor: &EngineDescriptor) -> u8 {
    let npu_override = if hardware.npu.is_some() {
        model.npu_engine_priorities
    } else if hardware.has_npu {
        model.other_npu_engine_priorities
    } else {
        &[]
    };
    if let Some((_, priority)) = npu_override.iter().find(|(engine, _)| *engine == descriptor.id) {
        return *priority;
    }
    if let Some((_, priority)) = model.engine_priorities.iter().find(|(engine, _)| *engine == descriptor.id) {
        return *priority;
    }
    descriptor.base_priority
}

fn reason_for(hardware: &HardwareProfile, engine: Engine) -> String {
    if (hardware.npu.is_some() || hardware.has_npu) && engine.is_openvino() {
        return "Best for your Intel NPU.".to_owned();
    }
    let part = match hardware.kind {
        HardwareKind::Nvidia => "NVIDIA graphics card",
        HardwareKind::Amd => "AMD graphics card",
        HardwareKind::Cpu => "processor",
    };
    format!("Best for your {part}.")
}

/// Whether `model` supports streaming with `descriptors`.
pub fn model_supports_streaming(model: &Model, descriptors: &[EngineDescriptor]) -> bool {
    descriptors.iter().any(|d| d.supports_streaming && d.available && model.compatible_engines.contains(&d.id))
}

/// Whether `model` supports batch transcription with `descriptors`.
pub fn model_supports_batch(model: &Model, descriptors: &[EngineDescriptor]) -> bool {
    let compatible: Vec<&EngineDescriptor> =
        descriptors.iter().filter(|d| model.compatible_engines.contains(&d.id)).collect();
    if compatible.is_empty() {
        return true;
    }
    compatible.iter().any(|d| !d.streaming_only)
}

/// Whether OpenVINO is the only engine on `hardware` that can run `model`.
pub fn runs_only_on_openvino(model: &Model, hardware: &HardwareProfile, descriptors: &[EngineDescriptor]) -> bool {
    let ranked = rank_engines(model, hardware, descriptors);
    !ranked.is_empty() && ranked.iter().all(|c| c.id.is_openvino())
}

impl Model {
    pub fn find(name: &str) -> Option<&'static Self> {
        MODELS.iter().find(|model| model.name == name)
    }

    pub fn find_meeting(name: &str) -> Option<&'static Self> {
        MEETING_MODELS.iter().copied().find(|model| model.name == name)
    }

    pub fn find_any(name: &str) -> Option<&'static Self> {
        Self::find(name).or_else(|| Self::find_meeting(name))
    }

    pub fn is_cohere(&self) -> bool {
        matches!(self.name, COHERE | COHERE_NANO)
    }

    pub fn display_size(&self) -> String {
        display_size(self.size_mb)
    }

    pub fn compatible_engines(&self) -> &'static [Engine] {
        self.compatible_engines
    }

    /// Whether this model hears `language`.
    pub fn hears(&self, language: &str) -> bool {
        self.languages.contains(&language)
    }

    /// The engines of `available` that run this model on `hardware`, the best first.
    /// None before the hardware is known, as every one of Skryb's own needs a certain kind.
    pub fn candidates(&self, hardware: Option<&Hardware>, available: &[Engine]) -> Vec<Candidate> {
        let Some(hardware) = hardware else { return Vec::new() };
        let profile = HardwareProfile::from(hardware);
        let descriptors = descriptors_for(available);
        rank_engines(self, &profile, &descriptors)
    }

    /// Rank candidates using full hardware profile and engine descriptors.
    pub fn candidates_with(
        &self,
        hardware: Option<&HardwareProfile>,
        descriptors: &[EngineDescriptor],
    ) -> Vec<Candidate> {
        let Some(hardware) = hardware else { return Vec::new() };
        rank_engines(self, hardware, descriptors)
    }

    pub(crate) fn has_descriptor_in(&self, descriptors: &[EngineDescriptor]) -> bool {
        descriptors.iter().any(|d| (d.available || d.comes_along) && self.compatible_engines.contains(&d.id))
    }

    /// The folder with its files, once all of them are there.
    pub fn snapshot(&self, models_dir: &Path) -> Option<PathBuf> {
        snapshot(models_dir, self.repo, self.revision, self.weights)
    }

    pub fn is_installed(&self, models_dir: &Path) -> bool {
        self.snapshot(models_dir).is_some()
    }

    pub fn is_offered_with(
        &self,
        mode: TranscriptionMode,
        hardware: Option<&HardwareProfile>,
        descriptors: &[EngineDescriptor],
    ) -> bool {
        let fits_mode = match mode {
            TranscriptionMode::Batch => model_supports_batch(self, descriptors),
            TranscriptionMode::Streaming => model_supports_streaming(self, descriptors),
        };
        let has_engine = self.has_descriptor_in(descriptors);
        fits_mode && has_engine && (hardware.is_none() || !self.candidates_with(hardware, descriptors).is_empty())
    }
}

/// The engine that runs the model in the settings here: the one picked, or else the best.
pub fn engine_for(settings: &Settings, hardware: Option<&Hardware>, available: &[Engine]) -> Option<Engine> {
    let picked = Engine::from_name(&settings.engine).filter(|engine| available.contains(engine));
    picked.or_else(|| Model::find(&settings.model_size)?.candidates(hardware, available).first().map(|best| best.id))
}

pub fn display_size(size_mb: u32) -> String {
    if size_mb >= 1000 { format!("{:.1} GB", f64::from(size_mb) / 1000.0) } else { format!("{size_mb} MB") }
}

/// The name people read for the model `name`.
pub fn label(name: &str) -> &str {
    Model::find_any(name).map_or(name, |model| model.label)
}

/// The display languages Windows reports for this user (UI display languages + user default locale),
/// as lowercase primary subtags such as `"en"` or `"cs"`.
pub fn windows_languages() -> HashSet<String> {
    let mut langs = HashSet::new();
    let mut count = 0u32;
    let mut buf_len = 0u32;
    // SAFETY: querying buffer length with None is documented by Win32.
    let ok = unsafe { GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut count, None, &mut buf_len) };
    if ok.is_ok() && buf_len > 0 {
        let mut buf = vec![0u16; buf_len as usize];
        // SAFETY: `buf` has `buf_len` UTF-16 code units as requested by the first call.
        if unsafe {
            GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut count, Some(PWSTR(buf.as_mut_ptr())), &mut buf_len)
        }
        .is_ok()
        {
            for slice in buf.split(|&ch| ch == 0) {
                if slice.is_empty() {
                    break;
                }
                if let Some(tag) = primary_subtag(&String::from_utf16_lossy(slice)) {
                    langs.insert(tag);
                }
            }
        }
    }
    let mut locale = [0u16; 85];
    // SAFETY: `locale` is a fixed-size UTF-16 buffer of `LOCALE_NAME_MAX_LENGTH` (85).
    let written = unsafe { GetUserDefaultLocaleName(&mut locale) };
    if written > 1 {
        let text = String::from_utf16_lossy(&locale[..(written as usize - 1)]);
        if let Some(tag) = primary_subtag(&text) {
            langs.insert(tag);
        }
    }
    langs
}

fn primary_subtag(locale: &str) -> Option<String> {
    let tag = locale.split(['-', '_']).next()?.trim().to_ascii_lowercase();
    (!tag.is_empty()).then_some(tag)
}

/// The model a fresh install starts with and setup recommends, based on hardware and Windows display languages.
pub fn default_model_for(
    hardware: HardwareKind,
    speaks: &HashSet<String>,
    engines_for: impl Fn(&str) -> Vec<Candidate>,
) -> &'static str {
    let wanted = match hardware {
        HardwareKind::Nvidia => DEFAULT_MODEL,
        HardwareKind::Cpu => SMALLEST_MODEL,
        HardwareKind::Amd => COHERE_NANO,
    };
    if wanted != COHERE_NANO {
        return wanted;
    }
    if ONLY_ULTRA_KNOWS.iter().any(|lang| speaks.contains(*lang)) {
        return DEFAULT_MODEL;
    }
    let runs_well = engines_for(wanted)
        .into_iter()
        .any(|candidate| hardware == HardwareKind::Cpu || candidate.id == Engine::NativeCohere);
    if runs_well {
        return wanted;
    }
    if hardware == HardwareKind::Cpu { SMALLEST_MODEL } else { DEFAULT_MODEL }
}

/// What meetings in `language` ask for on a PC with no speech-to-text model installed yet.
pub fn offered_for_meetings(
    language: &str,
    hardware: Option<HardwareKind>,
    engines_for: impl Fn(&str) -> Vec<Candidate>,
) -> &'static str {
    if hardware == Some(HardwareKind::Nvidia) {
        return if language == "ar" { JAIS_ASR } else { LARGEST_MODEL };
    }
    if !engines_for(COHERE_NANO).is_empty() { COHERE_NANO } else { LARGEST_MODEL }
}

/// Which models know what Cohere Transcribe doesn't, of those this PC can run.
pub fn models_for_other_languages(runs_here: impl Fn(&str) -> bool) -> String {
    let others = format!("{} other languages", ONLY_ULTRA_KNOWS.len());
    let (qwen, ultra) = (runs_here(LARGEST_MODEL), runs_here(DEFAULT_MODEL));
    if qwen && ultra {
        format!("Qwen3-ASR knows Urdu and Hindi, and Parakeet Ultra {others}.")
    } else if qwen {
        "Qwen3-ASR knows Urdu and Hindi.".to_owned()
    } else if ultra {
        format!("Parakeet Ultra knows {others}.")
    } else {
        String::new()
    }
}

/// Where a repository's files lie, laid out as Hugging Face's own tools do it.
pub(crate) fn folder_of(models_dir: &Path, repo: &str) -> PathBuf {
    models_dir.join(format!("models--{}", repo.replace('/', "--")))
}

/// A downloaded repository's files, once all of them are there.
///
/// A download writes `refs/main` last, so one that was cut short or cancelled has files but no such note.
pub(crate) fn snapshot(models_dir: &Path, repo: &str, revision: &str, weights: &str) -> Option<PathBuf> {
    let folder = folder_of(models_dir, repo);
    let note = fs::read_to_string(folder.join("refs").join("main")).ok()?;
    let commit = note.trim();
    if commit.is_empty()
        || commit == "."
        || commit == ".."
        || commit.contains(['/', '\\', '\0'])
        || (!revision.is_empty() && commit != revision)
    {
        return None;
    }
    let snapshot = folder.join("snapshots").join(commit);
    let complete = if !weights.is_empty() { snapshot.join(weights).is_file() } else { is_complete(&snapshot) };
    complete.then_some(snapshot)
}

fn is_complete(snapshot: &Path) -> bool {
    let Ok(files) = fs::read_dir(snapshot) else { return false };
    let names: HashSet<String> = files
        .flatten()
        .filter(|file| file.path().is_file())
        .map(|file| file.file_name().to_string_lossy().into_owned())
        .collect();
    if names.iter().any(|name| name.ends_with(".nemo") || name.ends_with(".tar.zst")) {
        return true;
    }
    if !names.contains("config.json") {
        return false;
    }
    if names.contains("model.safetensors.index.json") {
        return every_shard_is_there(snapshot);
    }
    names.contains("model.safetensors") || names.contains("pytorch_model.bin")
}

/// The index alone is no model: an interrupted download leaves it beside none of the files it names.
fn every_shard_is_there(snapshot: &Path) -> bool {
    let index = fs::read(snapshot.join("model.safetensors.index.json")).ok();
    let index: Option<Value> = index.and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let shards: HashSet<&str> = index
        .as_ref()
        .and_then(|index| index.get("weight_map")?.as_object())
        .into_iter()
        .flat_map(|map| map.values().filter_map(Value::as_str))
        .collect();
    !shards.is_empty() && shards.iter().all(|shard| snapshot.join(shard).is_file())
}

/// Whether any files exist in the model's cache directory (partial or installed).
pub(crate) fn has_files_on_disk(models_dir: &Path, model: &Model) -> bool {
    let folder = folder_of(models_dir, model.repo);
    folder.is_dir() && fs::read_dir(&folder).is_ok_and(|mut entries| entries.next().is_some())
}

/// The largest model this PC runs well, preferring one already downloaded.
pub fn best_model_left_for(
    kind: Option<HardwareKind>,
    native_gpu: bool,
    installed: impl Fn(&str) -> bool,
) -> &'static str {
    if matches!(kind, None | Some(HardwareKind::Cpu)) {
        return if installed(COHERE_NANO) { COHERE_NANO } else { SMALLEST_MODEL };
    }
    let ladder: &[&str] = if native_gpu {
        &[COHERE, COHERE_NANO, LARGEST_MODEL, DEFAULT_MODEL, SMALLEST_MODEL]
    } else {
        &[DEFAULT_MODEL, SMALLEST_MODEL]
    };
    if let Some(found) = ladder.iter().find(|name| installed(name)) {
        return found;
    }
    ladder
        .iter()
        .copied()
        .find(|name| kind != Some(HardwareKind::Nvidia) || !matches!(*name, COHERE | COHERE_NANO))
        .unwrap_or(ladder[0])
}

/// The largest model this PC runs well, a downloaded one before any other.
pub fn best_model_left(data: &Data, models_dir: &Path) -> &'static str {
    let kind = data.text("hardware.probe.kind").and_then(HardwareKind::from_name);
    let native_gpu = is_native_gpu_arch(data.text("hardware.probe.gfx_arch"));
    best_model_left_for(kind, native_gpu, |name| Model::find(name).is_some_and(|model| model.is_installed(models_dir)))
}

// Meeting model selection.

/// The diarizer file for this PC: full on GPU/NPU/unprobed, small on AVX2+ CPU, None on pre-AVX2 CPU.
pub fn diarizer_for(hardware: Option<&HardwareProfile>, has_cpu_diarizer: bool) -> Option<&'static Model> {
    match hardware {
        None => Some(&DIARIZER),
        Some(hw) if hw.kind != HardwareKind::Cpu || hw.has_npu || hw.npu.is_some() => Some(&DIARIZER),
        Some(_) if has_cpu_diarizer => Some(&SMALL_DIARIZER),
        Some(_) => None,
    }
}

/// Display name used on the Meetings page for meeting and speech models.
pub fn meeting_model_label(name: &str) -> &str {
    match name {
        "nemotron-3-diarization" | "nemotron-3-diarization-small" => "Speaker labels",
        LARGEST_MODEL => "Qwen3-ASR speech-to-text",
        "whisper-hindi2hinglish-apex" => "Roman Urdu speech-to-text",
        JAIS_ASR => "Jais-ASR Arabic speech-to-text",
        other => label(other),
    }
}

/// Meeting model overview and requirements computed from current settings, hardware, and installed models.
pub struct MeetingModels<'a> {
    pub language: &'a str,
    pub dictation_model: &'a str,
    pub hardware: Option<&'a HardwareProfile>,
    pub has_cpu_diarizer: bool,
    pub models_dir: &'a Path,
    pub descriptors: &'a [EngineDescriptor],
}

impl MeetingModels<'_> {
    pub fn installed(&self, name: &str) -> bool {
        Model::find_any(name).is_some_and(|model| model.is_installed(self.models_dir))
    }

    fn offered(&self, language: &str) -> &'static str {
        offered_for_meetings(language, self.hardware.map(|h| h.kind), |name| {
            let Some(model) = Model::find(name) else { return Vec::new() };
            match self.hardware {
                Some(hw) => rank_engines(model, hw, self.descriptors),
                None => self
                    .descriptors
                    .iter()
                    .filter(|d| (d.available || d.comes_along) && model.compatible_engines.contains(&d.id))
                    .map(|d| Candidate {
                        id: d.id,
                        label: d.label,
                        recommended: false,
                        reason: String::new(),
                        score: d.base_priority,
                        last_resort: d.last_resort,
                    })
                    .collect(),
            }
        })
    }

    pub fn asr_model(&self, language: &str, dictation: &str, without: &str) -> &'static str {
        let here = |name: &str| name != without && self.installed(name);
        let dictation = if dictation.is_empty() { self.dictation_model } else { dictation };
        let shared = match dictation {
            COHERE => Some(COHERE),
            COHERE_NANO => Some(COHERE_NANO),
            _ => None,
        };
        let others: &[&str] = if language == "ar" {
            &[COHERE, COHERE_NANO, JAIS_ASR, LARGEST_MODEL]
        } else {
            &[LARGEST_MODEL, COHERE, COHERE_NANO]
        };
        if let Some(shared_name) = shared
            && here(shared_name)
        {
            return shared_name;
        }
        if let Some(&found) = others.iter().find(|&&name| here(name)) {
            return found;
        }
        shared.unwrap_or_else(|| self.offered(language))
    }

    /// Whether deleting `name` would force a meeting to download another speech-to-text model.
    pub fn needs(&self, name: &str) -> bool {
        if !self.installed(name) || self.asr_model(self.language, "", "") != name {
            return false;
        }
        let instead = self.asr_model(self.language, "", name);
        instead == name || !self.installed(instead)
    }

    fn diarizer(&self) -> Option<&'static Model> {
        diarizer_for(self.hardware, self.has_cpu_diarizer)
    }

    fn needed(&self, language: &str) -> Vec<&'static str> {
        let mut list = Vec::new();
        if let Some(diarizer) = self.diarizer() {
            list.push(diarizer.name);
        }
        list.push(self.asr_model(language, "", ""));
        if matches!(language, "ur" | "auto") {
            list.push(ROMAN_URDU.name);
        }
        list
    }

    /// Labels of models missing for a meeting in `language`.
    pub fn missing(&self, language: Option<&str>) -> Vec<&'static str> {
        let lang = language.unwrap_or(self.language);
        self.needed(lang).into_iter().filter(|name| !self.installed(name)).map(meeting_model_label).collect()
    }

    fn better(&self) -> Option<&'static str> {
        let offered = self.offered(self.language);
        (self.language == "ar"
            && self.asr_model(self.language, "", "") == LARGEST_MODEL
            && matches!(offered, COHERE | COHERE_NANO))
        .then_some(offered)
    }

    fn all_models(&self) -> Vec<&'static Model> {
        let mut names: Vec<&'static str> = Vec::new();
        let mut push_unique = |name: &'static str| {
            if !names.contains(&name) {
                names.push(name);
            }
        };
        if let Some(diarizer) = self.diarizer() {
            push_unique(diarizer.name);
        }
        push_unique(self.asr_model("en", "", ""));
        push_unique(self.asr_model(self.language, "", ""));
        if let Some(better) = self.better() {
            push_unique(better);
        }
        push_unique(ROMAN_URDU.name);
        if self.installed(JAIS_ASR) {
            push_unique(JAIS_ASR);
        }
        names.into_iter().filter_map(Model::find_any).collect()
    }

    /// Model names to download when the user clicks Download on the Meetings page.
    pub fn models_to_download(&self) -> Vec<&'static Model> {
        let missing_needed: Vec<&'static Model> = self
            .needed(self.language)
            .into_iter()
            .filter(|name| !self.installed(name))
            .filter_map(Model::find_any)
            .collect();
        if !missing_needed.is_empty() {
            return missing_needed;
        }
        if let Some(better) = self.better().and_then(Model::find_any) {
            return vec![better];
        }
        self.all_models().into_iter().filter(|model| !self.installed(model.name)).collect()
    }

    /// `(models_ready, model_views)` matching `MeetingOverview` JSON shape.
    pub fn overview(&self, download_of: impl Fn(&str) -> Value) -> (bool, Vec<Value>) {
        let better = self.better();
        let views = self
            .all_models()
            .into_iter()
            .map(|info| {
                let description = if Some(info.name) == better { BETTER_IN_ARABIC } else { info.description };
                json!({
                    "name": info.name,
                    "label": meeting_model_label(info.name),
                    "display_size": info.display_size(),
                    "description": description,
                    "installed": self.installed(info.name),
                    "download": download_of(info.name),
                })
            })
            .collect();
        (self.missing(None).is_empty(), views)
    }
}

// Tray menu model and language selection.

/// The downloaded models with the names people read, in the order of the Model page.
pub fn models_to_offer(installed: &[&'static Model]) -> Vec<(&'static str, &'static str)> {
    let rank = |tier: Option<&str>| match tier {
        Some("Small") => 0,
        Some("Medium") => 1,
        Some("Large") => 2,
        _ => 3,
    };
    let mut models: Vec<&'static Model> =
        MODELS.iter().filter(|known| installed.iter().any(|one| one.name == known.name)).collect();
    models.sort_by_key(|model| rank(model.tier));
    models.into_iter().map(|model| (model.name, model.label)).collect()
}

/// The languages the downloaded models hear, and always the one in use.
pub fn languages_to_offer(installed: &[&'static Model], current: &str) -> Vec<(&'static str, &'static str)> {
    let offered = |language: &str| {
        let is_heard = OFFERED_LANGUAGES.iter().any(|(code, _)| *code == language)
            && installed.iter().any(|model| model.hears(language));
        is_heard || language == current
    };
    LANGUAGES.into_iter().filter(|(language, _)| offered(language)).collect()
}

/// `settings` on the model `name`, and in a language that model hears.
pub fn with_model(settings: &Settings, name: &str) -> Settings {
    let mut chosen = settings.clone();
    if name == settings.model_size {
        return chosen;
    }
    if let Some(model) = Model::find(name)
        && !model.hears(&settings.language)
        && let Some(&fallback) = model.languages.first()
    {
        chosen.language = fallback.to_owned();
    }
    chosen.model_size = name.to_owned();
    chosen.engine = "auto".to_owned();
    chosen
}

/// `settings` in `language`, on the model in use if it hears that, else on the downloaded one that makes the fewest mistakes.
pub fn with_language(settings: &Settings, language: &str, installed: &[&'static Model]) -> Settings {
    let mut chosen = settings.clone();
    if !Model::find(&settings.model_size).is_some_and(|model| model.hears(language)) {
        let best =
            MODELS.iter().rfind(|known| installed.iter().any(|one| one.name == known.name) && known.hears(language));
        let Some(best) = best else { return chosen };
        chosen.model_size = best.name.to_owned();
        chosen.engine = "auto".to_owned();
    }
    chosen.language = language.to_owned();
    chosen
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    /// Put a model's files where a finished download leaves them.
    pub fn install(models_dir: &Path, name: &str) {
        let model = Model::find_any(name).unwrap();
        let folder = models_dir.join(format!("models--{}", model.repo.replace('/', "--")));
        let commit = if model.revision.is_empty() { "abc123" } else { model.revision };
        let snapshot = folder.join("snapshots").join(commit);
        fs::create_dir_all(&snapshot).unwrap();
        fs::create_dir_all(folder.join("refs")).unwrap();
        if !model.weights.is_empty() {
            fs::write(snapshot.join(model.weights), "weights").unwrap();
        } else {
            fs::write(snapshot.join("config.json"), "{}").unwrap();
            fs::write(snapshot.join("model.safetensors"), "").unwrap();
        }
        fs::write(folder.join("refs").join("main"), format!("{commit}\n")).unwrap();
    }

    pub fn amd_card() -> Hardware {
        Hardware { kind: HardwareKind::Amd, device_name: "Radeon RX 9060 XT".into(), gfx_arch: Some("gfx1200".into()) }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{amd_card, install};
    use super::*;
    use crate::files::testing::Scratch;

    const HERE: [Engine; 5] = [
        Engine::NativeCohere,
        Engine::NativeQwen3Asr,
        Engine::NativeParakeet,
        Engine::NativeJaisAsr,
        Engine::CpuParakeet,
    ];

    fn settings(model: &str, language: &str) -> Settings {
        let mut settings = Settings::from_config(&Data::defaults());
        settings.model_size = model.into();
        settings.language = language.into();
        settings.engine = "native_parakeet".into();
        settings
    }

    #[test]
    fn catalog_contains_all_seven_models_three_meeting_models_and_fourteen_engines() {
        assert_eq!(MODELS.len(), 7);
        assert_eq!(MEETING_MODELS.len(), 3);
        assert_eq!(Engine::NAMES.len(), 14);
        assert_eq!(ONLY_ULTRA_KNOWS.len(), 16);
        let cohere = Model::find(COHERE).unwrap();
        assert_eq!((cohere.size_mb, cohere.packed_mb, cohere.tier), (4299, 2243, Some("Large")));
        assert_eq!(cohere.languages.len(), 14);
        let nano = Model::find(COHERE_NANO).unwrap();
        assert_eq!((nano.size_mb, nano.packed_mb, nano.tier), (916, 497, Some("Medium")));
        assert!(Model::find(JAIS_ASR).unwrap().only_if_here);
    }

    #[test]
    fn a_model_counts_as_downloaded_only_once_all_of_it_is_there() {
        let folder = Scratch::new();
        let model = Model::find(LARGEST_MODEL).unwrap();
        assert!(!model.is_installed(&folder));
        install(&folder, LARGEST_MODEL);
        let snapshot = model.snapshot(&folder).unwrap();
        fs::remove_file(snapshot.join("model.safetensors")).unwrap();
        assert!(!model.is_installed(&folder));
        let index = r#"{"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors", "c": 5}}"#;
        fs::write(snapshot.join("model.safetensors.index.json"), index).unwrap();
        fs::write(snapshot.join("model-1.safetensors"), "").unwrap();
        assert!(!model.is_installed(&folder));
        fs::write(snapshot.join("model-2.safetensors"), "").unwrap();
        assert!(model.is_installed(&folder));
        let note = folder.join("models--Qwen--Qwen3-ASR-1.7B-hf").join("refs").join("main");
        fs::write(note, "another commit").unwrap();
        assert!(!model.is_installed(&folder));
    }

    #[test]
    fn small_and_full_diarizers_share_a_repo_without_passing_for_each_other() {
        let folder = Scratch::new();
        install(&folder, DIARIZER.name);
        assert!(DIARIZER.is_installed(&folder));
        assert!(!SMALL_DIARIZER.is_installed(&folder));
        install(&folder, SMALL_DIARIZER.name);
        assert!(SMALL_DIARIZER.is_installed(&folder));
    }

    #[test]
    fn ranking_supports_gpu_cpu_fallback_npu_priorities_comes_along_and_last_resort() {
        let all_descriptors = descriptors_for(&[
            Engine::NativeCohere,
            Engine::CpuCohere,
            Engine::OpenvinoCohere,
            Engine::NativeParakeet,
            Engine::CpuParakeet,
            Engine::OpenvinoParakeet,
            Engine::NativeQwen3Asr,
            Engine::CpuQwen3Asr,
            Engine::OpenvinoQwen3Asr,
        ]);

        // GPU -> CPU fallback when card arch isn't in NATIVE_ARCHS.
        let old_amd = HardwareProfile {
            kind: HardwareKind::Amd,
            device_name: "AMD Radeon VII".into(),
            gfx_arch: Some("gfx906".into()),
            npu: None,
            has_npu: false,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        };
        let cohere = Model::find(COHERE_NANO).unwrap();
        let fallback = rank_engines(cohere, &old_amd, &all_descriptors);
        assert_eq!(fallback[0].id, Engine::CpuCohere);
        assert_eq!(fallback[0].reason, "Best for your processor.");

        // Tuned NPU prefers OpenVINO Cohere and OpenVINO Parakeet.
        let tuned_npu = HardwareProfile {
            kind: HardwareKind::Cpu,
            device_name: String::new(),
            gfx_arch: None,
            npu: Some("FD3E".into()),
            has_npu: true,
            problem: None,
            hip_runtime: None,
            hip_device: None,
        };
        let npu_cohere = rank_engines(cohere, &tuned_npu, &all_descriptors);
        assert_eq!(npu_cohere[0].id, Engine::OpenvinoCohere);
        assert_eq!(npu_cohere[0].reason, "Best for your Intel NPU.");

        // Untuned NPU skips needs_npu OpenvinoCohere, uses other_npu_engine_priorities for Parakeet.
        let untuned_npu = HardwareProfile { npu: None, has_npu: true, ..tuned_npu.clone() };
        let untuned_cohere = rank_engines(cohere, &untuned_npu, &all_descriptors);
        assert_eq!(untuned_cohere[0].id, Engine::CpuCohere);
        assert!(!untuned_cohere.iter().any(|c| c.id == Engine::OpenvinoCohere));
        let parakeet = Model::find(DEFAULT_MODEL).unwrap();
        let untuned_parakeet = rank_engines(parakeet, &untuned_npu, &all_descriptors);
        assert_eq!(untuned_parakeet[0].id, Engine::OpenvinoParakeet);
        assert_eq!(untuned_parakeet[0].reason, "Best for your Intel NPU.");

        // comes_along used when no available engine fits, and last_resort propagates to Candidate.
        let mut ov_qwen = Engine::OpenvinoQwen3Asr.descriptor();
        ov_qwen.available = false;
        ov_qwen.comes_along = true;
        ov_qwen.last_resort = true;
        let qwen = Model::find(LARGEST_MODEL).unwrap();
        let cpu = HardwareProfile { has_npu: false, ..untuned_npu };
        let came_along = rank_engines(qwen, &cpu, &[ov_qwen]);
        assert_eq!(came_along.len(), 1);
        assert_eq!(came_along[0].id, Engine::OpenvinoQwen3Asr);
        assert!(came_along[0].last_resort);
    }

    #[test]
    fn default_model_and_meeting_offer_follow_hardware_and_windows_languages() {
        let cohere_runs = |_: &str| {
            vec![Candidate {
                id: Engine::NativeCohere,
                label: "Graphics card",
                recommended: true,
                reason: String::new(),
                score: 100,
                last_resort: false,
            }]
        };
        let en: HashSet<String> = ["en".to_owned()].into_iter().collect();
        let cs: HashSet<String> = ["cs".to_owned()].into_iter().collect();

        assert_eq!(default_model_for(HardwareKind::Cpu, &en, cohere_runs), SMALLEST_MODEL);
        assert_eq!(default_model_for(HardwareKind::Amd, &en, cohere_runs), COHERE_NANO);
        assert_eq!(default_model_for(HardwareKind::Amd, &cs, cohere_runs), DEFAULT_MODEL);
        assert_eq!(default_model_for(HardwareKind::Nvidia, &en, cohere_runs), DEFAULT_MODEL);
        assert_eq!(default_model_for(HardwareKind::Amd, &en, |_| Vec::new()), DEFAULT_MODEL);

        assert_eq!(offered_for_meetings("en", Some(HardwareKind::Amd), cohere_runs), COHERE_NANO);
        assert_eq!(offered_for_meetings("ar", Some(HardwareKind::Cpu), cohere_runs), COHERE_NANO);
        assert_eq!(offered_for_meetings("en", Some(HardwareKind::Nvidia), cohere_runs), LARGEST_MODEL);
        assert_eq!(offered_for_meetings("ar", Some(HardwareKind::Nvidia), cohere_runs), JAIS_ASR);
        assert_eq!(offered_for_meetings("en", Some(HardwareKind::Cpu), |_| Vec::new()), LARGEST_MODEL);
    }

    #[test]
    fn best_model_left_follows_cohere_ladder() {
        let none = |_: &str| false;
        assert_eq!(best_model_left_for(Some(HardwareKind::Amd), true, none), COHERE);
        assert_eq!(best_model_left_for(Some(HardwareKind::Nvidia), true, none), LARGEST_MODEL);
        assert_eq!(
            best_model_left_for(Some(HardwareKind::Nvidia), true, |n| matches!(n, COHERE_NANO | LARGEST_MODEL)),
            COHERE_NANO
        );
        assert_eq!(best_model_left_for(Some(HardwareKind::Amd), false, none), DEFAULT_MODEL);
        assert_eq!(best_model_left_for(Some(HardwareKind::Cpu), false, |n| n == LARGEST_MODEL), SMALLEST_MODEL);
        assert_eq!(best_model_left_for(Some(HardwareKind::Cpu), false, |n| n == COHERE_NANO), COHERE_NANO);
        assert_eq!(best_model_left_for(None, false, none), SMALLEST_MODEL);
    }

    #[test]
    fn picking_a_model_or_a_language_keeps_the_two_fitting_each_other() {
        let installed: Vec<&Model> = MODELS.iter().filter(|model| model.name != JAIS_ASR).collect();
        let english = settings(DEFAULT_MODEL, "en");
        let arabic = with_language(&english, "ar", &installed);
        assert_eq!(
            (arabic.model_size.as_str(), arabic.language.as_str(), arabic.engine.as_str()),
            (COHERE, "ar", "auto")
        );
        let only_small: Vec<&Model> = [SMALLEST_MODEL, DEFAULT_MODEL].into_iter().filter_map(Model::find).collect();
        assert_eq!(with_language(&english, "ar", &only_small), english);
        assert_eq!(with_model(&arabic, DEFAULT_MODEL).language, "en");
        assert_eq!(with_model(&english, JAIS_ASR).language, "ar");
        assert_eq!(with_model(&english, DEFAULT_MODEL), english);
        let langs = languages_to_offer(&only_small, "hi");
        assert!(langs.contains(&("en", "English")));
        assert!(langs.contains(&("de", "German")));
        assert!(langs.contains(&("hi", "Hindi")));
        assert!(!langs.contains(&("ar", "Arabic")));
        assert_eq!(languages_to_offer(&[], "en"), [("en", "English")]);
        let offered: Vec<_> = models_to_offer(&installed).into_iter().map(|(name, _)| name).collect();
        assert_eq!(offered[0], SMALLEST_MODEL);
        assert_eq!(offered[1], COHERE_NANO);
        assert_eq!(offered[2], COHERE);
    }

    #[test]
    fn an_engine_that_is_not_in_this_version_gives_way_to_the_best_one() {
        let mut chosen = settings(LARGEST_MODEL, "en");
        chosen.engine = "qwen3_asr".into();
        assert_eq!(engine_for(&chosen, Some(&amd_card()), &HERE), Some(Engine::NativeQwen3Asr));
        chosen.engine = "cpu_parakeet".into();
        assert_eq!(engine_for(&chosen, Some(&amd_card()), &HERE), Some(Engine::CpuParakeet));
    }

    #[test]
    fn a_config_without_a_model_gets_the_largest_downloaded_one_the_card_runs() {
        let folder = Scratch::new();
        let mut data = Data::defaults();
        assert_eq!(best_model_left(&data, &folder), SMALLEST_MODEL);
        data.set("hardware.probe.kind", "amd_rocm");
        assert_eq!(best_model_left(&data, &folder), DEFAULT_MODEL);
        data.set("hardware.probe.gfx_arch", "gfx1200");
        assert_eq!(best_model_left(&data, &folder), COHERE);
        install(&folder, SMALLEST_MODEL);
        assert_eq!(best_model_left(&data, &folder), SMALLEST_MODEL);
    }

    #[test]
    fn meeting_models_ignore_unavailable_descriptors_before_hardware_probe() {
        let folder = Scratch::new();
        let mut unavailable_cohere = Engine::NativeCohere.descriptor();
        unavailable_cohere.available = false;
        unavailable_cohere.comes_along = false;
        let descriptors = [unavailable_cohere, Engine::NativeQwen3Asr.descriptor()];
        let catalog = MeetingModels {
            language: "en",
            dictation_model: DEFAULT_MODEL,
            hardware: None,
            has_cpu_diarizer: true,
            models_dir: &folder,
            descriptors: &descriptors,
        };
        assert_eq!(catalog.asr_model("en", "", ""), LARGEST_MODEL);
    }

    #[test]
    fn snapshot_rejects_refs_main_path_traversal() {
        let folder = Scratch::new();
        let model = Model::find(DEFAULT_MODEL).unwrap();
        let repo_dir = folder_of(&folder, model.repo);
        fs::create_dir_all(repo_dir.join("refs")).unwrap();
        fs::create_dir_all(repo_dir.join("snapshots")).unwrap();
        for bad in ["..", ".", "../escaped", "a/b", "a\\b", "rev\0x"] {
            fs::write(repo_dir.join("refs").join("main"), bad).unwrap();
            assert!(!model.is_installed(&folder), "bad refs/main {bad:?} must be rejected");
        }
    }
}
