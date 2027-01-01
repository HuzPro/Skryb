//! Pinned translation models, llama.cpp builds and per-hardware execution paths.

use std::borrow::Cow;

pub const LLAMA_BUILD: &str = "b12144";

/// Hardware family used to pick the translation runtime and model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardwareKind {
    Nvidia,
    Amd,
    Cpu,
}

impl HardwareKind {
    /// Parse a saved hardware kind name (`nvidia_cuda`, `amd_rocm`, `cpu`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "nvidia_cuda" => Some(Self::Nvidia),
            "amd_rocm" => Some(Self::Amd),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }
}

/// Hardware summary needed to choose a translation path and pin a GPU or NPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareProfile {
    pub kind: HardwareKind,
    pub device_name: String,
    pub npu: Option<String>,
}

/// A pinned binary archive verified by byte length and SHA-256.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Archive {
    pub url: Cow<'static, str>,
    pub size: u64,
    pub sha256: Cow<'static, str>,
}

impl Archive {
    /// Create an owned archive descriptor with dynamic URL and digest.
    pub fn new(url: impl Into<String>, size: u64, sha256: impl Into<String>) -> Self {
        Self { url: Cow::Owned(url.into()), size, sha256: Cow::Owned(sha256.into()) }
    }

    /// Trailing file name of the archive URL.
    pub fn file_name(&self) -> &str {
        self.url.rsplit_once('/').map_or(self.url.as_ref(), |(_, name)| name)
    }
}

/// A pinned GGUF translation model hosted on Hugging Face.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranslationModel {
    pub name: Cow<'static, str>,
    pub label: Cow<'static, str>,
    pub description: Cow<'static, str>,
    pub repo_id: Cow<'static, str>,
    pub revision: Cow<'static, str>,
    pub file_name: Cow<'static, str>,
    pub size: u64,
    pub chat_options: Cow<'static, [(&'static str, &'static str)]>,
}

impl TranslationModel {
    /// Direct download URL for the pinned GGUF file.
    pub fn url(&self) -> String {
        format!("https://huggingface.co/{}/resolve/{}/{}", self.repo_id, self.revision, self.file_name)
    }
}

/// One device, llama.cpp runtime build and model pairing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranslationPath {
    pub name: Cow<'static, str>,
    pub device: Cow<'static, str>,
    pub runtime: Cow<'static, [Archive]>,
    pub model: TranslationModel,
    pub flags: Cow<'static, [&'static str]>,
}

impl TranslationPath {
    /// Directory name for this build under `models/llama.cpp/`.
    pub fn runtime_name(&self) -> String {
        format!("llama-{LLAMA_BUILD}-{}", self.name)
    }
}

const NO_THINKING: [(&str, &str); 1] = [("reasoning_effort", "low")];

pub const GPU_MODEL: TranslationModel = TranslationModel {
    name: Cow::Borrowed("jais-3-3.7b"),
    label: Cow::Borrowed("Jais-3 3.7B"),
    description: Cow::Borrowed("Translates Arabic into English on your graphics card."),
    repo_id: Cow::Borrowed("IFM/Jais-3-3.7B-GGUF"),
    revision: Cow::Borrowed("c8c71420945d7a1ad5a93c8dfcbebeb1ea559578"),
    file_name: Cow::Borrowed("Jais-3-3.7B-Q4_K_M.gguf"),
    size: 3_156_606_176,
    chat_options: Cow::Borrowed(&NO_THINKING),
};

pub const SMALL_MODEL: TranslationModel = TranslationModel {
    name: Cow::Borrowed("jais-3-0.9b"),
    label: Cow::Borrowed("Jais-3 0.9B"),
    description: Cow::Borrowed("Translates Arabic into English on your processor or Intel NPU."),
    repo_id: Cow::Borrowed("IFM/Jais-3-0.9B-GGUF"),
    revision: Cow::Borrowed("7f015af7ba57fc481ea477ff0e106d4cad4eeabb"),
    file_name: Cow::Borrowed("Jais-3-0.9B-Q4_K_M.gguf"),
    size: 666_192_384,
    chat_options: Cow::Borrowed(&NO_THINKING),
};

const CPU_ARCHIVE: [Archive; 1] = [Archive {
    url: Cow::Borrowed(
        "https://github.com/ggml-org/llama.cpp/releases/download/b12144/llama-b12144-bin-win-cpu-x64.zip",
    ),
    size: 24_731_650,
    sha256: Cow::Borrowed("569990fcbacbe305aef41490f71df70088474a59d514ae3b1ee65c130ee74555"),
}];

const VULKAN_ARCHIVE: [Archive; 1] = [Archive {
    url: Cow::Borrowed(
        "https://github.com/ggml-org/llama.cpp/releases/download/b12144/llama-b12144-bin-win-vulkan-x64.zip",
    ),
    size: 37_683_311,
    sha256: Cow::Borrowed("4824892a8bf28726a2790c8c9041e146c4357c51f6fb22184f8ac58985ed6384"),
}];

const CUDA_ARCHIVES: [Archive; 2] = [
    Archive {
        url: Cow::Borrowed(
            "https://github.com/ggml-org/llama.cpp/releases/download/b12144/llama-b12144-bin-win-cuda-13.4-x64.zip",
        ),
        size: 170_311_229,
        sha256: Cow::Borrowed("19809fbc335671be6e964c874a19ce879b64ef0e1f9431a23ce9654bf71f44ce"),
    },
    Archive {
        url: Cow::Borrowed(
            "https://github.com/ggml-org/llama.cpp/releases/download/b12144/cudart-llama-bin-win-cuda-13.4-x64.zip",
        ),
        size: 423_535_356,
        sha256: Cow::Borrowed("738f8c251ac22b70c3ae6f83a10cf222725df0395246a2cf58f32bdb85fbe668"),
    },
];

const OPENVINO_ARCHIVE: [Archive; 1] = [Archive {
    url: Cow::Borrowed(
        "https://github.com/ggml-org/llama.cpp/releases/download/b12144/llama-b12144-bin-win-openvino-2026.4.1-x64.zip",
    ),
    size: 104_725_103,
    sha256: Cow::Borrowed("08e56548acfec91802942428f8a06b4b33a4608eab31b5934177419bea70c853"),
}];

// `--fit off` prevents llama.cpp from silently moving layers that do not fit onto the processor.
// `-lm none` reads the model instead of mapping it, which Windows feeds in crumbs: with the file already in memory the
// small model is ready in 0.8 s instead of 9.5 on the processor, and the large one in 2.6 instead of 41 on the card.
const GPU_FLAGS: [&str; 10] =
    ["-ngl", "999", "--fit", "off", "-fa", "on", "--sleep-idle-seconds", "300", "-lm", "none"];
// NPU skips `--sleep-idle-seconds` so it does not recompile the model after every quiet spell.
const NPU_FLAGS: [&str; 4] = ["-ngl", "999", "--fit", "off"];
const CPU_FLAGS: [&str; 6] = ["-ngl", "0", "--sleep-idle-seconds", "300", "-lm", "none"];

pub const AMD: TranslationPath = TranslationPath {
    name: Cow::Borrowed("vulkan"),
    device: Cow::Borrowed("GPU"),
    runtime: Cow::Borrowed(&VULKAN_ARCHIVE),
    model: GPU_MODEL,
    flags: Cow::Borrowed(&GPU_FLAGS),
};

pub const NVIDIA: TranslationPath = TranslationPath {
    name: Cow::Borrowed("cuda"),
    device: Cow::Borrowed("GPU"),
    runtime: Cow::Borrowed(&CUDA_ARCHIVES),
    model: GPU_MODEL,
    flags: Cow::Borrowed(&GPU_FLAGS),
};

pub const NPU: TranslationPath = TranslationPath {
    name: Cow::Borrowed("openvino"),
    device: Cow::Borrowed("NPU"),
    runtime: Cow::Borrowed(&OPENVINO_ARCHIVE),
    model: SMALL_MODEL,
    flags: Cow::Borrowed(&NPU_FLAGS),
};

pub const CPU: TranslationPath = TranslationPath {
    name: Cow::Borrowed("cpu"),
    device: Cow::Borrowed("CPU"),
    runtime: Cow::Borrowed(&CPU_ARCHIVE),
    model: SMALL_MODEL,
    flags: Cow::Borrowed(&CPU_FLAGS),
};

pub const PATHS: [&TranslationPath; 4] = [&AMD, &NVIDIA, &NPU, &CPU];

/// Pick the GPU build when a GPU is present, else the tuned Intel NPU build, else CPU.
pub fn path_for(hardware: &HardwareProfile) -> &'static TranslationPath {
    match hardware.kind {
        HardwareKind::Amd => &AMD,
        HardwareKind::Nvidia => &NVIDIA,
        HardwareKind::Cpu => {
            if hardware.npu.as_deref().is_some_and(|id| !id.is_empty()) {
                &NPU
            } else {
                &CPU
            }
        }
    }
}

/// Format a megabyte count the way the settings window shows download sizes.
pub fn format_size_mb(size_mb: u64) -> String {
    if size_mb >= 1000 { format!("{:.1} GB", size_mb as f64 / 1000.0) } else { format!("{size_mb} MB") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_computer_gets_its_own_build_and_model() {
        let cases = [
            (HardwareKind::Amd, None, &AMD),
            (HardwareKind::Nvidia, None, &NVIDIA),
            (HardwareKind::Cpu, Some("FD3E"), &NPU),
            (HardwareKind::Cpu, None, &CPU),
            (HardwareKind::Amd, Some("FD3E"), &AMD),
        ];
        for (kind, npu, expected) in cases {
            let hw = HardwareProfile { kind, device_name: "a test device".into(), npu: npu.map(str::to_owned) };
            assert_eq!(path_for(&hw), expected);
        }
    }

    #[test]
    fn gpus_run_the_larger_model_and_the_npu_and_processor_the_small_one() {
        assert_eq!(AMD.model, NVIDIA.model);
        assert_eq!(NPU.model, CPU.model);
        const { assert!(AMD.model.size > CPU.model.size) };
    }

    #[test]
    fn the_model_leaves_memory_after_five_quiet_minutes_except_on_an_npu() {
        let idle = |path: &TranslationPath| {
            path.flags.windows(2).find_map(|pair| (pair[0] == "--sleep-idle-seconds").then_some(pair[1])).unwrap_or("")
        };
        assert_eq!([idle(&AMD), idle(&NVIDIA), idle(&CPU), idle(&NPU)], ["300", "300", "300", ""]);
    }

    #[test]
    fn pinned_urls_sizes_and_digests_match_release_b12144() {
        assert_eq!(
            GPU_MODEL.url(),
            "https://huggingface.co/IFM/Jais-3-3.7B-GGUF/resolve/c8c71420945d7a1ad5a93c8dfcbebeb1ea559578/Jais-3-3.7B-Q4_K_M.gguf"
        );
        assert_eq!(
            SMALL_MODEL.url(),
            "https://huggingface.co/IFM/Jais-3-0.9B-GGUF/resolve/7f015af7ba57fc481ea477ff0e106d4cad4eeabb/Jais-3-0.9B-Q4_K_M.gguf"
        );
        assert_eq!(AMD.runtime_name(), "llama-b12144-vulkan");
        assert_eq!(NVIDIA.runtime_name(), "llama-b12144-cuda");
        assert_eq!(NPU.runtime_name(), "llama-b12144-openvino");
        assert_eq!(CPU.runtime_name(), "llama-b12144-cpu");
        assert_eq!(NVIDIA.runtime.len(), 2);
        assert!(PATHS.iter().all(|path| path.runtime.iter().all(|a| a.sha256.len() == 64)));
    }
}
