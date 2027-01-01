//! Arabic-to-English translation and word-by-word glossing over a local llama-server child process.

pub mod api;
pub mod gloss;
pub mod install;
pub mod llama_server;
pub mod models;
pub mod service;
#[cfg(test)]
pub(crate) mod testing;
pub mod translator;
pub mod win32_job;
mod words;
mod zip_unpack;

use std::sync::{Mutex, MutexGuard, PoisonError};

pub use api::{ApiError, MAX_TEXT_CHARS, TranslateResponse, handle_download, handle_status, handle_translate};
pub use gloss::{
    Gloss, GlossError, MAX_GLOSS_CHARS, WORDS_PER_CALL, gloss_grammar, gloss_line, gloss_prompt, is_arabic,
    read_glosses,
};
pub use install::{
    FileDownloadPlan, FileDownloader, INSTALL_JOB_ID, InstallError, InstallJob, WebDownloader, delete_other_builds,
    has_size, installed, missing_bytes, model_file, model_installed, runtime_exe,
};
pub use llama_server::{
    BASE_FLAGS, ChildProcess, Device, Endpoint, ListedDevice, LlamaServer, READINESS_TIMEOUT, REQUEST_TIMEOUT, Server,
    ServerError, ServerLaunch, StartChild, chat, list_devices, log_tail, parse_devices,
};
pub use models::{
    AMD, Archive, CPU, GPU_MODEL, HardwareKind, HardwareProfile, LLAMA_BUILD, NPU, NVIDIA, PATHS, SMALL_MODEL,
    TranslationModel, TranslationPath, format_size_mb, path_for,
};
pub use service::{Done, Downloads, ListDevices, TranslationService, TranslationStatus, TranslationView};
pub use translator::{TRANSLATE_PROMPT, TranslateError, Translation, Translator, WORDS_PER_PIECE, has_arabic, pieces};
pub use win32_job::bind_to_app_lifetime;
pub use words::IN_THE_LOGS;

pub(crate) fn unpoisoned<T: ?Sized>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}
