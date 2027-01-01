//! First-run setup: what this PC has, which model suits it, and a dictation to try. And the buttons beside a model.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use serde_json::{Value, json};
use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

use super::http::{Refusal, Reply, Request};
use super::{Answer, Api, nothing_there, read};
use crate::bindings::{self, Action};
use crate::models::{
    COHERE_NANO, DEFAULT_MODEL, EngineDescriptor, HardwareKind, HardwareProfile, LARGEST_MODEL, MODELS, Model,
    SMALLEST_MODEL, default_model_for, model_supports_batch, windows_languages,
};
use crate::settings::bindings_from_window;
use crate::unpoisoned;
use crate::words::rounded;

const GB: f64 = 1_000_000_000.0;
/// Left free on the drive with the models, so that Windows and the history still have room.
const RESERVE: u64 = 2_000_000_000;
const LOW_MEMORY_BYTES: u64 = 8_000_000_000;
/// Nothing louder than this on the meter's scale in all of a recording: the microphone heard no voice. A quiet room is
/// near 0.15, and speech goes past 0.5.
const SILENT: f64 = 0.2;
/// Writing may take as long as talking did, or this long for a short sentence.
const SLOW_SECONDS: f64 = 2.0;
const PRIVACY_PAGE: &str = "privacy-microphone";

struct Check {
    id: &'static str,
    title: &'static str,
    value: String,
    status: &'static str,
    detail: String,
    settings: &'static str,
}

impl Check {
    fn new(id: &'static str, title: &'static str, status: &'static str, value: impl Into<String>) -> Self {
        Self { id, title, value: value.into(), status, detail: String::new(), settings: "" }
    }

    fn detail(self, detail: impl Into<String>) -> Self {
        Self { detail: detail.into(), ..self }
    }

    fn json(&self) -> Value {
        json!({
            "id": self.id, "title": self.title, "value": self.value, "status": self.status, "detail": self.detail,
            "settings": self.settings,
        })
    }
}

impl Api {
    pub(super) fn is_first_run(&self) -> bool {
        self.first_run.load(Ordering::Acquire)
    }

    /// One row for each thing setup depends on, with the shortcuts and the microphone chosen so far.
    pub(super) fn check_this_pc(&self, request: &Request) -> Answer {
        let (shortcuts, chosen) = read(request, "Skryb couldn't read those choices.", |body| {
            Ok((bindings_from_window(body.items("bindings")?)?, body.text("input_device")?.to_owned()))
        })?;
        let hardware = self.host.hardware_profile();
        if hardware.is_none() {
            self.probe_hardware()?;
        }
        let descriptors = self.host.engine_descriptors();
        let microphones = self.host.microphones(false);
        let label = microphones.iter().find(|one| one.name == chosen).map_or(chosen.as_str(), |one| &one.label);
        let label = if chosen.is_empty() { "Windows default" } else { label };
        let dictate = shortcuts.iter().find(|shortcut| shortcut.action == Action::Dictate);
        let total_memory = self.host.total_memory_bytes().or_else(memory_of_this_pc);
        let checks = [
            graphics(hardware.as_ref(), &descriptors),
            npu(hardware.as_ref()),
            memory(total_memory),
            self.disk(),
            microphone(microphones.len(), label, self.host.microphones_are_blocked()),
            shortcut(
                &dictate.map(|shortcut| bindings::shown(&shortcut.keys)).unwrap_or_default(),
                bindings::check(&shortcuts).err(),
            ),
        ];
        Reply::json(&json!({"checks": checks.each_ref().map(Check::json)}))
    }

    fn disk(&self) -> Check {
        const TITLE: &str = "Free disk space";
        let Ok(free) = self.downloads.room() else { return Check::new("disk", TITLE, "absent", "Couldn't check") };
        let offered = self.offered_in_setup();
        let smallest = offered.iter().map(|model| self.room_needed_for(model)).min().unwrap_or(0);
        let value = format!("{:.1} GB free at {}", free as f64 / GB, self.core.paths.models().display());
        if free < smallest {
            return Check::new("disk", TITLE, "blocker", value).detail(format!(
                "You need {:.1} GB free for the smallest model. Free up some space on that drive first.",
                smallest as f64 / GB
            ));
        }
        Check::new("disk", TITLE, "ok", value).detail("Skryb keeps its models here.")
    }

    fn room_needed_for(&self, model: &Model) -> u64 {
        match self.downloads.room_for(model) {
            0 => 0,
            room => room + RESERVE,
        }
    }

    /// Every model this version can run on some PC, so that setup says why one doesn't run on this one.
    pub(super) fn offered_in_setup(&self) -> Vec<&'static Model> {
        let descriptors = self.host.engine_descriptors();
        MODELS
            .iter()
            .filter(|model| model_supports_batch(model, &descriptors) && model.has_descriptor_in(&descriptors))
            .collect()
    }

    /// Whether `model` is the one for this PC, or why it can't be used here and what to do about it.
    pub(super) fn fit(&self, model: &Model) -> (bool, Value) {
        let Some(hardware) = self.host.hardware_profile() else { return (false, Value::Null) };
        let descriptors = self.host.engine_descriptors();
        let candidates_for = |name: &str| {
            Model::find(name).map(|m| m.candidates_with(Some(&hardware), &descriptors)).unwrap_or_default()
        };
        let runs_here = |model: &Model| !model.candidates_with(Some(&hardware), &descriptors).is_empty();
        let speaks = self.host.display_languages().unwrap_or_else(windows_languages);
        let preferred = default_model_for(hardware.kind, &speaks, candidates_for);
        let pick = [preferred, COHERE_NANO, DEFAULT_MODEL, LARGEST_MODEL, SMALLEST_MODEL]
            .into_iter()
            .filter_map(Model::find)
            .find(|model| runs_here(model));
        if !runs_here(model) {
            let fix = pick.map_or_else(
                || "Skryb can't run any speech model on this PC yet.".to_owned(),
                |pick| format!("Use {} instead.", pick.label),
            );
            return (false, json!({"reason": "This model won't run on your PC.", "fix": fix}));
        }
        let needed = self.room_needed_for(model);
        if let Ok(free) = self.downloads.room()
            && free < needed
        {
            let reason = format!(
                "You need {:.1} GB free for this, and there's {:.1} GB at {}.",
                needed as f64 / GB,
                free as f64 / GB,
                self.core.paths.models().display()
            );
            return (false, json!({"reason": reason, "fix": "Free up some space, or pick a smaller model."}));
        }
        (pick.is_some_and(|pick| pick.name == model.name), Value::Null)
    }

    /// Listen on a microphone while `on`, then say what the chosen model made of it.
    pub(super) fn try_dictation(&self, request: &Request) -> Answer {
        if !self.is_first_run() {
            return Err(nothing_there());
        }
        let which = "Say which microphone, whether to listen, and which model.";
        let (device, is_on, name) = read(request, which, |body| {
            Ok((body.text("device")?.to_owned(), body.flag("on")?, body.text("model")?.to_owned()))
        })?;
        if is_on {
            *unpoisoned(&self.loudest) = 0.0;
            let (loudest, mut meter) = (Arc::clone(&self.loudest), self.meter());
            let heard = move |level: f64| {
                let mut loudest = unpoisoned(&loudest);
                *loudest = loudest.max(level);
                drop(loudest);
                meter(level);
            };
            self.host.start_take(&device, Box::new(heard))?;
            return Reply::done();
        }
        let loudest = *unpoisoned(&self.loudest);
        let is_installed = |model: &&Model| model.is_installed(&self.core.paths.models());
        let model = Model::find(&name).filter(is_installed).filter(|_| loudest >= SILENT);
        let take = self.host.finish_take(model).map_err(|error| {
            log::error!("The dictation to try failed with {name}: {error}");
            let label = model.map_or("The model", |model| model.label);
            Refusal::new(500, format!("{label} didn't run on this PC. Pick another model on step 2 and try again."))
                .with_detail(error)
        })?;
        let (text, seconds) = take.written.unzip();
        let problem = match (&text, seconds) {
            _ if loudest < SILENT => Some("silent"),
            (Some(text), _) if text.trim().is_empty() => Some("no_words"),
            (_, Some(seconds)) if seconds > take.audio_seconds.max(SLOW_SECONDS) => Some("slow"),
            _ => None,
        };
        Reply::json(&json!({
            "text": text,
            "audio_seconds": rounded(take.audio_seconds, 2),
            "transcribe_seconds": seconds.map(|seconds| rounded(seconds, 2)),
            "peak_level": rounded(loudest, 3),
            "problem": problem,
        }))
    }

    /// The window has saved what was chosen, and Skryb starts to work.
    pub(super) fn finish_setup(&self) -> Answer {
        if !self.is_first_run() {
            return Reply::done();
        }
        let chosen = Model::find(&self.core.settings().model_size);
        if !chosen.is_some_and(|model| model.is_installed(&self.core.paths.models())) {
            return Err(Refusal::new(400, "Download a model first."));
        }
        self.end_first_run();
        self.host.setup_done();
        Reply::done()
    }

    // -- the buttons beside a model --

    pub(super) fn start_model_download(&self, name: &str) -> Answer {
        let Some(model) = Model::find_any(name) else {
            return Err(Refusal::new(404, format!("There is no model called '{name}'.")));
        };
        if Model::find(name).is_some() && !model.has_descriptor_in(&self.host.engine_descriptors()) {
            return Err(Refusal::new(501, format!("{} can't run on this PC yet.", model.label)));
        }
        self.refuse_until_licensed(model.name)?;
        self.downloads.start(model);
        Reply::accepted()
    }

    pub(super) fn act_on_model(&self, name: &str, verb: &str) -> Answer {
        let Some(model) = Model::find_any(name) else {
            return Err(Refusal::new(404, format!("There is no model called '{name}'.")));
        };
        match verb {
            "pause" => self.downloads.pause(model),
            "resume" => self.downloads.resume(model),
            "cancel" => self.downloads.cancel(model),
            _ => self.delete_model(model)?,
        }
        Reply::accepted()
    }

    fn delete_model(&self, model: &Model) -> Result<(), Refusal> {
        let label = model.label;
        let refused = |why: String| Err(Refusal::new(409, why));
        if self.core.settings().model_size == model.name && !self.is_first_run() {
            return refused(format!("You're using {label}. Switch to another model before you delete it."));
        }
        if !self.is_first_run() && *unpoisoned(&self.live_model) == model.name {
            return refused(format!(
                "Skryb still uses {label} until the model you picked has loaded. Delete it after that."
            ));
        }
        if self.downloads.is_on_its_way(model) {
            return refused(format!("{label} is still downloading. Cancel that first."));
        }
        self.core.bus.publish(&crate::events::Event::ModelDeletionStarted { name: model.name.to_owned() });
        match self.downloads.delete(model) {
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied || error.raw_os_error() == Some(32) => {
                log::warn!("{label} isn't deleted: {error}");
                refused(format!(
                    "{label} is helping with what's running now, so nothing was deleted. Switch to another model or end the meeting, then delete it."
                ))
            }
            done => Ok(done?),
        }
    }
}

fn graphics(hardware: Option<&HardwareProfile>, descriptors: &[EngineDescriptor]) -> Check {
    const TITLE: &str = "Graphics card";
    let Some(hardware) = hardware else { return Check::new("graphics", TITLE, "pending", "Checking…") };
    if let Some(problem) = hardware.problem.as_deref().filter(|p| !p.is_empty()) {
        return Check::new("graphics", TITLE, "warning", "Not in use")
            .detail(format!("{problem} Until then your processor does the work."));
    }
    let runs = MODELS.iter().any(|model| !model.candidates_with(Some(hardware), descriptors).is_empty());
    if !runs {
        return Check::new("graphics", TITLE, "blocker", "None Skryb can use")
            .detail("Skryb can't run any speech model on this PC yet.");
    }
    if hardware.kind == HardwareKind::Cpu {
        return Check::new("graphics", TITLE, "absent", "None Skryb can use")
            .detail("Skryb will use your processor instead. The Small model is made for that.");
    }
    if hardware.native_engine_supports() {
        Check::new("graphics", TITLE, "ok", &hardware.device_name).detail("Skryb is at its fastest on this card.")
    } else {
        Check::new("graphics", TITLE, "warning", &hardware.device_name)
            .detail("Skryb works on this card, but it isn't tuned for it yet, so it'll be slower.")
    }
}

fn npu(hardware: Option<&HardwareProfile>) -> Check {
    const TITLE: &str = "Intel NPU";
    let Some(hardware) = hardware else { return Check::new("npu", TITLE, "pending", "Checking…") };
    if hardware.npu.is_some() || hardware.has_npu {
        Check::new("npu", TITLE, "ok", "Found").detail("Skryb can run on it.")
    } else {
        Check::new("npu", TITLE, "absent", "Not found").detail("That's fine. Skryb doesn't need one.")
    }
}

fn memory(total: Option<u64>) -> Check {
    const TITLE: &str = "Memory";
    let Some(total) = total else { return Check::new("memory", TITLE, "absent", "Couldn't check") };
    let gigabytes = total as f64 / GB;
    let is_little = total < LOW_MEMORY_BYTES;
    let check = Check::new("memory", TITLE, if is_little { "warning" } else { "ok" }, format!("{gigabytes:.1} GB"));
    if is_little { check.detail("That's not much. Pick the Small model, which needs under 1 GB.") } else { check }
}

pub(crate) fn memory_of_this_pc() -> Option<u64> {
    let mut status = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: `status` outlives the call and says how long it is.
    unsafe { GlobalMemoryStatusEx(&mut status) }.ok()?;
    Some(status.ullTotalPhys)
}

fn microphone(count: usize, chosen: &str, is_blocked: bool) -> Check {
    const TITLE: &str = "Microphone";
    let found = format!("{count} found");
    if is_blocked {
        let blocked = Check::new("microphone", TITLE, "blocker", found).detail(
            "Windows is blocking the microphone for Skryb. Allow it in Windows' settings, then press Check again.",
        );
        return Check { settings: PRIVACY_PAGE, ..blocked };
    }
    if count == 0 {
        return Check::new("microphone", TITLE, "blocker", "None found")
            .detail("Plug in a microphone or headset, then press Check again.");
    }
    Check::new("microphone", TITLE, "ok", found).detail(format!("Using {chosen}."))
}

fn shortcut(shown: &str, problem: Option<String>) -> Check {
    const TITLE: &str = "Dictation shortcut";
    match problem {
        Some(problem) => {
            Check::new("shortcut", TITLE, "blocker", if shown.is_empty() { "Not set" } else { shown }).detail(problem)
        }
        None => Check::new("shortcut", TITLE, "ok", shown),
    }
}
