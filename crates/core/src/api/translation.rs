//! Show English endpoints: translation model status, download trigger, and Arabic-to-English History translation.

use serde_json::json;
use skryb_translate::api::{
    ApiError as TranslateApiError, handle_download, handle_status, handle_translate, parse_translate_text,
};
use skryb_translate::{
    HardwareKind as TranslateHardwareKind, HardwareProfile as TranslateHardware, INSTALL_JOB_ID, format_size_mb,
    installed, missing_bytes, path_for,
};

use super::http::{Refusal, Reply, Request};
use super::{Answer, Api};
use crate::models::{HardwareKind, HardwareProfile};

impl Api {
    pub(super) fn route_translation(&self, method: &str, path: &[&str], request: &Request) -> Option<Answer> {
        Some(match (method, path) {
            ("GET", ["translation"]) => self.translation_status(),
            ("POST", ["translation"]) => self.translate_text(request),
            ("POST", ["translation", "download"]) => self.download_translation(),
            _ => return None,
        })
    }

    pub(super) fn is_translation_installed(&self) -> bool {
        if let Some(service) = self.host.translation_service() {
            return service.installed();
        }
        let path = path_for(&translate_hardware(self.host.hardware_profile().as_ref()));
        installed(&self.core.paths.models(), path)
    }

    fn translation_status(&self) -> Answer {
        let download = self.download_shown(INSTALL_JOB_ID);
        if let Some(service) = self.host.translation_service() {
            return Reply::json(&handle_status(&service, download));
        }
        let path = path_for(&translate_hardware(self.host.hardware_profile().as_ref()));
        let models_dir = self.core.paths.models();
        let missing = missing_bytes(&models_dir, path);
        let size_mb = (missing as f64 / 1e6).round_ties_even() as u64;
        Reply::json(&json!({
            "name": INSTALL_JOB_ID,
            "label": path.model.label.as_ref(),
            "description": path.model.description.as_ref(),
            "display_size": format_size_mb(size_mb),
            "installed": missing == 0,
            "device": null,
            "device_name": null,
            "error": null,
            "download": download,
        }))
    }

    fn translate_text(&self, request: &Request) -> Answer {
        let enabled = self.core.settings().show_english;
        if let Some(service) = self.host.translation_service() {
            let response = handle_translate(&service, enabled, &request.body).map_err(translate_refusal)?;
            return Reply::json(&response);
        }
        let _ = parse_translate_text(&request.body).map_err(translate_refusal)?;
        if !enabled {
            return Err(Refusal::new(409, "Show English under Arabic is off."));
        }
        if !self.is_translation_installed() {
            return Err(Refusal::new(409, "The translation model is still downloading."));
        }
        Err(Refusal::new(503, "Couldn't translate this. Translation isn't running yet."))
    }

    fn download_translation(&self) -> Answer {
        let enabled = self.core.settings().show_english;
        if let Some(service) = self.host.translation_service() {
            handle_download(&service, enabled).map_err(translate_refusal)?;
            return Reply::accepted();
        }
        if !enabled {
            return Err(Refusal::new(409, "Turn on Show English first."));
        }
        self.host.install_translation();
        Reply::accepted()
    }
}

fn translate_hardware(profile: Option<&HardwareProfile>) -> TranslateHardware {
    match profile {
        Some(hw) => TranslateHardware {
            kind: match hw.kind {
                HardwareKind::Nvidia => TranslateHardwareKind::Nvidia,
                HardwareKind::Amd => TranslateHardwareKind::Amd,
                HardwareKind::Cpu => TranslateHardwareKind::Cpu,
            },
            device_name: hw.device_name.clone(),
            npu: hw.npu.clone(),
        },
        None => TranslateHardware { kind: TranslateHardwareKind::Cpu, device_name: String::new(), npu: None },
    }
}

fn translate_refusal(error: TranslateApiError) -> Refusal {
    let refusal = Refusal::new(error.status, error.error);
    match error.detail {
        Some(detail) => refusal.with_detail(detail),
        None => refusal,
    }
}
