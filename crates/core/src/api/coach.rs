//! All 14 meeting coach endpoints backed by `skryb_coach::CoachApi`.

use std::path::PathBuf;
use std::sync::Arc;

use skryb_coach::{
    ApiError as CoachApiError, CoachApi, CoachCoordinator, CoachEvent, CoachSettings, SecretStore, default_draft_path,
};

use super::Answer;
use super::http::{Refusal, Reply, Request};
use super::hub::Hub;
use crate::core::Core;
use crate::host::Host;

pub(super) struct CoachState {
    api: CoachApi,
}

impl CoachState {
    pub(super) fn new(core: Arc<Core>, host: Arc<dyn Host>, hub: Arc<Hub>) -> Self {
        let coordinator = host.coach_coordinator().unwrap_or_else(|| default_coordinator(Arc::clone(&core), hub));
        let folder_core = Arc::clone(&core);
        let live_host = Arc::clone(&host);
        let recording_host = Arc::clone(&host);
        let api = CoachApi::new(
            coordinator,
            Arc::new(move || PathBuf::from(folder_core.settings().meetings.folder)),
            Arc::new(move |id| live_host.live_meeting_session(id).map(|session| session.folder)),
            Arc::new(move |id| recording_host.live_meeting_session(id).is_some_and(|session| session.is_recording)),
        );
        Self { api }
    }

    pub(super) fn publish_status(&self) {
        self.api.publish_status();
    }

    /// Whether the summary of meeting `id` is being written, which ends in the folder it began in.
    pub(super) fn is_summarizing(&self, id: &str) -> bool {
        self.api.meeting_state(id).is_ok_and(|state| state.body["summarizing"] == true)
    }

    pub(super) fn handle(&self, method: &str, path: &[&str], request: &Request) -> Option<Answer> {
        let result = self.api.handle(method, path, &request.body)?;
        Some(match result {
            Ok(response) => Reply::json_status(response.status, &response.body),
            Err(error) => Err(coach_refusal(error)),
        })
    }
}

fn default_coordinator(core: Arc<Core>, hub: Arc<Hub>) -> Arc<CoachCoordinator> {
    let secrets = Arc::new(SecretStore::new(core.paths.base.join("secrets.bin")));
    let draft_path = default_draft_path(&core.paths.base);
    let settings_core = Arc::clone(&core);
    let folder_core = Arc::clone(&core);
    Arc::new(CoachCoordinator::new(
        secrets,
        draft_path,
        Arc::new(move || coach_settings_from(&settings_core)),
        Arc::new(move || PathBuf::from(folder_core.settings().meetings.folder)),
        Arc::new(move |event: CoachEvent| hub.publish("coach", &event)),
    ))
}

fn coach_settings_from(core: &Core) -> CoachSettings {
    let coach = core.settings().coach;
    CoachSettings {
        enabled: coach.enabled,
        model: coach.model,
        interval_seconds: u32::try_from(coach.interval_seconds).unwrap_or(25),
        max_cost_usd: coach.max_cost_usd,
        auto_summarize: coach.auto_summarize,
    }
}

fn coach_refusal(error: CoachApiError) -> Refusal {
    let refusal = Refusal::new(error.status, error.error);
    if error.detail.is_empty() { refusal } else { refusal.with_detail(error.detail) }
}
