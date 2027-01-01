use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::coordinator::CoachCoordinator;
use crate::handlers::CoachApi;
use crate::models::{
    CoachBrief, CoachEvent, CoachPoint, CoachReply, CoachSettings, CoachState, SummaryReply, TokenUsage,
};
use crate::prompt::ChatMessage;
use crate::provider::{CoachProvider, CoachProviderError};
use crate::secrets::{PassthroughCipher, SecretStore};
use crate::storage::save_coach_state;
use crate::tests::write_meeting_transcript;
use crate::util::testing::Scratch;
use crate::util::{SUMMARY_MD, write_atomic};

struct StubProvider;

impl CoachProvider for StubProvider {
    fn check(
        &self,
        _system_prompt: &str,
        _messages: &[ChatMessage],
        _schema: &Value,
        _model: &str,
    ) -> Result<CoachReply, CoachProviderError> {
        Ok(CoachReply {
            raw_text: r#"{"point_updates":[],"suggestions":[]}"#.to_owned(),
            point_updates: Vec::new(),
            suggestions: Vec::new(),
            usage: TokenUsage { input_tokens: 100, output_tokens: 20, ..TokenUsage::default() },
            model: "claude-sonnet-5-5".to_owned(),
        })
    }

    fn summarize(
        &self,
        _system_prompt: &str,
        _user_prompt: &str,
        _model: &str,
    ) -> Result<SummaryReply, CoachProviderError> {
        Ok(SummaryReply {
            markdown: "## Overview\n\nSummary built over HTTP.".to_owned(),
            usage: TokenUsage { input_tokens: 250, output_tokens: 60, ..TokenUsage::default() },
            model: "claude-sonnet-5-5".to_owned(),
        })
    }

    fn test_connection(&self, model: &str) -> Result<String, CoachProviderError> {
        Ok(format!("Connected to Claude ({model})."))
    }
}

struct TestRig {
    _dir: Scratch,
    meetings_root: PathBuf,
    settings: Arc<Mutex<CoachSettings>>,
    recording_ids: Arc<Mutex<HashSet<String>>>,
    live_folders: Arc<Mutex<HashMap<String, PathBuf>>>,
    events: Arc<Mutex<Vec<CoachEvent>>>,
    coordinator: Arc<CoachCoordinator>,
    api: CoachApi,
}

impl TestRig {
    fn new(fail_writes_with_permission: bool) -> Self {
        let dir = Scratch::new();
        let meetings_root = dir.join("Meetings");
        fs::create_dir_all(&meetings_root).unwrap();
        let settings = Arc::new(Mutex::new(CoachSettings::default()));
        let recording_ids = Arc::new(Mutex::new(HashSet::new()));
        let live_folders = Arc::new(Mutex::new(HashMap::new()));
        let events = Arc::new(Mutex::new(Vec::new()));

        let secrets = Arc::new(SecretStore::with_cipher(dir.join("secrets.bin"), Arc::new(PassthroughCipher)));
        let settings_clone = Arc::clone(&settings);
        let root_clone = meetings_root.clone();
        let events_clone = Arc::clone(&events);

        let coordinator = Arc::new(CoachCoordinator::with_writer(
            secrets,
            dir.join("coach_draft.json"),
            Arc::new(move || settings_clone.lock().unwrap().clone()),
            Arc::new(move || root_clone.clone()),
            Arc::new(move |ev| events_clone.lock().unwrap().push(ev)),
            Arc::new(|_| Arc::new(StubProvider) as Arc<dyn CoachProvider>),
            Arc::new(|| "2026-12-19T14:00:00".to_owned()),
            Arc::new(move |path, text, prev| {
                if fail_writes_with_permission {
                    Err(io::Error::new(io::ErrorKind::PermissionDenied, "Permission denied"))
                } else {
                    write_atomic(path, text, prev)
                }
            }),
        ));

        let root_for_api = meetings_root.clone();
        let live_for_api = Arc::clone(&live_folders);
        let rec_for_api = Arc::clone(&recording_ids);
        let api = CoachApi::new(
            Arc::clone(&coordinator),
            Arc::new(move || root_for_api.clone()),
            Arc::new(move |id| live_for_api.lock().unwrap().get(id).cloned()),
            Arc::new(move |id| rec_for_api.lock().unwrap().contains(id)),
        );

        Self { _dir: dir, meetings_root, settings, recording_ids, live_folders, events, coordinator, api }
    }
}

impl Drop for TestRig {
    fn drop(&mut self) {
        self.coordinator.dispose();
    }
}

#[test]
fn api_key_routes_work_without_leaking_the_key() {
    let rig = TestRig::new(false);
    let raw_key = "sk-ant-api03-never-leak-this-secret-8899";

    let resp = rig.api.handle("GET", &["coach", "status"], &Value::Null).unwrap().unwrap();
    assert_eq!(resp.status, 200);
    assert_eq!(resp.body["configured"], false);

    let saved = rig.api.handle("PUT", &["coach", "api-key"], &json!({"key": raw_key})).unwrap().unwrap();
    assert_eq!(saved.status, 200);
    assert_eq!(saved.body["configured"], true);
    assert_eq!(saved.body["hint"], "sk-ant-\u{2026}8899");
    assert!(!saved.body.to_string().contains(raw_key));

    let tested = rig.api.handle("POST", &["coach", "test"], &Value::Null).unwrap().unwrap();
    assert_eq!(tested.status, 200);
    assert!(tested.body["message"].as_str().unwrap().contains("Connected to Claude"));

    *rig.settings.lock().unwrap() = CoachSettings {
        enabled: true,
        model: "claude-fable-5-2".to_owned(),
        interval_seconds: 15,
        max_cost_usd: 5.0,
        auto_summarize: true,
    };
    rig.events.lock().unwrap().clear();
    rig.api.publish_status();

    let events = rig.events.lock().unwrap().clone();
    assert_eq!(events.len(), 1);
    let event_json = serde_json::to_value(&events[0]).unwrap();
    assert_eq!(event_json["type"], "status");
    assert_eq!(event_json["status"]["ready"], true);
    assert_eq!(event_json["status"]["model"], "claude-fable-5-2");
    assert_eq!(event_json["status"]["max_cost_usd"], 5.0);
    assert_eq!(event_json["status"]["auto_summarize"], true);

    let cleared = rig.api.handle("DELETE", &["coach", "api-key"], &Value::Null).unwrap().unwrap();
    assert_eq!(cleared.status, 200);
    assert_eq!(cleared.body["configured"], false);
}

#[test]
fn what_cannot_be_saved_is_told_in_sentences() {
    let rig = TestRig::new(true);
    let meeting_id = "2026-12-19 16-00 \u{00dc}bergabe";
    let folder = rig.meetings_root.join(meeting_id);
    write_meeting_transcript(
        &folder,
        "2026-12-19T16:00:00",
        &[("me", 0, 1.0, 3.0, "The keys are with the caretaker.")],
    );
    let mut initial = CoachState::saved(meeting_id);
    initial.points.push(CoachPoint::open("p1", "Agree dates"));
    save_coach_state(&folder, &initial).unwrap();

    let point_err = rig
        .api
        .handle("POST", &["meetings", meeting_id, "coach", "points", "p1", "status"], &json!({"status": "covered"}))
        .unwrap()
        .unwrap_err();
    let draft_err = rig
        .api
        .handle("PUT", &["coach", "draft"], &json!({"context": "Partner review", "points": []}))
        .unwrap()
        .unwrap_err();

    let why =
        "Windows won't let Skryb use that file or folder. Close any program that has it open, or pick another folder.";
    assert_eq!(point_err.status, 400);
    assert_eq!(point_err.error, format!("Couldn't save that change. {why}"));
    assert_eq!(draft_err.status, 400);
    assert_eq!(draft_err.error, format!("Couldn't save what you wrote. {why}"));
}

#[test]
fn brief_draft_live_controls_and_on_demand_summary_work_over_coach_api() {
    let rig = TestRig::new(false);
    rig.settings.lock().unwrap().enabled = true;
    rig.api.handle("PUT", &["coach", "api-key"], &json!({"key": "sk-ant-api03-http-flow-4455"})).unwrap().unwrap();

    let draft = rig
        .api
        .handle(
            "PUT",
            &["coach", "draft"],
            &json!({"context": "Partner review", "points": ["Confirm roadmap", "Agree dates"]}),
        )
        .unwrap()
        .unwrap();
    assert_eq!(draft.status, 200);
    assert_eq!(draft.body["points"].as_array().unwrap().len(), 2);

    let got_draft = rig.api.handle("GET", &["coach", "draft"], &Value::Null).unwrap().unwrap();
    assert_eq!(got_draft.body, draft.body);

    let meeting_id = "2026-12-19 14-00 Partner";
    let folder = rig.meetings_root.join(meeting_id);
    write_meeting_transcript(
        &folder,
        "2026-12-19T14:00:00",
        &[("me", 0, 1.0, 5.0, "Let's confirm the roadmap and launch dates.")],
    );
    rig.recording_ids.lock().unwrap().insert(meeting_id.to_owned());
    rig.live_folders.lock().unwrap().insert(meeting_id.to_owned(), folder.clone());
    rig.coordinator.on_meeting_started(meeting_id, folder.clone(), false);

    let state = rig.api.handle("GET", &["meetings", meeting_id, "coach"], &Value::Null).unwrap().unwrap();
    assert_eq!(state.status, 200);
    assert_eq!(state.body["context"], "Partner review");

    let point_id = state.body["points"][0]["id"].as_str().unwrap().to_owned();
    let updated = rig
        .api
        .handle(
            "POST",
            &["meetings", meeting_id, "coach", "points", &point_id, "status"],
            &json!({"status": "covered"}),
        )
        .unwrap()
        .unwrap();
    assert_eq!(updated.status, 200);
    assert_eq!(updated.body["points"][0]["status"], "covered");

    let paused = rig.api.handle("POST", &["meetings", meeting_id, "coach", "pause"], &Value::Null).unwrap().unwrap();
    assert_eq!(paused.status, 200);
    assert_eq!(paused.body["status"], "paused");

    let resumed = rig.api.handle("POST", &["meetings", meeting_id, "coach", "resume"], &Value::Null).unwrap().unwrap();
    assert_eq!(resumed.status, 200);
    assert_eq!(resumed.body["status"], "watching");

    let nudged = rig.api.handle("POST", &["meetings", meeting_id, "coach", "nudge"], &Value::Null).unwrap().unwrap();
    assert_eq!(nudged.status, 200);

    let dismissed = rig
        .api
        .handle("POST", &["meetings", meeting_id, "coach", "suggestions", "s1", "dismiss"], &Value::Null)
        .unwrap()
        .unwrap();
    assert_eq!(dismissed.status, 200);

    let brief_updated = rig
        .api
        .handle(
            "PUT",
            &["meetings", meeting_id, "coach", "brief"],
            &json!({"context": "Updated partner review", "points": [{"id": point_id, "text": "Confirm roadmap"}]}),
        )
        .unwrap()
        .unwrap();
    assert_eq!(brief_updated.status, 200);
    assert_eq!(brief_updated.body["context"], "Updated partner review");
    assert_eq!(brief_updated.body["points"][0]["status"], "covered");

    let refused =
        rig.api.handle("POST", &["meetings", meeting_id, "coach", "summary"], &Value::Null).unwrap().unwrap_err();
    assert_eq!(refused.status, 400);
    assert!(refused.error.contains("Stop the meeting"));

    rig.recording_ids.lock().unwrap().clear();
    rig.coordinator.on_meeting_stopping(meeting_id);
    rig.coordinator.on_meeting_saved(meeting_id, meeting_id, folder.clone(), false);

    let summary_started =
        rig.api.handle("POST", &["meetings", meeting_id, "coach", "summary"], &Value::Null).unwrap().unwrap();
    assert_eq!(summary_started.status, 202);
    assert_eq!(summary_started.body["started"], true);

    let deadline = Instant::now() + Duration::from_secs(3);
    while !folder.join(SUMMARY_MD).is_file() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(fs::read_to_string(folder.join(SUMMARY_MD)).unwrap().contains("Summary built over HTTP."));
}

#[test]
fn routes_validate_bodies_and_emit_all_four_sse_event_shapes() {
    let rig = TestRig::new(false);

    assert!(rig.api.handle("GET", &["settings"], &Value::Null).is_none());

    let bad_key = rig.api.handle("PUT", &["coach", "api-key"], &json!({})).unwrap().unwrap_err();
    assert_eq!(bad_key.status, 400);
    assert_eq!(bad_key.error, "Send the API key as text.");

    let bad_draft_obj = rig.api.handle("PUT", &["coach", "draft"], &json!(123)).unwrap().unwrap_err();
    assert_eq!(bad_draft_obj.status, 400);
    assert_eq!(bad_draft_obj.error, "Send the meeting brief as a JSON object.");

    let bad_ctx =
        rig.api.handle("PUT", &["coach", "draft"], &json!({"context": null, "points": []})).unwrap().unwrap_err();
    assert_eq!(bad_ctx.status, 400);
    assert_eq!(bad_ctx.error, "Meeting context must be text.");

    let bad_pts =
        rig.api.handle("PUT", &["coach", "draft"], &json!({"context": "ok", "points": "nope"})).unwrap().unwrap_err();
    assert_eq!(bad_pts.status, 400);
    assert_eq!(bad_pts.error, "Meeting points must be a list.");

    let missing_meeting = rig.api.handle("GET", &["meetings", "missing", "coach"], &Value::Null).unwrap().unwrap_err();
    assert_eq!(missing_meeting.status, 404);

    let not_live =
        rig.api.handle("POST", &["meetings", "missing", "coach", "pause"], &Value::Null).unwrap().unwrap_err();
    assert_eq!(not_live.status, 400);
    assert_eq!(not_live.error, "You can only do that while the meeting is running.");

    let sse_shapes = [
        serde_json::to_value(CoachEvent::Status { status: rig.coordinator.status() }).unwrap(),
        serde_json::to_value(CoachEvent::Draft { draft: CoachBrief::default() }).unwrap(),
        serde_json::to_value(CoachEvent::State { id: "m1".to_owned(), coach: Box::new(CoachState::idle("m1")) })
            .unwrap(),
        serde_json::to_value(CoachEvent::Summary {
            id: "m1".to_owned(),
            status: "ready".to_owned(),
            error: String::new(),
        })
        .unwrap(),
    ];
    assert_eq!(sse_shapes[0]["type"], "status");
    assert!(sse_shapes[0]["status"].is_object());
    assert_eq!(sse_shapes[1]["type"], "draft");
    assert!(sse_shapes[1]["draft"].is_object());
    assert_eq!(sse_shapes[2]["type"], "state");
    assert_eq!(sse_shapes[2]["id"], "m1");
    assert!(sse_shapes[2]["coach"].is_object());
    assert_eq!(sse_shapes[3]["type"], "summary");
    assert_eq!(sse_shapes[3]["id"], "m1");
    assert_eq!(sse_shapes[3]["status"], "ready");
    assert_eq!(sse_shapes[3]["error"], "");
}
