use std::collections::VecDeque;
use std::fs;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::coordinator::CoachCoordinator;
use crate::models::{
    COACH_JSON, CoachBrief, CoachEvent, CoachPoint, CoachReply, CoachSettings, PointUpdate, SuggestionDraft,
    SummaryReply, TokenUsage,
};
use crate::prompt::ChatMessage;
use crate::provider::{CoachProvider, CoachProviderError};
use crate::secrets::{PassthroughCipher, SecretStore};
use crate::session::{LiveCoachOptions, LiveCoachSession};
use crate::tests::write_meeting_transcript;
use crate::util::testing::Scratch;
use crate::util::{IN_THE_LOGS, PREVIOUS_SUMMARY_MD, SUMMARY_MD, write_atomic};

struct Clock {
    now: Mutex<f64>,
}

impl Clock {
    fn new(start: f64) -> Arc<Self> {
        Arc::new(Self { now: Mutex::new(start) })
    }

    fn get(&self) -> f64 {
        *self.now.lock().unwrap()
    }

    fn advance(&self, seconds: f64) {
        *self.now.lock().unwrap() += seconds;
    }
}

struct FakeProvider {
    check_calls: Mutex<Vec<Vec<ChatMessage>>>,
    summary_calls: Mutex<Vec<String>>,
    next_replies: Mutex<VecDeque<Result<CoachReply, CoachProviderError>>>,
    next_summary: Mutex<Result<SummaryReply, CoachProviderError>>,
    panic_next: AtomicBool,
}

impl FakeProvider {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            check_calls: Mutex::new(Vec::new()),
            summary_calls: Mutex::new(Vec::new()),
            next_replies: Mutex::new(VecDeque::new()),
            next_summary: Mutex::new(Ok(SummaryReply {
                markdown: "## Overview\n\nAligned on launch dates.".to_owned(),
                usage: TokenUsage { input_tokens: 400, cache_write_tokens: 0, cache_read_tokens: 0, output_tokens: 80 },
                model: "claude-sonnet-5-5".to_owned(),
            })),
            panic_next: AtomicBool::new(false),
        })
    }

    fn push_reply(&self, outcome: Result<CoachReply, CoachProviderError>) {
        self.next_replies.lock().unwrap().push_back(outcome);
    }

    fn set_summary(&self, outcome: Result<SummaryReply, CoachProviderError>) {
        *self.next_summary.lock().unwrap() = outcome;
    }
}

impl CoachProvider for FakeProvider {
    fn check(
        &self,
        _system_prompt: &str,
        messages: &[ChatMessage],
        _schema: &Value,
        model: &str,
    ) -> Result<CoachReply, CoachProviderError> {
        self.check_calls.lock().unwrap().push(messages.to_vec());
        if self.panic_next.swap(false, Ordering::AcqRel) {
            panic!("simulated coach provider panic");
        }
        if let Some(outcome) = self.next_replies.lock().unwrap().pop_front() {
            return outcome;
        }
        Ok(CoachReply {
            raw_text: r#"{"point_updates":[],"suggestions":[]}"#.to_owned(),
            point_updates: Vec::new(),
            suggestions: Vec::new(),
            usage: TokenUsage { input_tokens: 100, cache_write_tokens: 0, cache_read_tokens: 0, output_tokens: 20 },
            model: model.to_owned(),
        })
    }

    fn summarize(
        &self,
        _system_prompt: &str,
        user_prompt: &str,
        _model: &str,
    ) -> Result<SummaryReply, CoachProviderError> {
        self.summary_calls.lock().unwrap().push(user_prompt.to_owned());
        self.next_summary.lock().unwrap().clone()
    }

    fn test_connection(&self, model: &str) -> Result<String, CoachProviderError> {
        Ok(format!("Connected to Claude ({model})."))
    }
}

fn twenty_words(prefix: &str) -> String {
    format!(
        "{prefix} reviewed the full LedgerLine onboarding schedule, confirmed FormDeck ownership, checked two regional beds, and agreed on the next review."
    )
}

fn session_options(settings: CoachSettings, provider: Arc<FakeProvider>, clock: Arc<Clock>) -> LiveCoachOptions {
    let mut opts = LiveCoachOptions::new(
        Arc::new(move || settings.clone()),
        Arc::new(move || Some(Arc::clone(&provider) as Arc<dyn CoachProvider>)),
        Arc::new(|_| {}),
    );
    opts.monotonic = Arc::new(move || clock.get());
    opts.start_worker = false;
    opts
}

#[test]
fn coach_stays_completely_silent_without_brief_or_when_disabled() {
    let dir = Scratch::new();
    let folder = dir.join("2026-12-19 10-00");
    fs::create_dir(&folder).unwrap();
    let provider = FakeProvider::new();
    let clock = Clock::new(100.0);

    let session = LiveCoachSession::new(
        "2026-12-19 10-00",
        folder.clone(),
        CoachBrief::default(),
        session_options(
            CoachSettings { enabled: true, interval_seconds: 20, ..CoachSettings::default() },
            Arc::clone(&provider),
            Arc::clone(&clock),
        ),
    );
    session.on_entry(0, "them:0", 1.0, &twenty_words("We"));
    clock.advance(60.0);

    assert!(!session.run_once());
    assert!(provider.check_calls.lock().unwrap().is_empty());
    assert!(!folder.join(COACH_JSON).exists());
}

#[test]
fn coach_respects_word_threshold_interval_quiet_fallback_and_manual_nudge() {
    let dir = Scratch::new();
    let folder = dir.join("2026-12-19 10-05");
    fs::create_dir(&folder).unwrap();
    let provider = FakeProvider::new();
    let clock = Clock::new(100.0);
    let brief = CoachBrief {
        context: "Keep scope tight.".to_owned(),
        points: vec![CoachPoint::open("p1", "Confirm timeline")],
    };

    let session = LiveCoachSession::new(
        "2026-12-19 10-05",
        folder,
        brief,
        session_options(
            CoachSettings { enabled: true, interval_seconds: 25, ..CoachSettings::default() },
            Arc::clone(&provider),
            Arc::clone(&clock),
        ),
    );

    session.on_entry(0, "them:0", 2.0, "Hey everyone ready?");
    assert!(!session.run_once());
    assert_eq!(provider.check_calls.lock().unwrap().len(), 0);

    session.request_nudge().unwrap();
    assert!(session.run_once());
    assert_eq!(provider.check_calls.lock().unwrap().len(), 1);

    session.on_entry(1, "me:0", 8.0, &twenty_words("I"));
    clock.advance(10.0);
    assert!(!session.run_once());
    assert_eq!(provider.check_calls.lock().unwrap().len(), 1);

    clock.advance(20.0);
    assert!(session.run_once());
    let calls = provider.check_calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[1].len(), 3);
    drop(calls);

    // Fewer than 20 words still fires once the 45s quiet fallback elapses.
    session.on_entry(2, "them:0", 55.0, "Sounds good.");
    clock.advance(30.0);
    assert!(!session.run_once());
    clock.advance(20.0);
    assert!(session.run_once());
    assert_eq!(provider.check_calls.lock().unwrap().len(), 3);
}

#[test]
fn manual_point_overrides_and_dismissed_suggestions_survive_ai_updates() {
    let dir = Scratch::new();
    let folder = dir.join("2026-12-19 10-10");
    fs::create_dir(&folder).unwrap();
    let provider = FakeProvider::new();
    let clock = Clock::new(100.0);
    let brief = CoachBrief {
        context: "Sales discovery.".to_owned(),
        points: vec![CoachPoint::open("p1", "Confirm budget"), CoachPoint::open("p2", "Confirm launch date")],
    };

    let session = LiveCoachSession::new(
        "2026-12-19 10-10",
        folder,
        brief,
        session_options(
            CoachSettings { enabled: true, interval_seconds: 15, ..CoachSettings::default() },
            Arc::clone(&provider),
            Arc::clone(&clock),
        ),
    );

    session.set_point_status("p1", "covered").unwrap();
    session.on_entry(0, "them:0", 14.5, &twenty_words("Marta"));
    provider.push_reply(Ok(CoachReply {
        raw_text: r#"{"point_updates":[],"suggestions":[]}"#.to_owned(),
        point_updates: vec![
            PointUpdate {
                id: "p1".to_owned(),
                status: "open".to_owned(),
                note: "AI tries to revert".to_owned(),
                entry_id: None,
            },
            PointUpdate {
                id: "p2".to_owned(),
                status: "partial".to_owned(),
                note: "Mentioned Q3 loosely".to_owned(),
                entry_id: Some(0),
            },
        ],
        suggestions: vec![
            SuggestionDraft {
                kind: "ask".to_owned(),
                text: "Ask for a firm Q3 launch date.".to_owned(),
                point_id: Some("p2".to_owned()),
            },
            SuggestionDraft {
                kind: "ask".to_owned(),
                text: "Ask for a firm Q3 launch date!".to_owned(),
                point_id: Some("p2".to_owned()),
            },
        ],
        usage: TokenUsage { input_tokens: 200, output_tokens: 40, ..TokenUsage::default() },
        model: "claude-sonnet-5-5".to_owned(),
    }));

    assert!(session.run_once());
    let snap = session.snapshot();
    let p1 = snap.points.iter().find(|p| p.id == "p1").unwrap();
    let p2 = snap.points.iter().find(|p| p.id == "p2").unwrap();
    assert_eq!(p1.status, "covered");
    assert!(p1.manual);
    assert_eq!(p2.status, "partial");
    assert_eq!(p2.entry_time, Some(14.5));
    assert_eq!(snap.suggestions.len(), 1);
    let first_id = snap.suggestions[0].id.clone();

    session.dismiss_suggestion(&first_id);
    session.on_entry(1, "me:0", 35.0, &twenty_words("We"));
    clock.advance(20.0);
    provider.push_reply(Ok(CoachReply {
        raw_text: r#"{"point_updates":[],"suggestions":[]}"#.to_owned(),
        point_updates: Vec::new(),
        suggestions: vec![
            SuggestionDraft {
                kind: "ask".to_owned(),
                text: "ask for a firm q3 launch date".to_owned(),
                point_id: Some("p2".to_owned()),
            },
            SuggestionDraft {
                kind: "steer".to_owned(),
                text: "Wrap up and confirm next owner.".to_owned(),
                point_id: None,
            },
        ],
        usage: TokenUsage { input_tokens: 150, output_tokens: 30, ..TokenUsage::default() },
        model: "claude-sonnet-5-5".to_owned(),
    }));

    assert!(session.run_once());
    let snap2 = session.snapshot();
    assert_eq!(snap2.suggestions.len(), 1);
    assert_eq!(snap2.suggestions[0].id, "s2");
    assert_eq!(snap2.suggestions[0].kind, "steer");
    assert_eq!(snap2.suggestions[0].text, "Wrap up and confirm next owner.");
    assert_eq!(snap2.suggestions[0].point_id, None);
}

#[test]
fn repeat_nudges_for_same_open_point_are_suppressed_during_cooldown_unless_status_changes_or_manual() {
    let dir = Scratch::new();
    let folder = dir.join("2026-12-19 10-15");
    fs::create_dir(&folder).unwrap();
    let provider = FakeProvider::new();
    let clock = Clock::new(100.0);
    let brief = CoachBrief {
        context: "Quarterly review.".to_owned(),
        points: vec![CoachPoint::open("p1", "Confirm release scope"), CoachPoint::open("p2", "Confirm owner")],
    };
    let session = LiveCoachSession::new(
        "2026-12-19 10-15",
        folder,
        brief,
        session_options(
            CoachSettings { enabled: true, interval_seconds: 15, ..CoachSettings::default() },
            Arc::clone(&provider),
            Arc::clone(&clock),
        ),
    );

    session.on_entry(0, "them:0", 5.0, &twenty_words("Marta"));
    provider.push_reply(Ok(CoachReply {
        raw_text: r#"{"point_updates":[],"suggestions":[]}"#.to_owned(),
        point_updates: Vec::new(),
        suggestions: vec![
            SuggestionDraft {
                kind: "ask".to_owned(),
                text: "Ask whether phase one includes mobile.".to_owned(),
                point_id: Some("p1".to_owned()),
            },
            SuggestionDraft {
                kind: "watch".to_owned(),
                text: "Watch the Friday deadline risk.".to_owned(),
                point_id: None,
            },
        ],
        usage: TokenUsage { input_tokens: 100, output_tokens: 20, ..TokenUsage::default() },
        model: "claude-opus-5-5".to_owned(),
    }));
    assert!(session.run_once());
    assert_eq!(session.snapshot().suggestions.len(), 2);

    clock.advance(30.0);
    session.on_entry(1, "me:0", 35.0, &twenty_words("We"));
    provider.push_reply(Ok(CoachReply {
        raw_text: r#"{"point_updates":[],"suggestions":[]}"#.to_owned(),
        point_updates: Vec::new(),
        suggestions: vec![
            SuggestionDraft {
                kind: "ask".to_owned(),
                text: "Clarify if mobile is inside phase one.".to_owned(),
                point_id: Some("p1".to_owned()),
            },
            SuggestionDraft {
                kind: "watch".to_owned(),
                text: "Watch the Friday deadline risk!".to_owned(),
                point_id: None,
            },
        ],
        usage: TokenUsage { input_tokens: 100, output_tokens: 20, ..TokenUsage::default() },
        model: "claude-opus-5-5".to_owned(),
    }));
    assert!(session.run_once());
    assert!(session.snapshot().suggestions.is_empty());

    clock.advance(30.0);
    session.on_entry(2, "them:0", 65.0, &twenty_words("Marta"));
    provider.push_reply(Ok(CoachReply {
        raw_text: r#"{"point_updates":[],"suggestions":[]}"#.to_owned(),
        point_updates: vec![PointUpdate {
            id: "p1".to_owned(),
            status: "partial".to_owned(),
            note: "Desktop agreed".to_owned(),
            entry_id: Some(2),
        }],
        suggestions: vec![SuggestionDraft {
            kind: "ask".to_owned(),
            text: "Confirm whether tablet is out of scope.".to_owned(),
            point_id: Some("p1".to_owned()),
        }],
        usage: TokenUsage { input_tokens: 100, output_tokens: 20, ..TokenUsage::default() },
        model: "claude-opus-5-5".to_owned(),
    }));
    assert!(session.run_once());
    assert_eq!(
        session.snapshot().suggestions.iter().map(|s| s.text.as_str()).collect::<Vec<_>>(),
        ["Confirm whether tablet is out of scope."]
    );

    clock.advance(10.0);
    session.request_nudge().unwrap();
    provider.push_reply(Ok(CoachReply {
        raw_text: r#"{"point_updates":[],"suggestions":[]}"#.to_owned(),
        point_updates: Vec::new(),
        suggestions: vec![SuggestionDraft {
            kind: "steer".to_owned(),
            text: "Lock down phase one scope now.".to_owned(),
            point_id: Some("p1".to_owned()),
        }],
        usage: TokenUsage { input_tokens: 100, output_tokens: 20, ..TokenUsage::default() },
        model: "claude-opus-5-5".to_owned(),
    }));
    assert!(session.run_once());
    assert_eq!(
        session.snapshot().suggestions.iter().map(|s| s.text.as_str()).collect::<Vec<_>>(),
        ["Lock down phase one scope now."]
    );

    clock.advance(200.0);
    session.on_entry(3, "them:0", 275.0, &twenty_words("Marta"));
    provider.push_reply(Ok(CoachReply {
        raw_text: r#"{"point_updates":[],"suggestions":[]}"#.to_owned(),
        point_updates: Vec::new(),
        suggestions: vec![SuggestionDraft {
            kind: "ask".to_owned(),
            text: "Final check on phase one sign-off.".to_owned(),
            point_id: Some("p1".to_owned()),
        }],
        usage: TokenUsage { input_tokens: 100, output_tokens: 20, ..TokenUsage::default() },
        model: "claude-opus-5-5".to_owned(),
    }));
    assert!(session.run_once());
    assert_eq!(
        session.snapshot().suggestions.iter().map(|s| s.text.as_str()).collect::<Vec<_>>(),
        ["Final check on phase one sign-off."]
    );
}

#[test]
fn rate_limits_back_off_and_spend_cap_auto_pauses_the_coach() {
    let dir = Scratch::new();
    let folder = dir.join("2026-12-19 10-20");
    fs::create_dir(&folder).unwrap();
    let provider = FakeProvider::new();
    let clock = Clock::new(100.0);
    let brief = CoachBrief { context: "Budget call".to_owned(), points: vec![CoachPoint::open("p1", "Sign off")] };
    let session = LiveCoachSession::new(
        "2026-12-19 10-20",
        folder,
        brief,
        session_options(
            CoachSettings { enabled: true, interval_seconds: 10, max_cost_usd: 0.05, ..CoachSettings::default() },
            Arc::clone(&provider),
            Arc::clone(&clock),
        ),
    );
    session.on_entry(0, "them:0", 5.0, &twenty_words("We"));

    provider.push_reply(Err(CoachProviderError::retryable("Rate limit").with_status(429)));
    assert!(!session.run_once());
    assert!(session.snapshot().active);
    assert!(session.snapshot().error.contains("Rate limit"));

    clock.advance(15.0);
    assert!(!session.run_once());

    clock.advance(20.0);
    provider.push_reply(Ok(CoachReply {
        raw_text: r#"{"point_updates":[],"suggestions":[]}"#.to_owned(),
        point_updates: Vec::new(),
        suggestions: Vec::new(),
        usage: TokenUsage { input_tokens: 30_000, output_tokens: 1_000, ..TokenUsage::default() },
        model: "claude-sonnet-5-5".to_owned(),
    }));
    assert!(session.run_once());
    let snap = session.snapshot();
    assert_eq!(snap.status, "cap_reached");
    assert!(!snap.active);
}

#[test]
fn worker_panic_restores_watching_status_sets_error_and_backs_off() {
    let dir = Scratch::new();
    let folder = dir.join("2026-12-19 10-30");
    fs::create_dir(&folder).unwrap();
    let provider = FakeProvider::new();
    provider.panic_next.store(true, Ordering::Release);
    let clock = Clock::new(100.0);
    let (ev_tx, ev_rx) = mpsc::channel();
    let mut opts = session_options(
        CoachSettings { enabled: true, interval_seconds: 10, max_cost_usd: 5.0, ..CoachSettings::default() },
        Arc::clone(&provider),
        Arc::clone(&clock),
    );
    opts.start_worker = true;
    opts.publish = Arc::new(move |ev| {
        let _ = ev_tx.send(ev);
    });
    let session = LiveCoachSession::new(
        "2026-12-19 10-30",
        folder.clone(),
        CoachBrief { context: "Sprint call".to_owned(), points: vec![CoachPoint::open("p1", "Ship")] },
        opts,
    );
    session.on_entry(0, "them:0", 5.0, &twenty_words("We"));

    // Wait for status to leave "thinking" after the provider panics.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut after_panic = None;
    let mut saw_thinking = false;
    while Instant::now() < deadline {
        if let Ok(CoachEvent::State { coach, .. }) = ev_rx.recv_timeout(Duration::from_millis(200)) {
            if coach.status == "thinking" {
                saw_thinking = true;
            } else if saw_thinking {
                after_panic = Some(*coach);
                break;
            }
        }
    }
    let snap = after_panic.expect("coach must publish recovered state after worker panic");
    assert_eq!(snap.status, "watching", "recovered status must be 'watching', not invalid {:?}", snap.status);
    assert!(!snap.error.is_empty(), "panic must set a user-visible error message");
    assert!(!session.run_once(), "coach must back off after panic instead of retrying immediately");
    assert_eq!(provider.check_calls.lock().unwrap().len(), 1, "provider must not be hammered immediately after panic");
    let saved = fs::read_to_string(folder.join(COACH_JSON)).expect("coach.json must be persisted on panic");
    assert!(saved.contains("watching"), "persisted coach.json must record watching status: {saved}");

    session.finish();
}

#[test]
fn an_answer_the_coach_cannot_read_still_counts_towards_the_spending_limit() {
    let dir = Scratch::new();
    let folder = dir.join("2026-12-19 11-00");
    fs::create_dir(&folder).unwrap();
    let provider = FakeProvider::new();
    let clock = Clock::new(100.0);
    let session = LiveCoachSession::new(
        "2026-12-19 11-00",
        folder,
        CoachBrief { context: "Budget call".to_owned(), points: vec![CoachPoint::open("p1", "Sign off")] },
        session_options(
            CoachSettings {
                enabled: true,
                model: "claude-opus-5-5".to_owned(),
                interval_seconds: 10,
                max_cost_usd: 0.25,
                auto_summarize: false,
            },
            Arc::clone(&provider),
            Arc::clone(&clock),
        ),
    );
    session.on_entry(0, "them:0", 5.0, &twenty_words("We"));

    for _ in 0..2 {
        provider.push_reply(Err(CoachProviderError::retryable("Couldn't read it.").with_usage(TokenUsage {
            input_tokens: 30_000,
            output_tokens: 1_000,
            ..TokenUsage::default()
        })));
        assert!(!session.run_once());
        clock.advance(600.0);
    }

    let snap = session.snapshot();
    assert!((snap.usage.estimated_cost_usd - 0.28).abs() < 1e-6);
    assert_eq!(snap.usage.checks, 0);

    assert!(!session.run_once());
    assert_eq!(session.snapshot().status, "cap_reached");
    assert_eq!(provider.check_calls.lock().unwrap().len(), 2);
}

#[test]
fn a_summary_that_fails_is_told_in_sentences() {
    let cases: Vec<(Result<SummaryReply, CoachProviderError>, bool, &str)> = vec![
        (
            Err(CoachProviderError::retryable("Claude is busy. Try again in a moment.")),
            false,
            "Claude is busy. Try again in a moment.",
        ),
        (
            Ok(SummaryReply {
                markdown: "## Overview\n\nFine.".to_owned(),
                usage: TokenUsage::default(),
                model: "claude-opus-5-5".to_owned(),
            }),
            true,
            "The disk is full. Free up some space, then try again.",
        ),
        (Err(CoachProviderError::new("KeyError: 'content'")), false, IN_THE_LOGS),
    ];

    for (summary_outcome, disk_full, expected_why) in cases {
        let dir = Scratch::new();
        let folder = dir.join("2026-12-19 15-00 \u{00dc}bergabe");
        write_meeting_transcript(
            &folder,
            "2026-12-19T15:00:00",
            &[("me", 0, 0.5, 4.0, "The keys are with the caretaker.")],
        );
        let secrets = Arc::new(SecretStore::with_cipher(dir.join("secrets.bin"), Arc::new(PassthroughCipher)));
        secrets.set_api_key("sk-ant-api03-coord-test-1234").unwrap();
        let provider = FakeProvider::new();
        provider.set_summary(summary_outcome);
        let (tx, rx) = mpsc::channel();
        let root = dir.to_path_buf();
        let coord =
            CoachCoordinator::with_writer(
                secrets,
                dir.join("coach_draft.json"),
                Arc::new(|| CoachSettings { enabled: true, ..CoachSettings::default() }),
                Arc::new(move || root.clone()),
                Arc::new(move |ev| {
                    let _ = tx.send(ev);
                }),
                Arc::new(move |_| Arc::clone(&provider) as Arc<dyn CoachProvider>),
                Arc::new(|| "2026-12-19T15:00:00".to_owned()),
                Arc::new(move |path, text, prev| {
                    if disk_full { Err(io::Error::from_raw_os_error(112)) } else { write_atomic(path, text, prev) }
                }),
            );

        let meeting_id = folder.file_name().unwrap().to_string_lossy().into_owned();
        assert!(coord.start_summary_in_background(&meeting_id, folder.clone()));

        let first = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            first,
            CoachEvent::Summary { id: meeting_id.clone(), status: "generating".to_owned(), error: String::new() }
        );
        let second = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            second,
            CoachEvent::Summary {
                id: meeting_id,
                status: "error".to_owned(),
                error: format!("Couldn't write the summary. {expected_why}"),
            }
        );
        coord.dispose();
    }
}

#[test]
fn coordinator_attaches_draft_renames_cleanly_and_only_auto_summarizes_when_toggled_on() {
    let dir = Scratch::new();
    let meetings_root = dir.join("Meetings");
    let folder = meetings_root.join("2026-12-19 11-00");
    write_meeting_transcript(
        &folder,
        "2026-12-19T11:00:00",
        &[
            ("me", 0, 0.5, 4.0, "Let's finalize the Northwind delivery date."),
            ("them", 0, 5.0, 9.0, "Thursday afternoon works for everyone."),
        ],
    );

    let secrets = Arc::new(SecretStore::with_cipher(dir.join("secrets.bin"), Arc::new(PassthroughCipher)));
    secrets.set_api_key("sk-ant-api03-coord-test-1234").unwrap();
    let provider = FakeProvider::new();
    let auto_flag = Arc::new(AtomicBool::new(false));
    let auto_clone = Arc::clone(&auto_flag);
    let events: Arc<Mutex<Vec<CoachEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let events_clone = Arc::clone(&events);
    let root_clone = meetings_root.clone();
    let provider_clone = Arc::clone(&provider);

    let coord = CoachCoordinator::with_builder(
        secrets,
        dir.join("coach_draft.json"),
        Arc::new(move || CoachSettings {
            enabled: true,
            auto_summarize: auto_clone.load(Ordering::Acquire),
            ..CoachSettings::default()
        }),
        Arc::new(move || root_clone.clone()),
        Arc::new(move |ev| events_clone.lock().unwrap().push(ev)),
        Arc::new(move |_| Arc::clone(&provider_clone) as Arc<dyn CoachProvider>),
        Arc::new(|| "2026-12-19T11:00:00".to_owned()),
    );

    let brief = CoachBrief {
        context: "Northwind kickoff".to_owned(),
        points: vec![CoachPoint::open("p1", "Lock delivery date")],
    };
    coord.save_draft(brief).unwrap();
    coord.on_meeting_started("2026-12-19 10-50 clip", meetings_root.join("2026-12-19 10-50 clip"), true);
    assert_eq!(coord.get_draft().context, "Northwind kickoff");

    coord.on_meeting_started("2026-12-19 11-00", folder.clone(), false);
    assert_eq!(coord.get_draft().context, "");

    coord.on_meeting_stopping("2026-12-19 11-00");
    let renamed = meetings_root.join("2026-12-19 11-00 Northwind");
    fs::rename(&folder, &renamed).unwrap();
    coord.on_meeting_saved("2026-12-19 11-00", "2026-12-19 11-00 Northwind", renamed.clone(), false);

    assert!(!renamed.join(SUMMARY_MD).exists());
    assert!(provider.summary_calls.lock().unwrap().is_empty());
    let saved_state = coord.state_for("2026-12-19 11-00 Northwind", Some(&renamed));
    assert_eq!(saved_state.context, "Northwind kickoff");
    assert_eq!(saved_state.status, "saved");

    // An old editor saved both in Windows' own encoding, in which "é" is one byte that UTF-8 doesn't know.
    fs::write(renamed.join("notes.md"), b"Ask Ren\xe9 about the caf\xe9 on Friday").unwrap();
    let transcript = fs::read_to_string(renamed.join("transcript.json")).unwrap().replace("Northwind", "Caf#");
    let transcript: Vec<u8> = transcript.bytes().map(|byte| if byte == b'#' { 0xe9 } else { byte }).collect();
    fs::write(renamed.join("transcript.json"), transcript).unwrap();
    let first = coord.generate_summary("2026-12-19 11-00 Northwind", Some(&renamed)).unwrap();
    assert!(first.contains("Aligned on launch dates."));
    let asked = provider.summary_calls.lock().unwrap().last().cloned().unwrap();
    assert!(asked.contains("Ask Ren\u{fffd} about the caf\u{fffd} on Friday"), "{asked}");
    assert!(asked.contains("finalize the Caf\u{fffd} delivery date"), "{asked}");
    assert!(renamed.join(SUMMARY_MD).is_file());
    assert!(!renamed.join(PREVIOUS_SUMMARY_MD).exists());

    provider.set_summary(Ok(SummaryReply {
        markdown: "## Overview\n\nUpdated Thursday delivery confirmation.".to_owned(),
        usage: TokenUsage { input_tokens: 450, output_tokens: 90, ..TokenUsage::default() },
        model: "claude-sonnet-5-5".to_owned(),
    }));
    coord.generate_summary("2026-12-19 11-00 Northwind", Some(&renamed)).unwrap();
    assert!(fs::read_to_string(renamed.join(SUMMARY_MD)).unwrap().contains("Updated Thursday"));
    assert!(fs::read_to_string(renamed.join(PREVIOUS_SUMMARY_MD)).unwrap().contains("Aligned on launch dates."));

    let folder2 = meetings_root.join("2026-12-19 12-00");
    write_meeting_transcript(&folder2, "2026-12-19T12:00:00", &[("me", 0, 1.0, 3.0, "Quick check-in complete.")]);
    auto_flag.store(true, Ordering::Release);
    coord.on_meeting_started("2026-12-19 12-00", folder2.clone(), false);
    coord.on_meeting_stopping("2026-12-19 12-00");
    coord.on_meeting_saved("2026-12-19 12-00", "2026-12-19 12-00", folder2.clone(), false);

    let deadline = Instant::now() + Duration::from_secs(3);
    while !folder2.join(SUMMARY_MD).is_file() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(folder2.join(SUMMARY_MD).is_file());
    coord.dispose();
}

#[test]
fn brief_edit_clears_cooldown_backoff_escalates_and_journal_is_replayed_for_summary() {
    let dir = Scratch::new();
    let folder = dir.join("2026-12-19 13-00");
    fs::create_dir(&folder).unwrap();
    let provider = FakeProvider::new();
    let clock = Clock::new(100.0);
    let brief = CoachBrief { context: "Review".to_owned(), points: vec![CoachPoint::open("p1", "Confirm schedule")] };
    let session = LiveCoachSession::new(
        "2026-12-19 13-00",
        folder.clone(),
        brief,
        session_options(
            CoachSettings { enabled: true, interval_seconds: 10, ..CoachSettings::default() },
            Arc::clone(&provider),
            Arc::clone(&clock),
        ),
    );

    session.on_entry(0, "them:0", 1.0, &twenty_words("Speaker"));
    session.on_names([("them:0".to_owned(), "Marta".to_owned())].into_iter().collect());
    provider.push_reply(Ok(CoachReply {
        raw_text: r#"{"point_updates":[],"suggestions":[]}"#.to_owned(),
        point_updates: Vec::new(),
        suggestions: vec![SuggestionDraft {
            kind: "ask".to_owned(),
            text: "Ask Marta about the deadline.".to_owned(),
            point_id: Some("p1".to_owned()),
        }],
        usage: TokenUsage { input_tokens: 100, output_tokens: 20, ..TokenUsage::default() },
        model: "claude-opus-5-5".to_owned(),
    }));
    assert!(session.run_once());
    assert!(provider.check_calls.lock().unwrap()[0][0].content.contains("Marta"));

    // Editing the brief clears point cooldown so p1 can be nudged again right away.
    session.update_brief(CoachBrief {
        context: "Review updated".to_owned(),
        points: vec![CoachPoint::open("p1", "Confirm Q4 schedule")],
    });
    clock.advance(15.0);
    session.on_entry(1, "me:0", 20.0, &twenty_words("We"));
    provider.push_reply(Ok(CoachReply {
        raw_text: r#"{"point_updates":[],"suggestions":[]}"#.to_owned(),
        point_updates: Vec::new(),
        suggestions: vec![SuggestionDraft {
            kind: "ask".to_owned(),
            text: "Confirm the Q4 milestone date.".to_owned(),
            point_id: Some("p1".to_owned()),
        }],
        usage: TokenUsage { input_tokens: 100, output_tokens: 20, ..TokenUsage::default() },
        model: "claude-opus-5-5".to_owned(),
    }));
    assert!(session.run_once());
    assert_eq!(session.snapshot().suggestions.len(), 1);

    // Retry backoff escalates 30s -> 60s -> 120s.
    clock.advance(15.0);
    session.on_entry(2, "me:0", 40.0, &twenty_words("We"));
    provider.push_reply(Err(CoachProviderError::retryable("Busy").with_status(529)));
    assert!(!session.run_once());
    clock.advance(29.0);
    assert!(!session.run_once());
    clock.advance(2.0);
    provider.push_reply(Err(CoachProviderError::retryable("Busy").with_status(529)));
    assert!(!session.run_once());
    clock.advance(59.0);
    assert!(!session.run_once());
    clock.advance(2.0);
    provider.push_reply(Err(CoachProviderError::retryable("Busy").with_status(529)));
    assert!(!session.run_once());
    clock.advance(119.0);
    assert!(!session.run_once());
    clock.advance(2.0);
    assert!(session.run_once());

    // Summary replays unmerged transcript.jsonl entries when transcript.json has a journal offset.
    let journal_folder = dir.join("2026-12-19 13-30");
    fs::create_dir(&journal_folder).unwrap();
    fs::write(
        journal_folder.join(crate::util::TRANSCRIPT_JSON),
        r#"{"started":"2026-12-19T13:30:00","names":{"them:0":"Marta"},"journal":0,"entries":[{"id":0,"track":"me","speaker":0,"start":1.0,"end":2.0,"text":"Dropped echo"}]}"#,
    )
    .unwrap();
    fs::write(
        journal_folder.join(crate::util::TRANSCRIPT_JOURNAL),
        "\n{\"id\":0}\n{\"id\":1,\"track\":\"them\",\"speaker\":0,\"start\":3.0,\"end\":5.0,\"text\":\"Confirmed from journal\"}\n",
    )
    .unwrap();
    let secrets = Arc::new(SecretStore::with_cipher(dir.join("secrets.bin"), Arc::new(PassthroughCipher)));
    secrets.set_api_key("sk-ant-api03-journal-test-1234").unwrap();
    let sum_provider = FakeProvider::new();
    let sum_clone = Arc::clone(&sum_provider);
    let root = dir.to_path_buf();
    let coord = CoachCoordinator::with_builder(
        secrets,
        dir.join("coach_draft.json"),
        Arc::new(CoachSettings::default),
        Arc::new(move || root.clone()),
        Arc::new(|_| {}),
        Arc::new(move |_| Arc::clone(&sum_clone) as Arc<dyn CoachProvider>),
        Arc::new(|| "2026-12-19T13:30:00".to_owned()),
    );
    coord.generate_summary("2026-12-19 13-30", Some(&journal_folder)).unwrap();
    let prompt = sum_provider.summary_calls.lock().unwrap()[0].clone();
    assert!(prompt.contains("[id=1 00:03 Marta] Confirmed from journal"));
    assert!(!prompt.contains("Dropped echo"));
    coord.dispose();
}
