use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{Value, json};
use skryb_download::testing::Server;

use super::Api;
use crate::core::Core;
use crate::events::Event;
use crate::files::testing::Scratch;
use crate::history::testing::{dictation, session};
use crate::host::{Microphone, MicrophoneRefused, Take};
use crate::models::testing::{amd_card, install};
use crate::models::{DEFAULT_MODEL, Engine, Hardware, HardwareKind, LARGEST_MODEL, Model, SMALLEST_MODEL};
use crate::paths::Paths;
use crate::state::AppState;
use crate::testing::TestHost;
use crate::time::Stamp;

const ENGINES: [Engine; 3] = [Engine::NativeParakeet, Engine::NativeQwen3Asr, Engine::NativeJaisAsr];
const NAME: &str = "20260920T080001Z-0123abcd";

struct Rig {
    core: Arc<Core>,
    host: Arc<TestHost>,
    api: Arc<Api>,
    home: Scratch,
}

/// The event stream of an open window.
struct Window(BufReader<TcpStream>);

fn rig() -> Rig {
    rig_with(TestHost::default(), |_| ())
}

fn rig_with(host: TestHost, prepare: impl FnOnce(&Scratch)) -> Rig {
    let home = Scratch::new();
    install(&home.join("models"), DEFAULT_MODEL);
    install(&home.join("models"), SMALLEST_MODEL);
    prepare(&home);
    let engines = if host.engines.is_empty() { ENGINES.to_vec() } else { host.engines };
    let core = Core::open(Paths::at(home.to_path_buf()), "1.2.3", Stamp::now(), &engines).unwrap();
    core.config.set("meetings.folder", home.join("meetings").to_string_lossy());
    let core = Arc::new(core);
    core.state.end_loading(false);
    let host = Arc::new(TestHost { engines, hardware: Some(amd_card()).into(), ..host });
    let api = Api::start(Arc::clone(&core), host.clone(), false).unwrap();
    Rig { core, host, api, home }
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.api.close();
    }
}

impl Rig {
    fn ask(&self, method: &str, path: &str, body: Option<&Value>) -> (u16, Value) {
        let body = body.map(Value::to_string).unwrap_or_default();
        let mut connection = TcpStream::connect(("127.0.0.1", self.api.port())).unwrap();
        connection.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        write!(
            connection,
            "{method} {path} HTTP/1.1\r\nAuthorization: Bearer {}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
            self.api.token(),
            body.len()
        )
        .unwrap();
        let mut answer = String::new();
        connection.read_to_string(&mut answer).unwrap();
        let (head, body) = answer.split_once("\r\n\r\n").unwrap();
        let status = head.split(' ').nth(1).unwrap().parse().unwrap();
        (status, if body.is_empty() { Value::Null } else { serde_json::from_str(body).unwrap() })
    }

    fn get(&self, path: &str) -> Value {
        let (status, body) = self.ask("GET", path, None);
        assert_eq!(status, 200, "{path}: {body}");
        body
    }

    fn post(&self, path: &str, body: Value) -> (u16, Value) {
        self.ask("POST", path, Some(&body))
    }

    /// Save the settings with `change` made to them.
    fn put(&self, change: impl FnOnce(&mut Value)) -> (u16, Value) {
        let mut settings = self.get("/api/settings");
        change(&mut settings);
        self.ask("PUT", "/api/settings", Some(&settings))
    }

    fn refused(&self, method: &str, path: &str, body: &Value) -> (u16, String) {
        let (status, body) = self.ask(method, path, Some(body));
        (status, body["error"].as_str().unwrap().to_owned())
    }

    fn window(&self) -> Window {
        let mut connection = TcpStream::connect(("127.0.0.1", self.api.port())).unwrap();
        connection.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        write!(connection, "GET /api/events?token={} HTTP/1.1\r\n\r\n", self.api.token()).unwrap();
        connection.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
        let mut window = Window(BufReader::new(connection));
        assert_eq!(window.next().0, "app");
        window
    }

    fn file(&self, name: &str) -> PathBuf {
        self.home.join(name)
    }

    fn wait_for_call(&self, call: &str) {
        for _ in 0..1000 {
            if self.host.calls().iter().any(|made| made == call) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("no {call} in {:?}", self.host.calls());
    }
}

impl Window {
    fn next(&mut self) -> (String, Value) {
        let mut name = String::new();
        loop {
            let mut line = String::new();
            assert!(self.0.read_line(&mut line).unwrap() > 0, "the stream has ended");
            if let Some(event) = line.strip_prefix("event: ") {
                event.trim().clone_into(&mut name);
            } else if let Some(data) = line.strip_prefix("data: ") {
                return (name, serde_json::from_str(data).unwrap());
            }
        }
    }

    /// The next event called `name`.
    fn event(&mut self, name: &str) -> Value {
        loop {
            let (event, data) = self.next();
            if event == name {
                return data;
            }
        }
    }
}

#[test]
fn the_app_says_how_it_is_and_where_dictation_runs() {
    let device = (Some("CPU".to_owned()), Some("The card is full.".to_owned()));
    let rig = rig_with(TestHost { device, ..TestHost::default() }, |_| ());
    let app = rig.get("/api/app");
    let folder = rig.core.history.root().to_str().unwrap();
    assert_eq!(
        app,
        json!({
            "version": "1.2.3", "state": "idle",
            "engine": {"loading": false, "ready": false, "error": null, "model": DEFAULT_MODEL,
                       "device": "CPU", "device_note": "The card is full."},
            "first_run": false, "diagnostics_directory": folder, "history_directory": folder,
            "pill_default_position": [0.5, 1.0], "update": null, "meeting_recording": false,
        })
    );
}

#[test]
fn saving_settings_applies_them_and_tells_every_open_window() {
    let rig = rig();
    let (mut one, mut other) = (rig.window(), rig.window());
    let (status, answer) = rig.put(|settings| {
        settings["output_mode"] = json!("clipboard_only");
        settings["theme"] = json!("paper");
        settings["recording"]["preferred_devices"] = json!([" Mic é ", "Mic é", ""]);
    });
    assert_eq!(
        (status, &answer["engine_reload_started"], &answer["changes"]["output_changed"]),
        (200, &json!(false), &json!(true))
    );
    for window in [&mut one, &mut other] {
        let settings = window.event("settings");
        assert_eq!(settings, rig.get("/api/settings"));
        assert_eq!(settings["recording"]["preferred_devices"], json!(["Mic é"]));
        assert_eq!(window.event("coach")["type"], "status");
    }
    assert_eq!(rig.host.calls().len(), 3);
    assert_eq!(rig.host.calls()[0], "repaint icon");
    assert_eq!(rig.host.calls()[1], "look changed");
    let saved = fs::read_to_string(rig.file("config.json")).unwrap();
    assert!(saved.contains("clipboard_only"));
}

#[test]
fn what_is_saved_with_another_model_takes_effect_once_that_has_loaded() {
    let rig = rig();
    let mut window = rig.window();
    let change = |settings: &mut Value| settings["model_size"] = json!(SMALLEST_MODEL);
    assert_eq!(rig.put(change).1["engine_reload_started"], true);
    assert_eq!(rig.host.calls(), ["load model"]);
    let (status, error) = rig.put(|_| ());
    assert_eq!((status, &error["error"]), (409, &json!("A model is still loading. Try again when it's done.")));
    let publish = |event| rig.core.bus.publish(&event);
    publish(Event::EngineLoadStarted { model: SMALLEST_MODEL.into() });
    assert_eq!(
        window.event("engine"),
        json!({"state": "loading", "loading": true, "ready": false, "error": null, "model": SMALLEST_MODEL})
    );
    // The old model comes back from a rest meanwhile.
    publish(Event::EngineLoadCompleted { model: String::new() });
    assert_eq!(rig.host.calls().len(), 1);
    assert_eq!(rig.get("/api/app")["engine"]["loading"], true);
    publish(Event::EngineLoadCompleted { model: SMALLEST_MODEL.into() });
    assert_eq!(window.event("engine")["state"], "ready");
    assert!(rig.host.calls()[1].starts_with("saved "));

    rig.put(|settings| settings["model_size"] = json!(DEFAULT_MODEL));
    publish(Event::EngineLoadFailed { model: DEFAULT_MODEL.into(), error: "No memory.".into() });
    let engine = window.event("engine");
    assert_eq!((&engine["state"], &engine["error"]), (&json!("failed"), &json!("No memory.")));
    publish(Event::EngineLoadCompleted { model: DEFAULT_MODEL.into() });
    assert_eq!(rig.host.calls().iter().filter(|call| call.starts_with("saved")).count(), 1);
}

#[test]
fn the_first_model_is_ready_when_the_app_is_idle_for_the_first_time_unless_it_failed() {
    for fails in [false, true] {
        let home = Scratch::new();
        let core = Core::open(Paths::at(home.to_path_buf()), "1", Stamp::now(), &ENGINES).unwrap();
        let core = Arc::new(core);
        let api = Api::start(Arc::clone(&core), Arc::new(TestHost::default()), false).unwrap();
        assert_eq!(api.app_info()["engine"]["loading"], true);
        if fails {
            core.bus.publish(&Event::EngineLoadFailed { model: String::new(), error: "ignored".into() });
            core.bus.publish(&Event::EngineLoadFailed { model: DEFAULT_MODEL.into(), error: "No.".into() });
        }
        core.state.end_loading(fails);
        let app = api.app_info();
        assert_eq!((&app["state"], &app["engine"]["ready"]), (&json!("idle"), &json!(!fails)));
        assert_eq!(app["engine"]["error"], if fails { json!("No.") } else { Value::Null });
        api.close();
    }
}

#[test]
fn settings_that_cannot_be_saved_are_refused_and_nothing_changes() {
    let rig = rig();
    let before = rig.get("/api/settings");
    let refused = |change: &dyn Fn(&mut Value)| {
        let (status, body) = rig.put(|settings| change(settings));
        (status, body["error"].as_str().unwrap().to_owned(), body["detail"].clone())
    };
    let unreadable = "Skryb couldn't read those settings.".to_owned();
    assert_eq!(
        refused(&|settings| settings["theme"] = json!("neon")),
        (400, unreadable, json!("settings.theme must be one of default, glass, material, paper."))
    );
    assert_eq!(
        refused(&|settings| settings["model_size"] = json!("qwen3-asr-1.7b")).1,
        "Qwen3-ASR 1.7B isn't downloaded yet. Download it first."
    );
    let clash = json!([{"keys": "f9", "mode": "toggle", "action": "dictate"}, {"keys": "f9", "mode": "press", "action": "paste_last"}]);
    assert_eq!(refused(&|settings| settings["hotkey_bindings"] = clash.clone()).0, 400);
    rig.core.state.transition_to(AppState::Recording).unwrap();
    let (status, error, _) = refused(&|settings| settings["theme"] = json!("paper"));
    assert_eq!((status, error.as_str()), (409, "Skryb is busy recording or writing. Try again when it's done."));
    assert_eq!(rig.get("/api/settings"), before);
    assert_eq!(rig.host.calls(), Vec::<String>::new());
}

#[test]
fn a_choice_made_outside_the_window_reaches_it_and_a_microphone_even_mid_recording() {
    let rig = rig();
    let mut window = rig.window();
    rig.api.change_settings(|settings| crate::models::with_model(settings, SMALLEST_MODEL)).unwrap();
    assert_eq!(window.event("settings")["model_size"], SMALLEST_MODEL);
    let refused = rig.api.change_settings(|settings| crate::models::with_model(settings, DEFAULT_MODEL));
    assert_eq!(refused, Err("A model is still loading. Try again when it's done.".to_owned()));
    rig.core.state.transition_to(AppState::Recording).unwrap();
    rig.api.choose_microphone("Mic 東京").unwrap();
    assert_eq!(window.event("settings")["input_device"], "Mic 東京");
}

#[test]
fn settings_go_to_another_pc_with_words_and_names_and_its_own_words_stay() {
    let from = rig();
    let to = rig();
    let words = |spoken: &str, replacement: &str| {
        json!({"kind": "literal", "spoken": [spoken], "replacement": replacement, "case_sensitive": false,
               "whole_words": true, "phonetic": false, "enabled": true})
    };
    let name = |written: &str| json!({"written": written, "note": "", "heard_as": [], "phonetic": false});
    for (rig, word, person) in [(&from, "from", "Ana"), (&to, "to", "Bo")] {
        let mut dictionary = rig.get("/api/dictionary");
        dictionary["rules"] = json!([words(word, "x"), words("both", word)]);
        dictionary["people"] = json!([name(person)]);
        assert_eq!(rig.ask("PUT", "/api/dictionary", Some(&dictionary)).0, 204);
    }
    from.put(|settings| settings["appearance"] = json!("dark"));
    let file = json!({"path": from.file("out.json")});
    assert_eq!(from.post("/api/settings/export", file.clone()).0, 204);
    let mut window = to.window();
    assert_eq!(to.post("/api/settings/import", file).0, 204);
    assert_eq!(window.event("settings")["appearance"], "dark");
    let dictionary = to.get("/api/dictionary");
    let rules: Vec<_> =
        dictionary["rules"].as_array().unwrap().iter().map(|rule| (&rule["spoken"][0], &rule["replacement"])).collect();
    assert_eq!(rules, [(&json!("from"), &json!("x")), (&json!("both"), &json!("from")), (&json!("to"), &json!("x"))]);
    assert_eq!(dictionary["people"], json!([name("Ana"), name("Bo")]));
    assert!(to.host.calls().last().unwrap().contains("\"output_changed\":true"));
}

#[test]
fn imported_settings_do_not_send_a_copy_of_its_own_to_the_history_of_another() {
    let (from, to) = (rig(), rig());
    let file = json!({"path": from.file("out.json")});
    let logs = |rig: &Rig| json!({"path": *rig.home});
    assert_eq!(from.ask("PUT", "/api/logs/directory", Some(&logs(&from))).0, 204);
    from.core.config.set("meetings.folder", "D:\\Calls");
    assert_eq!(from.post("/api/settings/export", file.clone()).0, 204);
    assert_eq!(to.post("/api/settings/import", file.clone()).0, 204);
    assert_eq!(to.core.config.get("diagnostics.directory"), Some(json!("")));
    assert_eq!(to.core.config.get("meetings.folder"), Some(json!("D:\\Calls")));
    assert_eq!(to.ask("PUT", "/api/logs/directory", Some(&logs(&to))).0, 204);
    assert_eq!(to.post("/api/settings/import", file).0, 204);
    assert_eq!(to.core.config.get("diagnostics.directory"), Some(json!(*to.home)));
}

#[test]
fn imported_settings_run_on_an_engine_that_is_here_or_else_on_the_best() {
    let rig = rig();
    let mut here = crate::models::descriptors_for(&[Engine::NativeParakeet, Engine::NanoParakeet]);
    here[1].available = false;
    *rig.host.descriptors.lock().unwrap() = Some(here);
    let file = rig.file("in.json");
    for (picked, kept) in [("nano_parakeet", "auto"), ("native_parakeet", "native_parakeet")] {
        fs::write(&file, json!({"transcription": {"engine": picked}}).to_string()).unwrap();
        assert_eq!(rig.post("/api/settings/import", json!({"path": file})).0, 204);
        assert_eq!(rig.core.config.get("transcription.engine"), Some(json!(kept)), "{picked}");
    }
}

#[test]
fn a_file_that_is_not_settings_is_refused_before_anything_is_saved() {
    let rig = rig();
    let file = rig.file("in.json");
    let refused = |content: &str| {
        fs::write(&file, content).unwrap();
        rig.refused("POST", "/api/settings/import", &json!({"path": file})).1
    };
    let what = "Couldn't import those settings.";
    assert_eq!(refused("[1]"), format!("{what} That isn't a file with Skryb's settings, or it's damaged."));
    assert_eq!(refused(r#"{"people": {}}"#), format!("{what} The words or names in it can't be read."));
    let half = r#"{"ui": {"theme": "paper"}, "people": [{"written": "A"}], "dictionary": {"rules": 1}}"#;
    assert_eq!(refused(half), format!("{what} The dictionary needs true or false options and a list of rules."));
    assert!(!rig.file("people.json").exists());
    assert_eq!(rig.get("/api/settings")["theme"], "default");
    fs::remove_file(&file).unwrap();
    assert!(rig.refused("POST", "/api/settings/import", &json!({"path": file})).1.contains("isn't there"));
    let blank = rig.refused("POST", "/api/settings/import", &json!({"path": " "}));
    assert_eq!(blank, (400, "Say which file to use.".into()));
}

#[test]
fn the_logs_folder_the_pill_and_the_end_of_setup_are_one_call_each() {
    let rig = rig();
    rig.core.config.set("overlay.position.x", 0.1);
    assert_eq!(rig.post("/api/pill/reset-position", json!({})).0, 204);
    assert_eq!(rig.core.config.get("overlay.position.x"), Some(json!(0.5)));
    assert_eq!(rig.post("/api/logs/open", json!({})).0, 204);
    assert_eq!(rig.post("/api/setup/done", json!({})).0, 204);
    assert_eq!(rig.host.calls(), ["look changed".to_owned(), format!("open {}", rig.core.history.root().display())]);
    let folder = json!({"path": rig.home.to_str().unwrap().replace('\\', "/")});
    assert_eq!(rig.ask("PUT", "/api/logs/directory", Some(&folder)).0, 204);
    assert_eq!(rig.core.config.get("diagnostics.directory"), Some(json!(*rig.home)));
    let missing = rig.refused("PUT", "/api/logs/directory", &json!({"path": "Q:/none"}));
    assert_eq!(missing, (400, "Q:\\none isn't a folder on this PC.".into()));
}

#[test]
fn models_and_engines_are_those_that_run_here_with_what_each_can_do() {
    let rig = rig();
    let models = rig.get("/api/models");
    let listed: Vec<_> = models
        .as_array()
        .unwrap()
        .iter()
        .map(|model| (model["name"].as_str().unwrap(), model["installed"].as_bool().unwrap()))
        .collect();
    // Models come worst-to-best so the UI picks the best installed model with findLast; jais-asr is only_if_here.
    assert_eq!(listed, [(SMALLEST_MODEL, true), (DEFAULT_MODEL, true), ("qwen3-asr-1.7b", false)]);
    assert_eq!(models[0]["languages"], json!(["en"]));
    assert_eq!(models[0]["only_if_here"], json!(false));
    assert_eq!(models[0]["needed_for_meetings"], json!(false));
    // Installing an only_if_here model makes it appear on the Model page.
    install(&rig.file("models"), "jais-asr");
    let with_jais = rig.get("/api/models");
    let jais = with_jais.as_array().unwrap().iter().find(|m| m["name"] == "jais-asr").unwrap();
    assert_eq!(
        (&jais["installed"], &jais["only_if_here"], &jais["languages"]),
        (&json!(true), &json!(true), &json!(["ar"]))
    );

    let engines = rig.get("/api/engines?model=parakeet-ultra");
    assert_eq!(
        engines["candidates"],
        json!([{"id": "native_parakeet", "label": "Graphics card", "recommended": true, "reason": "Best for your AMD graphics card."}])
    );
    assert_eq!(engines["hardware"]["kind"], "amd_rocm");
    assert_eq!(engines["pytorch"], Value::Null);
    assert_eq!(rig.refused("GET", "/api/engines", &json!({})), (400, "Say which model to list engines for.".into()));
    assert_eq!(rig.get("/api/engines?model=none")["candidates"], json!([]));
}

#[test]
fn the_hardware_is_looked_at_when_asked_and_told_once_known() {
    let rig = rig_with(TestHost { found: Some(amd_card()), ..TestHost::default() }, |_| ());
    *crate::unpoisoned(&rig.host.hardware) = None;
    assert_eq!(rig.get("/api/engines?model=parakeet-ultra")["hardware"]["probe_pending"], true);
    let mut window = rig.window();
    assert_eq!(rig.post("/api/hardware/probe", json!({})).0, 202);
    assert_eq!(window.event("hardware")["device_name"], amd_card().device_name);
}

#[test]
fn microphones_are_the_connected_ones_and_a_chosen_one_that_is_unplugged() {
    let microphone = |name: &str, is_default| Microphone {
        name: name.into(),
        label: format!("{name} label"),
        is_default,
        is_bluetooth: !is_default,
    };
    let microphones = vec![microphone("Desk", true), microphone("Ear", false)];
    let rig = rig_with(TestHost { microphones, ..TestHost::default() }, |_| ());
    assert_eq!(rig.get("/api/microphones").as_array().unwrap().len(), 2);
    assert_eq!(rig.host.calls(), Vec::<String>::new());
    rig.api.choose_microphone("Gone").unwrap();
    let list = rig.get("/api/microphones?rescan=1");
    assert_eq!(
        list[1],
        json!({"name": "Ear", "label": "Ear label", "connected": true, "is_default": false, "bluetooth": true})
    );
    assert_eq!(
        list[2],
        json!({"name": "Gone", "label": "Gone", "connected": false, "is_default": false, "bluetooth": false})
    );
    assert_eq!(rig.host.calls(), ["look for microphones"]);
}

#[test]
fn the_level_meter_sends_a_first_level_at_once_and_says_why_it_cannot_listen() {
    let rig = rig_with(TestHost { levels: vec![0.25, 0.75, 0.5], ..TestHost::default() }, |_| ());
    let mut window = rig.window();
    assert_eq!(rig.post("/api/microphones/meter", json!({"device": "Desk", "on": true})).0, 204);
    assert_eq!(window.event("meter"), json!({"level": 0.25}));
    assert_eq!(rig.post("/api/microphones/meter", json!({"device": "", "on": false})).0, 204);
    assert_eq!(rig.host.calls(), ["meter Desk", "stop meter"]);
    let told =
        MicrophoneRefused { message: "Windows is blocking it.".into(), settings: Some("privacy-microphone".into()) };
    let blocked = rig_with(TestHost { refuses_microphone: Some(told), ..TestHost::default() }, |_| ());
    assert_eq!(
        blocked.post("/api/microphones/meter", json!({"device": "", "on": true})),
        (400, json!({"error": "Windows is blocking it.", "settings": "privacy-microphone"}))
    );
}

#[test]
fn sounds_windows_pages_and_dictating_take_only_what_there_is() {
    let rig = rig();
    assert_eq!(rig.post("/api/sounds/preview", json!({"cue": "stop", "volume": 0.5})).0, 204);
    assert_eq!(rig.post("/api/windows-settings", json!({"page": "sound"})).0, 204);
    for action in ["toggle", "start", "stop", "cancel"] {
        assert_eq!(rig.post(&format!("/api/dictation/{action}"), json!({})).0, 204);
    }
    assert_eq!(
        rig.host.calls(),
        ["cue Stop 0.5", "open ms-settings:sound", "dictate Toggle", "dictate Start", "dictate Stop", "dictate Cancel"]
    );
    assert_eq!(rig.post("/api/sounds/preview", json!({"cue": "stop", "volume": 1.5})).0, 400);
    assert_eq!(rig.post("/api/windows-settings", json!({"page": "apps"})).0, 400);
    assert_eq!(rig.post("/api/dictation/dance", json!({})).0, 404);
}

#[test]
fn a_dictation_can_start_while_settings_are_being_saved() {
    let rig = rig();
    let _saving = crate::unpoisoned(&rig.api.saving);
    assert_eq!(rig.post("/api/dictation/toggle", json!({})).0, 204);
    assert_eq!(rig.get("/api/settings")["theme"], "default");
}

#[test]
fn a_window_that_goes_away_while_it_records_a_shortcut_gives_the_keyboard_back() {
    let rig = rig();
    let mut window = rig.window();
    assert_eq!(rig.post("/api/shortcuts/capture", json!({"on": true})).0, 204);
    rig.host.key(crate::host::KeyMove::Down("f9"));
    assert_eq!(window.event("capture"), json!({"keys": "f9", "display": "F9"}));
    drop(window);
    for _ in 0..200 {
        rig.api.publish_app();
        if rig.api.windows() == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    rig.wait_for_call("stop meter");
    rig.wait_for_call("finish take with nothing");
    rig.wait_for_call("stop capture");
}

#[test]
fn shortcuts_are_checked_before_they_are_saved() {
    let rig = rig();
    let check = |keys: &str| {
        rig.post(
            "/api/shortcuts/validate",
            json!({"bindings": [{"keys": keys, "mode": "toggle", "action": "dictate"}]}),
        )
    };
    assert_eq!(check("ctrl+m"), (200, json!({"ok": true})));
    assert_eq!(check("m").0, 400);
    assert_eq!(
        rig.post("/api/shortcuts/validate", json!({"bindings": [4]})).1["detail"],
        "hotkey_bindings[0] must be an object."
    );
}

#[test]
fn the_dictionary_page_has_words_names_and_how_often_each_rule_has_fired() {
    let rig = rig();
    rig.core.people.suggest("scribe", "Skryb").unwrap();
    rig.core.people.suggest("beau", "Bo").unwrap();
    let mut dictionary = rig.get("/api/dictionary");
    assert_eq!(dictionary["suggestions"].as_array().unwrap().len(), 2);
    dictionary["rules"] = json!([{"kind": "regex", "pattern": "a+", "replacement": "é", "enabled": true}]);
    assert_eq!(rig.ask("PUT", "/api/dictionary", Some(&dictionary)).0, 204);
    rig.core.rule_counts.add(rig.core.dictionary.load().rules.iter().map(crate::rule_counts::key));
    assert_eq!(rig.get("/api/dictionary")["rules"][0]["fired"], 1);
    assert_eq!(rig.post("/api/people/suggestions/SCRIBE/accept", json!({})).0, 204);
    assert_eq!(rig.ask("DELETE", "/api/people/suggestions/beau", None).0, 204);
    assert_eq!(
        rig.refused("DELETE", "/api/people/suggestions/beau", &json!({})),
        (404, "That suggestion is gone.".into())
    );
    let page = rig.get("/api/dictionary");
    assert_eq!((&page["suggestions"], &page["people"][0]["heard_as"]), (&json!([]), &json!(["scribe"])));
    assert_eq!(rig.host.calls().len(), 3);

    let saved = fs::read(rig.file("dictionary.json")).unwrap();
    let mut broken = page;
    broken["rules"][0]["pattern"] = json!("(");
    let (status, answer) = rig.ask("PUT", "/api/dictionary", Some(&broken));
    assert_eq!((status, &answer["detail"]), (400, &json!("Replacement 1 doesn't work. Check its pattern.")));
    assert_eq!(fs::read(rig.file("dictionary.json")).unwrap(), saved);
}

#[test]
fn a_rule_saved_before_that_this_version_cannot_use_does_not_stop_others_from_being_saved() {
    let rule = json!({"type": "regex", "pattern": "old (", "replacement": "", "enabled": true});
    let rig = rig_with(TestHost::default(), |home| {
        let document = json!({"version": 2, "options": {}, "rules": [rule]});
        fs::write(home.join("dictionary.json"), document.to_string()).unwrap();
    });
    let mut dictionary = rig.get("/api/dictionary");
    dictionary["options"]["numbers"] = json!(true);
    assert_eq!(rig.ask("PUT", "/api/dictionary", Some(&dictionary)).0, 204);
    assert_eq!(rig.get("/api/dictionary")["rules"].as_array().unwrap().len(), 1);
}

#[test]
fn history_comes_in_pages_and_an_entry_can_be_played_tried_again_exported_and_deleted() {
    let heard = Some(Ok("again".to_owned()));
    let rig = rig_with(TestHost { heard, ..TestHost::default() }, |home| {
        let lines: Vec<Value> = (0..3000)
            .map(|n| {
                dictation(n, &format!("2026-09-20T08:{:02}:{:02}.{n:06}Z", n / 60 % 60, n % 60), &format!("said {n}"))
            })
            .collect();
        let folder = session(&home.join("diagnostics"), NAME, &lines);
        let sound = crate::audio::Sound { samples: &[0.5; 1600], rate: 16000 };
        crate::audio::save_flac(&folder.join("audio/2999.flac"), sound).unwrap();
    });
    let page = rig.get("/api/history?limit=100&offset=100");
    assert_eq!(page.as_array().unwrap().len(), 100);
    assert_eq!((&page[0]["has_audio"], &page[0]["status"]), (&json!(true), &json!("")));
    let newest = &rig.get("/api/history?limit=1&query=SAID")[0];
    let id = newest["id"].as_str().unwrap();
    assert_eq!(rig.get("/api/history?query=nothing"), json!([]));
    assert_eq!(rig.refused("GET", "/api/history?limit=x", &json!({})), (400, "limit must be a whole number.".into()));

    let last = format!("/api/history/{NAME}.2999");
    assert_eq!(rig.get(&last)["has_audio"], true);
    assert_eq!(rig.post(&format!("{last}/play"), json!({})).0, 204);
    assert_eq!(rig.post(&format!("{last}/stop"), json!({})).0, 204);
    let mut window = rig.window();
    assert_eq!(rig.post(&format!("{last}/retry"), json!({})).0, 202);
    assert_eq!(window.event("history"), json!({"event": "retry_done", "id": format!("{NAME}.2999"), "text": "again"}));
    assert_eq!(rig.host.calls(), ["play 1600 at 16000", "stop playing", "transcribe 2999.flac"]);
    assert_eq!(rig.post(&format!("{last}/export"), json!({"path": rig.file("a.wav")})).0, 204);
    assert!(rig.file("a.wav").exists());
    assert_eq!(rig.post("/api/history/export?query=said%202", json!({"path": rig.file("a.csv")})).1["rows"], 1111);

    if id != format!("{NAME}.2999") {
        assert_eq!(rig.refused("POST", &format!("/api/history/{id}/play"), &json!({})).0, 404);
    }
    assert_eq!(rig.ask("DELETE", &last, None).0, 204);
    assert_eq!(window.event("history"), json!({"event": "changed"}));
    let gone = (404, "That dictation isn't in your history any more.".to_owned());
    assert_eq!(rig.refused("GET", &last, &json!({})), gone);
    assert_eq!(rig.refused("DELETE", "/api/history/..%2F..%2Fx.1", &json!({})), gone);
    assert_eq!(rig.ask("DELETE", "/api/history", None).0, 202);
    assert_eq!(window.event("history"), json!({"event": "deleted_all"}));
    assert_eq!(rig.get("/api/history"), json!([]));
    assert_eq!(rig.get("/api/history/usage")["all"]["dictations"], 0);
}

#[test]
fn a_finished_dictation_and_a_new_microphone_are_told_at_once() {
    let rig = rig();
    let mut window = rig.window();
    rig.core.bus.publish(&Event::TranscriptionCompleted { text: "x".into(), transcription_seconds: 0.1 });
    assert_eq!(window.next(), ("history".into(), json!({"event": "changed"})));
    rig.core.bus.publish(&Event::MicrophoneConnected { name: "Desk".into(), will_be_used: true });
    assert_eq!(window.next(), ("microphones".into(), json!({"name": "Desk", "will_be_used": true})));
    assert!(rig.api.show("history"));
    assert_eq!(window.next(), ("show".into(), json!({"page": "history"})));
    rig.api.ask_to_close();
    assert_eq!(window.next(), ("quit".into(), json!({})));
}

#[test]
fn telemetry_is_counted_exported_without_names_and_deleted() {
    let rig = rig();
    rig.put(|settings| {
        settings["telemetry"] = json!(true);
        settings["input_device"] = json!("My own mic");
        settings["recording"]["preferred_devices"] = json!(["My own mic"]);
    });
    let events = json!({"events": [{"kind": "page", "name": "home", "ms": 5}, {"kind": "page", "name": "My secret"}]});
    assert_eq!(rig.post("/api/telemetry", events).0, 204);
    assert_eq!(rig.get("/api/telemetry"), json!({"events": 1, "counts": {"page:home": 1}}));
    assert_eq!(rig.post("/api/telemetry/export", json!({"path": rig.file("t.json")})), (200, json!({"events": 1})));
    let exported = fs::read_to_string(rig.file("t.json")).unwrap();
    assert!(
        !exported.contains("My own")
            && !exported.contains("My secret")
            && !exported.contains(&*rig.home.to_string_lossy())
    );
    let exported: Value = serde_json::from_str(&exported).unwrap();
    assert_eq!(exported["settings"]["recording"]["preferred_devices"], 1);
    assert_eq!(rig.ask("DELETE", "/api/telemetry", None).0, 204);
    assert_eq!(rig.get("/api/telemetry"), json!({"events": 0, "counts": {}}));
    assert_eq!(rig.post("/api/telemetry", json!({})).0, 400);
}

#[test]
fn unknown_routes_and_pytorch_downloads_are_refused_cleanly() {
    let rig = rig();
    assert_eq!(rig.get("/api/meetings")["meetings"], json!([]));
    assert_eq!(rig.get("/api/meetings/live"), json!({"meeting": null}));
    for path in
        ["/api/meeting-search?q=x", "/api/coach/status", "/api/coach/draft", "/api/translation", "/api/agents/setup"]
    {
        assert!(rig.get(path).is_object());
    }
    for verb in ["download", "pause", "resume", "cancel"] {
        let (status, error) = rig.refused("POST", &format!("/api/models/pytorch/{verb}"), &json!({}));
        assert_eq!(status, 409, "{verb}: {error}");
        assert_eq!(error, "Your graphics card works without it now, so nothing was downloaded.");
    }
    for (method, path, status) in [
        ("POST", "/api/setup/try", 404),
        ("POST", "/api/models/none/download", 404),
        ("GET", "/api/meetings/x/coach", 404),
        ("POST", "/api/license/accept", 400),
        ("GET", "/api/nothing", 404),
        ("GET", "/api/history/", 404),
        ("PATCH", "/api/settings", 404),
        ("GET", "/", 404),
    ] {
        let (answered, error) = rig.refused(method, path, &json!({}));
        assert_eq!(answered, status, "{path}: {error}");
    }
}

/// A first start on a PC with nothing of Skryb on it yet, and with models to be had from `server`.
fn setup_rig(host: TestHost, server: &Server) -> Rig {
    let model = Model::find(LARGEST_MODEL).unwrap();
    let files = json!([{"rfilename": "config.json", "size": 2}, {"rfilename": "model.safetensors", "size": 5}]);
    let list = json!({"sha": model.revision, "siblings": files}).to_string();
    server.put(&format!("/api/models/{}/revision/{}?blobs=true", model.repo, model.revision), list.as_bytes());
    for (name, content) in [("config.json", "{}"), ("model.safetensors", "tiny!")] {
        server.put(&format!("/{}/resolve/{}/{name}", model.repo, model.revision), content.as_bytes());
    }
    let home = Scratch::new();
    let engines = vec![Engine::NativeQwen3Asr];
    let core = Core::open(Paths::at(home.to_path_buf()), "1.2.3", Stamp::now(), &engines).unwrap();
    core.config.set("meetings.folder", home.join("meetings").to_string_lossy());
    let core = Arc::new(core);
    let host = Arc::new(TestHost { engines, ..host });
    let api = Api::start_with(Arc::clone(&core), host.clone(), true, server.address()).unwrap();
    Rig { core, host, api, home }
}

fn chosen_so_far(rig: &Rig) -> Value {
    json!({"bindings": rig.get("/api/settings")["hotkey_bindings"], "input_device": ""})
}

fn check(rig: &Rig, id: &str) -> Value {
    let (status, body) = rig.post("/api/setup/check", chosen_so_far(rig));
    assert_eq!(status, 200, "{body}");
    body["checks"].as_array().unwrap().iter().find(|check| check["id"] == id).unwrap().clone()
}

#[test]
fn a_new_pc_is_checked_gets_its_model_and_begins_to_work_once_setup_is_done() {
    let server = Server::start();
    let microphones = vec![Microphone {
        name: "Desk Mic".into(),
        label: "Desk Mic 300".into(),
        is_default: true,
        is_bluetooth: false,
    }];
    let rig = setup_rig(TestHost { microphones, found: Some(amd_card()), ..TestHost::default() }, &server);
    let app = rig.get("/api/app");
    assert_eq!((&app["first_run"], &app["engine"]["loading"]), (&json!(true), &json!(false)));
    assert_eq!(check(&rig, "graphics")["status"], "pending");
    rig.wait_for_call("probe");
    assert_eq!(check(&rig, "graphics")["value"], "Radeon RX 9060 XT");
    assert_eq!(check(&rig, "microphone")["detail"], "Using Windows default.");
    assert_eq!(check(&rig, "disk")["status"], "ok");
    assert_eq!(check(&rig, "shortcut")["status"], "ok");

    let models = rig.get("/api/models");
    assert_eq!(models.as_array().unwrap().len(), 1);
    assert_eq!((&models[0]["name"], &models[0]["recommended"]), (&json!(LARGEST_MODEL), &json!(true)));
    assert_eq!((&models[0]["blocked"], &models[0]["installed"]), (&Value::Null, &json!(false)));
    let too_soon = (400, json!("Download a model first."));
    let (status, body) = rig.put(|settings| settings["model_size"] = json!(LARGEST_MODEL));
    assert_eq!((status, body["error"].clone()), too_soon);
    let (status, body) = rig.post("/api/setup/done", json!({}));
    assert_eq!((status, body["error"].clone()), too_soon);

    let mut window = rig.window();
    assert_eq!(rig.post(&format!("/api/models/{LARGEST_MODEL}/download"), json!({})).0, 202);
    assert_eq!(window.event("download")["state"], "queued");
    while window.event("download")["state"] != "completed" {}
    rig.wait_for_call(&format!("make {LARGEST_MODEL} ready"));
    assert_eq!(rig.get("/api/models")[0]["installed"], true);

    let (status, body) = rig.put(|settings| settings["model_size"] = json!(LARGEST_MODEL));
    assert_eq!((status, &body["engine_reload_started"]), (200, &json!(false)));
    assert_eq!(rig.post("/api/setup/done", json!({})).0, 204);
    assert_eq!(rig.post("/api/setup/done", json!({})).0, 204);
    let calls = rig.host.calls();
    assert!(!calls.contains(&"load model".to_owned()));
    assert_eq!(calls.iter().filter(|call| *call == "setup done").count(), 1);
    let app = rig.get("/api/app");
    assert_eq!((&app["first_run"], &app["engine"]["loading"]), (&json!(false), &json!(true)));
    rig.core.state.end_loading(false);
    assert_eq!(rig.get("/api/app")["engine"]["ready"], true);
}

#[test]
fn a_pc_that_cannot_run_skryb_is_told_so_before_it_downloads_anything() {
    let server = Server::start();
    let processor = Hardware { kind: HardwareKind::Cpu, device_name: "CPU".into(), gfx_arch: None };
    let host = TestHost {
        hardware: Some(processor).into(),
        is_blocked_by_windows: true,
        room_to_make_ready: 1 << 60,
        ..TestHost::default()
    };
    let rig = setup_rig(host, &server);
    let graphics = check(&rig, "graphics");
    assert_eq!(graphics["status"], "blocker");
    assert_eq!(graphics["detail"], "Skryb can't run any speech model on this PC yet.");
    let microphone = check(&rig, "microphone");
    assert_eq!((&microphone["status"], &microphone["settings"]), (&json!("blocker"), &json!("privacy-microphone")));
    assert_eq!(check(&rig, "disk")["status"], "blocker");
    let model = &rig.get("/api/models")[0];
    assert_eq!((&model["recommended"], model["blocked"]["reason"].is_string()), (&json!(false), true));
    let other = rig.refused("POST", &format!("/api/models/{DEFAULT_MODEL}/download"), &json!({}));
    assert_eq!(other, (501, "Parakeet Ultra can't run on this PC yet.".into()));
}

#[test]
fn a_model_that_is_here_already_needs_no_room_on_the_drive() {
    let server = Server::start();
    let rig = setup_rig(TestHost { room_to_make_ready: 1 << 60, ..TestHost::default() }, &server);
    assert_eq!(check(&rig, "disk")["status"], "blocker");
    install(&rig.file("models"), LARGEST_MODEL);
    assert_ne!(check(&rig, "disk")["status"], "blocker");
    assert_eq!(rig.get("/api/models")[0]["blocked"], Value::Null);
}

#[test]
fn a_dictation_to_try_says_what_was_wrong_with_it() {
    let server = Server::start();
    let tried = |levels: &[f64], text: &str, seconds: f64| {
        let take = Take { audio_seconds: 3.0, written: Some((text.into(), seconds)) };
        let rig = setup_rig(TestHost { levels: levels.to_vec(), take, ..TestHost::default() }, &server);
        install(&rig.file("models"), LARGEST_MODEL);
        let ask = |is_on: bool| json!({"device": "Desk", "model": LARGEST_MODEL, "on": is_on});
        assert_eq!(rig.post("/api/setup/try", ask(true)).0, 204);
        let (status, result) = rig.post("/api/setup/try", ask(false));
        assert_eq!(status, 200, "{result}");
        assert!(rig.host.calls().contains(&"take Desk".to_owned()), "what is said has to be kept");
        (result["problem"].clone(), result["text"].clone(), result["transcribe_seconds"].clone())
    };
    assert_eq!(tried(&[0.1, 0.6, 0.2], "Move it.", 0.4), (Value::Null, json!("Move it."), json!(0.4)));
    assert_eq!(tried(&[0.1, 0.15], "ghost", 0.4), (json!("silent"), Value::Null, Value::Null));
    assert_eq!(tried(&[0.6], " ", 0.4).0, "no_words");
    assert_eq!(tried(&[0.6], "Move it.", 3.5).0, "slow");
}

#[test]
fn a_model_in_use_is_not_deleted_and_another_one_is() {
    let rig = rig();
    let refused = rig.refused("POST", &format!("/api/models/{DEFAULT_MODEL}/delete"), &json!({}));
    assert_eq!(refused, (409, "You're using Parakeet Ultra. Switch to another model before you delete it.".into()));
    let mut window = rig.window();
    assert_eq!(rig.post(&format!("/api/models/{SMALLEST_MODEL}/delete"), json!({})).0, 202);
    let event = window.event("download");
    assert_eq!((&event["name"], &event["state"]), (&json!(SMALLEST_MODEL), &json!("deleted")));
    let installed = |name: &str| Model::find(name).unwrap().is_installed(&rig.file("models"));
    assert!(installed(DEFAULT_MODEL) && !installed(SMALLEST_MODEL));
}

#[test]
fn updates_appear_in_app_info_stream_changes_and_handle_check_and_install() {
    use skryb_update::{UpdateState, UpdateStatus};

    let rig = rig();
    assert_eq!(rig.get("/api/app")["update"], Value::Null);
    assert_eq!(rig.refused("POST", "/api/updates/check", &json!({})).0, 404);
    assert_eq!(rig.refused("POST", "/api/updates/install", &json!({})).0, 404);

    let mut window = rig.window();
    let checking = UpdateStatus { state: UpdateState::Checking, ..UpdateStatus::default() };
    *crate::unpoisoned(&rig.host.update) = Some(checking);
    rig.api.publish_app();
    let event = window.event("app");
    assert_eq!(event["update"]["state"], "checking");
    assert_eq!(rig.post("/api/updates/check", json!({})).0, 202);
    assert_eq!(
        rig.refused("POST", "/api/updates/install", &json!({})),
        (409, "There's no update to install yet.".into())
    );

    *crate::unpoisoned(&rig.host.update) =
        Some(UpdateStatus { state: UpdateState::Ready, version: "0.2.0".into(), ..UpdateStatus::default() });
    *crate::unpoisoned(&rig.host.update_ready) = true;
    rig.api.publish_app();
    let ready = window.event("app");
    assert_eq!((&ready["update"]["state"], &ready["update"]["version"]), (&json!("ready"), &json!("0.2.0")));
    assert_eq!(rig.post("/api/updates/install", json!({})).0, 202);
    assert_eq!(rig.host.calls(), ["check updates", "install update"]);
}

#[test]
fn meeting_read_io_error_uses_plain_words_instead_of_raw_os_error() {
    use std::os::windows::fs::OpenOptionsExt;

    let rig = rig();
    let meeting = rig.file("meetings/2026-11-15 10-00 Locked");
    fs::create_dir_all(&meeting).unwrap();
    let transcript = meeting.join("transcript.json");
    fs::write(&transcript, r#"{"started":"2026-11-15T10:00:00","seconds":10.0,"names":{},"entries":[]}"#).unwrap();

    // Hold transcript.json exclusively open so Windows returns sharing violation (os error 32).
    let _held = fs::OpenOptions::new().read(true).share_mode(0).open(&transcript).unwrap();

    let (status_read, err_read) = rig.refused("GET", "/api/meetings/2026-11-15%2010-00%20Locked", &json!({}));
    assert_eq!(status_read, 400);
    assert!(!err_read.contains("os error"), "raw OS error leaked: {err_read}");
    assert!(err_read.contains("Another program is using the file."), "got: {err_read}");

    let (status_text, err_text) = rig.refused("GET", "/api/meetings/2026-11-15%2010-00%20Locked/text", &json!({}));
    assert_eq!(status_text, 400);
    assert!(!err_text.contains("os error"), "raw OS error leaked: {err_text}");
    assert!(err_text.contains("Another program is using the file."), "got: {err_text}");
}

#[test]
fn meetings_endpoints_use_active_model_instead_of_picked_model() {
    use crate::models::{COHERE, DIARIZER};

    let rig = rig_with(
        TestHost {
            engines: vec![Engine::NativeParakeet, Engine::NativeCohere, Engine::NativeQwen3Asr],
            active_model: Some(COHERE.to_owned()).into(),
            ..TestHost::default()
        },
        |home| {
            install(&home.join("models"), COHERE);
            install(&home.join("models"), DIARIZER.name);
        },
    );
    // Config's picked model is DEFAULT_MODEL (Parakeet Ultra), while the live dictation engine is still COHERE,
    // and Qwen3-ASR is NOT installed. Meetings must share the live COHERE model and report ready.
    let overview = rig.get("/api/meetings");
    assert_eq!(overview["models_ready"], json!(true), "overview: {overview}");

    let models = rig.get("/api/models");
    let cohere_row = models.as_array().unwrap().iter().find(|m| m["name"] == COHERE).expect("cohere listed");
    assert_eq!(cohere_row["needed_for_meetings"], json!(true), "cohere row: {cohere_row}");
}

#[test]
fn delete_model_allows_unrelated_during_load_and_refuses_live_model_after_failed_switch() {
    let rig = rig_with(TestHost::default(), |home| {
        install(&home.join("models"), LARGEST_MODEL);
    });
    // Start switching from DEFAULT_MODEL (live) to SMALLEST_MODEL (picked, loading).
    let (status, body) = rig.put(|s| s["model_size"] = SMALLEST_MODEL.into());
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["engine_reload_started"], true);

    // Deleting an unrelated model (LARGEST_MODEL) must succeed even while SMALLEST_MODEL is loading.
    let (del_unrelated, err_unrelated) = rig.post(&format!("/api/models/{LARGEST_MODEL}/delete"), json!({}));
    assert_eq!(del_unrelated, 202, "unrelated model must be deletable while another loads: {err_unrelated}");

    // Now the switch to SMALLEST_MODEL fails: DEFAULT_MODEL is STILL the live model.
    rig.core
        .bus
        .publish(&Event::EngineLoadFailed { model: SMALLEST_MODEL.to_owned(), error: "Could not load.".to_owned() });
    let (del_live, err_live) = rig.refused("POST", &format!("/api/models/{DEFAULT_MODEL}/delete"), &json!({}));
    assert_eq!(del_live, 409, "live model must stay protected after a failed switch: {err_live}");
    assert!(err_live.contains("Parakeet Ultra"), "got: {err_live}");
}

#[test]
fn first_run_refuses_dictate_meetings_and_history_until_setup_done() {
    let home = Scratch::new();
    install(&home.join("models"), DEFAULT_MODEL);
    let core = Arc::new(Core::open(Paths::at(home.to_path_buf()), "1.2.3", Stamp::now(), &ENGINES).unwrap());
    core.config.set("meetings.folder", home.join("meetings").to_string_lossy());
    let host =
        Arc::new(TestHost { engines: ENGINES.to_vec(), hardware: Some(amd_card()).into(), ..TestHost::default() });
    let api = Api::start(Arc::clone(&core), host.clone(), true).unwrap();
    let rig = Rig { core, host, api, home };

    assert_eq!(rig.refused("POST", "/api/dictation/toggle", &json!({})).0, 404);
    assert!(rig.host.calls().is_empty(), "dictate must not reach host during first-run setup");
    assert_eq!(rig.refused("GET", "/api/meetings", &json!({})).0, 404);
    assert_eq!(rig.refused("GET", "/api/history", &json!({})).0, 404);

    // Once setup finishes, dictation, meetings, and history are reachable.
    assert_eq!(rig.post("/api/setup/done", json!({})).0, 204);
    assert_eq!(rig.post("/api/dictation/toggle", json!({})).0, 204);
    assert_eq!(rig.ask("GET", "/api/meetings", None).0, 200);
    assert_eq!(rig.ask("GET", "/api/history", None).0, 200);
}

#[test]
fn settings_save_and_import_refuse_with_409_while_host_is_swapping_engine() {
    let rig = rig_with(TestHost::default(), |home| {
        install(&home.join("models"), LARGEST_MODEL);
    });
    let exported = rig.file("exported.json");
    assert_eq!(rig.post("/api/settings/export", json!({"path": exported})).0, 204);

    // Simulate a non-UI swap (e.g. hw-model-swap or swap_to_processor) while `waiting` is None.
    *crate::unpoisoned(&rig.host.engine_swapping) = true;
    let (put_status, put_body) = rig.put(|s| s["model_size"] = SMALLEST_MODEL.into());
    assert_eq!(put_status, 409, "PUT /api/settings must return 409 during host swap: {put_body}");
    assert_eq!(put_body["error"], json!("A model is still loading. Try again when it's done."));

    let (imp_status, imp_err) = rig.refused("POST", "/api/settings/import", &json!({"path": exported}));
    assert_eq!(imp_status, 409, "POST /api/settings/import must return 409 during host swap: {imp_err}");
    assert_eq!(imp_err, "A model is still loading. Try again when it's done.");

    // Unrelated model deletion is still allowed during a swap (matches Python _reject_if_active).
    let (del_status, del_body) = rig.post(&format!("/api/models/{LARGEST_MODEL}/delete"), json!({}));
    assert_eq!(del_status, 202, "unrelated delete must still succeed: {del_body}");

    *crate::unpoisoned(&rig.host.engine_swapping) = false;
    let (ok_status, ok_body) = rig.put(|s| s["model_size"] = SMALLEST_MODEL.into());
    assert_eq!(ok_status, 200, "save must succeed once host swap ends: {ok_body}");
}

#[test]
fn setup_check_uses_decimal_gb_for_8gb_pc_and_2gb_reserve() {
    // Typical 8 GB PC (~8.2 decimal GB = ~7.64 GiB) must be "ok", not "warning".
    let rig = rig_with(TestHost { total_memory_bytes: Some(8_200_000_000), ..TestHost::default() }, |_| ());
    let (status, body) = rig.post("/api/setup/check", json!({"bindings": [], "input_device": ""}));
    assert_eq!(status, 200, "{body}");
    let checks = body["checks"].as_array().unwrap();
    let mem = checks.iter().find(|c| c["id"] == "memory").unwrap();
    assert_eq!(mem["status"], json!("ok"), "8.2 decimal GB PC must not warn: {mem}");
    assert_eq!(mem["value"], json!("8.2 GB"), "must report decimal GB: {mem}");

    let rig_low = rig_with(TestHost { total_memory_bytes: Some(7_999_999_999), ..TestHost::default() }, |_| ());
    let (_, low_body) = rig_low.post("/api/setup/check", json!({"bindings": [], "input_device": ""}));
    let low_mem = low_body["checks"].as_array().unwrap().iter().find(|c| c["id"] == "memory").unwrap();
    assert_eq!(low_mem["status"], json!("warning"), "< 8 decimal GB must warn: {low_mem}");
}

#[test]
fn pill_reset_and_pill_changes_saved_with_model_swap_apply_immediately() {
    let rig = rig();

    // Resetting pill position must notify host immediately without waiting for a restart.
    let (reset_status, _) = rig.post("/api/pill/reset-position", json!({}));
    assert_eq!(reset_status, 204);
    assert!(
        rig.host.calls().iter().any(|c| c == "look changed"),
        "POST /api/pill/reset-position must call host.look_changed(): {:?}",
        rig.host.calls()
    );

    // Saving a pill change together with a model swap must apply look_changed BEFORE the load finishes,
    // and survive even if the model load fails.
    let before_count = rig.host.calls().iter().filter(|c| c.as_str() == "look changed").count();
    let (put_status, put_body) = rig.put(|s| {
        s["model_size"] = SMALLEST_MODEL.into();
        s["recording"]["show_pill"] = false.into();
    });
    assert_eq!(put_status, 200, "{put_body}");
    assert_eq!(put_body["engine_reload_started"], json!(true));
    let during_count = rig.host.calls().iter().filter(|c| c.as_str() == "look changed").count();
    assert!(
        during_count > before_count,
        "pill change saved with model swap must call look_changed immediately: {:?}",
        rig.host.calls()
    );

    // Even if the swap fails, the pill setting was already applied.
    rig.core.bus.publish(&Event::EngineLoadFailed { model: SMALLEST_MODEL.into(), error: "load failed".into() });
    assert!(!rig.core.settings().recording.show_pill);
}

#[test]
fn model_room_check_includes_running_translation_download() {
    let rig = rig();
    rig.api.publish_download(&json!({
        "name": "translation",
        "state": "downloading",
        "bytes_done": 100,
        "bytes_total": 2_000_000_100u64,
    }));
    let pending = rig.api.others_to_come(SMALLEST_MODEL);
    assert!(pending >= 2_000_000_000, "others_to_come must include active Show English download bytes, got {pending}");
    // Asking for "translation" itself excludes its own bytes.
    assert_eq!(rig.api.others_to_come("translation"), 0);
}

#[test]
fn saving_or_importing_settings_retries_translation_install_when_already_enabled_and_installed() {
    let rig = rig_with(TestHost::default(), |home| {
        // Seed installed translation runtime + model files for AMD card so is_translation_installed() is true.
        let path = skryb_translate::path_for(&skryb_translate::HardwareProfile {
            kind: skryb_translate::HardwareKind::Amd,
            device_name: "AMD Radeon RX".into(),
            npu: None,
        });
        let models_dir = home.join("models");
        let rt_dir = models_dir.join("llama.cpp").join(path.runtime_name());
        fs::create_dir_all(&rt_dir).unwrap();
        fs::write(rt_dir.join("llama-server.exe"), b"stub").unwrap();
        let repo_root = models_dir.join(format!("models--{}", path.model.repo_id.replace('/', "--")));
        let gguf_dir = repo_root.join("snapshots").join(path.model.revision.as_ref());
        let refs_dir = repo_root.join("refs");
        fs::create_dir_all(&gguf_dir).unwrap();
        fs::create_dir_all(&refs_dir).unwrap();
        let gguf = fs::File::create(gguf_dir.join(path.model.file_name.as_ref())).unwrap();
        gguf.set_len(path.model.size).unwrap();
        fs::write(refs_dir.join("main"), path.model.revision.as_ref()).unwrap();
    });
    assert!(rig.api.is_translation_installed());

    // Enable show_english first.
    let (s1, _) = rig.put(|s| s["show_english"] = true.into());
    assert_eq!(s1, 200);
    let after_first = rig.host.calls().iter().filter(|c| c.as_str() == "install translation").count();
    assert_eq!(after_first, 1);

    // Re-saving while show_english is already true and installed must still call install_translation
    // so any earlier llama-server startup failure is cleared.
    let (s2, _) = rig.put(|s| s["recording"]["show_pill"] = false.into());
    assert_eq!(s2, 200);
    let after_second = rig.host.calls().iter().filter(|c| c.as_str() == "install translation").count();
    assert_eq!(after_second, 2, "re-saving with show_english=true must retry install_translation");

    // Importing settings with show_english=true while already enabled and installed must also retry.
    let exported = rig.file("tr-export.json");
    assert_eq!(rig.post("/api/settings/export", json!({"path": exported})).0, 204);
    assert_eq!(rig.post("/api/settings/import", json!({"path": exported})).0, 204);
    let after_import = rig.host.calls().iter().filter(|c| c.as_str() == "install translation").count();
    assert_eq!(after_import, 3, "importing with show_english=true must retry install_translation");
}

#[test]
fn show_english_is_only_downloaded_once_the_settings_saved_with_it_are_in_effect() {
    let rig = rig_with(TestHost::default(), |home| install(&home.join("models"), LARGEST_MODEL));
    let installs = || rig.host.calls().iter().filter(|call| *call == "install translation").count();
    let switch_to = |model: &str| {
        rig.put(|settings| (settings["model_size"], settings["show_english"]) = (model.into(), true.into()))
    };
    assert_eq!(switch_to(LARGEST_MODEL).0, 200);
    assert_eq!(installs(), 0, "the model still loads");
    let failed = Event::EngineLoadFailed { model: LARGEST_MODEL.into(), error: "No memory.".into() };
    rig.core.bus.publish(&failed);
    assert_eq!(installs(), 0);

    assert_eq!(switch_to(SMALLEST_MODEL).0, 200);
    rig.core.bus.publish(&Event::EngineLoadCompleted { model: SMALLEST_MODEL.into() });
    assert_eq!(installs(), 1);

    // Saving words is another chance for a download that failed.
    let dictionary = rig.get("/api/dictionary");
    assert_eq!(rig.ask("PUT", "/api/dictionary", Some(&dictionary)).0, 204);
    assert_eq!(installs(), 2);
}

#[test]
fn meetings_export_uses_windows_crlf_line_endings() {
    let rig = rig();
    let meeting_dir = rig.home.join("meetings").join("2026-12-31 09-00 Standup");
    fs::create_dir_all(&meeting_dir).unwrap();
    let tr = skryb_meetings::Transcript::new(
        meeting_dir.clone(),
        skryb_meetings::MeetingDateTime::new(2026, 12, 31, 9, 0, 0).unwrap(),
        false,
    );
    tr.add("me", skryb_meetings::Segment { start: 0.0, end: 1.5, speaker: 0 }, "First line.").unwrap();
    tr.add("them", skryb_meetings::Segment { start: 2.0, end: 3.5, speaker: 1 }, "Second line.").unwrap();
    tr.finish(4.0);

    let list = rig.get("/api/meetings");
    let id = list["meetings"][0]["id"].as_str().unwrap().replace(' ', "%20");
    for ext in ["txt", "md", "srt", "vtt"] {
        let out = rig.file(&format!("exported.{ext}"));
        let (st, body) = rig.post(&format!("/api/meetings/{id}/export"), json!({"path": out}));
        assert_eq!(st, 204, "{ext}: {body}");
        let raw = fs::read_to_string(&out).unwrap();
        assert!(raw.contains("\r\n"), "{ext} export must use CRLF: {raw:?}");
        assert!(!raw.replace("\r\n", "").contains('\n'), "{ext} export must not contain bare LF: {raw:?}");
    }
}

#[test]
fn a_model_without_the_runtime_it_needs_shows_both_sizes_and_cannot_be_picked_yet() {
    let needs_it = (SMALLEST_MODEL, 88_000_000);
    let rig = rig_with(TestHost { comes_along: Some(needs_it).into(), ..TestHost::default() }, |_| ());
    let row = |rig: &Rig| {
        let rows = rig.get("/api/models");
        rows.as_array().unwrap().iter().find(|row| row["name"] == SMALLEST_MODEL).unwrap().clone()
    };
    let size_mb = Model::find(SMALLEST_MODEL).unwrap().size_mb;
    let shown = row(&rig);
    assert_eq!(shown["installed"], false, "its own files are there, but nothing here can run them");
    assert_eq!(shown["display_size"], json!(crate::models::display_size(size_mb + 88)));
    let (status, answer) = rig.put(|settings| settings["model_size"] = SMALLEST_MODEL.into());
    assert_eq!(status, 400, "{answer}");
    assert!(answer["error"].as_str().unwrap().contains("isn't downloaded yet"), "{answer}");

    *crate::unpoisoned(&rig.host.comes_along) = None;
    let shown = row(&rig);
    assert_eq!(shown["installed"], true);
    assert_eq!(shown["display_size"], json!(crate::models::display_size(size_mb)));
    assert_eq!(rig.put(|settings| settings["model_size"] = SMALLEST_MODEL.into()).0, 200);
}

#[test]
fn openvino_comes_along_only_where_nothing_else_runs_the_model() {
    use crate::models::{EngineDescriptor, HardwareProfile, runs_only_on_openvino};

    let cpu = HardwareProfile {
        kind: HardwareKind::Cpu,
        device_name: "Pre-AVX2 CPU".into(),
        gfx_arch: None,
        npu: None,
        has_npu: false,
        problem: None,
        hip_runtime: None,
        hip_device: None,
    };
    let only_ov =
        vec![EngineDescriptor { available: false, comes_along: true, ..Engine::OpenvinoParakeet.descriptor() }];
    let phonon = Model::find(SMALLEST_MODEL).unwrap();
    assert!(runs_only_on_openvino(phonon, &cpu, &only_ov));

    // When a CPU engine is also available, OpenVINO is NOT the only engine.
    let with_cpu = vec![
        EngineDescriptor { available: true, ..Engine::CpuParakeet.descriptor() },
        EngineDescriptor { available: false, comes_along: true, ..Engine::OpenvinoParakeet.descriptor() },
    ];
    assert!(!runs_only_on_openvino(phonon, &cpu, &with_cpu));
}
