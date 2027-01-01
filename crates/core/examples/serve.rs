//! The window's API over a folder of its own, with nothing behind it that hears, types or draws:
//! `serve <folder>`. It says where it listens, and goes on until its input ends.
//!
//! A line of input is something that happens: `idle`, `recording`, `loaded <model>`, `failed <model>`,
//! `heard <text>` for a second of a tone that became that text, and `estimate <seconds>`, which is answered.

use std::io::{self, BufRead, Write};
use std::sync::{Arc, Mutex};

use skryb_core::Core;
use skryb_core::api::Api;
use skryb_core::audio::Sound;
use skryb_core::events::Event;
use skryb_core::host::Microphone;
use skryb_core::models::{Engine, Hardware, HardwareKind};
use skryb_core::paths::Paths;
use skryb_core::session::{Dictation, Heard};
use skryb_core::state::AppState;
use skryb_core::testing::TestHost;
use skryb_core::time::Stamp;

fn main() -> io::Result<()> {
    let home = std::env::args_os().nth(1).ok_or_else(|| io::Error::other("serve <folder>"))?;
    let engines = vec![Engine::NativeParakeet, Engine::NativeQwen3Asr, Engine::NativeJaisAsr];
    let core = Arc::new(Core::open(Paths::at(home), "9.9.9", Stamp::now(), &engines)?);
    core.config.save_if_changed()?;
    core.state.end_loading(false);
    let microphone = |name: &str, label: &str| Microphone {
        name: name.into(),
        label: label.into(),
        is_default: false,
        is_bluetooth: false,
    };
    let hardware = Some(Hardware {
        kind: HardwareKind::Amd,
        device_name: "AMD Radeon RX 9060 XT".into(),
        gfx_arch: Some("gfx1200".into()),
    });
    let host = Arc::new(TestHost {
        engines,
        hardware: Mutex::new(hardware.clone()),
        found: hardware,
        microphones: vec![
            microphone("Microphone (Desk Mic 300)", "Microphone (Desk Mic 300)"),
            microphone("Headset (Quiet Calls Pro 65 Mon", "Headset (Quiet Calls Pro 65 Mono)"),
        ],
        heard: Some(Err("no engine in this test".into())),
        ..TestHost::default()
    });
    let api = Api::start(Arc::clone(&core), host.clone(), false)?;
    println!("{} {}", api.port(), api.token());
    io::stdout().flush()?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let (what, model) = line.split_once(' ').unwrap_or((&line, ""));
        let model = model.to_owned();
        match what {
            "idle" => core.state.transition_to(AppState::Idle).map_err(io::Error::other)?,
            "recording" => core.state.transition_to(AppState::Recording).map_err(io::Error::other)?,
            "loaded" => core.bus.publish(&Event::EngineLoadCompleted { model }),
            "failed" => core.bus.publish(&Event::EngineLoadFailed { model, error: "It didn't load.".into() }),
            "heard" => {
                let tone: Vec<f32> = (0..16000u16).map(|at| (f32::from(at) / 9.0).sin() * 0.4).collect();
                let saved = core.session.finished(&Dictation {
                    sound: Some(Sound { samples: &tone, rate: 16000 }),
                    outcome: Ok(Heard { text: &model, engine_seconds: 0.2, ..Heard::default() }),
                    requested_at: Stamp::now(),
                    output_seconds: 0.0,
                    typed: Some(&model),
                    is_secret: false,
                });
                println!("{}", serde_json::json!(saved));
                continue;
            }
            "estimate" => {
                core.session.tidy_up_and_learn();
                let seconds = model.parse().map_err(io::Error::other)?;
                println!("{}", serde_json::json!(core.session.estimate(seconds)));
                continue;
            }
            _ => eprintln!("nothing is called {what}"),
        }
        println!("{}", serde_json::json!(host.calls()));
        io::stdout().flush()?;
    }
    api.close();
    core.session.end();
    Ok(())
}
