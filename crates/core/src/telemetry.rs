//! Opt-in usage data: which pages were opened, which controls used and which settings saved, never what was said.
//!
//! A name and any text value must be a short lowercase token, so a sentence, a path or a person's name can't pass. All
//! of it stays in one file on this PC until its owner exports it.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::config::Config;
use crate::time::Stamp;
use crate::{jsonl, unpoisoned};

pub(crate) const FILE_NAME: &str = "telemetry.jsonl";
const KINDS: [&str; 3] = ["page", "click", "setting"];
/// Past this many the oldest go.
const MOST_EVENTS: usize = 100_000;
const MOST_AT_ONCE: usize = 500;
/// Events say how long ago they happened; longer ago than this is a wrong clock.
const LONGEST_AGO_MS: f64 = 3_600_000.0;
const ABOUT: &str = "Opt-in usage data from one Skryb install, exported by its owner. It holds no dictated text, audio, \
    names or file paths. 'events' is every recorded event, oldest first: 'at' is local time with its offset from UTC; 'kind' is \
    'page' (a page was left; 'name' is the page and 'ms' the time spent on it), 'click' (a control was \
    used; 'name' is page.control, the control named by its purpose or its icon) or 'setting' (a setting \
    was saved; 'value' is its new value when that is a number, a switch or a fixed choice). 'summary' \
    counts the same events by kind:name, most used first. 'settings', 'hardware', 'engine' and \
    'dictation' describe the install at the time of export; 'dictation' is counts of words and seconds.";

type Event = Map<String, Value>;

pub(crate) struct Telemetry {
    path: PathBuf,
    config: Arc<Config>,
    counts: Mutex<Option<Counts>>,
}

/// How often each thing has happened, and in which order they first did.
#[derive(Clone, Default)]
struct Counts {
    names: Vec<(String, i64)>,
    places: HashMap<String, usize>,
}

impl Counts {
    fn add(&mut self, name: String, amount: i64) {
        let at = *self.places.entry(name).or_insert_with_key(|name| {
            self.names.push((name.clone(), 0));
            self.names.len() - 1
        });
        self.names[at].1 += amount;
    }

    /// Most used first.
    fn shown(&self) -> Map<String, Value> {
        let mut names = self.names.clone();
        names.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        names.into_iter().map(|(name, count)| (name, count.into())).collect()
    }
}

impl Telemetry {
    pub fn new(root: &Path, config: Arc<Config>) -> Self {
        Self { path: root.join(FILE_NAME), config, counts: Mutex::default() }
    }

    /// Keep those of `events` that are any; none at all while telemetry is off.
    pub fn record(&self, events: &[Value]) -> io::Result<()> {
        if !self.config.read(|data| data.is_on("telemetry.enabled")) {
            return Ok(());
        }
        let now = Stamp::now();
        let clean: Vec<Event> = events.iter().take(MOST_AT_ONCE).filter_map(|event| scrubbed(event, now)).collect();
        let mut counts = unpoisoned(&self.counts);
        let counts = self.loaded(&mut counts)?;
        if let Some(folder) = self.path.parent() {
            fs::create_dir_all(folder)?;
        }
        jsonl::append(&self.path, &clean)?;
        clean.iter().for_each(|event| counts.add(key(event), 1));
        Ok(())
    }

    /// How many events there are, and how often each thing has happened, most used first.
    pub fn counts(&self) -> io::Result<(i64, Map<String, Value>)> {
        let mut counts = unpoisoned(&self.counts);
        let counts = self.loaded(&mut counts)?;
        Ok((counts.names.iter().map(|(_, count)| count).sum(), counts.shown()))
    }

    pub fn clear(&self) -> io::Result<()> {
        let mut counts = unpoisoned(&self.counts);
        match fs::remove_file(&self.path) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => *counts = Some(Counts::default()),
        }
        Ok(())
    }

    /// Write everything as one JSON file that explains itself. Returns how many events it holds.
    pub fn export(&self, path: &Path, context: Map<String, Value>) -> io::Result<usize> {
        let events = {
            let _still = unpoisoned(&self.counts);
            self.events()?
        };
        let mut head = json!({
            "format": "skryb-telemetry/1",
            "about": ABOUT,
            "exported_at": Stamp::now().local().iso(),
        });
        if let Value::Object(head) = &mut head {
            head.extend(context);
            head.insert("summary".into(), summary(&events));
        }
        let head = format!("{head:#}");
        let lines: Vec<String> = events.iter().map(|event| format!("    {}", json!(event))).collect();
        let lines = if lines.is_empty() { "[]".to_owned() } else { format!("[\n{}\n  ]", lines.join(",\n")) };
        fs::write(path, format!("{},\n  \"events\": {lines}\n}}\n", &head[..head.len() - 2]))?;
        Ok(events.len())
    }

    fn loaded<'a>(&self, counts: &'a mut Option<Counts>) -> io::Result<&'a mut Counts> {
        if counts.is_none() {
            let mut events = self.events()?;
            if events.len() > MOST_EVENTS {
                jsonl::rewrite(&self.path, |lines| Ok(lines[lines.len().saturating_sub(MOST_EVENTS)..].concat()))?;
                events = self.events()?;
            }
            let mut loaded = Counts::default();
            events.iter().for_each(|event| loaded.add(key(event), 1));
            *counts = Some(loaded);
        }
        Ok(counts.get_or_insert_default())
    }

    /// Without the lines a crash cut short or somebody edited into something else.
    fn events(&self) -> io::Result<Vec<Event>> {
        let lines = match fs::read_to_string(&self.path) {
            Ok(lines) => lines,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let is_one = |event: &Event| token(event.get("name")).is_some() && kind(event).is_some();
        Ok(lines.lines().filter_map(|line| serde_json::from_str(line).ok()).filter(is_one).collect())
    }
}

/// `event` with only what telemetry may hold, and when it happened.
fn scrubbed(event: &Value, now: Stamp) -> Option<Event> {
    let event = event.as_object()?;
    let (kind, name) = (kind(event)?, token(event.get("name"))?);
    let number = |key: &str| event.get(key).and_then(Value::as_f64).filter(|number| number.is_finite());
    let ago = number("ago").filter(|ago| (0.0..=LONGEST_AGO_MS).contains(ago)).unwrap_or(0.0);
    let at = now.minus(Duration::from_secs_f64(ago / 1000.0)).local().iso();
    let mut clean = Map::from_iter([
        ("at".to_owned(), at.into()),
        ("kind".to_owned(), kind.into()),
        ("name".to_owned(), name.into()),
    ]);
    if let Some(value) = event.get("value")
        && (value.is_boolean() || number("value").is_some() || token(Some(value)).is_some())
    {
        clean.insert("value".into(), value.clone());
    }
    if let Some(ms) = number("ms").filter(|ms| *ms >= 0.0) {
        clean.insert("ms".into(), (ms.round_ties_even() as i64).into());
    }
    Some(clean)
}

fn kind(event: &Event) -> Option<&str> {
    event.get("kind")?.as_str().filter(|kind| KINDS.contains(kind))
}

fn token(value: Option<&Value>) -> Option<&str> {
    let text = value?.as_str()?;
    let plain = |byte: u8| byte.is_ascii_lowercase() || byte.is_ascii_digit();
    let is_token = matches!(text.len(), 1..=64)
        && text.bytes().all(|byte| plain(byte) || matches!(byte, b'_' | b'.' | b'-'))
        && plain(text.as_bytes()[0]);
    is_token.then_some(text)
}

fn text<'a>(event: &'a Event, key: &str) -> &'a str {
    event.get(key).and_then(Value::as_str).unwrap_or_default()
}

fn key(event: &Event) -> String {
    format!("{}:{}", text(event, "kind"), text(event, "name"))
}

fn summary(events: &[Event]) -> Value {
    let (mut counts, mut time_on_pages) = (Counts::default(), Counts::default());
    for event in events {
        counts.add(key(event), 1);
        if text(event, "kind") == "page"
            && let Some(ms) = event.get("ms").and_then(Value::as_f64)
        {
            time_on_pages.add(text(event, "name").to_owned(), ms as i64);
        }
    }
    let times = || events.iter().map(|event| text(event, "at"));
    let days: BTreeSet<&str> = times().map(|at| at.get(..10).unwrap_or(at)).collect();
    json!({
        "events": events.len(),
        "first": times().min(),
        "last": times().max(),
        "days_active": days.len(),
        "by_name": counts.shown(),
        "ms_on_pages": time_on_pages.shown(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::testing::Scratch;

    fn telemetry(folder: &Scratch, is_on: bool) -> Telemetry {
        let config = Config::load(folder.join("config.json"), "1").unwrap();
        config.set("telemetry.enabled", is_on);
        Telemetry::new(folder, Arc::new(config))
    }

    #[test]
    fn nothing_is_kept_while_it_is_off() {
        let folder = Scratch::new();
        telemetry(&folder, false).record(&[json!({"kind": "page", "name": "home"})]).unwrap();
        assert!(!folder.join(FILE_NAME).exists());
    }

    #[test]
    fn only_tokens_numbers_and_switches_get_in() {
        let now = Stamp::parse_iso("2026-09-20T08:00:00Z").unwrap();
        for refused in [
            json!({"kind": "text", "name": "home"}),
            json!({"kind": "page", "name": "What I said"}),
            json!({"kind": "page", "name": "C:\\Users"}),
            json!({"kind": "page", "name": ""}),
            json!({"kind": "page", "name": "a".repeat(65)}),
            json!({"kind": "page", "name": "home\n"}),
            json!("page"),
        ] {
            assert_eq!(scrubbed(&refused, now), None, "{refused}");
        }
        let event =
            json!({"kind": "setting", "name": "ui.theme", "value": "A Name", "ms": 12.5, "ago": 1500, "note": "x"});
        let clean = scrubbed(&event, now).unwrap();
        assert_eq!(clean.keys().collect::<Vec<_>>(), ["at", "kind", "name", "ms"]);
        assert_eq!(
            (&clean["ms"], &clean["at"]),
            (&json!(12), &json!(now.minus(Duration::from_millis(1500)).local().iso()))
        );
        for value in [json!(true), json!(0.5), json!("paper")] {
            let event = json!({"kind": "setting", "name": "x", "value": value});
            assert_eq!(scrubbed(&event, now).unwrap()["value"], value);
        }
    }

    #[test]
    fn counts_last_between_starts_and_an_export_explains_itself() {
        let folder = Scratch::new();
        let first = telemetry(&folder, true);
        let clicks: Vec<Value> = (0..600).map(|_| json!({"kind": "click", "name": "home.copy"})).collect();
        first.record(&[json!({"kind": "page", "name": "home", "ms": 40})]).unwrap();
        first.record(&clicks).unwrap();
        let log = fs::read_to_string(folder.join(FILE_NAME)).unwrap();
        fs::write(folder.join(FILE_NAME), log + "{\"kind\": \"cl").unwrap();
        let again = telemetry(&folder, true);
        let (all, counts) = again.counts().unwrap();
        assert_eq!((all, json!(counts)), (501, json!({"click:home.copy": 500, "page:home": 1})));
        assert_eq!(counts.keys().next().unwrap(), "click:home.copy");
        let context = Map::from_iter([("engine".to_owned(), json!("x"))]);
        assert_eq!(again.export(&folder.join("out.json"), context).unwrap(), 501);
        let out: Value = serde_json::from_str(&fs::read_to_string(folder.join("out.json")).unwrap()).unwrap();
        assert_eq!((&out["engine"], &out["summary"]["ms_on_pages"]), (&json!("x"), &json!({"home": 40})));
        assert_eq!((out["events"].as_array().unwrap().len(), &out["summary"]["days_active"]), (501, &json!(1)));
        again.clear().unwrap();
        again.clear().unwrap();
        assert_eq!(again.counts().unwrap().0, 0);
        assert_eq!(again.export(&folder.join("out.json"), Map::new()).unwrap(), 0);
        assert!(fs::read_to_string(folder.join("out.json")).unwrap().ends_with("  },\n  \"events\": []\n}\n"));
    }
}
