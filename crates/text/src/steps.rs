//! Runs the clean-up of a text in steps, so that a mistake in one of them doesn't cost the dictation.

use std::any::Any;
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};

thread_local!(static IS_UNDER_WAY: Cell<bool> = const { Cell::new(false) });

/// What a step can die of. Only which of these it was is ever told: the rest of what a panic says can quote the text.
const KINDS: [&str; 7] =
    ["char boundary", "out of bounds", "out of range", "overflow", "divide by zero", "`None` value", "`Err` value"];

/// Whether this thread is in the middle of a step, so that nothing a panic says may get into a log.
pub fn text_step_is_under_way() -> bool {
    IS_UNDER_WAY.get()
}

/// What `step` makes of a text, or `before` when it panics.
pub fn or_before<T>(name: &str, before: T, step: impl FnOnce() -> T) -> T {
    let was_under_way = IS_UNDER_WAY.replace(true);
    let made = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(test)]
        tests::break_if_asked(name);
        step()
    }));
    IS_UNDER_WAY.set(was_under_way);
    made.unwrap_or_else(|panic| {
        let kind = kind_of(&*panic);
        log::error!("The step \"{name}\" of the text clean-up broke ({kind}). The text stays as it was before it.");
        before
    })
}

fn kind_of(panic: &(dyn Any + Send)) -> &'static str {
    let said = panic.downcast_ref::<String>().map(String::as_str);
    let said = said.or_else(|| panic.downcast_ref::<&str>().copied()).unwrap_or_default();
    KINDS.into_iter().find(|kind| said.contains(kind)).unwrap_or("something else")
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Mutex;

    use serde_json::json;

    use super::*;
    use crate::{CaretContext, Pipeline, ProcessOptions};

    thread_local!(static BROKEN: Cell<&'static str> = const { Cell::new("") });

    pub fn break_if_asked(name: &str) {
        if BROKEN.get() == name {
            quote_the_text();
        }
    }

    fn quote_the_text() {
        panic!("out of range: my secret words");
    }

    fn broken<T>(name: &'static str, work: impl FnOnce() -> T) -> T {
        BROKEN.set(name);
        let made = work();
        BROKEN.set("");
        made
    }

    struct Log;
    static LOGGED: Mutex<Vec<String>> = Mutex::new(Vec::new());

    impl log::Log for Log {
        fn enabled(&self, _: &log::Metadata) -> bool {
            true
        }
        fn log(&self, record: &log::Record) {
            LOGGED.lock().unwrap().push(record.args().to_string());
        }
        fn flush(&self) {}
    }

    fn pipeline() -> Pipeline {
        let options =
            json!({"remove_fillers": true, "numbers": true, "spoken_commands": true, "texting_shortcuts": false});
        let rules = json!([{"type": "literal", "spoken": ["scribe"], "replacement": "Skryb"}]);
        let people = json!({"version": 1, "people": [{"written": "Zarqa", "heard_as": ["zarka"]}]});
        Pipeline::new(&json!({"version": 2, "options": options, "rules": rules}), &people)
    }

    #[test]
    fn a_step_that_breaks_leaves_the_text_as_it_was_before_it() {
        const SAID: &str = "Um, the the scribe costs twenty five euros, zarka comma and. I think.";
        let pipeline = pipeline();
        let context = CaretContext { before: "We know that".into(), ..CaretContext::default() };
        let typed = || pipeline.process_full(SAID, &context, "", &ProcessOptions::default());
        for (step, text) in [
            ("", " the Skryb costs 25 euros, Zarqa, and I think. "),
            ("language", " um, the the Skryb costs twenty five euros, Zarqa, and. I think. "),
            ("fillers", " um, the Skryb costs 25 euros, Zarqa, and I think. "),
            ("stutters", " the the Skryb costs 25 euros, Zarqa, and I think. "),
            ("pauses", " the Skryb costs 25 euros, Zarqa, and. I think. "),
            ("spoken commands", " the Skryb costs 25 euros, Zarqa comma and I think. "),
            ("numbers", " the Skryb costs twenty five euros, Zarqa, and I think. "),
            ("dictionary", " the scribe costs 25 euros, zarka, and I think. "),
            ("caret", "The Skryb costs 25 euros, Zarqa, and I think. "),
        ] {
            let typed = broken(step, typed);
            assert_eq!(typed.text, text, "{step}");
            assert_eq!(typed.rules_fired.len(), if step == "dictionary" { 0 } else { 2 }, "{step}");
        }
    }

    #[test]
    fn only_the_step_and_the_kind_of_its_error_get_into_the_log() {
        let _ = log::set_logger(&Log).map(|()| log::set_max_level(log::LevelFilter::Trace));
        let step = || {
            quote_the_text();
            "after"
        };
        assert_eq!(or_before("a test", "before", step), "before");
        assert!(!text_step_is_under_way());
        let logged = LOGGED.lock().unwrap().iter().find(|line| line.contains("\"a test\"")).cloned().expect("a line");
        assert!(logged.contains("(out of range)") && !logged.contains("secret"), "{logged}");
        assert!(LOGGED.lock().unwrap().iter().all(|line| !line.contains("secret")));

        let breaks: [(fn(), &str); 3] = [
            (|| drop("é"[1..].to_owned()), "char boundary"),
            (|| drop("e"[9..].to_owned()), "out of bounds"),
            (|| std::panic::panic_any(7), "something else"),
        ];
        for (step, kind) in breaks {
            assert_eq!(kind_of(&*catch_unwind(step).unwrap_err()), kind);
        }
        assert!(or_before("outer", false, || or_before("inner", true, || panic!("x")) && text_step_is_under_way()));
    }
}
