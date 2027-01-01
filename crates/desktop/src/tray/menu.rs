//! What the tray menu says.

use super::TrayEvent;

const SYSTEM_DEFAULT: &str = "Windows default";

/// What the menu depends on, asked for each time it opens.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MenuContent {
    /// The greyed line at the top.
    pub state: String,
    /// The version an update would bring, when one is ready.
    pub update: Option<String>,
    /// Whether a meeting is being recorded; nothing leaves the meeting items out.
    pub meeting: Option<bool>,
    /// Nothing when the microphones can't be listed.
    pub microphones: Option<Choice>,
    /// More submenus to pick one thing in, such as the language. One with fewer than two entries has
    /// nothing to pick and stays out.
    pub choices: Vec<Choice>,
}

/// A submenu to pick one of several things in, with a tick at the one in use.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Choice {
    pub title: String,
    /// Each value and what it is called.
    pub offered: Vec<(String, String)>,
    pub chosen: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Item {
    Greyed(String),
    Separator,
    Action(String, TrayEvent),
    Choices(String, Vec<Entry>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Entry {
    pub(super) label: String,
    pub(super) is_chosen: bool,
    pub(super) event: TrayEvent,
}

pub(super) fn items(content: MenuContent) -> Vec<Item> {
    let action = |label: &str, event| Item::Action(label.into(), event);
    let mut items = vec![Item::Greyed(content.state), Item::Separator];
    if let Some(version) = content.update.filter(|version| !version.is_empty()) {
        items.extend([Item::Action(format!("Restart and update to {version}"), TrayEvent::Update), Item::Separator]);
    }
    if let Some(is_recording) = content.meeting {
        let label = if is_recording { "Stop recording the meeting" } else { "Start meeting" };
        items.extend([
            action(label, TrayEvent::ToggleMeeting),
            action("Meetings", TrayEvent::Meetings),
            Item::Separator,
        ]);
    }
    items.extend([
        action("Paste the last dictation again", TrayEvent::PasteLast),
        action("Copy the last dictation", TrayEvent::CopyLast),
        action("History", TrayEvent::History),
    ]);
    if let Some(microphones) = content.microphones {
        items.push(submenu(with_default(microphones), |_, name| TrayEvent::Microphone(name)));
    }
    let choices = content.choices.into_iter().filter(|choice| choice.offered.len() > 1);
    items
        .extend(choices.map(|choice| submenu(choice, |title, value| TrayEvent::Chosen { title: title.into(), value })));
    items.extend([action("Settings", TrayEvent::Open), Item::Separator, action("Quit", TrayEvent::Quit)]);
    items
}

/// A chosen microphone that is unplugged stays listed, so the menu still shows what was picked.
fn with_default(mut microphones: Choice) -> Choice {
    let chosen = &microphones.chosen;
    if !chosen.is_empty() && !microphones.offered.iter().any(|(name, _)| name == chosen) {
        microphones.offered.push((chosen.clone(), format!("{chosen} (not connected)")));
    }
    microphones.offered.insert(0, (String::new(), SYSTEM_DEFAULT.into()));
    Choice { title: "Microphone".into(), ..microphones }
}

fn submenu(choice: Choice, event: impl Fn(&str, String) -> TrayEvent) -> Item {
    let Choice { title, offered, chosen } = choice;
    let entries = offered
        .into_iter()
        .map(|(value, label)| Entry { label, is_chosen: value == chosen, event: event(&title, value) })
        .collect();
    Item::Choices(title, entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offered(names: &[(&str, &str)]) -> Vec<(String, String)> {
        names.iter().map(|&(value, label)| (value.into(), label.into())).collect()
    }

    /// One line for each item, `*` before what is ticked.
    fn shown(content: MenuContent) -> Vec<String> {
        let lines = items(content).into_iter().flat_map(|item| match item {
            Item::Greyed(label) => vec![format!("({label})")],
            Item::Separator => vec!["-".into()],
            Item::Action(label, _) => vec![label],
            Item::Choices(title, entries) => {
                let tick = |entry: &Entry| if entry.is_chosen { "*" } else { "" };
                let entries: Vec<_> = entries.iter().map(|entry| format!("{}{}", tick(entry), entry.label)).collect();
                vec![format!("{title}: {}", entries.join(", "))]
            }
        });
        lines.collect()
    }

    #[test]
    fn the_plain_menu_reads_as_the_original() {
        let content = MenuContent { state: "Ready  ·  main 1a2b3c".into(), ..Default::default() };
        assert_eq!(
            shown(content),
            [
                "(Ready  ·  main 1a2b3c)",
                "-",
                "Paste the last dictation again",
                "Copy the last dictation",
                "History",
                "Settings",
                "-",
                "Quit"
            ]
        );
    }

    #[test]
    fn an_update_a_meeting_and_the_choices_go_where_they_were() {
        let language = Choice {
            title: "Language".into(),
            offered: offered(&[("en", "English"), ("ar", "Arabic")]),
            chosen: "ar".into(),
        };
        let content = MenuContent {
            state: "Recording…".into(),
            update: Some("0.37.0".into()),
            meeting: Some(true),
            microphones: Some(Choice { offered: offered(&[("Desk", "Desk (USB)")]), ..Default::default() }),
            choices: vec![language, Choice { offered: offered(&[("one", "One")]), ..Default::default() }],
        };
        assert_eq!(
            shown(content),
            [
                "(Recording…)",
                "-",
                "Restart and update to 0.37.0",
                "-",
                "Stop recording the meeting",
                "Meetings",
                "-",
                "Paste the last dictation again",
                "Copy the last dictation",
                "History",
                "Microphone: *Windows default, Desk (USB)",
                "Language: English, *Arabic",
                "Settings",
                "-",
                "Quit"
            ]
        );
    }

    #[test]
    fn a_chosen_microphone_that_is_unplugged_stays_ticked_in_the_menu() {
        for (connected, line) in [
            (offered(&[("Desk", "Desk")]), "Microphone: Windows default, Desk, *Kopfhörer 🎧 (not connected)"),
            (offered(&[("Kopfhörer 🎧", "Kopfhörer")]), "Microphone: Windows default, *Kopfhörer"),
            (vec![], "Microphone: Windows default, *Kopfhörer 🎧 (not connected)"),
        ] {
            let microphones = Choice { offered: connected, chosen: "Kopfhörer 🎧".into(), ..Default::default() };
            let lines = shown(MenuContent { microphones: Some(microphones), ..Default::default() });
            assert_eq!(lines[5], line);
        }
    }

    #[test]
    fn picking_an_entry_says_what_was_picked() {
        let choice = |title: &str| Choice {
            title: title.into(),
            offered: offered(&[("a", "A"), ("b", "B")]),
            chosen: "a".into(),
        };
        let content =
            MenuContent { microphones: Some(choice("")), choices: vec![choice("Model")], ..Default::default() };
        let events: Vec<_> = items(content)
            .into_iter()
            .filter_map(|item| match item {
                Item::Choices(_, entries) => entries.last().map(|entry| entry.event.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            events,
            [TrayEvent::Microphone("b".into()), TrayEvent::Chosen { title: "Model".into(), value: "b".into() }]
        );
    }
}
