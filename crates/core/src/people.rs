//! `people.json`: the names and words dictation should spell right, and the swaps suggested by dictating over them.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::dictionary::Literal;
use crate::files::{ReadError, read_before_saving, read_words, write_whole};
use crate::unpoisoned;
use crate::words::{fold, split_words, strip};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Term {
    pub written: String,
    pub note: String,
    /// The spellings it has been heard as, which are swapped for it.
    pub heard_as: Vec<String>,
    /// Also swap words that only sound like it.
    pub phonetic: bool,
}

/// A spelling to swap for `written`, from dictating over a selection that held `heard`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Suggestion {
    pub heard: String,
    pub written: String,
    pub times: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct People {
    pub terms: Vec<Term>,
    pub suggestions: Vec<Suggestion>,
    /// What was heard, folded, and what it was to become: never suggested again.
    pub dismissed: Vec<(String, String)>,
    pub vocabulary_imported: bool,
}

/// The file, changed by one thread at a time.
pub struct PeopleFile {
    path: PathBuf,
    writing: Mutex<()>,
}

impl Term {
    fn from_json(row: &Value) -> Option<Self> {
        let row = row.as_object()?;
        let written = strip(row.get("written")?.as_str()?);
        let note = row.get("note").map_or(Some(""), Value::as_str)?;
        let phonetic = row.get("phonetic").map_or(Some(false), Value::as_bool)?;
        let heard: Vec<&str> = match row.get("heard_as") {
            Some(heard) => heard.as_array()?.iter().map(Value::as_str).collect::<Option<_>>()?,
            None => Vec::new(),
        };
        if written.is_empty() {
            return None;
        }
        let mut seen = HashSet::from([fold(written)]);
        let heard = heard.into_iter().map(strip).filter(|heard| !heard.is_empty());
        Some(Self {
            written: written.to_owned(),
            note: split_words(note).collect::<Vec<_>>().join(" "),
            heard_as: heard.filter(|heard| seen.insert(fold(heard))).map(str::to_owned).collect(),
            phonetic,
        })
    }

    /// The swap this makes; one with no spellings but a sound matches by that alone.
    pub fn rule(&self) -> Option<Literal> {
        let by_sound_alone = self.heard_as.is_empty();
        (!by_sound_alone || self.phonetic).then(|| Literal {
            spoken: if by_sound_alone { vec![self.written.clone()] } else { self.heard_as.clone() },
            replacement: self.written.clone(),
            case_sensitive: by_sound_alone,
            whole_words: true,
            phonetic: self.phonetic,
            enabled: true,
        })
    }
}

impl Suggestion {
    fn from_json(row: &Value) -> Option<Self> {
        let text = |key: &str| row.get(key)?.as_str().map(strip).filter(|text| !text.is_empty());
        Some(Self {
            heard: text("heard")?.to_owned(),
            written: text("written")?.to_owned(),
            times: row.get("times").and_then(Value::as_i64).filter(|times| *times >= 1).unwrap_or(1),
        })
    }
}

impl People {
    fn from_file(document: &Map<String, Value>) -> Self {
        let rows = |key: &str| document.get(key).and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
        let pair = |row: &Value| match row.as_array()?.as_slice() {
            [Value::String(heard), Value::String(written)] => Some((heard.clone(), written.clone())),
            _ => None,
        };
        Self {
            terms: tidy(rows("people").iter().filter_map(Term::from_json)),
            suggestions: rows("suggestions").iter().filter_map(Suggestion::from_json).collect(),
            dismissed: rows("dismissed").iter().filter_map(pair).collect(),
            vocabulary_imported: document.get("vocabulary_imported") == Some(&Value::Bool(true)),
        }
    }

    pub(crate) fn to_json(&self) -> Value {
        json!({
            "version": 1,
            "people": self.terms,
            "suggestions": self.suggestions,
            "dismissed": self.dismissed,
            "vocabulary_imported": self.vocabulary_imported,
        })
    }

    /// With what was heard for a suggestion added to its entry, a new one if need be. None without such a suggestion.
    pub fn accept(mut self, heard: &str) -> Option<Self> {
        let suggestion = self.take_suggestion(heard)?;
        let key = fold(&suggestion.written);
        match self.terms.iter_mut().find(|term| fold(&term.written) == key) {
            Some(term) => term.heard_as.push(suggestion.heard),
            None => self.terms.push(Term {
                written: suggestion.written,
                heard_as: vec![suggestion.heard],
                ..Term::default()
            }),
        }
        self.terms = tidy(self.terms);
        Some(self)
    }

    /// Without a suggestion, for good. None when there is no such one.
    pub fn dismiss(mut self, heard: &str) -> Option<Self> {
        let suggestion = self.take_suggestion(heard)?;
        self.dismissed.push((fold(&suggestion.heard), suggestion.written));
        Some(self)
    }

    fn take_suggestion(&mut self, heard: &str) -> Option<Suggestion> {
        let key = fold(strip(heard));
        let at = self.suggestions.iter().position(|suggestion| fold(&suggestion.heard) == key)?;
        Some(self.suggestions.remove(at))
    }

    /// `terms` in place of the saved ones, without the suggestions they settle or that belonged to one that is gone.
    pub fn with_terms(mut self, terms: Vec<Term>) -> Self {
        let kept: HashSet<String> = terms.iter().map(|term| fold(&term.written)).collect();
        let gone: HashSet<String> =
            self.terms.iter().map(|term| fold(&term.written)).filter(|written| !kept.contains(written)).collect();
        let heard: HashSet<String> = terms.iter().flat_map(|term| &term.heard_as).map(|heard| fold(heard)).collect();
        self.suggestions.retain(|suggestion| {
            let spelling = fold(&suggestion.heard);
            !gone.contains(&fold(&suggestion.written)) && !kept.contains(&spelling) && !heard.contains(&spelling)
        });
        self.terms = terms;
        self
    }

    fn suggest(mut self, heard: &str, written: &str) -> Self {
        let (heard_key, written_key) = (fold(heard), fold(written));
        let known = self.terms.iter().find(|term| fold(&term.written) == written_key);
        let target = known.map_or(written, |term| &term.written).to_owned();
        let was_dismissed =
            self.dismissed.iter().any(|(heard, to)| fold(heard) == heard_key && fold(to) == written_key);
        let is_taken = self.terms.iter().any(|term| {
            fold(&term.written) == heard_key || term.heard_as.iter().any(|spelling| fold(spelling) == heard_key)
        });
        if was_dismissed || is_taken {
            return self;
        }
        let earlier = self.take_suggestion(heard).filter(|earlier| fold(&earlier.written) == written_key);
        let times = earlier.map_or(1, |earlier| earlier.times + 1);
        self.suggestions.push(Suggestion { heard: heard.to_owned(), written: target, times });
        self
    }
}

/// The entries the window sent, or what is wrong with the first that can't be saved.
pub fn terms_from_json(rows: &[Value]) -> Result<Vec<Term>, String> {
    let mut terms = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        terms.push(Term::from_json(row).ok_or_else(|| {
            format!("Entry {} needs how it is written, a note, heard-as spellings and sounds-alike.", index + 1)
        })?);
    }
    let mut names = HashSet::new();
    for term in &terms {
        if !names.insert(fold(&term.written)) {
            return Err(format!("“{}” is in the list twice.", term.written));
        }
    }
    let mut owners: HashMap<String, &str> = HashMap::new();
    for term in &terms {
        for spelling in &term.heard_as {
            let key = fold(spelling);
            if names.contains(&key) {
                return Err(format!(
                    "“{spelling}” has its own line in the list, so it can't become “{}”.",
                    term.written
                ));
            }
            if let Some(owner) = owners.insert(key, &term.written) {
                return Err(format!("“{spelling}” can't become both “{owner}” and “{}”.", term.written));
            }
        }
    }
    Ok(terms)
}

/// Both lists as one. An entry in both is written as in `first` and keeps the spellings of either.
pub fn joined(first: Vec<Term>, second: Vec<Term>) -> Vec<Term> {
    let mut all: Vec<Term> = Vec::with_capacity(first.len() + second.len());
    let mut places: HashMap<String, usize> = HashMap::new();
    for term in first {
        match places.get(&fold(&term.written)) {
            Some(at) => all[*at] = term,
            None => {
                places.insert(fold(&term.written), all.len());
                all.push(term);
            }
        }
    }
    for term in second {
        match places.get(&fold(&term.written)) {
            Some(at) => {
                let known = &mut all[*at];
                if known.note.is_empty() {
                    known.note = term.note;
                }
                known.heard_as.extend(term.heard_as);
            }
            None => {
                places.insert(fold(&term.written), all.len());
                all.push(term);
            }
        }
    }
    tidy(all)
}

/// The first entry for each name, without the spellings that are another entry's or already taken: swapping one name
/// for another would erase that person, and a spelling under two entries could go to either.
fn tidy(terms: impl IntoIterator<Item = Term>) -> Vec<Term> {
    let mut taken = HashSet::new();
    let mut tidy: Vec<Term> = terms.into_iter().filter(|term| taken.insert(fold(&term.written))).collect();
    for term in &mut tidy {
        term.heard_as.retain(|spelling| taken.insert(fold(spelling)));
    }
    tidy
}

fn read(path: &Path) -> Result<People, ReadError> {
    Ok(People::from_file(&read_words(path)?))
}

impl PeopleFile {
    pub fn new(path: PathBuf) -> Self {
        Self { path, writing: Mutex::default() }
    }

    /// The list for dictating; without one that can be read, an empty one.
    pub fn load(&self) -> People {
        match read(&self.path) {
            Ok(people) => people,
            Err(ReadError::Closed(error)) if error.kind() == io::ErrorKind::NotFound => People::default(),
            Err(error) => {
                log::warn!("People and terms list ignored: {error}");
                People::default()
            }
        }
    }

    /// The list for the window. An error when the file can't be opened just now: given as empty, it would be saved so.
    pub fn to_edit(&self) -> io::Result<People> {
        let _writing = unpoisoned(&self.writing);
        read_before_saving(&self.path, read)
    }

    /// Save what `change` makes of the list, and return it. None from `change` leaves the list as it is.
    pub fn update(&self, change: impl FnOnce(People) -> Option<People>) -> io::Result<Option<People>> {
        let _writing = unpoisoned(&self.writing);
        let before = read_before_saving(&self.path, read)?;
        let Some(after) = change(before.clone()) else { return Ok(None) };
        if after != before {
            write_whole(&self.path, &format!("{:#}\n", after.to_json()))?;
        }
        Ok(Some(after))
    }

    /// Fold the meetings' old `vocabulary.txt` into the list, once. The file itself is left as it was.
    pub fn import_vocabulary(&self, vocabulary: &Path) -> io::Result<()> {
        if self.load().vocabulary_imported {
            return Ok(());
        }
        let lines = match fs::read_to_string(vocabulary) {
            Ok(lines) => lines,
            Err(error) if error.kind() == io::ErrorKind::NotFound => String::new(),
            Err(error) => {
                log::warn!("The meetings' vocabulary.txt could not be read, so it is not in the list yet: {error}");
                return Ok(());
            }
        };
        let words = || {
            let lines = lines.trim_start_matches('\u{feff}').lines().map(strip);
            lines.filter(|line| !line.is_empty() && !line.starts_with('#'))
        };
        self.update(|people| {
            if people.vocabulary_imported {
                return None;
            }
            let added = words().map(|word| Term { written: word.to_owned(), ..Term::default() });
            Some(People { terms: tidy(people.terms.iter().cloned().chain(added)), vocabulary_imported: true, ..people })
        })?;
        if words().next().is_some() {
            log::info!("Moved the names and terms from {} into the people and terms list.", vocabulary.display());
        }
        Ok(())
    }

    /// Remember that a selection holding `heard` was dictated over with `written`.
    pub fn suggest(&self, heard: &str, written: &str) -> io::Result<()> {
        let (heard, written) = (strip(heard), strip(written));
        if !heard.is_empty() && !written.is_empty() && fold(heard) != fold(written) {
            self.update(|people| Some(people.suggest(heard, written)))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::testing::Scratch;

    fn term(written: &str, heard_as: &[&str]) -> Term {
        Term {
            written: written.to_owned(),
            heard_as: heard_as.iter().map(|heard| (*heard).to_owned()).collect(),
            ..Term::default()
        }
    }

    #[test]
    fn a_list_of_thousands_comes_back_as_saved_and_an_unchanged_one_is_not_written_again() {
        let folder = Scratch::new();
        let path = folder.join("people.json");
        let file = PeopleFile::new(path.clone());
        assert_eq!(file.load(), People::default());
        let terms: Vec<Term> = (0..3000).map(|n| term(&format!("Zoë {n}"), &[&format!("zoey {n}")])).collect();
        file.update(|people| Some(people.with_terms(terms.clone()))).unwrap();
        assert_eq!(file.load().terms, terms);
        fs::write(&path, format!("{} ", fs::read_to_string(&path).unwrap())).unwrap();
        let touched = fs::read(&path).unwrap();
        file.update(Some).unwrap();
        assert_eq!(fs::read(&path).unwrap(), touched);
    }

    #[test]
    fn a_part_that_cannot_be_read_is_skipped_and_the_rest_stays() {
        let folder = Scratch::new();
        let path = folder.join("people.json");
        let document = json!({
            "people": [
                {"written": " Ana  Li ", "note": " a \n b ", "heard_as": ["anna lee", "", "ANNA LEE", "ana  li"]},
                {"written": "ana  li"}, {"written": " "}, {"written": 4}, 9,
                {"written": "Bo", "heard_as": ["Anna Lee", "Ana  Li", "beau"], "phonetic": true},
                {"written": "Cy", "heard_as": [1]},
            ],
            "suggestions": [{"heard": " a ", "written": "b", "times": true}, {"heard": "", "written": "b"}, 1],
            "dismissed": [["a", "b"], ["a"], [1, 2]],
            "vocabulary_imported": 1,
        });
        fs::write(&path, document.to_string()).unwrap();
        let people = PeopleFile::new(path).load();
        assert_eq!(people.terms.len(), 2);
        assert_eq!(
            (people.terms[0].note.as_str(), &people.terms[0].heard_as[..]),
            ("a b", &["anna lee".to_owned()][..])
        );
        assert_eq!(people.terms[1].heard_as, ["beau"]);
        assert_eq!(people.suggestions, [Suggestion { heard: "a".into(), written: "b".into(), times: 1 }]);
        assert_eq!(people.dismissed, [("a".to_owned(), "b".to_owned())]);
        assert!(!people.vocabulary_imported);
    }

    #[test]
    fn a_suggestion_counts_up_and_can_be_accepted_or_dismissed_for_good() {
        let folder = Scratch::new();
        let file = PeopleFile::new(folder.join("people.json"));
        file.update(|people| Some(people.with_terms(vec![term("Skryb", &[])]))).unwrap();
        for heard in ["scribe", "Scribe ", "SKRYB", "", "skrib"] {
            file.suggest(heard, "skryb").unwrap();
        }
        let people = file.load();
        assert_eq!(people.suggestions[0], Suggestion { heard: "Scribe".into(), written: "Skryb".into(), times: 2 });
        assert_eq!(people.suggestions.len(), 2);
        assert_eq!(people.clone().accept("nothing"), None);
        file.update(|people| people.accept(" SCRIBE")?.dismiss("skrib")).unwrap();
        file.suggest("SKRIB", "SKRYB").unwrap();
        file.suggest("scribe", "Skribble").unwrap();
        let people = file.load();
        assert_eq!(people.terms, [term("Skryb", &["Scribe"])]);
        assert_eq!(people.suggestions, []);
        assert_eq!(people.dismissed, [("skrib".to_owned(), "Skryb".to_owned())]);
    }

    #[test]
    fn the_old_vocabulary_comes_in_once_and_keeps_what_is_saved_beside_it() {
        let folder = Scratch::new();
        let (path, vocabulary) = (folder.join("people.json"), folder.join("vocabulary.txt"));
        let file = PeopleFile::new(path.clone());
        let known = Term { note: "the client".into(), ..term("Northwind", &[]) };
        file.update(|people| Some(people.with_terms(vec![known.clone()]))).unwrap();
        fs::write(&vocabulary, [0xFF, 0xFE, b'Z', 0]).unwrap();
        file.import_vocabulary(&vocabulary).unwrap();
        assert!(!file.load().vocabulary_imported, "one that can't be read comes in at a later start");

        let old = "# Names\n\nLaunch Board\n  Zürich  \nnorthwind\nLaunch Board\n";
        fs::write(&vocabulary, old).unwrap();
        // A name saved in the window at the same moment stays, whichever comes first.
        std::thread::scope(|scope| {
            scope.spawn(|| file.import_vocabulary(&vocabulary).unwrap());
            scope.spawn(|| file.suggest("scribe", "Skryb").unwrap());
        });
        let people = file.load();
        assert_eq!(people.terms, [known, term("Launch Board", &[]), term("Zürich", &[])]);
        assert_eq!(people.suggestions.len(), 1);
        assert!(people.vocabulary_imported);
        assert_eq!(fs::read_to_string(&vocabulary).unwrap(), old);

        fs::write(&vocabulary, "Added Later\n").unwrap();
        file.import_vocabulary(&vocabulary).unwrap();
        assert_eq!(file.load().terms.len(), 3);
    }

    #[test]
    fn without_an_old_vocabulary_a_later_one_is_not_looked_for() {
        let folder = Scratch::new();
        let file = PeopleFile::new(folder.join("people.json"));
        file.import_vocabulary(&folder.join("vocabulary.txt")).unwrap();
        assert!(file.load().vocabulary_imported);
    }

    #[test]
    fn a_suggestion_goes_with_its_entry_or_once_its_spelling_is_covered() {
        let people = People { terms: vec![term("Ana", &[]), term("Bo", &[])], ..People::default() };
        let people = people.suggest("anna", "Ana").suggest("beau", "Bo").suggest("sigh", "Cy");
        let left = people.with_terms(vec![term("Ana", &["ANNA"])]);
        assert_eq!(left.suggestions.iter().map(|one| one.heard.as_str()).collect::<Vec<_>>(), ["sigh"]);
    }

    #[test]
    fn a_list_that_contradicts_itself_is_refused_saying_how() {
        for (rows, why) in [
            (json!([{"written": "Ana"}, {"written": "ANA"}]), "“ANA” is in the list twice."),
            (
                json!([{"written": "Ana", "heard_as": ["bo"]}, {"written": "Bo"}]),
                "“bo” has its own line in the list, so it can't become “Ana”.",
            ),
            (
                json!([{"written": "Ana", "heard_as": ["x"]}, {"written": "Bo", "heard_as": ["X"]}]),
                "“X” can't become both “Ana” and “Bo”.",
            ),
            (
                json!([{"written": "Ana"}, {"written": ""}]),
                "Entry 2 needs how it is written, a note, heard-as spellings and sounds-alike.",
            ),
        ] {
            assert_eq!(terms_from_json(rows.as_array().unwrap()), Err(why.to_owned()));
        }
    }

    #[test]
    fn two_lists_join_into_one_that_keeps_the_spellings_of_both() {
        let mut noted = term("ana", &["hannah", "anna"]);
        noted.note = "my sister".into();
        let together = joined(vec![term("Ana", &["anna"])], vec![noted, term("Bo", &["Hannah"])]);
        assert_eq!(together[0].heard_as, ["anna", "hannah"]);
        assert_eq!((together[0].written.as_str(), together[0].note.as_str()), ("Ana", "my sister"));
        assert_eq!(together[1], term("Bo", &[]));
    }

    #[test]
    fn an_entry_known_only_by_its_sound_is_a_rule_that_leaves_its_exact_spelling_alone() {
        assert_eq!(term("Ana", &[]).rule(), None);
        let by_sound = Term { phonetic: true, ..term("Ana", &[]) }.rule().unwrap();
        assert!(by_sound.case_sensitive && by_sound.phonetic && by_sound.spoken == ["Ana"]);
        let swap = term("Ana", &["anna"]).rule().unwrap();
        assert!(!swap.case_sensitive && !swap.phonetic && swap.spoken == ["anna"]);
    }
}
