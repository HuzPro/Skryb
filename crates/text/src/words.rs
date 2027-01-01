//! The word lists the cleanup rules go by. Each is sorted, for `contains`.

pub fn contains(sorted: &[&str], word: &str) -> bool {
    sorted.binary_search(&word).is_ok()
}

#[rustfmt::skip]
pub static CONTRACTIONS: &[&str] = &[
    "he'll", "he's", "here's", "i'd", "i'll", "i'm", "i've", "it'll", "it's", "let's", "she'll",
    "she's", "that's", "there's", "they'd", "they'll", "they're", "they've", "we'd", "we'll",
    "we're", "we've", "what's", "who's", "you'd", "you'll", "you're", "you've",
];

/// No clause ends on these, so the commas around a filler go with it: "the, uh, engine" is "the
/// engine". After any other word one comma stays, as it is right about as often as not.
#[rustfmt::skip]
pub static ENDS_NO_CLAUSE: &[&str] = &[
    "a", "against", "although", "among", "an", "and", "another", "any", "as", "at", "because",
    "between", "but", "by", "during", "every", "for", "from", "he", "he'll", "he's", "here's",
    "his", "how", "i", "i'd", "i'll", "i'm", "i've", "if", "into", "it'll", "it's", "its", "just",
    "let's", "like", "my", "of", "onto", "or", "other", "our", "per", "she", "she'll", "she's",
    "since", "some", "than", "that", "that's", "the", "their", "there's", "they", "they'd",
    "they'll", "they're", "they've", "to", "toward", "towards", "unless", "very", "we", "we'd",
    "we'll", "we're", "we've", "what", "what's", "when", "where", "whether", "which", "while",
    "who", "who's", "whose", "why", "with", "without", "you'd", "you'll", "you're", "you've",
    "your",
];

/// Short words said twice by accident. Doubles that can be meant are left out: "had had",
/// "that that", "is is", "her her", "so so", "very very".
#[rustfmt::skip]
pub static STUTTERED: &[&str] = &[
    "a", "an", "and", "are", "at", "but", "can", "for", "from", "he", "his", "how", "i", "if", "in",
    "it", "its", "just", "like", "me", "my", "of", "on", "or", "our", "she", "the", "their", "they",
    "this", "to", "was", "we", "what", "when", "where", "which", "who", "why", "with", "you",
    "your",
];

/// With a comma between them these are a restart too ("it's, it's late"). Words said twice on
/// purpose ("no, no") are left out.
#[rustfmt::skip]
pub static RESTARTED_OVER_A_COMMA: &[&str] = &[
    "about", "also", "another", "as", "by", "even", "he'll", "he's", "here's", "i'd", "i'll", "i'm",
    "i've", "it'll", "it's", "let's", "might", "not", "other", "she'll", "she's", "should", "some",
    "that's", "there's", "they'd", "they'll", "they're", "they've", "we'd", "we'll", "we're",
    "we've", "were", "what's", "who's", "without", "would", "you'd", "you'll", "you're", "you've",
];

/// A phrase said twice is a stutter when it starts with and leans on these; "very, very" and
/// "I know, I know" are meant.
#[rustfmt::skip]
pub static STARTS_A_PHRASE: &[&str] = &[
    "a", "about", "also", "am", "an", "and", "are", "aren't", "as", "at", "be", "because", "been",
    "being", "but", "by", "can", "can't", "could", "couldn't", "did", "didn't", "do", "does",
    "doesn't", "don't", "for", "from", "had", "hadn't", "has", "hasn't", "have", "haven't", "he",
    "he's", "here's", "his", "how", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is",
    "isn't", "it", "it's", "its", "just", "like", "may", "me", "might", "must", "my", "not", "of",
    "on", "or", "our", "shall", "she", "she's", "should", "shouldn't", "since", "so", "still",
    "than", "that", "that's", "the", "their", "then", "there", "there's", "these", "they", "they'd",
    "they'll", "they're", "they've", "this", "those", "to", "unless", "until", "was", "wasn't",
    "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "where",
    "which", "while", "who", "who's", "why", "will", "with", "won't", "would", "wouldn't", "you",
    "you'd", "you'll", "you're", "you've", "your",
];

#[rustfmt::skip]
pub static NOT_ENGLISH: &[&str] = &[
    "auf", "az", "bir", "che", "com", "con", "da", "dans", "das", "dat", "de", "den", "der", "des",
    "det", "di", "die", "een", "ein", "eine", "el", "em", "es", "est", "et", "het", "hogy", "ich",
    "ik", "il", "ir", "ist", "ja", "je", "jest", "la", "las", "le", "les", "los", "mit", "na",
    "nicht", "nie", "niet", "non", "nous", "o", "och", "og", "os", "para", "pas", "por", "pour",
    "que", "se", "sie", "som", "sono", "uma", "un", "una", "und", "une", "van", "ve", "vous", "w",
    "wir", "z", "zijn", "zu",
];

/// Repeats that are grammatical or deliberate.
#[rustfmt::skip]
pub static KEPT_WHEN_REPEATED: &[&str] = &[
    "acha", "balley", "blah", "bye", "cetera", "chalo", "come", "et", "etc", "go", "ha", "haan",
    "had", "her", "hmm", "is", "ji", "la", "no", "ok", "okay", "on", "really", "so", "something",
    "super", "that", "very", "what", "yeah", "yes",
];

/// After a comma only these single words repeat by accident; "click on it, it plays" is grammatical.
#[rustfmt::skip]
pub static STUTTERED_OVER_A_COMMA: &[&str] = &[
    "a", "an", "and", "for", "in", "my", "of", "the", "to", "with",
];

#[rustfmt::skip]
pub static CLOCK_BEFORE: &[&str] = &[
    "about", "after", "around", "at", "before", "by", "from", "till", "to", "until",
];

#[rustfmt::skip]
pub static ONE_THING_BEFORE: &[&str] = &[
    "a", "an", "gtx", "her", "his", "my", "number", "rtx", "rx", "that", "the", "this", "your",
];

#[rustfmt::skip]
pub static SINGULAR_UNITS: &[&str] = &[
    "cent", "day", "dollar", "euro", "foot", "hour", "inch", "kilometer", "kilometre", "man",
    "meter", "metre", "mile", "minute", "month", "page", "percent", "person", "pound", "rupee",
    "second", "week", "woman", "yard", "year",
];

#[rustfmt::skip]
pub static YEAR_BEFORE: &[&str] = &[
    "after", "before", "by", "in", "of", "since", "until", "year",
];

/// Words a sentence never ends on. A full stop or question mark after one is the transcriber
/// hearing a pause to think, as in "Make a plan and. Do reviews".
#[rustfmt::skip]
pub static NEVER_FINAL: &[&str] = &[
    "a", "an", "and", "but", "my", "or", "our", "the", "their", "your",
];

/// Words that can end a dictation ("Just because."), so only a full stop before more words is a pause.
#[rustfmt::skip]
pub static PAUSE_ONLY_BEFORE_MORE: &[&str] = &[
    "against", "although", "among", "because", "between", "during", "if", "into", "like", "onto",
    "per", "since", "through", "toward", "towards", "unless", "whether", "while", "whose",
    "without",
];

/// Words that open a sentence without being a name, so they can lose their capital after "idk,".
/// Any word missing here keeps its capital and the full stop before it.
#[rustfmt::skip]
pub static ORDINARY_OPENERS: &[&str] = &[
    "a", "about", "actually", "add", "after", "again", "against", "all", "also", "although",
    "always", "am", "among", "an", "and", "another", "any", "anything", "anyway", "anyways",
    "apparently", "are", "aren't", "as", "ask", "at", "basically", "be", "because", "been",
    "before", "being", "besides", "between", "both", "build", "but", "by", "can", "can't", "cause",
    "change", "check", "come", "continue", "could", "couldn't", "currently", "cuz", "definitely",
    "delete", "did", "didn't", "do", "does", "doesn't", "don't", "draft", "during", "each",
    "either", "essentially", "even", "every", "everything", "except", "explain", "feel", "figure",
    "find", "first", "fix", "for", "from", "get", "give", "go", "good", "got", "great", "had",
    "hadn't", "has", "hasn't", "have", "haven't", "he", "he's", "her", "here", "here's", "him",
    "his", "hold", "honestly", "how", "how's", "however", "i", "i'd", "i'll", "i'm", "i've",
    "ideally", "if", "in", "instead", "into", "is", "isn't", "it", "it'll", "it's", "its", "just",
    "keep", "kind", "kinda", "let", "let's", "like", "literally", "look", "make", "man", "may",
    "maybe", "me", "might", "more", "must", "my", "need", "never", "nice", "no", "not", "note",
    "nothing", "now", "obviously", "of", "ok", "okay", "on", "once", "one", "only", "onto", "open",
    "or", "other", "otherwise", "our", "per", "perhaps", "pick", "please", "potentially",
    "probably", "push", "put", "read", "really", "remove", "right", "run", "same", "say", "search",
    "see", "seems", "send", "set", "shall", "she", "she's", "should", "shouldn't", "show", "since",
    "so", "some", "something", "sorry", "sort", "sounds", "start", "still", "stop", "stuff", "sure",
    "take", "talk", "tell", "than", "thank", "thanks", "that", "that's", "the", "their", "them",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've", "think",
    "this", "those", "though", "three", "through", "to", "toward", "towards", "try", "two",
    "unless", "until", "update", "us", "use", "wait", "was", "wasn't", "we", "we'd", "we'll",
    "we're", "we've", "well", "were", "weren't", "what", "what's", "whatever", "when", "whenever",
    "where", "where's", "whether", "which", "while", "who", "who's", "whose", "why", "will", "with",
    "without", "won't", "work", "would", "wouldn't", "write", "yeah", "yes", "you", "you'd",
    "you'll", "you're", "you've", "your",
];

/// Too common to be swapped for a name that sounds like them.
#[rustfmt::skip]
pub static NOT_ALONE_BY_SOUND: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "if", "in", "is", "it",
    "of", "on", "or", "the", "to", "was", "with",
];

/// A few words said into one of these are a search, an address or a form entry far more often than
/// a sentence.
#[rustfmt::skip]
pub static SEARCH_FIELD_APPS: &[&str] = &[
    "arc.exe", "brave.exe", "chrome.exe", "firefox.exe", "floorp.exe", "librewolf.exe",
    "msedge.exe", "opera.exe", "skryb-ui.exe", "skryb.exe", "vivaldi.exe", "waterfox.exe",
    "zen.exe",
];

#[rustfmt::skip]
pub static TITLE_CONNECTORS: &[&str] = &[
    "&", "a", "al", "an", "and", "at", "by", "de", "du", "for", "in", "la", "le", "of", "on", "the",
    "to", "van", "von",
];

#[rustfmt::skip]
pub static NOT_FIRST_IN_A_TITLE: &[&str] = &[
    "a", "about", "above", "across", "after", "against", "along", "already", "also", "although",
    "always", "am", "among", "an", "and", "are", "around", "as", "at", "be", "because", "been",
    "before", "behind", "being", "below", "beneath", "beside", "between", "beyond", "but", "by",
    "can", "could", "did", "do", "does", "during", "even", "except", "for", "from", "had", "has",
    "have", "he", "hello", "her", "here", "hey", "hi", "him", "his", "how", "i", "if", "in",
    "inside", "into", "is", "it", "its", "just", "like", "may", "maybe", "me", "might", "must",
    "my", "near", "never", "no", "nope", "nor", "not", "now", "of", "off", "ok", "okay", "on",
    "only", "onto", "or", "our", "out", "outside", "over", "past", "per", "perhaps", "please",
    "probably", "quite", "really", "shall", "she", "should", "since", "so", "sorry", "still",
    "than", "thank", "thanks", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "though", "through", "throughout", "to", "too", "toward", "towards", "under",
    "underneath", "unless", "until", "up", "upon", "us", "very", "via", "was", "we", "well", "were",
    "what", "when", "where", "whether", "which", "while", "who", "whom", "whose", "why", "will",
    "with", "within", "without", "would", "yeah", "yep", "yes", "yet", "you", "your",
];

/// Swapping one of these for another is a change of mind, not a word that was heard wrong.
#[rustfmt::skip]
pub static FUNCTION_WORDS: &[&str] = &[
    "a", "about", "after", "ain't", "all", "also", "although", "am", "an", "and", "another", "any",
    "are", "aren't", "as", "at", "be", "because", "been", "before", "being", "between", "but", "by",
    "can", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "don't", "done", "during", "each", "every", "few", "for", "from", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers",
    "him", "his", "how", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it'll", "it's", "its", "just", "let's", "like", "many", "may", "me", "might", "mine", "more",
    "most", "much", "must", "my", "near", "no", "nope", "nor", "not", "now", "of", "off", "ok",
    "okay", "on", "one", "only", "onto", "or", "other", "our", "ours", "out", "over", "own", "same",
    "shall", "she", "she'd", "she'll", "she's", "should", "shouldn't", "since", "so", "some",
    "such", "than", "that", "that's", "the", "their", "theirs", "them", "then", "there", "there's",
    "these", "they", "they'd", "they'll", "they're", "they've", "this", "those", "though", "three",
    "through", "to", "too", "two", "under", "unless", "until", "up", "us", "very", "was", "wasn't",
    "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "where",
    "whether", "which", "while", "who", "who's", "whom", "whose", "why", "will", "with", "within",
    "without", "won't", "would", "wouldn't", "yeah", "yep", "yes", "yet", "you", "you'd", "you'll",
    "you're", "you've", "your", "yours",
];

#[rustfmt::skip]
pub static LEADING_DETERMINERS: &[&str] = &[
    "a", "an", "her", "his", "its", "my", "our", "that", "the", "their", "these", "this", "those",
    "your",
];

#[cfg(test)]
mod tests {
    #[test]
    fn every_list_is_sorted_and_names_each_word_once() {
        for list in [
            super::CONTRACTIONS,
            super::ENDS_NO_CLAUSE,
            super::STUTTERED,
            super::RESTARTED_OVER_A_COMMA,
            super::STARTS_A_PHRASE,
            super::NOT_ENGLISH,
            super::KEPT_WHEN_REPEATED,
            super::STUTTERED_OVER_A_COMMA,
            super::CLOCK_BEFORE,
            super::ONE_THING_BEFORE,
            super::SINGULAR_UNITS,
            super::YEAR_BEFORE,
            super::NEVER_FINAL,
            super::PAUSE_ONLY_BEFORE_MORE,
            super::ORDINARY_OPENERS,
            super::NOT_ALONE_BY_SOUND,
            super::SEARCH_FIELD_APPS,
            super::TITLE_CONNECTORS,
            super::NOT_FIRST_IN_A_TITLE,
            super::FUNCTION_WORDS,
            super::LEADING_DETERMINERS,
        ] {
            assert!(list.is_sorted_by(|a, b| a < b), "{list:?}");
        }
    }
}
