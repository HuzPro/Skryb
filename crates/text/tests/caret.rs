use skryb_text::{CaretContext, fit_to_caret};

fn fit(before: &str, selected: &str, after: &str, text: &str) -> String {
    let context = CaretContext { before: before.into(), selected: selected.into(), after: after.into() };
    fit_to_caret(text, &context, &["Kestril"])
}

#[test]
fn nothing_known_about_the_caret_leaves_the_text_alone() {
    assert_eq!(fit("", "", "", "hello. "), "hello. ");
}

#[test]
fn a_dictation_after_a_word_goes_on_in_lower_case_with_a_space() {
    assert_eq!(fit("I think", "", "", "That works. "), " that works. ");
    assert_eq!(fit("Done.", "", "", "that works."), " That works.");
}

#[test]
fn names_acronyms_and_titles_keep_their_capital_inside_a_sentence() {
    assert_eq!(fit("ask ", "", "", "Kestril"), "Kestril");
    assert_eq!(fit("ask ", "", "", "NASA"), "NASA");
    assert_eq!(fit("ask the ", "", "", "Account Manager"), "Account Manager");
    assert_eq!(fit("ask ", "", "", "The Manager"), "the Manager");
}

#[test]
fn the_full_stop_goes_where_the_sentence_runs_on() {
    assert_eq!(fit("I ", "", "agree.", "Fully."), "fully ");
    assert_eq!(fit("I agree", "", ".", "Fully."), " fully");
}

#[test]
fn a_replacement_takes_the_shape_of_what_it_replaces() {
    assert_eq!(fit("the ", "old plan ", "works", "New idea."), "new idea ");
    assert_eq!(fit("", "word", "", "Other."), "other");
}

#[test]
fn a_list_goes_on_with_the_next_number_or_bullet() {
    assert_eq!(fit("1. Milk", "", "", "eggs\nbread"), "\n2. Eggs\n3. Bread");
    assert_eq!(fit("- milk\n", "", "", "Eggs"), "- eggs");
    assert_eq!(fit("9) A\n10) ", "", "", "b"), "B");
    assert_eq!(fit("1, 2, 3", "", "", "four five."), ", 4, 5.");
}

#[test]
fn arabic_marks_end_and_continue_a_sentence_like_latin_ones() {
    assert_eq!(fit("كيف؟", "", "", "yes"), " Yes");
    assert_eq!(fit("نعم،", "", "", "Yes"), " yes");
}

#[test]
fn markers_an_editor_hides_count_for_nothing() {
    assert_eq!(fit("\u{feff}\u{200b}", "", "\u{fffc}", "hello."), "Hello.");
}
