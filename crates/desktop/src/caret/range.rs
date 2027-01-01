//! The walk around the caret, on ranges of text as UI Automation hands them out.

use super::{Caret, CaretText};
use crate::paste::CONTEXT_CHARS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Edge {
    Start,
    End,
}

pub(super) trait TextRange: Sized {
    type Error;

    fn copy(&self) -> Result<Self, Self::Error>;
    fn text(&self) -> Result<String, Self::Error>;
    /// Below, at or above zero, as this range's `edge` lies before, at or after the other's.
    fn compare(&self, edge: Edge, other: &Self, other_edge: Edge) -> Result<i32, Self::Error>;
    fn move_edge(&self, edge: Edge, other: &Self, other_edge: Edge) -> Result<(), Self::Error>;
    fn move_by_characters(&self, edge: Edge, count: i32) -> Result<(), Self::Error>;
    fn expand_to_line(&self) -> Result<(), Self::Error>;
}

/// Part of `selection` lying within `field`, clamping a ProseMirror end-of-field caret to `end_of`.
pub(super) fn part_inside<R: TextRange>(selection: R, field: &R) -> Result<Option<R>, R::Error> {
    if rests_at_the_end_of(&selection, field)? {
        Ok(Some(end_of(field)?))
    } else if lies_within(&selection, field)? {
        Ok(Some(selection))
    } else if overlaps(&selection, field)? {
        clamp(&selection, Edge::Start, field)?;
        clamp(&selection, Edge::End, field)?;
        Ok(Some(selection))
    } else {
        Ok(None)
    }
}

/// What stands around `selection` in `field`. A box that reads as empty says as little as one that
/// can't be read.
pub(super) fn around<R: TextRange>(selection: R, field: &R) -> Result<Caret, R::Error> {
    let Some(selection) = part_inside(selection, field)? else {
        return Ok(Caret::OutsideField);
    };
    Ok(Caret::from(CaretText {
        before: text_before(&selection, field)?,
        selected: selection.text()?,
        after: adjacent_text(&selection, field, Edge::End)?,
    }))
}

/// Whether the selection is the field's own. Chromium answers with the selection of the whole page,
/// so an unfocused box reports a caret outside itself.
fn lies_within<R: TextRange>(selection: &R, field: &R) -> Result<bool, R::Error> {
    Ok(selection.compare(Edge::Start, field, Edge::Start)? >= 0 && selection.compare(Edge::End, field, Edge::End)? <= 0)
}

/// Whether a bare caret past the field has no text between the field and itself.
///
/// With the caret at the end of the last line of a ProseMirror composer, Chromium reports it one
/// position after the field, yet not one character lies between the two. That is the end of the
/// field, the commonest place to dictate from.
fn rests_at_the_end_of<R: TextRange>(selection: &R, field: &R) -> Result<bool, R::Error> {
    if selection.compare(Edge::Start, field, Edge::End)? <= 0 || !selection.text()?.is_empty() {
        return Ok(false);
    }
    let gap = end_of(field)?;
    gap.move_edge(Edge::End, selection, Edge::Start)?;
    Ok(gap.text()?.is_empty())
}

/// A bare caret at the end of the field.
fn end_of<R: TextRange>(field: &R) -> Result<R, R::Error> {
    let caret = field.copy()?;
    caret.move_edge(Edge::Start, field, Edge::End)?;
    Ok(caret)
}

/// Whether some selected text lies inside the field. The space after a full stop, or a line break
/// counted outside the field, can carry one edge over; a bare caret elsewhere never overlaps.
fn overlaps<R: TextRange>(selection: &R, field: &R) -> Result<bool, R::Error> {
    Ok(selection.compare(Edge::Start, field, Edge::End)? < 0 && selection.compare(Edge::End, field, Edge::Start)? > 0)
}

/// The text before the selection, ending with a line break when that starts an empty line.
///
/// Chromium puts no character between two paragraphs, so on the empty paragraph Enter makes in
/// ProseMirror, Lexical, Quill or CodeMirror the one before reads as if it were the same line.
fn text_before<R: TextRange>(selection: &R, field: &R) -> Result<String, R::Error> {
    let mut before = adjacent_text(selection, field, Edge::Start)?;
    // A provider that can't tell lines at all keeps the reading it gave.
    if !before.is_empty() && !before.ends_with(['\r', '\n']) && starts_an_empty_line(selection).unwrap_or(false) {
        before.push('\n');
        if before.chars().count() > CONTEXT_CHARS {
            before.remove(0);
        }
    }
    Ok(before)
}

/// Chromium's paragraph unit folds an empty paragraph into the one before it, so only the line unit
/// tells. Asking for the line break rules out a soft-wrapped line, which holds words, and a caret at
/// the end of the text that can't be expanded, which holds nothing.
fn starts_an_empty_line<R: TextRange>(selection: &R) -> Result<bool, R::Error> {
    let line = selection.copy()?;
    line.move_edge(Edge::End, selection, Edge::Start)?;
    line.expand_to_line()?;
    Ok(line.compare(Edge::Start, selection, Edge::Start)? == 0 && matches!(&*line.text()?, "\n" | "\r" | "\r\n"))
}

/// The text just outside `edge` of the selection, no wider than the context.
fn adjacent_text<R: TextRange>(selection: &R, field: &R, edge: Edge) -> Result<String, R::Error> {
    let (opposite, count) = match edge {
        Edge::Start => (Edge::End, -(CONTEXT_CHARS as i32)),
        Edge::End => (Edge::Start, CONTEXT_CHARS as i32),
    };
    let adjacent = selection.copy()?;
    adjacent.move_edge(opposite, selection, edge)?;
    adjacent.move_by_characters(edge, count)?;
    clamp(&adjacent, edge, field)?;
    adjacent.text()
}

/// Holds `edge` inside the field. Chromium exposes one flat text per page, so a walk out of a box
/// keeps going, and the buttons and labels around it read as ordinary text.
fn clamp<R: TextRange>(range: &R, edge: Edge, field: &R) -> Result<(), R::Error> {
    if range.compare(edge, field, Edge::Start)? < 0 {
        range.move_edge(edge, field, Edge::Start)
    } else if range.compare(edge, field, Edge::End)? > 0 {
        range.move_edge(edge, field, Edge::End)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use super::*;

    const CHROME_BEFORE: &str = "png\nRemove image.png\n";
    const CHROME_AFTER: &str = "\nSend\nAdd\nPress an";

    /// A range over a flat text. `past_the_text` makes it compare as that much later than its place,
    /// the way Chromium orders a caret at the end of a composer. Lines start after each line break
    /// and at `line_start`, where Chromium starts a paragraph with no character in between.
    #[derive(Clone)]
    struct Fake {
        page: Rc<Vec<char>>,
        start: Cell<usize>,
        end: Cell<usize>,
        past_the_text: i32,
        line_start: Option<usize>,
        tells_lines: bool,
    }

    impl Fake {
        fn new(page: &str, start: usize, end: usize) -> Self {
            Self {
                page: Rc::new(page.chars().collect()),
                start: start.into(),
                end: end.into(),
                past_the_text: 0,
                line_start: None,
                tells_lines: true,
            }
        }
        fn at(&self, edge: Edge) -> &Cell<usize> {
            if edge == Edge::Start { &self.start } else { &self.end }
        }
        fn order(&self, edge: Edge) -> i32 {
            self.at(edge).get() as i32 + self.past_the_text
        }
    }

    impl TextRange for Fake {
        type Error = &'static str;

        fn copy(&self) -> Result<Self, Self::Error> {
            Ok(self.clone())
        }
        fn text(&self) -> Result<String, Self::Error> {
            Ok(self.page.get(self.start.get()..self.end.get()).unwrap_or_default().iter().collect())
        }
        fn compare(&self, edge: Edge, other: &Self, other_edge: Edge) -> Result<i32, Self::Error> {
            Ok(self.order(edge) - other.order(other_edge))
        }
        fn move_edge(&self, edge: Edge, other: &Self, other_edge: Edge) -> Result<(), Self::Error> {
            self.at(edge).set(other.at(other_edge).get());
            Ok(())
        }
        fn move_by_characters(&self, edge: Edge, count: i32) -> Result<(), Self::Error> {
            let moved = self.at(edge).get().saturating_add_signed(count as isize);
            self.at(edge).set(moved.min(self.page.len()));
            Ok(())
        }
        fn expand_to_line(&self) -> Result<(), Self::Error> {
            if !self.tells_lines {
                return Err("this provider has no line unit");
            }
            let breaks = self.page.iter().enumerate().filter(|(_, c)| matches!(c, '\r' | '\n'));
            let starts: Vec<_> = breaks.map(|(at, _)| at + 1).chain([0]).chain(self.line_start).collect();
            let from = self.start.get();
            self.end.set(starts.iter().copied().filter(|&at| at > from).min().unwrap_or(self.page.len()));
            self.start.set(starts.into_iter().filter(|&at| at <= from).max().unwrap_or(0));
            Ok(())
        }
    }

    fn text(before: &str, selected: &str, after: &str) -> Caret {
        Caret::Text(CaretText { before: before.into(), selected: selected.into(), after: after.into() })
    }

    fn whole(page: &str, start: usize, end: usize) -> Caret {
        around(Fake::new(page, start, end), &Fake::new(page, 0, page.chars().count())).expect("read")
    }

    /// A field with page chrome on both sides; positions count from the start of the field.
    fn in_a_page(field: &str, start: i32, end: i32, past_the_text: i32) -> Caret {
        let page = format!("{CHROME_BEFORE}{field}{CHROME_AFTER}");
        let from = CHROME_BEFORE.chars().count();
        let place = |at: i32| from.saturating_add_signed(at as isize);
        let selection = Fake { past_the_text, ..Fake::new(&page, place(start), place(end)) };
        around(selection, &Fake::new(&page, from, from + field.chars().count())).expect("read")
    }

    fn on_a_line_of_its_own(before: &str, line: &str) -> Caret {
        let page = format!("{before}{line}");
        let at = before.chars().count();
        let caret = Fake { line_start: Some(at), ..Fake::new(&page, at, at) };
        around(caret, &Fake::new(&page, 0, page.chars().count())).expect("read")
    }

    fn end(text: &str) -> String {
        let characters: Vec<_> = text.chars().collect();
        characters[characters.len().saturating_sub(CONTEXT_CHARS)..].iter().collect()
    }

    #[test]
    fn the_document_is_split_around_the_selection_up_to_its_edges() {
        let page = "Hello, I'm here for water. ";
        assert_eq!(whole(page, 11, 25), text("Hello, I'm ", "here for water", ". "));
        assert_eq!(whole(page, 11, 11), text("Hello, I'm ", "", "here for water. "));
        assert_eq!(whole(page, 0, 0), text("", "", page));
        assert_eq!(whole(page, 27, 27), text(page, "", ""));
        assert_eq!(whole(page, 0, 27), text("", page, ""));
        assert_eq!(whole("", 0, 0), Caret::Nothing);
        let (a, b) = ("a".repeat(200), "b".repeat(200));
        let page = format!("{a}SELECTED{b}");
        assert_eq!(whole(&page, 200, 208), text(&a[..CONTEXT_CHARS], "SELECTED", &b[..CONTEXT_CHARS]));
    }

    #[test]
    fn the_page_around_a_field_is_never_read() {
        assert_eq!(in_a_page("Hello there. ", 0, 0, 0), text("", "", "Hello there. "));
        assert_eq!(in_a_page("Hello there. ", 13, 13, 0), text("Hello there. ", "", ""));
        let field = "I went to the store and bought milk.";
        assert_eq!(in_a_page(field, 24, 38, 0), text("I went to the store and ", "bought milk.", ""));
        let field = "bought milk. Then home.";
        assert_eq!(in_a_page(field, -3, 13, 0), text("", "bought milk. ", "Then home."));
    }

    #[test]
    fn a_selection_elsewhere_on_the_page_is_not_the_fields() {
        for (start, end) in [(-21, -21), (-4, 0), (14, 14), (14, 17)] {
            assert_eq!(in_a_page("Hello there. ", start, end, 0), Caret::OutsideField, "{start} to {end}");
        }
    }

    #[test]
    fn a_caret_just_past_the_text_of_a_field_is_read_as_its_end() {
        for field in ["Pack the lantern, and ", "x", &"naïve الطرد. ".repeat(40)] {
            let length = field.chars().count() as i32;
            assert_eq!(in_a_page(field, length, length, 1), text(&end(field), "", ""));
        }
    }

    #[test]
    fn a_caret_on_a_new_paragraph_reads_a_line_break_before_it() {
        for before in ["Pack the lantern.", "x", "Ça va — naïve 東京 café", &"y".repeat(39), &"z".repeat(300)] {
            assert_eq!(on_a_line_of_its_own(before, "\n"), text(&end(&format!("{before}\n")), "", "\n"));
        }
        for line_break in ["\n", "\r", "\r\n"] {
            let before = format!("Pack the lantern.{line_break}");
            assert_eq!(on_a_line_of_its_own(&before, "\n"), text(&before, "", "\n"));
        }
    }

    #[test]
    fn a_wrapped_line_the_end_of_a_text_and_a_box_without_lines_read_no_line_break() {
        assert_eq!(on_a_line_of_its_own("Pack it and ", "walk down."), text("Pack it and ", "", "walk down."));
        assert_eq!(on_a_line_of_its_own("Pack it, and ", ""), text("Pack it, and ", "", ""));
        let caret = Fake { tells_lines: false, ..Fake::new("Pack it", 7, 7) };
        assert_eq!(around(caret, &Fake::new("Pack it", 0, 7)), Ok(text("Pack it", "", "")));
    }
}
