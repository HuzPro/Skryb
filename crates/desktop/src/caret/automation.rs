//! Asks UI Automation what has the focus and what stands around its caret.

use std::cell::OnceCell;

use log::debug;
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::UI::Accessibility::{
    CUIAutomation8, IUIAutomation2, IUIAutomationElement, IUIAutomationTextPattern, IUIAutomationTextRange,
    TextPatternRangeEndpoint, TextPatternRangeEndpoint_End, TextPatternRangeEndpoint_Start, TextUnit_Character,
    TextUnit_Line, TreeScope_Descendants, UIA_CONTROLTYPE_ID, UIA_DocumentControlTypeId, UIA_EditControlTypeId,
    UIA_HasKeyboardFocusPropertyId, UIA_PATTERN_ID, UIA_PaneControlTypeId, UIA_SpinnerControlTypeId, UIA_TextPatternId,
    UIA_ValuePatternId,
};
use windows::core::{Error, Interface, Result};

use super::Caret;
use super::edit_control::has_child_of_class;
use super::range::{Edge, TextRange, around};
use crate::win::join_com;

/// Windows' own limit is twenty seconds a question, which is how long a frozen app would hold up the
/// dictation. An app that is well answers in about ten milliseconds.
const ANSWER_LIMIT_MS: u32 = 500;

/// Chromium, Electron and WebView2 describe a page only once somebody asks, so until then the focus
/// reads as a blank pane of the browser around the page, or of the window hosting it. That means
/// "cannot tell", not "no text field".
const CHROMIUM: &str = "Chrome";
const WEB_VIEW_HOSTS: [&str; 4] =
    ["Chrome_WidgetWin_0", "Chrome_WidgetWin_1", "Chrome_RenderWidgetHostHWND", "Microsoft.UI.Xaml.Controls.WebView2"];
/// How the names of Java's windows start: SunAwtFrame, SunAwtDialog. They never describe what is
/// inside; PyCharm's editor reads as the window around it.
const JAVA_WINDOWS: &str = "SunAwt";

thread_local!(static CLIENT: OnceCell<IUIAutomation2> = const { OnceCell::new() });

pub(super) fn read() -> Result<Caret> {
    let element = Focus::get()?.element;
    // SAFETY: plain COM calls on objects this function holds.
    unsafe {
        if element.CurrentIsPassword()?.as_bool() {
            debug!("No caret context: the focused element is a password field.");
            return Ok(Caret::PasswordBox);
        }
        let Some(pattern) = present(element.GetCurrentPattern(UIA_TextPatternId))? else {
            debug!("No caret context: the focused element has no text pattern.");
            return Ok(Caret::Nothing);
        };
        let pattern: IUIAutomationTextPattern = pattern.cast()?;
        let selections = pattern.GetSelection()?;
        if selections.Length()? == 0 {
            debug!("No caret context: the text pattern reports no selection.");
            return Ok(Caret::Nothing);
        }
        let caret = around(Range(selections.GetElement(0)?), &Range(pattern.DocumentRange()?))?;
        debug!("Caret context: {caret}");
        Ok(caret)
    }
}

/// Whether what has the focus hides its letters, or nothing from a web view that reports only itself.
pub(super) fn focus_hides_letters() -> Result<Option<bool>> {
    let focus = Focus::get()?;
    if focus.described.is_blank_web_view {
        return Ok(None);
    }
    // SAFETY: a plain COM call.
    Ok(Some(unsafe { focus.element.CurrentIsPassword() }?.as_bool()))
}

/// Whether what has the focus is an edit field or document, or holds a value.
pub(super) fn focus_takes_text(in_skryb: bool) -> Result<bool> {
    let focus = Focus::get()?;
    let takes_text =
        takes_text(&focus.described, in_skryb, || Ok(focus.has(UIA_TextPatternId)? || focus.has(UIA_ValuePatternId)?))?;
    if !takes_text {
        debug!("The focus takes no text ({:?}).", focus.described);
    }
    Ok(takes_text)
}

#[derive(Debug, Default)]
struct Description {
    kind: UIA_CONTROLTYPE_ID,
    class: String,
    /// A web view that reports only itself.
    is_blank_web_view: bool,
}

/// Any other program's document may be one to write in. The one in Skryb's own window is only the
/// page, which has the focus until a box is clicked.
fn takes_text(focus: &Description, in_skryb: bool, holds_text: impl FnOnce() -> Result<bool>) -> Result<bool> {
    if focus.is_blank_web_view {
        return Ok(true);
    }
    if in_skryb {
        return Ok([UIA_EditControlTypeId, UIA_SpinnerControlTypeId].contains(&focus.kind));
    }
    Ok([UIA_EditControlTypeId, UIA_DocumentControlTypeId].contains(&focus.kind)
        || holds_text()?
        || focus.class.starts_with(JAVA_WINDOWS))
}

struct Focus {
    element: IUIAutomationElement,
    described: Description,
}

impl Focus {
    /// What has the focus, looked for inside a web view that reports only itself: WhatsApp's composer
    /// often reads as the bridge around its page, while the page inside still marks the composer.
    fn get() -> Result<Self> {
        let client = client()?;
        // SAFETY: plain COM calls.
        unsafe {
            let outer = Self::of(client.GetFocusedElement()?)?;
            if !outer.described.is_blank_web_view {
                return Ok(outer);
            }
            let focused = client.CreatePropertyCondition(UIA_HasKeyboardFocusPropertyId, &true.into())?;
            let Some(inner) = present(outer.element.FindFirst(TreeScope_Descendants, &focused))? else {
                return Ok(outer);
            };
            let inner = Self::of(inner)?;
            debug!("The focus reads as {:?}; using {:?} inside it.", outer.described, inner.described);
            Ok(inner)
        }
    }

    fn of(element: IUIAutomationElement) -> Result<Self> {
        // SAFETY: plain COM calls.
        let described = unsafe {
            let kind = element.CurrentControlType()?;
            let class = element.CurrentClassName()?.to_string();
            let framework = element.CurrentFrameworkId()?.to_string();
            let is_blank_web_view = kind == UIA_PaneControlTypeId
                && (framework == CHROMIUM || WEB_VIEW_HOSTS.contains(&&*class) || {
                    let window = element.CurrentNativeWindowHandle()?;
                    !window.is_invalid() && has_child_of_class(window, &WEB_VIEW_HOSTS)
                });
            Description { kind, class, is_blank_web_view }
        };
        Ok(Self { element, described })
    }

    fn has(&self, pattern: UIA_PATTERN_ID) -> Result<bool> {
        // SAFETY: a plain COM call.
        Ok(present(unsafe { self.element.GetCurrentPattern(pattern) })?.is_some())
    }
}

/// UI Automation answers "there is none" with success and an empty pointer.
fn present<T>(answer: Result<T>) -> Result<Option<T>> {
    match answer {
        Ok(found) => Ok(Some(found)),
        Err(error) if error.code().is_ok() => Ok(None),
        Err(error) => Err(error),
    }
}

fn client() -> Result<IUIAutomation2> {
    CLIENT.with(|client| {
        if let Some(client) = client.get() {
            return Ok(client.clone());
        }
        join_com();
        // SAFETY: plain COM calls.
        let fresh = unsafe {
            let fresh: IUIAutomation2 = CoCreateInstance(&CUIAutomation8, None, CLSCTX_INPROC_SERVER)?;
            fresh.SetConnectionTimeout(ANSWER_LIMIT_MS)?;
            fresh.SetTransactionTimeout(ANSWER_LIMIT_MS)?;
            fresh
        };
        Ok(client.get_or_init(|| fresh).clone())
    })
}

struct Range(IUIAutomationTextRange);

impl From<Edge> for TextPatternRangeEndpoint {
    fn from(edge: Edge) -> Self {
        match edge {
            Edge::Start => TextPatternRangeEndpoint_Start,
            Edge::End => TextPatternRangeEndpoint_End,
        }
    }
}

// SAFETY (every call below): plain COM calls on ranges held by `Range`.
impl TextRange for Range {
    type Error = Error;

    fn copy(&self) -> Result<Self> {
        unsafe { self.0.Clone() }.map(Self)
    }
    fn text(&self) -> Result<String> {
        const ALL: i32 = -1;
        unsafe { self.0.GetText(ALL) }.map(|text| text.to_string())
    }
    fn compare(&self, edge: Edge, other: &Self, other_edge: Edge) -> Result<i32> {
        unsafe { self.0.CompareEndpoints(edge.into(), &other.0, other_edge.into()) }
    }
    fn move_edge(&self, edge: Edge, other: &Self, other_edge: Edge) -> Result<()> {
        unsafe { self.0.MoveEndpointByRange(edge.into(), &other.0, other_edge.into()) }
    }
    fn move_by_characters(&self, edge: Edge, count: i32) -> Result<()> {
        unsafe { self.0.MoveEndpointByUnit(edge.into(), TextUnit_Character, count) }.map(drop)
    }
    fn expand_to_line(&self) -> Result<()> {
        unsafe { self.0.ExpandToEnclosingUnit(TextUnit_Line) }
    }
}

#[cfg(test)]
mod tests {
    use windows::Win32::UI::Accessibility::{UIA_ButtonControlTypeId, UIA_WindowControlTypeId};

    use super::*;

    fn asks(focus: &Description, in_skryb: bool, holds_text: bool) -> bool {
        takes_text(focus, in_skryb, || Ok(holds_text)).expect("answered")
    }

    fn of_kind(kind: UIA_CONTROLTYPE_ID) -> Description {
        Description { kind, ..Default::default() }
    }

    #[test]
    fn fields_documents_and_anything_that_holds_text_are_pasted_into() {
        assert!(asks(&of_kind(UIA_EditControlTypeId), false, false));
        assert!(asks(&of_kind(UIA_DocumentControlTypeId), false, false));
        assert!(asks(&of_kind(UIA_ButtonControlTypeId), false, true));
        assert!(!asks(&of_kind(UIA_ButtonControlTypeId), false, false));
        assert!(!asks(&of_kind(UIA_PaneControlTypeId), false, false));
    }

    #[test]
    fn windows_that_do_not_describe_themselves_are_pasted_into() {
        let web_view = Description { is_blank_web_view: true, ..of_kind(UIA_PaneControlTypeId) };
        let java = Description { class: "SunAwtDialog".into(), ..of_kind(UIA_WindowControlTypeId) };
        assert!(asks(&web_view, false, false) && asks(&web_view, true, false));
        assert!(asks(&java, false, false));
    }

    #[test]
    fn skrybs_own_window_takes_text_only_in_its_boxes() {
        assert!(asks(&of_kind(UIA_EditControlTypeId), true, true));
        assert!(asks(&of_kind(UIA_SpinnerControlTypeId), true, true));
        assert!(!asks(&of_kind(UIA_DocumentControlTypeId), true, true));
        assert!(!asks(&of_kind(UIA_ButtonControlTypeId), true, false));
    }
}
