//! Restores keyboard focus and caret position to the last text box before pasting a dictation.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Sender};
use std::thread;
use std::time::{Duration, Instant};

use log::{debug, info};
use windows::Win32::Foundation::HWND;
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::UI::Accessibility::{
    CUIAutomation8, IUIAutomation2, IUIAutomationElement, IUIAutomationTextPattern, IUIAutomationTextRange,
    IUIAutomationValuePattern, TextPatternRangeEndpoint_End, TextPatternRangeEndpoint_Start, TextUnit_Character,
    TextUnit_Line, TreeScope_Descendants, UIA_AutomationIdPropertyId, UIA_ClassNamePropertyId,
    UIA_ComboBoxControlTypeId, UIA_ControlTypePropertyId, UIA_DocumentControlTypeId, UIA_EditControlTypeId,
    UIA_HasKeyboardFocusPropertyId, UIA_MenuControlTypeId, UIA_MenuItemControlTypeId, UIA_PaneControlTypeId,
    UIA_TextPatternId, UIA_ValuePatternId,
};
use windows::core::{Error, Interface, Result};

use super::Caret;
use super::edit_control::{has_child_of_class, menu_is_open};
use super::range::{Edge, TextRange, around};
use crate::foreground::foreground_window;
use crate::keyboard;
use crate::win::join_com;

const LONGEST_WAIT: Duration = Duration::from_secs(1);
const LOOK_AGAIN: Duration = Duration::from_millis(20);
const SETTLES_WITHIN: Duration = Duration::from_millis(300);
const WAITS_FOR_DESCRIPTION: [Duration; 3] =
    [Duration::from_millis(100), Duration::from_millis(200), Duration::from_millis(300)];
const WINDOWS_REMEMBERED: usize = 16;
const BROWSERS_OWN_CLASS: &str = "View";
const CHROMIUM: &str = "Chrome";
const JAVA_WINDOWS: &str = "SunAwt";
const WEB_VIEW_HOSTS: [&str; 4] =
    ["Chrome_WidgetWin_0", "Chrome_WidgetWin_1", "Chrome_RenderWidgetHostHWND", "Microsoft.UI.Xaml.Controls.WebView2"];
const ANSWER_LIMIT_MS: u32 = 500;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Focus {
    InABox,
    Elsewhere,
    Unknown,
}

/// Identifying tuple of a box, used to locate a replacement chat box when a web app re-mounts it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoxLooks {
    pub control_type: i32,
    pub class_name: String,
    pub automation_id: String,
}

/// UI Automation operations needed by `LastTextBox`, abstracted so unit tests run deterministically without live windows.
pub(crate) trait UiBackend: 'static {
    type Element: Clone;
    type Caret: Clone;

    fn reset(&mut self) {}
    fn focused_element(&mut self) -> Result<Self::Element>;
    fn focus_kind(&mut self, element: &Self::Element) -> Result<Focus>;
    fn is_worth_going_back_to(&mut self, element: &Self::Element) -> Result<bool>;
    fn is_in_a_menu(&mut self, element: &Self::Element) -> Result<bool>;
    fn is_chromium(&mut self, element: &Self::Element) -> Result<bool>;
    fn looks_of(&mut self, element: &Self::Element) -> Result<BoxLooks>;
    fn is_still_there(&mut self, element: &Self::Element) -> bool;
    fn can_take_focus(&mut self, element: &Self::Element) -> Result<bool>;
    fn set_focus(&mut self, element: &Self::Element) -> Result<()>;
    fn has_keyboard_focus(&mut self, element: &Self::Element) -> Result<bool>;
    fn find_unique_like(&mut self, looks: &BoxLooks, window: isize) -> Result<Option<Self::Element>>;
    fn selection_of(&mut self, element: &Self::Element) -> Result<Option<Self::Caret>>;
    fn context_at(&mut self, caret: &Self::Caret, element: &Self::Element) -> Result<Option<Caret>>;
    fn end_of_text(&mut self, element: &Self::Element) -> Result<Option<Self::Caret>>;
    fn select_caret(&mut self, caret: &Self::Caret) -> Result<()>;
}

struct Remembered<E, C> {
    window: isize,
    element: E,
    looks: BoxLooks,
    caret: Option<C>,
    around: Option<Caret>,
}

enum Command {
    Look { patiently: bool },
    GoBack { give_up_at: Instant, reply: Sender<bool> },
}

/// Remembers the last focused text box per top-level window (up to 16) and restores focus before pasting.
pub struct LastTextBox {
    commands: Sender<Command>,
}

impl LastTextBox {
    /// Creates a `LastTextBox` backed by Windows UI Automation on its own single-threaded worker.
    pub fn new() -> std::io::Result<Self> {
        Self::with_hooks(
            Win32Ui::default,
            Box::new(foreground_window),
            Box::new(|| {
                let _ = keyboard::send_escape();
            }),
            Box::new(menu_is_open),
            Box::new(thread::sleep),
        )
    }

    /// One that knows of no box and never moves the focus, for tests: they run on a PC that somebody is using.
    pub fn none() -> Self {
        Self { commands: mpsc::channel().0 }
    }

    pub(crate) fn with_hooks<B: UiBackend>(
        make_backend: impl FnOnce() -> B + Send + 'static,
        window: Box<dyn Fn() -> isize + Send>,
        close_menu: Box<dyn Fn() + Send>,
        menu_open: Box<dyn Fn() -> bool + Send>,
        sleep: Box<dyn Fn(Duration) + Send>,
    ) -> std::io::Result<Self> {
        let (tx, rx) = mpsc::channel();
        thread::Builder::new().name("last-text-box".into()).spawn(move || {
            let backend = make_backend();
            let mut worker = Worker { backend, window, close_menu, menu_open, sleep, boxes: VecDeque::new() };
            for cmd in rx {
                match cmd {
                    Command::Look { patiently } => worker.look(patiently),
                    Command::GoBack { give_up_at, reply } => {
                        let moved = if Instant::now() >= give_up_at { false } else { worker.go_back(give_up_at) };
                        let _ = reply.send(moved);
                    }
                }
            }
        })?;
        Ok(Self { commands: tx })
    }

    /// Notes the currently focused text box on the worker thread.
    pub fn look(&self, patiently: bool) {
        let _ = self.commands.send(Command::Look { patiently });
    }

    /// Restores focus (and caret) to the last remembered box of the foreground window when focus has drifted.
    pub fn go_back(&self) -> bool {
        let give_up_at = Instant::now() + LONGEST_WAIT;
        let (reply, rx) = mpsc::channel();
        if self.commands.send(Command::GoBack { give_up_at, reply }).is_err() {
            return false;
        }
        match rx.recv_timeout(LONGEST_WAIT) {
            Ok(moved) => moved,
            Err(_) => {
                debug!("The app in front took too long to say where the focus is.");
                false
            }
        }
    }
}

struct Worker<B: UiBackend> {
    backend: B,
    window: Box<dyn Fn() -> isize + Send>,
    close_menu: Box<dyn Fn() + Send>,
    menu_open: Box<dyn Fn() -> bool + Send>,
    sleep: Box<dyn Fn(Duration) + Send>,
    boxes: VecDeque<Remembered<B::Element, B::Caret>>,
}

impl<B: UiBackend> Worker<B> {
    fn look(&mut self, patiently: bool) {
        if patiently {
            for wait in WAITS_FOR_DESCRIPTION {
                match self.note_the_box() {
                    Ok(Focus::Unknown) => (self.sleep)(wait),
                    Ok(_) => return,
                    Err(err) => {
                        self.backend.reset();
                        debug!("Looking for the text box failed: {err}");
                        return;
                    }
                }
            }
        } else if let Err(err) = self.note_the_box() {
            self.backend.reset();
            debug!("Looking for the text box failed: {err}");
        }
    }

    fn note_the_box(&mut self) -> Result<Focus> {
        let window = (self.window)();
        let element = self.backend.focused_element()?;
        let focus = self.backend.focus_kind(&element)?;
        if focus == Focus::InABox && self.backend.is_worth_going_back_to(&element)? {
            let looks = self.backend.looks_of(&element)?;
            let (caret, around) = self.caret_in(&element)?;
            self.boxes.retain(|entry| entry.window != window);
            self.boxes.push_back(Remembered { window, element, looks, caret, around });
            while self.boxes.len() > WINDOWS_REMEMBERED {
                self.boxes.pop_front();
            }
        }
        Ok(focus)
    }

    fn go_back(&mut self, give_up_at: Instant) -> bool {
        match self.try_return(give_up_at) {
            Ok(moved) => moved,
            Err(err) => {
                self.backend.reset();
                debug!("Returning to the last text box failed: {err}");
                false
            }
        }
    }

    fn try_return(&mut self, give_up_at: Instant) -> Result<bool> {
        if Instant::now() >= give_up_at {
            return Ok(false);
        }
        if (self.menu_open)() {
            if Instant::now() >= give_up_at {
                return Ok(false);
            }
            (self.close_menu)();
            self.until(give_up_at, |w| Ok(!(w.menu_open)()))?;
        }
        let window = (self.window)();
        let Some(pos) = self.boxes.iter().position(|entry| entry.window == window) else {
            return Ok(false);
        };
        let element = self.backend.focused_element()?;
        if self.backend.focus_kind(&element)? != Focus::Elsewhere {
            return Ok(false);
        }
        if self.backend.is_in_a_menu(&element)? {
            if Instant::now() >= give_up_at {
                return Ok(false);
            }
            (self.close_menu)();
            if self.until(give_up_at, |w| {
                let current = w.backend.focused_element()?;
                Ok(w.backend.focus_kind(&current)? == Focus::InABox)
            })? {
                return Ok(true);
            }
        }
        let remembered_el = self.boxes[pos].element.clone();
        let remembered_looks = self.boxes[pos].looks.clone();
        let remembered_caret = self.boxes[pos].caret.clone();
        let remembered_around = self.boxes[pos].around.clone();

        let (target_el, target_caret, target_around) = if self.backend.is_still_there(&remembered_el) {
            (remembered_el, remembered_caret, remembered_around)
        } else {
            let Some(replacement) = self.backend.find_unique_like(&remembered_looks, window)? else {
                return Ok(false);
            };
            (replacement, None, None)
        };

        if !self.backend.can_take_focus(&target_el)? || Instant::now() >= give_up_at || (self.window)() != window {
            return Ok(false);
        }
        self.backend.set_focus(&target_el)?;
        if !self.until(give_up_at, |w| w.backend.has_keyboard_focus(&target_el))? {
            debug!("The last text box didn't take the focus back.");
            return Ok(false);
        }
        if let Some(caret) = self.place_of_caret(&target_el, target_caret.as_ref(), target_around.as_ref())? {
            if Instant::now() >= give_up_at {
                return Ok(false);
            }
            self.backend.select_caret(&caret)?;
            let expected = self.backend.context_at(&caret, &target_el)?;
            self.until(give_up_at, |w| {
                let now = match w.backend.selection_of(&target_el)? {
                    Some(sel) => w.backend.context_at(&sel, &target_el)?,
                    None => None,
                };
                Ok(now == expected)
            })?;
        }
        info!("The focus had left the text box; it is back there for this dictation.");
        Ok(true)
    }

    fn caret_in(&mut self, element: &B::Element) -> Result<(Option<B::Caret>, Option<Caret>)> {
        let Some(sel) = self.backend.selection_of(element)? else {
            return Ok((None, None));
        };
        let ctx = self.backend.context_at(&sel, element)?;
        Ok((Some(sel), ctx))
    }

    fn place_of_caret(
        &mut self,
        element: &B::Element,
        saved_caret: Option<&B::Caret>,
        saved_around: Option<&Caret>,
    ) -> Result<Option<B::Caret>> {
        if !self.backend.is_chromium(element)? && self.caret_in(element)?.1.as_ref() == saved_around {
            return Ok(None);
        }
        if let Some(caret) = saved_caret
            && self.backend.context_at(caret, element)?.as_ref() == saved_around
        {
            return Ok(Some(caret.clone()));
        }
        self.backend.end_of_text(element)
    }

    fn until(&mut self, give_up_at: Instant, mut check: impl FnMut(&mut Self) -> Result<bool>) -> Result<bool> {
        let end = give_up_at.min(Instant::now() + SETTLES_WITHIN);
        loop {
            if check(self)? {
                return Ok(true);
            }
            if Instant::now() >= end {
                return Ok(false);
            }
            (self.sleep)(LOOK_AGAIN);
        }
    }
}

#[derive(Default)]
struct Win32Ui {
    client: Option<IUIAutomation2>,
}

impl Win32Ui {
    fn client(&mut self) -> Result<IUIAutomation2> {
        if let Some(client) = &self.client {
            return Ok(client.clone());
        }
        join_com();
        // SAFETY: standard COM UIA initialization.
        let fresh: IUIAutomation2 = unsafe {
            let fresh: IUIAutomation2 = CoCreateInstance(&CUIAutomation8, None, CLSCTX_INPROC_SERVER)?;
            fresh.SetConnectionTimeout(ANSWER_LIMIT_MS)?;
            fresh.SetTransactionTimeout(ANSWER_LIMIT_MS)?;
            fresh
        };
        self.client = Some(fresh.clone());
        Ok(fresh)
    }
}

fn present<T>(answer: Result<T>) -> Result<Option<T>> {
    match answer {
        Ok(found) => Ok(Some(found)),
        Err(error) if error.code().is_ok() => Ok(None),
        Err(error) => Err(error),
    }
}

struct UiaRange(IUIAutomationTextRange);

impl TextRange for UiaRange {
    type Error = Error;

    fn copy(&self) -> Result<Self> {
        unsafe { self.0.Clone() }.map(Self)
    }
    fn text(&self) -> Result<String> {
        unsafe { self.0.GetText(-1) }.map(|text| text.to_string())
    }
    fn compare(&self, edge: Edge, other: &Self, other_edge: Edge) -> Result<i32> {
        let map = |e| match e {
            Edge::Start => TextPatternRangeEndpoint_Start,
            Edge::End => TextPatternRangeEndpoint_End,
        };
        unsafe { self.0.CompareEndpoints(map(edge), &other.0, map(other_edge)) }
    }
    fn move_edge(&self, edge: Edge, other: &Self, other_edge: Edge) -> Result<()> {
        let map = |e| match e {
            Edge::Start => TextPatternRangeEndpoint_Start,
            Edge::End => TextPatternRangeEndpoint_End,
        };
        unsafe { self.0.MoveEndpointByRange(map(edge), &other.0, map(other_edge)) }
    }
    fn move_by_characters(&self, edge: Edge, count: i32) -> Result<()> {
        let map = |e| match e {
            Edge::Start => TextPatternRangeEndpoint_Start,
            Edge::End => TextPatternRangeEndpoint_End,
        };
        unsafe { self.0.MoveEndpointByUnit(map(edge), TextUnit_Character, count) }.map(drop)
    }
    fn expand_to_line(&self) -> Result<()> {
        unsafe { self.0.ExpandToEnclosingUnit(TextUnit_Line) }
    }
}

fn is_blank_web_view(element: &IUIAutomationElement) -> Result<bool> {
    unsafe {
        let kind = element.CurrentControlType()?;
        if kind != UIA_PaneControlTypeId {
            return Ok(false);
        }
        let class = element.CurrentClassName()?.to_string();
        let framework = element.CurrentFrameworkId()?.to_string();
        if framework == CHROMIUM || WEB_VIEW_HOSTS.contains(&class.as_str()) {
            return Ok(true);
        }
        let hwnd = element.CurrentNativeWindowHandle()?;
        Ok(!hwnd.is_invalid() && has_child_of_class(hwnd, &WEB_VIEW_HOSTS))
    }
}

fn is_part_of_a_page(element: &IUIAutomationElement) -> Result<bool> {
    unsafe {
        let hwnd = element.CurrentNativeWindowHandle()?;
        let class = element.CurrentClassName()?.to_string();
        Ok(hwnd.is_invalid() && class != BROWSERS_OWN_CLASS && !WEB_VIEW_HOSTS.contains(&class.as_str()))
    }
}

impl UiBackend for Win32Ui {
    type Element = IUIAutomationElement;
    type Caret = IUIAutomationTextRange;

    fn reset(&mut self) {
        self.client = None;
    }

    fn focused_element(&mut self) -> Result<Self::Element> {
        let client = self.client()?;
        unsafe {
            let outer = client.GetFocusedElement()?;
            if !is_blank_web_view(&outer)? {
                return Ok(outer);
            }
            let cond = client.CreatePropertyCondition(UIA_HasKeyboardFocusPropertyId, &true.into())?;
            Ok(present(outer.FindFirst(TreeScope_Descendants, &cond))?.unwrap_or(outer))
        }
    }

    fn focus_kind(&mut self, element: &Self::Element) -> Result<Focus> {
        unsafe {
            let class = element.CurrentClassName()?.to_string();
            if class.starts_with(JAVA_WINDOWS) {
                return Ok(Focus::Unknown);
            }
            if let Some(pattern) = present(element.GetCurrentPattern(UIA_ValuePatternId))? {
                let value: IUIAutomationValuePattern = pattern.cast()?;
                return Ok(if value.CurrentIsReadOnly()?.as_bool() { Focus::Elsewhere } else { Focus::InABox });
            }
            let kind = element.CurrentControlType()?;
            if kind == UIA_EditControlTypeId || kind == UIA_DocumentControlTypeId {
                return Ok(Focus::InABox);
            }
            if present(element.GetCurrentPattern(UIA_TextPatternId))?.is_some() {
                return Ok(Focus::InABox);
            }
            if is_blank_web_view(element)? && !is_part_of_a_page(element)? {
                return Ok(Focus::Unknown);
            }
            Ok(Focus::Elsewhere)
        }
    }

    fn is_worth_going_back_to(&mut self, element: &Self::Element) -> Result<bool> {
        unsafe {
            if element.CurrentIsPassword()?.as_bool() {
                return Ok(false);
            }
            let kind = element.CurrentControlType()?;
            Ok([UIA_EditControlTypeId, UIA_DocumentControlTypeId, UIA_ComboBoxControlTypeId].contains(&kind))
        }
    }

    fn is_in_a_menu(&mut self, element: &Self::Element) -> Result<bool> {
        unsafe {
            let framework = element.CurrentFrameworkId()?.to_string();
            let kind = element.CurrentControlType()?;
            Ok(framework != CHROMIUM && [UIA_MenuControlTypeId, UIA_MenuItemControlTypeId].contains(&kind))
        }
    }

    fn is_chromium(&mut self, element: &Self::Element) -> Result<bool> {
        Ok(unsafe { element.CurrentFrameworkId()? } == CHROMIUM)
    }

    fn looks_of(&mut self, element: &Self::Element) -> Result<BoxLooks> {
        unsafe {
            Ok(BoxLooks {
                control_type: element.CurrentControlType()?.0,
                class_name: element.CurrentClassName()?.to_string(),
                automation_id: element.CurrentAutomationId()?.to_string(),
            })
        }
    }

    fn is_still_there(&mut self, element: &Self::Element) -> bool {
        unsafe { element.CurrentControlType() }.is_ok_and(|kind| kind.0 != 0)
    }

    fn can_take_focus(&mut self, element: &Self::Element) -> Result<bool> {
        unsafe {
            Ok(element.CurrentIsEnabled()?.as_bool()
                && element.CurrentIsKeyboardFocusable()?.as_bool()
                && !element.CurrentIsOffscreen()?.as_bool())
        }
    }

    fn set_focus(&mut self, element: &Self::Element) -> Result<()> {
        unsafe { element.SetFocus() }
    }

    fn has_keyboard_focus(&mut self, element: &Self::Element) -> Result<bool> {
        Ok(unsafe { element.CurrentHasKeyboardFocus()? }.as_bool())
    }

    fn find_unique_like(&mut self, looks: &BoxLooks, window: isize) -> Result<Option<Self::Element>> {
        if looks.class_name.is_empty() && looks.automation_id.is_empty() {
            return Ok(None);
        }
        let client = self.client()?;
        unsafe {
            let c1 = client.CreatePropertyCondition(UIA_ControlTypePropertyId, &looks.control_type.into())?;
            let c2 = client.CreatePropertyCondition(UIA_ClassNamePropertyId, &looks.class_name.as_str().into())?;
            let c3 =
                client.CreatePropertyCondition(UIA_AutomationIdPropertyId, &looks.automation_id.as_str().into())?;
            let c12 = client.CreateAndCondition(&c1, &c2)?;
            let cond = client.CreateAndCondition(&c12, &c3)?;
            let root = client.ElementFromHandle(HWND(std::ptr::with_exposed_provenance_mut(window as usize)))?;
            let found = root.FindAll(TreeScope_Descendants, &cond)?;
            let len = found.Length()?;
            let mut usable = Vec::new();
            for i in 0..len {
                let el = found.GetElement(i)?;
                if self.can_take_focus(&el)? {
                    usable.push(el);
                    if usable.len() > 1 {
                        return Ok(None);
                    }
                }
            }
            Ok(usable.pop())
        }
    }

    fn selection_of(&mut self, element: &Self::Element) -> Result<Option<Self::Caret>> {
        unsafe {
            let Some(pattern) = present(element.GetCurrentPattern(UIA_TextPatternId))? else {
                return Ok(None);
            };
            let text: IUIAutomationTextPattern = pattern.cast()?;
            let selections = text.GetSelection()?;
            if selections.Length()? == 0 {
                return Ok(None);
            }
            let inside =
                super::range::part_inside(UiaRange(selections.GetElement(0)?), &UiaRange(text.DocumentRange()?))?;
            Ok(inside.map(|range| range.0))
        }
    }

    fn context_at(&mut self, caret: &Self::Caret, element: &Self::Element) -> Result<Option<Caret>> {
        unsafe {
            let Some(pattern) = present(element.GetCurrentPattern(UIA_TextPatternId))? else {
                return Ok(None);
            };
            let text: IUIAutomationTextPattern = pattern.cast()?;
            Ok(Some(around(UiaRange(caret.clone()), &UiaRange(text.DocumentRange()?))?))
        }
    }

    fn end_of_text(&mut self, element: &Self::Element) -> Result<Option<Self::Caret>> {
        unsafe {
            let Some(pattern) = present(element.GetCurrentPattern(UIA_TextPatternId))? else {
                return Ok(None);
            };
            let text: IUIAutomationTextPattern = pattern.cast()?;
            let end = text.DocumentRange()?.Clone()?;
            end.MoveEndpointByRange(TextPatternRangeEndpoint_Start, &end, TextPatternRangeEndpoint_End)?;
            Ok(Some(end))
        }
    }

    fn select_caret(&mut self, caret: &Self::Caret) -> Result<()> {
        unsafe { caret.Select() }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex, PoisonError};

    use super::*;
    use crate::caret::CaretText;

    const EDIT: i32 = 50004;
    const DOCUMENT: i32 = 50030;
    const PANE: i32 = 50033;
    const MENU_ITEM: i32 = 50011;

    #[derive(Clone)]
    struct FakeEl {
        id: usize,
        kind: i32,
        writable: Option<bool>,
        class_name: String,
        auto_id: String,
        password: bool,
        framework: String,
        text: String,
        caret: usize,
        gone: bool,
        offscreen: bool,
    }

    struct FakeWorld {
        window: isize,
        menu_open: bool,
        escapes: usize,
        elements: Vec<FakeEl>,
        page: Vec<usize>,
        focus: usize,
        focus_calls: Vec<usize>,
        fail_focus_query: bool,
    }

    impl FakeWorld {
        fn new() -> Arc<Mutex<Self>> {
            let page = FakeEl {
                id: 0,
                kind: DOCUMENT,
                writable: Some(false),
                class_name: String::new(),
                auto_id: "RootWebArea".into(),
                password: false,
                framework: CHROMIUM.into(),
                text: String::new(),
                caret: 0,
                gone: false,
                offscreen: false,
            };
            let box_el = FakeEl {
                id: 1,
                kind: EDIT,
                writable: Some(true),
                class_name: "composer".into(),
                auto_id: "box".into(),
                password: false,
                framework: CHROMIUM.into(),
                text: "hi there".into(),
                caret: 8,
                gone: false,
                offscreen: false,
            };
            Arc::new(Mutex::new(Self {
                window: 101,
                menu_open: false,
                escapes: 0,
                elements: vec![page, box_el],
                page: vec![1],
                focus: 1,
                focus_calls: Vec::new(),
                fail_focus_query: false,
            }))
        }

        fn add(&mut self, mut el: FakeEl) -> usize {
            el.id = self.elements.len();
            let id = el.id;
            self.elements.push(el);
            id
        }
    }

    struct FakeBackend(Arc<Mutex<FakeWorld>>);

    impl UiBackend for FakeBackend {
        type Element = usize;
        type Caret = (usize, usize);

        fn focused_element(&mut self) -> Result<usize> {
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            if world.fail_focus_query {
                return Err(Error::from_hresult(windows::core::HRESULT(-2147467259)));
            }
            Ok(world.focus)
        }

        fn focus_kind(&mut self, element: &usize) -> Result<Focus> {
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            let el = &world.elements[*element];
            if el.class_name.starts_with(JAVA_WINDOWS) {
                return Ok(Focus::Unknown);
            }
            if let Some(w) = el.writable {
                return Ok(if w { Focus::InABox } else { Focus::Elsewhere });
            }
            if el.kind == EDIT || el.kind == DOCUMENT {
                return Ok(Focus::InABox);
            }
            if el.kind == PANE && WEB_VIEW_HOSTS.contains(&el.class_name.as_str()) {
                return Ok(Focus::Unknown);
            }
            Ok(Focus::Elsewhere)
        }

        fn is_worth_going_back_to(&mut self, element: &usize) -> Result<bool> {
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            let el = &world.elements[*element];
            Ok(!el.password && (el.kind == EDIT || el.kind == DOCUMENT))
        }

        fn is_in_a_menu(&mut self, element: &usize) -> Result<bool> {
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            let el = &world.elements[*element];
            Ok(el.framework != CHROMIUM && el.kind == MENU_ITEM)
        }

        fn is_chromium(&mut self, element: &usize) -> Result<bool> {
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            Ok(world.elements[*element].framework == CHROMIUM)
        }

        fn looks_of(&mut self, element: &usize) -> Result<BoxLooks> {
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            let el = &world.elements[*element];
            Ok(BoxLooks { control_type: el.kind, class_name: el.class_name.clone(), automation_id: el.auto_id.clone() })
        }

        fn is_still_there(&mut self, element: &usize) -> bool {
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            !world.elements[*element].gone
        }

        fn can_take_focus(&mut self, element: &usize) -> Result<bool> {
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            Ok(!world.elements[*element].offscreen)
        }

        fn set_focus(&mut self, element: &usize) -> Result<()> {
            let mut world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            world.focus_calls.push(*element);
            world.focus = *element;
            if world.elements[*element].framework == CHROMIUM {
                world.elements[*element].caret = 0;
            }
            Ok(())
        }

        fn has_keyboard_focus(&mut self, element: &usize) -> Result<bool> {
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            Ok(world.focus == *element)
        }

        fn find_unique_like(&mut self, looks: &BoxLooks, _window: isize) -> Result<Option<usize>> {
            if looks.class_name.is_empty() && looks.automation_id.is_empty() {
                return Ok(None);
            }
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            let matches: Vec<usize> = world
                .page
                .iter()
                .copied()
                .filter(|&id| {
                    let el = &world.elements[id];
                    !el.gone
                        && !el.offscreen
                        && el.kind == looks.control_type
                        && el.class_name == looks.class_name
                        && el.auto_id == looks.automation_id
                })
                .collect();
            Ok((matches.len() == 1).then(|| matches[0]))
        }

        fn selection_of(&mut self, element: &usize) -> Result<Option<(usize, usize)>> {
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            Ok(Some((*element, world.elements[*element].caret)))
        }

        fn context_at(&mut self, caret: &(usize, usize), element: &usize) -> Result<Option<Caret>> {
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            let text = &world.elements[*element].text;
            let at = caret.1.min(text.len());
            Ok(Some(Caret::Text(CaretText {
                before: text[..at].into(),
                selected: String::new(),
                after: text[at..].into(),
            })))
        }

        fn end_of_text(&mut self, element: &usize) -> Result<Option<(usize, usize)>> {
            let world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            Ok(Some((*element, world.elements[*element].text.len())))
        }

        fn select_caret(&mut self, caret: &(usize, usize)) -> Result<()> {
            let mut world = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            world.elements[caret.0].caret = caret.1;
            Ok(())
        }
    }

    fn make_box(world: &Arc<Mutex<FakeWorld>>) -> LastTextBox {
        let wb = Arc::clone(world);
        let w1 = Arc::clone(world);
        let w2 = Arc::clone(world);
        let w3 = Arc::clone(world);
        LastTextBox::with_hooks(
            move || FakeBackend(wb),
            Box::new(move || w1.lock().unwrap().window),
            Box::new(move || {
                let mut w = w2.lock().unwrap();
                w.escapes += 1;
                w.menu_open = false;
            }),
            Box::new(move || w3.lock().unwrap().menu_open),
            Box::new(|_| ()),
        )
        .unwrap()
    }

    #[test]
    fn restores_focus_and_caret_after_stray_click_or_text_change() {
        let world = FakeWorld::new();
        let last = make_box(&world);
        world.lock().unwrap().elements[1].caret = 2;
        last.look(false);
        assert!(!last.go_back()); // sync barrier while still focused on box
        world.lock().unwrap().focus = 0; // clicked page beside box
        assert!(last.go_back());
        {
            let w = world.lock().unwrap();
            assert_eq!((w.focus, w.elements[1].caret), (1, 2));
        }

        // If box text changed meanwhile, caret moves to the end instead of stale offset.
        {
            let mut w = world.lock().unwrap();
            w.focus = 0;
            w.elements[1].text = "something else".into();
        }
        assert!(last.go_back());
        assert_eq!(world.lock().unwrap().elements[1].caret, "something else".len());
    }

    #[test]
    fn dismisses_open_menu_and_handles_replaced_or_ambiguous_chat_boxes() {
        let world = FakeWorld::new();
        let last = make_box(&world);
        last.look(false);
        assert!(!last.go_back());

        // Open menu is closed with Escape even while box keeps focus.
        world.lock().unwrap().menu_open = true;
        assert!(!last.go_back());
        assert_eq!(world.lock().unwrap().escapes, 1);

        // Replaced chat box with unique matching look gets focus + caret at end.
        {
            let mut w = world.lock().unwrap();
            w.elements[1].gone = true;
            w.focus = 0;
            let replacement = w.add(FakeEl {
                id: 0,
                kind: EDIT,
                writable: Some(true),
                class_name: "composer".into(),
                auto_id: "box".into(),
                password: false,
                framework: CHROMIUM.into(),
                text: "a draft".into(),
                caret: 0,
                gone: false,
                offscreen: false,
            });
            w.page = vec![replacement];
        }
        assert!(last.go_back());
        {
            let w = world.lock().unwrap();
            assert_eq!((w.focus, w.elements[w.focus].caret), (2, "a draft".len()));
        }

        // Ambiguous boxes: refuses to guess.
        {
            let mut w = world.lock().unwrap();
            w.elements[1].gone = true;
            w.focus = 0;
            let dup = w.add(FakeEl {
                id: 0,
                kind: EDIT,
                writable: Some(true),
                class_name: "composer".into(),
                auto_id: "box".into(),
                password: false,
                framework: CHROMIUM.into(),
                text: String::new(),
                caret: 0,
                gone: false,
                offscreen: false,
            });
            w.page.push(dup);
        }
        assert!(!last.go_back());
        assert_eq!(world.lock().unwrap().focus, 0);
    }

    #[test]
    fn refuses_password_boxes_other_windows_and_hanging_apps() {
        let world = FakeWorld::new();
        let last = make_box(&world);
        world.lock().unwrap().elements[1].password = true;
        last.look(false);
        world.lock().unwrap().focus = 0;
        assert!(!last.go_back());

        // Non-password box remembered on window 101, then window changes to 202.
        {
            let mut w = world.lock().unwrap();
            w.elements[1].password = false;
            w.focus = 1;
        }
        last.look(false);
        assert!(!last.go_back());
        {
            let mut w = world.lock().unwrap();
            w.window = 202;
            w.focus = 0;
        }
        assert!(!last.go_back());

        // UIA query error returns false cleanly instead of panicking.
        {
            let mut w = world.lock().unwrap();
            w.window = 101;
            w.fail_focus_query = true;
        }
        assert!(!last.go_back());
    }

    #[test]
    fn timed_out_go_back_skips_late_escape_and_focus_changes() {
        let world = FakeWorld::new();
        let (gate_tx, gate_rx) = mpsc::channel::<()>();
        let gate_rx = Arc::new(Mutex::new(Some(gate_rx)));
        let gate_for_sleep = Arc::clone(&gate_rx);
        let (alive, ended) = mpsc::channel::<()>();
        let world_win = Arc::clone(&world);
        let world_esc = Arc::clone(&world);
        let world_menu = Arc::clone(&world);
        let world_bg = Arc::clone(&world);
        let last = LastTextBox::with_hooks(
            move || FakeBackend(world_bg),
            Box::new(move || {
                let _ = &alive; // goes with the worker, once it has done all it was asked
                world_win.lock().unwrap().window
            }),
            Box::new(move || {
                let mut w = world_esc.lock().unwrap();
                w.escapes += 1;
                w.menu_open = false;
            }),
            Box::new(move || world_menu.lock().unwrap().menu_open),
            Box::new(move |_| {
                if let Some(rx) = gate_for_sleep.lock().unwrap().take() {
                    let _ = rx.recv_timeout(Duration::from_secs(5));
                }
            }),
        )
        .unwrap();

        // Remember the text box first.
        last.look(false);
        assert!(!last.go_back());

        // Block the worker inside a patient Look on an unknown Java element, while focus drifted and a menu opened.
        {
            let mut w = world.lock().unwrap();
            let java = w.add(FakeEl {
                id: 0,
                kind: PANE,
                writable: None,
                class_name: "SunAwtFrame".into(),
                auto_id: String::new(),
                password: false,
                framework: String::new(),
                text: String::new(),
                caret: 0,
                gone: false,
                offscreen: false,
            });
            w.focus = java;
            w.menu_open = true;
        }
        last.look(true);

        // Call go_back() while the worker is blocked: caller times out after LONGEST_WAIT (1s) and returns false.
        assert!(!last.go_back());
        // The focus is on no text box, a menu is open, and the worker gets to what it was asked too late.
        world.lock().unwrap().focus = 0;
        drop(last);
        let _ = gate_tx.send(());
        assert_eq!(ended.recv_timeout(Duration::from_secs(5)), Err(mpsc::RecvTimeoutError::Disconnected));

        let w = world.lock().unwrap();
        assert_eq!(w.escapes, 0, "timed-out go_back must not press Escape late after timeout");
        assert!(w.focus_calls.is_empty(), "timed-out go_back must not steal focus late: {:?}", w.focus_calls);
    }
}
