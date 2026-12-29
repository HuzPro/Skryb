"""Read the text around the caret in the focused window via UI Automation.

Read-only throughout: no window is activated and no input is injected, so
asking for the context can never disturb what the user is typing into.
"""

import logging
import threading
from functools import cache
from types import ModuleType
from typing import Protocol

from skryb.output.caret_context import (
    CONTEXT_CHARS,
    NO_CONTEXT,
    PASSWORD_BOX,
    SELECTION_OUTSIDE_FIELD,
    CaretContext,
    caret_log_line,
)
from skryb.output.win32_edit_control_context import (
    has_child_window_of_class,
    foreground_has_caret,
    read_edit_control_context,
)


_logger = logging.getLogger(__name__)

# IUIAutomationTextRange.GetText takes a maximum length, where -1 means
# "the whole range".
_ALL_TEXT = -1

# CUIAutomation8, the class that also serves pre-Windows-8 clients.
_AUTOMATION_CLSID = "{E22AD333-B25F-460C-83D0-0581107395C9}"
# Windows' own limit is twenty seconds a question, which is how long a frozen app would hold up the
# dictation. An app that is well answers in about ten milliseconds.
_ANSWER_LIMIT_MILLISECONDS = 500

# Chromium, Electron and WebView2 build a page's accessibility tree lazily,
# so until it exists the focus reads as a blank pane of the browser around
# the page, or of the window hosting it (WhatsApp's composer reads as its
# WinUI content bridge). That means "cannot tell", not "no text field".
_CHROMIUM_FRAMEWORK = "Chrome"
_WEB_VIEW_HOST_CLASSES = frozenset({
    "Chrome_WidgetWin_0",
    "Chrome_WidgetWin_1",
    "Chrome_RenderWidgetHostHWND",
    "Microsoft.UI.Xaml.Controls.WebView2",
})
# How the names of Java's windows start: SunAwtFrame, SunAwtDialog.
_JAVA_WINDOW_CLASSES = "SunAwt"


class _TextRange(Protocol):
    def Clone(self) -> "_TextRange": ...  # noqa: N802 (COM name)
    def CompareEndpoints(  # noqa: N802 (COM name)
        self, endpoint: int, target: "_TextRange", target_endpoint: int,
    ) -> int: ...
    def ExpandToEnclosingUnit(self, unit: int) -> None: ...
    def GetText(self, max_length: int) -> str: ...  # noqa: N802 (COM name)
    def MoveEndpointByRange(  # noqa: N802 (COM name)
        self, endpoint: int, target: "_TextRange", target_endpoint: int,
    ) -> None: ...
    def MoveEndpointByUnit(  # noqa: N802 (COM name)
        self, endpoint: int, unit: int, count: int,
    ) -> int: ...
    def Select(self) -> None: ...  # noqa: N802 (COM name)


class _TextRangeArray(Protocol):
    @property
    def Length(self) -> int: ...  # noqa: N802 (COM name)
    def GetElement(self, index: int) -> _TextRange: ...  # noqa: N802 (COM name)


class _TextPattern(Protocol):
    @property
    def DocumentRange(self) -> _TextRange: ...  # noqa: N802 (COM name)
    def GetSelection(self) -> _TextRangeArray: ...  # noqa: N802 (COM name)


class _PatternHandle(Protocol):
    """What ``GetCurrentPattern`` hands back: an IUnknown to narrow."""

    def QueryInterface(self, interface: object) -> _TextPattern: ...  # noqa: N802 (COM name)


class _Element(Protocol):
    @property
    def CurrentIsPassword(self) -> int: ...  # noqa: N802 (COM name)
    @property
    def CurrentControlType(self) -> int: ...  # noqa: N802 (COM name)
    @property
    def CurrentClassName(self) -> str: ...  # noqa: N802 (COM name)
    @property
    def CurrentAutomationId(self) -> str: ...  # noqa: N802 (COM name)
    @property
    def CurrentFrameworkId(self) -> str: ...  # noqa: N802 (COM name)
    @property
    def CurrentNativeWindowHandle(self) -> int | None: ...  # noqa: N802 (COM name)
    @property
    def CurrentHasKeyboardFocus(self) -> int: ...  # noqa: N802 (COM name)
    @property
    def CurrentIsKeyboardFocusable(self) -> int: ...  # noqa: N802 (COM name)
    @property
    def CurrentIsEnabled(self) -> int: ...  # noqa: N802 (COM name)
    @property
    def CurrentIsOffscreen(self) -> int: ...  # noqa: N802 (COM name)
    def SetFocus(self) -> None: ...  # noqa: N802 (COM name)
    def GetCurrentPattern(  # noqa: N802 (COM name)
        self, pattern_id: int,
    ) -> _PatternHandle: ...
    def FindFirst(self, scope: int, condition: object) -> "_Element | None": ...  # noqa: N802 (COM name)
    def FindAll(self, scope: int, condition: object) -> "_ElementArray": ...  # noqa: N802 (COM name)


class _ElementArray(Protocol):
    @property
    def Length(self) -> int: ...  # noqa: N802 (COM name)
    def GetElement(self, index: int) -> _Element: ...  # noqa: N802 (COM name)


class _Automation(Protocol):
    def GetFocusedElement(self) -> _Element: ...  # noqa: N802 (COM name)
    def ElementFromHandle(self, hwnd: int) -> _Element: ...  # noqa: N802 (COM name)
    def CreatePropertyCondition(self, property_id: int, value: object) -> object: ...  # noqa: N802 (COM name)
    def CreateAndCondition(self, one: object, other: object) -> object: ...  # noqa: N802 (COM name)


def read_caret_context() -> CaretContext:
    """Text around the caret in the focused control, or ``NO_CONTEXT``.

    Never raises. UI Automation answers first because it reaches every modern
    framework. A WinForms ``TextBox`` publishes no text pattern, so the
    edit-control reader picks up what UI Automation cannot see.
    """
    context = read_ui_automation_context()
    if context != NO_CONTEXT or context is PASSWORD_BOX:
        return context
    fallback = read_edit_control_context()
    # Kept as it is, so the caller can tell why nothing was read.
    return fallback if fallback != NO_CONTEXT or fallback is PASSWORD_BOX else context


def read_ui_automation_context() -> CaretContext:
    """The UI Automation half of the reading on its own, or ``NO_CONTEXT``.

    Never raises. A window with no text pattern, a control that reports no
    selection, a COM failure and a missing UIAutomationCore.dll all read as
    "no context", which callers treat as ordinary data.
    """
    try:
        return _context_from(_automation())
    except Exception:
        _reset_automation()
        _logger.debug("Reading the caret context failed.", exc_info=True)
        return NO_CONTEXT


def text_field_focused(*, in_skryb: bool = False) -> bool:
    """Whether the keyboard focus is somewhere text can be pasted. Never raises.

    A system caret answers first and cheaply. Otherwise UI Automation is
    asked what the focused element is. When neither can answer, the paste
    goes ahead as it always did: an unreadable app must not lose dictation.
    *in_skryb* says that Skryb's own window is in front.
    """
    try:
        if foreground_has_caret():
            return True
    except OSError:
        _logger.debug("The foreground thread has no GUI state to read.")
    try:
        return focused_element_takes_text(in_skryb=in_skryb)
    except Exception:
        _reset_automation()
        _logger.debug("UI Automation could not describe the focus.", exc_info=True)
        return True


def focused_element_takes_text(*, in_skryb: bool = False) -> bool:
    """Whether the focused element is an edit field or document, or holds a value.

    Any other program's document may be one to write in. The one in Skryb's
    window is only the page, which has the focus until a box is clicked.

    A blank web view pane with no focused element found inside counts as
    one too: the page inside is not described yet. So does a Java window,
    which never describes what is inside: PyCharm's editor reads as the
    window around it. Raises when UI Automation cannot answer.
    """
    uia = _uia()
    element = _focused_element(_automation())
    if in_skryb and not _is_blank_web_view(element):
        _logger.debug("The focus in Skryb's own window (%s).", _described(element))
        return element.CurrentControlType in (uia.UIA_EditControlTypeId, uia.UIA_SpinnerControlTypeId)
    if element.CurrentControlType in (
        uia.UIA_EditControlTypeId, uia.UIA_DocumentControlTypeId,
    ):
        return True
    if any(
        element.GetCurrentPattern(pattern)
        for pattern in (uia.UIA_TextPatternId, uia.UIA_ValuePatternId)
    ):
        return True
    if _is_blank_web_view(element):
        _logger.debug("The focus is a web view not described yet (%s).", _described(element))
        return True
    if (element.CurrentClassName or "").startswith(_JAVA_WINDOW_CLASSES):
        _logger.debug("The focus is somewhere in a Java window (%s).", _described(element))
        return True
    _logger.debug("The focus takes no text (%s).", _described(element))
    return False


def _focused_element(automation: "_Automation") -> "_Element":
    """The focused element, looking inside a web view that reports only itself.

    WhatsApp's composer often reads as the WinUI bridge around its WebView2,
    while the page inside still marks the composer as the one with the focus.
    """
    element = automation.GetFocusedElement()
    if not _is_blank_web_view(element):
        return element
    uia = _uia()
    inner = element.FindFirst(
        uia.TreeScope_Descendants,
        automation.CreatePropertyCondition(uia.UIA_HasKeyboardFocusPropertyId, True),
    )
    if not inner:
        return element
    _logger.debug(
        "The focus reads as %s; using the focused element inside it (%s).",
        _described(element), _described(inner),
    )
    return inner


def _described(element: "_Element") -> str:
    return (
        f"control type {element.CurrentControlType}, class {element.CurrentClassName!r},"
        f" framework {element.CurrentFrameworkId!r}"
    )


def _is_blank_web_view(element: "_Element") -> bool:
    return element.CurrentControlType == _uia().UIA_PaneControlTypeId and _is_web_view(element)


def _is_web_view(element: "_Element") -> bool:
    if (
        element.CurrentFrameworkId == _CHROMIUM_FRAMEWORK
        or element.CurrentClassName in _WEB_VIEW_HOST_CLASSES
    ):
        return True
    hwnd = element.CurrentNativeWindowHandle
    return bool(hwnd) and has_child_window_of_class(int(hwnd), _WEB_VIEW_HOST_CLASSES)


def caret_context_of_hwnd(hwnd: int) -> CaretContext:
    """Same reading, aimed at one window handle instead of the focused one.

    Lets the field probe exercise the range walk against a control that was
    never given the keyboard focus.
    """
    try:
        return _context_of(_automation().ElementFromHandle(hwnd))
    except Exception:
        _reset_automation()
        _logger.debug("Reading the caret context of %s failed.", hwnd, exc_info=True)
        return NO_CONTEXT


def _context_from(automation: _Automation) -> CaretContext:
    return _context_of(_focused_element(automation))


def _context_of(element: _Element) -> CaretContext:
    if element.CurrentIsPassword:
        _logger.debug("No caret context: the focused element is a password field.")
        return PASSWORD_BOX
    pattern = _text_pattern_of(element)
    if pattern is None:
        _logger.debug("No caret context: the focused element has no text pattern.")
        return NO_CONTEXT
    ranges = pattern.GetSelection()
    if ranges.Length == 0:
        _logger.debug("No caret context: the text pattern reports no selection.")
        return NO_CONTEXT
    document = pattern.DocumentRange
    selection = _part_inside(ranges.GetElement(0), document)
    if selection is None:
        return SELECTION_OUTSIDE_FIELD
    context = _context_around(selection, document)
    _logger.debug("Caret context: %s", caret_log_line(context))
    return context


def selection_of(element: _Element) -> _TextRange | None:
    """What is selected in *element*, or its bare caret; ``None`` when it names neither."""
    pattern = _text_pattern_of(element)
    ranges = pattern.GetSelection() if pattern is not None else None
    if pattern is None or ranges is None or ranges.Length == 0:
        return None
    return _part_inside(ranges.GetElement(0), pattern.DocumentRange)


def context_at(selection: _TextRange | None, element: _Element) -> CaretContext | None:
    """The text of *element* around *selection*, wherever its caret is now."""
    pattern = _text_pattern_of(element)
    return None if selection is None or pattern is None else _context_around(selection, pattern.DocumentRange)


def end_of_the_text(element: _Element) -> _TextRange | None:
    pattern = _text_pattern_of(element)
    return None if pattern is None else _end_of(pattern.DocumentRange)


def _text_pattern_of(element: _Element) -> _TextPattern | None:
    uia = _uia()
    handle = element.GetCurrentPattern(uia.UIA_TextPatternId)
    return handle.QueryInterface(uia.IUIAutomationTextPattern) if handle else None


def _part_inside(selection: _TextRange, document: _TextRange) -> _TextRange | None:
    if _rests_at_the_end_of(selection, document):
        _logger.debug("The caret reads as just past the field's end; reading it as the end of the field.")
        return _end_of(document)
    if _lies_within(selection, document):
        return selection
    if _overlaps(selection, document):
        _logger.debug("The selection runs past the field's edge; reading the part inside it.")
        return _clamped_to(selection, document)
    _logger.debug("No caret context: the selection lies outside the field (%s).", _edges_described(selection, document))
    return None


def _context_around(selection: _TextRange, document: _TextRange) -> CaretContext:
    return CaretContext(
        before=_text_before(selection, document),
        selected=selection.GetText(_ALL_TEXT),
        after=_adjacent_text(selection, document, _uia().TextPatternRangeEndpoint_End),
    )


def _lies_within(selection: _TextRange, document: _TextRange) -> bool:
    """Whether the selection is the control's own, not the page's elsewhere.

    Chromium answers ``GetSelection`` on any text pattern with the page-wide
    selection, so an unfocused box reports a caret that sits outside it.
    """
    uia = _uia()
    start = uia.TextPatternRangeEndpoint_Start
    end = uia.TextPatternRangeEndpoint_End
    return (
        selection.CompareEndpoints(start, document, start) >= 0
        and selection.CompareEndpoints(end, document, end) <= 0
    )


def _rests_at_the_end_of(selection: _TextRange, document: _TextRange) -> bool:
    """Whether a bare caret past the field has no text between the field and itself.

    With the caret at the end of the last line of a ProseMirror composer,
    Chromium reports it one position after the document range, yet not one
    character lies between the two. That is the end of the field, the
    commonest place to dictate from, and not a caret elsewhere on the page.
    """
    uia = _uia()
    start = uia.TextPatternRangeEndpoint_Start
    end = uia.TextPatternRangeEndpoint_End
    if selection.CompareEndpoints(start, document, end) <= 0 or selection.GetText(_ALL_TEXT):
        return False
    gap = _end_of(document)
    gap.MoveEndpointByRange(end, selection, start)
    return not gap.GetText(_ALL_TEXT)


def _end_of(document: _TextRange) -> _TextRange:
    """A bare caret at the end of the field's own range."""
    uia = _uia()
    caret = document.Clone()
    caret.MoveEndpointByRange(
        uia.TextPatternRangeEndpoint_Start, document, uia.TextPatternRangeEndpoint_End,
    )
    return caret


def _overlaps(selection: _TextRange, document: _TextRange) -> bool:
    """Whether some selected text lies inside the field.

    A selection that starts inside the field and runs past its end (or the
    other way round) is still the user's selection in this field: the
    trailing space after a full stop, or a line break the provider counts
    outside the field, can carry its edge over. A bare caret elsewhere on
    the page never overlaps.
    """
    uia = _uia()
    start = uia.TextPatternRangeEndpoint_Start
    end = uia.TextPatternRangeEndpoint_End
    return (
        selection.CompareEndpoints(start, document, end) < 0
        and selection.CompareEndpoints(end, document, start) > 0
    )


def _edges_described(selection: _TextRange, document: _TextRange) -> str:
    """Where the selection's edges sit against the field's, for the log."""
    uia = _uia()
    start = uia.TextPatternRangeEndpoint_Start
    end = uia.TextPatternRangeEndpoint_End
    return (
        f"start vs field start {selection.CompareEndpoints(start, document, start)}, "
        f"end vs field end {selection.CompareEndpoints(end, document, end)}, "
        f"{len(selection.GetText(_ALL_TEXT))} characters selected"
    )


def _clamped_to(selection: _TextRange, document: _TextRange) -> _TextRange:
    uia = _uia()
    clamped = selection.Clone()
    _clamp_to_document(clamped, uia.TextPatternRangeEndpoint_Start, document)
    _clamp_to_document(clamped, uia.TextPatternRangeEndpoint_End, document)
    return clamped


def _text_before(selection: _TextRange, document: _TextRange) -> str:
    """The text before the selection, ending with a line break when it starts an empty line.

    Chromium puts no character between two paragraphs, so on the empty
    paragraph Enter makes in ProseMirror, Lexical, Quill or CodeMirror the
    previous paragraph reads as if the caret followed it on the same line.
    """
    before = _adjacent_text(selection, document, _uia().TextPatternRangeEndpoint_Start)
    if before and before[-1] not in "\r\n" and _starts_an_empty_line(selection):
        return (before + "\n")[-CONTEXT_CHARS:]
    return before


def _starts_an_empty_line(selection: _TextRange) -> bool:
    """Whether the selection starts a line holding nothing but its line break.

    Chromium's paragraph unit folds an empty paragraph into the one before
    it, so only the line unit tells. Asking for the line break rules out the
    start of a soft-wrapped line, which holds words, and a caret at the end
    of the text that the provider cannot expand, which holds nothing. A
    provider that cannot tell lines at all keeps the reading it gave.
    """
    try:
        return _line_at_the_caret_is_empty(selection)
    except Exception:
        _logger.debug("The provider could not say which line the caret is on.", exc_info=True)
        return False


def _line_at_the_caret_is_empty(selection: _TextRange) -> bool:
    uia = _uia()
    start = uia.TextPatternRangeEndpoint_Start
    line = selection.Clone()
    line.MoveEndpointByRange(uia.TextPatternRangeEndpoint_End, selection, start)
    line.ExpandToEnclosingUnit(uia.TextUnit_Line)
    return (
        line.CompareEndpoints(start, selection, start) == 0
        and line.GetText(_ALL_TEXT) in ("\n", "\r", "\r\n")
    )


def _adjacent_text(selection: _TextRange, document: _TextRange, edge: int) -> str:
    """The text just outside ``edge`` of the selection, ``CONTEXT_CHARS`` wide.

    Reads backwards from the start of the selection and forwards from its
    end, stopping at the edge of ``document``.
    """
    uia = _uia()
    reads_backwards = edge == uia.TextPatternRangeEndpoint_Start
    opposite_edge = (
        uia.TextPatternRangeEndpoint_End
        if reads_backwards
        else uia.TextPatternRangeEndpoint_Start
    )
    adjacent = selection.Clone()
    adjacent.MoveEndpointByRange(opposite_edge, selection, edge)
    adjacent.MoveEndpointByUnit(
        edge,
        uia.TextUnit_Character,
        -CONTEXT_CHARS if reads_backwards else CONTEXT_CHARS,
    )
    _clamp_to_document(adjacent, edge, document)
    return adjacent.GetText(_ALL_TEXT)


def _clamp_to_document(adjacent: _TextRange, edge: int, document: _TextRange) -> None:
    """Hold ``edge`` inside the text pattern's own document range.

    Chromium exposes one flat text tree per page, so a character walk out of
    an editable box keeps going, and the buttons and labels around a composer
    read as ordinary text. The pattern's document range is bounded to the
    control, and is the only boundary the provider offers.
    """
    uia = _uia()
    start = uia.TextPatternRangeEndpoint_Start
    end = uia.TextPatternRangeEndpoint_End
    if adjacent.CompareEndpoints(edge, document, start) < 0:
        adjacent.MoveEndpointByRange(edge, document, start)
    elif adjacent.CompareEndpoints(edge, document, end) > 0:
        adjacent.MoveEndpointByRange(edge, document, end)


_thread_automation = threading.local()


def _reset_automation() -> None:
    _thread_automation.client = None


def _automation() -> _Automation:
    """A per-thread UI Automation client, reused across calls on the same apartment thread."""
    cached = getattr(_thread_automation, "client", None)
    if cached is not None:
        return cached
    import comtypes
    import comtypes.client

    comtypes.CoInitializeEx()
    automation = comtypes.client.CreateObject(
        _AUTOMATION_CLSID, interface=_uia().IUIAutomation2,
    )
    automation.ConnectionTimeout = _ANSWER_LIMIT_MILLISECONDS
    automation.TransactionTimeout = _ANSWER_LIMIT_MILLISECONDS
    _thread_automation.client = automation
    return automation


@cache
def _uia() -> ModuleType:
    """The generated ``UIAutomationClient`` module.

    Imported lazily: ``GetModule`` writes the generated wrapper under
    ``comtypes/gen`` on first use and needs UIAutomationCore.dll, neither of
    which should be able to break importing this module.
    """
    import comtypes.client

    comtypes.client.GetModule("UIAutomationCore.dll")
    from comtypes.gen import UIAutomationClient

    return UIAutomationClient
