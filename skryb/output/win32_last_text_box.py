"""Puts the keyboard focus back into the text box the person was last in, before a dictation is pasted.

A click beside the chat box, or a right-click menu, leaves no text box with the focus. A web page then has it
as a whole, and takes a paste without a word and without the text. ``LastTextBox`` notes the box while a
dictation is on its way, and goes back to it if the focus has left it by the time the text is there.
"""

import functools
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Any

from skryb.output import win32_caret_context as reader
from skryb.output.caret_context import CaretContext
from skryb.output.handler import TextOutputHandler
from skryb.output.win32_edit_control_context import menu_is_open

_logger = logging.getLogger(__name__)

# A dictation never waits longer than this for its box, and nothing is touched any more after it.
_LONGEST_WAIT_SECONDS = 1.0
_LOOK_AGAIN_SECONDS = 0.02
_SETTLES_WITHIN_SECONDS = 0.3
_WAITS_FOR_A_DESCRIPTION = (0.1, 0.2, 0.3)
_WINDOWS_REMEMBERED = 16
_BROWSERS_OWN_CLASS = "View"


class Focus(Enum):
    IN_A_BOX = "in a text box"
    ELSEWHERE = "not in a text box"
    # An app that doesn't describe itself. The paste goes ahead there as it always did.
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class _Box:
    element: reader._Element
    # Its kind, class and id, by which to know the one a chat app puts in its place for the next chat.
    looks: tuple[int, str, str]
    # Where the caret was, and the text around it. A page puts it at the start of a box that gets the focus back.
    caret: reader._TextRange | None = None
    around: CaretContext | None = None


class LastTextBox:
    """The text box last seen with the focus, for each window.

    UI Automation's elements belong to the thread that asked for them, so one thread does all of the asking.
    """

    def __init__(
        self,
        window: Callable[[], int],
        close_menu: Callable[[], None],
        *,
        menu_is_open: Callable[[], bool] = menu_is_open,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._window = window
        self._close_menu = close_menu
        self._menu_is_open = menu_is_open
        self._clock = clock
        self._sleep = sleep
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="last-text-box")
        self._boxes: dict[int, _Box] = {}

    def look(self, *, patiently: bool = False) -> None:
        """Note the box that has the focus now, on its own thread.

        A browser describes its page only from the first question on, so *patiently* asks a few times.
        """
        self._thread.submit(self._quietly, self._note_a_described_box if patiently else self._note_the_box)

    def go_back(self) -> bool:
        """Give the focus back to the last box of the window in front, if it is in none. Whether it moved."""
        give_up_at = self._clock() + _LONGEST_WAIT_SECONDS
        going = self._thread.submit(self._quietly, lambda: self._return(give_up_at))
        try:
            return bool(going.result(timeout=_LONGEST_WAIT_SECONDS))
        except TimeoutError:
            going.cancel()
            _logger.debug("The app in front took too long to say where the focus is.")
            return False

    def _quietly(self, action: Callable[[], object]) -> object:
        try:
            return action()
        except Exception:
            reader._reset_automation()
            _logger.debug("Looking for the text box failed.", exc_info=True)
            return None

    def _note_a_described_box(self) -> None:
        for wait in _WAITS_FOR_A_DESCRIPTION:
            if self._note_the_box() is not Focus.UNKNOWN:
                return
            self._sleep(wait)

    def _note_the_box(self) -> Focus:
        window = self._window()
        element, focus = _focus_now()
        if focus is Focus.IN_A_BOX and _is_worth_going_back_to(element):
            self._boxes.pop(window, None)
            self._boxes[window] = _Box(element, _looks_of(element), *_caret_in(element))
            while len(self._boxes) > _WINDOWS_REMEMBERED:
                del self._boxes[next(iter(self._boxes))]
        return focus

    def _return(self, give_up_at: float) -> bool:
        if self._menu_is_open():
            # It would take the paste keys for itself.
            self._close_menu()
            self._until(lambda: not self._menu_is_open(), give_up_at)
        window = self._window()
        box = self._boxes.get(window)
        if box is None:
            return False
        element, focus = _focus_now()
        if focus is not Focus.ELSEWHERE:
            return False
        if _is_in_a_menu(element):
            self._close_menu()
            if self._until(lambda: _focus_now()[1] is Focus.IN_A_BOX, give_up_at):
                return True
        box = box if _is_still_there(box.element) else _the_only_one_like(box, window)
        if box is None or not _can_take_the_focus(box.element) or self._clock() > give_up_at or self._window() != window:
            return False
        box.element.SetFocus()
        if not self._until(lambda: bool(box.element.CurrentHasKeyboardFocus), give_up_at):
            _logger.debug("The last text box didn't take the focus back.")
            return False
        if caret := _place_of_the_caret(box):
            caret.Select()
            # A browser tells of it a moment later. Until then the text would be fitted to the old place.
            there = reader.context_at(caret, box.element)
            self._until(lambda: reader.context_at(reader.selection_of(box.element), box.element) == there, give_up_at)
        _logger.info("The focus had left the text box; it is back there for this dictation.")
        return True

    def _until(self, is_so: Callable[[], bool], give_up_at: float) -> bool:
        end = min(give_up_at, self._clock() + _SETTLES_WITHIN_SECONDS)
        while not (so := is_so()) and self._clock() < end:
            self._sleep(_LOOK_AGAIN_SECONDS)
        return so


class BackInTheTextBox(TextOutputHandler):
    """Goes back to the last text box before *inner* reads what stands around the caret there."""

    def __init__(
        self, inner: TextOutputHandler, box: LastTextBox, *, wanted: Callable[[], bool], on_moved: Callable[[], None],
    ) -> None:
        self._inner = inner
        self._box = box
        self._wanted = wanted
        self._on_moved = on_moved

    def output(self, text: str) -> None:
        if self._wanted() and self._box.go_back():
            self._on_moved()
        self._inner.output(text)


def _focus_now() -> tuple[reader._Element, Focus]:
    element = reader._focused_element(reader._automation())
    return element, _focus_on(element)


def _focus_on(element: reader._Element) -> Focus:
    """Stricter than ``focused_element_takes_text``: a page as a whole, or its menu, is no text box."""
    uia = reader._uia()
    kind = element.CurrentControlType
    if (element.CurrentClassName or "").startswith(reader._JAVA_WINDOW_CLASSES):
        return Focus.UNKNOWN
    value: Any = element.GetCurrentPattern(uia.UIA_ValuePatternId)
    if value:
        read_only = value.QueryInterface(uia.IUIAutomationValuePattern).CurrentIsReadOnly
        return Focus.ELSEWHERE if read_only else Focus.IN_A_BOX
    if kind in (uia.UIA_EditControlTypeId, uia.UIA_DocumentControlTypeId):
        return Focus.IN_A_BOX
    if element.GetCurrentPattern(uia.UIA_TextPatternId):
        return Focus.IN_A_BOX
    if reader._is_blank_web_view(element) and not _is_part_of_a_page(element):
        return Focus.UNKNOWN
    return Focus.ELSEWHERE


def _is_part_of_a_page(element: reader._Element) -> bool:
    """And not the browser around it, which has the focus while it hasn't described the page yet."""
    return not element.CurrentNativeWindowHandle and element.CurrentClassName not in (
        _BROWSERS_OWN_CLASS, *reader._WEB_VIEW_HOST_CLASSES,
    )


def _is_worth_going_back_to(element: reader._Element) -> bool:
    uia = reader._uia()
    return not element.CurrentIsPassword and element.CurrentControlType in (
        uia.UIA_EditControlTypeId, uia.UIA_DocumentControlTypeId, uia.UIA_ComboBoxControlTypeId,
    )


def _is_in_a_menu(element: reader._Element) -> bool:
    """In a menu of the app's own. One that a page draws goes by itself, and Escape can close the chat behind it."""
    uia = reader._uia()
    return element.CurrentFrameworkId != reader._CHROMIUM_FRAMEWORK and element.CurrentControlType in (
        uia.UIA_MenuControlTypeId, uia.UIA_MenuItemControlTypeId,
    )


def _looks_of(element: reader._Element) -> tuple[int, str, str]:
    return element.CurrentControlType, element.CurrentClassName or "", element.CurrentAutomationId or ""


def _is_still_there(element: reader._Element) -> bool:
    try:
        return element.CurrentControlType != 0
    except Exception:  # noqa: BLE001 - whatever COM says about it, it can't be asked any more
        return False


def _the_only_one_like(gone: _Box, window: int) -> _Box | None:
    """The box that took the place of the one that is *gone*, unless the window has several like it."""
    if not any(gone.looks[1:]):
        return None
    uia, automation = reader._uia(), reader._automation()
    properties = uia.UIA_ControlTypePropertyId, uia.UIA_ClassNamePropertyId, uia.UIA_AutomationIdPropertyId
    alike = functools.reduce(
        automation.CreateAndCondition,
        (automation.CreatePropertyCondition(*one) for one in zip(properties, gone.looks, strict=True)),
    )
    found = automation.ElementFromHandle(window).FindAll(uia.TreeScope_Descendants, alike)
    usable = [one for one in (found.GetElement(at) for at in range(found.Length)) if _can_take_the_focus(one)]
    return _Box(usable[0], gone.looks) if len(usable) == 1 else None


def _can_take_the_focus(element: reader._Element) -> bool:
    return bool(element.CurrentIsEnabled and element.CurrentIsKeyboardFocusable and not element.CurrentIsOffscreen)


def _caret_in(element: reader._Element) -> tuple[reader._TextRange | None, CaretContext | None]:
    selection = reader.selection_of(element)
    return (None, None) if selection is None else (selection, reader.context_at(selection, element))


def _place_of_the_caret(box: _Box) -> reader._TextRange | None:
    """Where the caret has to go: where it was if the text there is still the same, or else behind the text.

    ``None`` where the app has put it back itself. A page never does for a box of its own making, and may say so too early.
    """
    if box.element.CurrentFrameworkId != reader._CHROMIUM_FRAMEWORK and _caret_in(box.element)[1] == box.around:
        return None
    if box.caret is not None and reader.context_at(box.caret, box.element) == box.around:
        return box.caret
    return reader.end_of_the_text(box.element)
