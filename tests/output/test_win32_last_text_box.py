"""A dictation goes back to the last text box when a stray click has taken the focus out of it.

The window in front is a few hand-made UI Automation elements that answer as Edge does: a page that has the focus as a
whole is a read-only document, and a box that gets the focus back has its caret at the start.
"""

from types import SimpleNamespace

import pytest

from skryb.output import win32_caret_context
from skryb.output.caret_context import CaretContext
from skryb.output.win32_last_text_box import BackInTheTextBox, LastTextBox
from tests.fakes.output import FakeTextOutputHandler

CHAT, OTHER_WINDOW = 101, 202
EDIT, DOCUMENT, PANE, MENU_ITEM, COMBO_BOX, MENU = 50004, 50030, 50033, 50011, 50003, 50009
TEXT, VALUE = "text", "value"


class Element:
    """One UI Automation element, with the text and the caret of a box as plain values."""

    CurrentIsEnabled = CurrentIsKeyboardFocusable = 1
    CurrentIsOffscreen = 0
    CurrentNativeWindowHandle = None

    def __init__(
        self, app: "App", kind: int, *, writable: bool | None = None, class_name: str = "", id_: str = "", password: bool = False,
        framework: str = "Chrome", text: str = "",
    ) -> None:
        self._app = app
        self.CurrentControlType, self.CurrentClassName, self.CurrentAutomationId = kind, class_name, id_
        self.CurrentFrameworkId, self.CurrentIsPassword = framework, password
        self.writable, self.text, self.caret = writable, text, len(text)
        self.gone = False

    @property
    def CurrentHasKeyboardFocus(self) -> bool:  # noqa: N802 (COM name)
        return self._app.focus is self

    def GetCurrentPattern(self, pattern: str) -> object:  # noqa: N802 (COM name)
        if pattern == VALUE and self.writable is not None:
            return SimpleNamespace(QueryInterface=lambda _: SimpleNamespace(CurrentIsReadOnly=not self.writable))
        return None

    def SetFocus(self) -> None:  # noqa: N802 (COM name)
        self._app.focused.append(self)
        self._app.focus = self
        if self.CurrentFrameworkId == "Chrome":
            self.caret = 0

    def __getattribute__(self, name: str) -> object:
        if name.startswith("Current") and object.__getattribute__(self, "__dict__").get("gone"):
            raise OSError("UIA_E_ELEMENTNOTAVAILABLE")
        return object.__getattribute__(self, name)


class Caret:
    def __init__(self, box: Element, at: int) -> None:
        self.box, self.at = box, at

    def Select(self) -> None:  # noqa: N802 (COM name)
        self.box.caret = self.at


class App:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.window, self.menu_open, self.escapes = CHAT, False, 0
        self.focused: list[Element] = []
        self.page = Element(self, DOCUMENT, writable=False, id_="RootWebArea")
        self.box = Element(self, EDIT, writable=True, class_name="composer", id_="box", text="hi there")
        self.on_the_page = [self.box]
        self.focus: Element = self.box
        uia = SimpleNamespace(
            UIA_ValuePatternId=VALUE, UIA_TextPatternId=TEXT, IUIAutomationValuePattern=None, TreeScope_Descendants=4,
            UIA_EditControlTypeId=EDIT, UIA_DocumentControlTypeId=DOCUMENT, UIA_ComboBoxControlTypeId=COMBO_BOX,
            UIA_PaneControlTypeId=PANE, UIA_MenuControlTypeId=MENU, UIA_MenuItemControlTypeId=MENU_ITEM,
            UIA_ControlTypePropertyId="CurrentControlType", UIA_ClassNamePropertyId="CurrentClassName",
            UIA_AutomationIdPropertyId="CurrentAutomationId", UIA_HasKeyboardFocusPropertyId="CurrentHasKeyboardFocus",
        )
        monkeypatch.setattr(win32_caret_context, "_uia", lambda: uia)
        monkeypatch.setattr(win32_caret_context, "_automation", lambda: self)
        monkeypatch.setattr(win32_caret_context, "selection_of", lambda box: Caret(box, box.caret))
        monkeypatch.setattr(
            win32_caret_context, "context_at", lambda caret, box: CaretContext(box.text[:caret.at], "", box.text[caret.at:]),
        )
        monkeypatch.setattr(win32_caret_context, "end_of_the_text", lambda box: Caret(box, len(box.text)))
        self.last_box = LastTextBox(
            lambda: self.window, self._escape, menu_is_open=lambda: self.menu_open, sleep=lambda _seconds: None,
        )

    def GetFocusedElement(self) -> Element:  # noqa: N802 (COM name)
        return self.focus

    def CreatePropertyCondition(self, name: str, value: object) -> dict[str, object]:  # noqa: N802 (COM name)
        return {name: value}

    def CreateAndCondition(self, one: dict[str, object], other: dict[str, object]) -> dict[str, object]:  # noqa: N802
        return one | other

    def ElementFromHandle(self, _window: int) -> "App":  # noqa: N802 (COM name)
        return self

    def FindAll(self, _scope: int, wanted: dict[str, object]) -> SimpleNamespace:  # noqa: N802 (COM name)
        found = [one for one in self.on_the_page if all(getattr(one, name) == value for name, value in wanted.items())]
        return SimpleNamespace(Length=len(found), GetElement=found.__getitem__)

    def _escape(self) -> None:
        self.escapes += 1
        self.menu_open = False


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> App:
    return App(monkeypatch)


def test_after_a_click_beside_the_box_the_focus_goes_back_with_the_caret_where_it_was(app: App) -> None:
    app.box.caret = 2
    app.last_box.look()
    app.focus = app.page

    assert app.last_box.go_back() is True

    assert (app.focus, app.box.caret) == (app.box, 2)


def test_when_the_text_has_changed_meanwhile_the_caret_goes_behind_it(app: App) -> None:
    app.box.caret = 2
    app.last_box.look()
    app.focus, app.box.text = app.page, "something else"

    assert app.last_box.go_back() is True

    assert app.box.caret == len("something else")


def test_a_menu_that_the_page_draws_is_left_by_the_focus_alone(app: App) -> None:
    app.last_box.look()
    app.focus = Element(app, MENU_ITEM, class_name="reply")

    assert app.last_box.go_back() is True
    assert app.escapes == 0  # it closes the whole chat in WhatsApp


def test_a_menu_that_takes_the_keys_is_closed_even_when_the_box_still_has_the_focus(app: App) -> None:
    app.last_box.look()
    app.menu_open = True

    assert app.last_box.go_back() is False
    assert (app.escapes, app.focus, app.focused) == (1, app.box, [])


def test_the_box_of_another_chat_takes_the_place_of_the_one_that_is_gone(app: App) -> None:
    app.last_box.look()
    app.last_box.go_back()
    app.box.gone, app.focus = True, app.page
    new = Element(app, EDIT, writable=True, class_name="composer", id_="box", text="a draft")
    app.on_the_page = [new]

    assert app.last_box.go_back() is True

    assert (app.focus, new.caret) == (new, len("a draft"))


def test_among_several_boxes_like_the_one_that_is_gone_none_is_guessed(app: App) -> None:
    app.last_box.look()
    app.last_box.go_back()
    app.box.gone, app.focus = True, app.page
    app.on_the_page = [Element(app, EDIT, writable=True, class_name="composer", id_="box") for _ in range(2)]

    assert app.last_box.go_back() is False
    assert app.focus is app.page


@pytest.mark.parametrize("why", ["another box", "another window", "a password", "out of sight", "not described", "nothing seen yet"])
def test_the_focus_stays_where_it_is(app: App, why: str) -> None:
    if why == "a password":
        app.box.CurrentIsPassword = True
    if why != "nothing seen yet":
        app.last_box.look()
        app.last_box.go_back()
    app.focus = here = {
        "another box": Element(app, EDIT, writable=True, id_="search"),
        "not described": Element(app, PANE, class_name="Chrome_WidgetWin_1"),
    }.get(why, app.page)
    app.window = OTHER_WINDOW if why == "another window" else CHAT
    app.box.CurrentIsOffscreen = int(why == "out of sight")

    assert app.last_box.go_back() is False
    assert (app.focus, app.focused) == (here, [])


def test_an_app_that_fails_to_answer_gets_its_paste_as_always(app: App, monkeypatch: pytest.MonkeyPatch) -> None:
    app.last_box.look()

    def no_answer() -> None:
        raise OSError("the app hangs")

    monkeypatch.setattr(app, "GetFocusedElement", no_answer)

    assert app.last_box.go_back() is False


@pytest.mark.parametrize(("wanted", "moves", "read_again"), [(True, True, 1), (True, False, 0), (False, True, 0)])
def test_the_text_is_fitted_to_the_box_only_after_the_focus_is_back(wanted: bool, moves: bool, read_again: int) -> None:
    happened: list[str] = []
    box = SimpleNamespace(go_back=lambda: happened.append("back") or moves)
    typed = FakeTextOutputHandler()

    BackInTheTextBox(typed, box, wanted=lambda: wanted, on_moved=lambda: happened.append("forget")).output("On my way.")

    assert happened.count("forget") == read_again
    assert typed.outputs == ["On my way."]
