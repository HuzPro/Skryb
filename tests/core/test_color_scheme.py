import ctypes
import sys
from types import SimpleNamespace

import pytest

from skryb.core.color_scheme import ContrastColours, animation_effects_on, contrast_colours

_GET_HIGH_CONTRAST = 0x0042
_GET_CLIENT_AREA_ANIMATION = 0x1042
_ON = 0x0001
# What Windows also sets while contrast themes are off: one is available, and its shortcut works.
_AVAILABLE_AND_SHORTCUT = 0x0002 | 0x0004
# Windows' "Desert", as GetSysColor gives it: blue, green, red.
_DESERT = {5: 0xEFFAFF, 8: 0x3D3D3D, 13: 0x093990, 14: 0xE3F5FF}


def _windows_with(monkeypatch: pytest.MonkeyPatch, contrast_flags: int = 0, animations: bool = True) -> None:
    def system_parameters_info(question: int, size: int, answer, _update: int) -> int:
        if question == _GET_HIGH_CONTRAST:
            assert size == answer._obj.cbSize == ctypes.sizeof(answer._obj)
            answer._obj.dwFlags = contrast_flags
            return 1
        assert (question, size) == (_GET_CLIENT_AREA_ANIMATION, 0)
        answer._obj.value = animations
        return 1

    user32 = SimpleNamespace(SystemParametersInfoW=system_parameters_info, GetSysColor=_DESERT.__getitem__)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=user32), raising=False)


def test_a_contrast_theme_gives_its_own_colours_red_first(monkeypatch) -> None:
    _windows_with(monkeypatch, contrast_flags=_ON | _AVAILABLE_AND_SHORTCUT)

    assert contrast_colours() == ContrastColours(
        window=(255, 250, 239), text=(61, 61, 61), highlight=(144, 57, 9), highlight_text=(255, 245, 227),
    )


def test_without_a_contrast_theme_there_are_no_contrast_colours(monkeypatch) -> None:
    _windows_with(monkeypatch, contrast_flags=_AVAILABLE_AND_SHORTCUT)

    assert contrast_colours() is None


@pytest.mark.parametrize("switch", [True, False])
def test_animation_effects_are_on_or_off_as_windows_says(monkeypatch, switch) -> None:
    _windows_with(monkeypatch, animations=switch)

    assert animation_effects_on() is switch


def _refuses(*_arguments: object) -> int:
    return 0


@pytest.mark.parametrize("windll", [SimpleNamespace(), SimpleNamespace(user32=SimpleNamespace(SystemParametersInfoW=_refuses))])
def test_a_windows_that_cannot_say_has_no_contrast_theme_and_moves_as_usual(monkeypatch, windll) -> None:
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)

    assert contrast_colours() is None
    assert animation_effects_on() is True


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows itself")
def test_windows_itself_answers_both_questions() -> None:
    colours = contrast_colours()

    assert colours is None or all(0 <= channel <= 255 for colour in colours for channel in colour)
    assert animation_effects_on() in (True, False)
