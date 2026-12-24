"""Which languages Windows is set to, for what Skryb picks before anybody has said which one they speak."""

import ctypes
import sys

import pytest

from skryb.core.win32_languages import windows_languages


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows")
@pytest.mark.parametrize(("menus", "region", "languages"), [
    (0x0405, "cs-CZ", {"cs"}),
    (0x0409, "sv-SE", {"en", "sv"}),
    (0x0464, "fil-PH", {"fil"}),  # Filipino, whose first two letters are Finnish
    (0x0C1A, "sr-Latn-RS", {"sr"}),
    (0x0409, "", {"en", ""}),
])
def test_the_language_of_windows_menus_counts_and_so_does_that_of_its_region(
    monkeypatch: pytest.MonkeyPatch, menus: int, region: str, languages: set[str],
) -> None:
    monkeypatch.setattr(ctypes.windll.kernel32, "GetUserDefaultUILanguage", lambda: menus)
    monkeypatch.setattr(ctypes.windll.kernel32, "GetUserDefaultLocaleName", lambda name, _length: setattr(name, "value", region))

    assert windows_languages() == languages


def test_this_pc_has_an_answer_on_windows_and_none_anywhere_else() -> None:
    assert bool(windows_languages()) is (sys.platform == "win32")
