"""The languages of this Windows, for what Skryb picks before anybody has said which one they speak."""

import ctypes
import sys

_LONGEST_NAME = 85  # Windows' LOCALE_NAME_MAX_LENGTH


def windows_languages() -> set[str]:
    """The language Windows shows its own menus in, and the one of its region, as in "en" or "cs"."""
    if sys.platform != "win32":
        return set()
    kernel32 = ctypes.windll.kernel32
    menus, region = ctypes.create_unicode_buffer(_LONGEST_NAME), ctypes.create_unicode_buffer(_LONGEST_NAME)
    kernel32.LCIDToLocaleName(kernel32.GetUserDefaultUILanguage() & 0xFFFF, menus, _LONGEST_NAME, 0)
    kernel32.GetUserDefaultLocaleName(region, _LONGEST_NAME)
    return {name.value.split("-")[0] for name in (menus, region)}
