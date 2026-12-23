import ctypes
import ctypes.wintypes as wintypes
from enum import Enum
from typing import NamedTuple

Rgb = tuple[int, int, int]


class ColorScheme(Enum):
    LIGHT = "light"
    DARK = "dark"


class ContrastColours(NamedTuple):
    """The colours of a Windows contrast theme that Skryb's own drawing uses."""

    window: Rgb
    text: Rgb
    highlight: Rgb
    highlight_text: Rgb


# The taskbar and tray follow the system switch, not the apps one.
_SYSTEM_VALUE = "SystemUsesLightTheme"
# Windows like Settings and the pill follow the apps one.
_APPS_VALUE = "AppsUseLightTheme"
# Settings > Personalisation > Colours > Transparency effects.
_TRANSPARENCY_VALUE = "EnableTransparency"
_PERSONALIZE_KEY = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"

_SPI_GETHIGHCONTRAST = 0x0042
_SPI_GETCLIENTAREAANIMATION = 0x1042
_HCF_HIGHCONTRASTON = 0x0001
# COLOR_WINDOW, COLOR_WINDOWTEXT, COLOR_HIGHLIGHT and COLOR_HIGHLIGHTTEXT, in ContrastColours' order.
_CONTRAST_COLOUR_IDS = (5, 8, 13, 14)


class _HighContrast(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwFlags", wintypes.DWORD), ("lpszDefaultScheme", wintypes.LPWSTR)]


def detect_color_scheme() -> ColorScheme:
    """Read the Windows taskbar light/dark setting, defaulting to light.

    Returns :attr:`ColorScheme.LIGHT` when the registry value is missing
    or ``winreg`` is unavailable (non-Windows), so callers can run
    cross-platform without guarding the import themselves.
    """
    return _detect(_SYSTEM_VALUE)


def detect_app_color_scheme() -> ColorScheme:
    """Read the Windows apps light/dark setting, defaulting to light the same way."""
    return _detect(_APPS_VALUE)


def _detect(value_name: str) -> ColorScheme:
    try:
        import winreg
    except ImportError:
        return ColorScheme.LIGHT
    return color_scheme_from_registry(winreg, value_name)


def color_scheme_from_registry(
    winreg: object, value_name: str = _SYSTEM_VALUE,
) -> ColorScheme:
    try:
        return _read_color_scheme(winreg, value_name)
    except OSError:
        return ColorScheme.LIGHT


def _read_color_scheme(winreg: object, value_name: str) -> ColorScheme:
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _PERSONALIZE_KEY) as key:
        uses_light, _ = winreg.QueryValueEx(key, value_name)
    return ColorScheme.LIGHT if uses_light else ColorScheme.DARK


def transparency_effects_on() -> bool:
    """Whether Windows' Transparency effects switch is on; on, as Windows ships it, when it can't be read."""
    try:
        import winreg
    except ImportError:
        return True
    return transparency_from_registry(winreg)


def transparency_from_registry(winreg: object) -> bool:
    try:
        return _read_transparency(winreg)
    except OSError:
        return True


def _read_transparency(winreg: object) -> bool:
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _PERSONALIZE_KEY) as key:
        enabled, _ = winreg.QueryValueEx(key, _TRANSPARENCY_VALUE)
    return bool(enabled)


def contrast_colours() -> ContrastColours | None:
    """The colours of the contrast theme that is on in Windows' accessibility settings; None while none is."""
    contrast = _HighContrast(cbSize=ctypes.sizeof(_HighContrast))
    if not _ask_windows(_SPI_GETHIGHCONTRAST, contrast.cbSize, contrast) or not contrast.dwFlags & _HCF_HIGHCONTRASTON:
        return None
    return ContrastColours(*(_rgb(ctypes.windll.user32.GetSysColor(colour)) for colour in _CONTRAST_COLOUR_IDS))


def _rgb(colorref: int) -> Rgb:
    return colorref & 0xFF, colorref >> 8 & 0xFF, colorref >> 16 & 0xFF


def animation_effects_on() -> bool:
    """Whether Windows' Animation effects switch is on; on, as Windows ships it, when it can't be read."""
    enabled = wintypes.BOOL(True)
    _ask_windows(_SPI_GETCLIENTAREAANIMATION, 0, enabled)
    return bool(enabled.value)


def _ask_windows(question: int, size: int, answer: ctypes.Structure | wintypes.BOOL) -> bool:
    try:
        return bool(ctypes.windll.user32.SystemParametersInfoW(question, size, ctypes.byref(answer), 0))
    except (AttributeError, OSError):
        return False
