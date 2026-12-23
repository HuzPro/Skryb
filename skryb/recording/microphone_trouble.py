"""What keeps a microphone from being heard, as Windows sees it, and the words for it."""

import logging
import sys

from skryb.core.exceptions import MicrophoneError
from skryb.recording.input_devices import windows_endpoint, windows_has_no_microphone

_logger = logging.getLogger(__name__)

BLOCKED_BY_WINDOWS = "Windows is blocking the microphone for Skryb."
# Pages of Windows' settings.
PRIVACY_PAGE = "privacy-microphone"
SOUND_PAGE = "sound"

# PortAudio's numbers.
_DEVICE_UNAVAILABLE = -9985
_INVALID_SAMPLE_RATE = -9997
# Windows' own, for a microphone set to a format it won't convert to ours, such as 192 kHz.
_BAD_FORMAT = 32

_PRIVACY_SWITCHES = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"


def microphone_error(error: Exception) -> MicrophoneError:
    """What to tell the user about a microphone that wouldn't open; the driver's own words go to the log."""
    if isinstance(error, MicrophoneError):
        return error
    _logger.warning("A microphone would not open.", exc_info=error)
    # sounddevice wraps Windows' number as (driver, number, text).
    numbers = [part[1] if isinstance(part, tuple) else part for part in error.args]
    if is_blocked_by_windows():
        return MicrophoneError(BLOCKED_BY_WINDOWS, PRIVACY_PAGE)
    if windows_has_no_microphone():
        return MicrophoneError("No microphone found.")
    if _DEVICE_UNAVAILABLE in numbers:
        return MicrophoneError("Another app is using the microphone.")
    if _BAD_FORMAT in numbers or _INVALID_SAMPLE_RATE in numbers:
        return MicrophoneError("Skryb can't use this microphone's format. Set it to 48000 Hz in Windows.", SOUND_PAGE)
    return MicrophoneError("Couldn't open the microphone.")


# From handy-recorder (https://github.com/handy-computer/handy-recorder, MIT,
# Copyright (c) 2026 handy-computer; see NOTICE).
def is_blocked_by_windows() -> bool:
    """Whether Windows' privacy settings keep the microphone from Skryb; Windows never asks for a desktop app."""
    if sys.platform != "win32":
        return False
    import winreg

    return "Deny" in (
        _switch(winreg.HKEY_LOCAL_MACHINE, _PRIVACY_SWITCHES),  # for everyone on this PC
        _switch(winreg.HKEY_CURRENT_USER, _PRIVACY_SWITCHES),  # for all of this user's apps
        _switch(winreg.HKEY_CURRENT_USER, rf"{_PRIVACY_SWITCHES}\NonPackaged"),  # for desktop apps
    )


def _switch(root: int, path: str) -> str:
    import winreg

    try:
        with winreg.OpenKey(root, path) as key:
            return winreg.QueryValueEx(key, "Value")[0]
    except OSError:  # never touched
        return ""


def is_muted_in_windows(name: str) -> bool:
    """Whether Windows has the microphone called ``name`` on mute; False when it won't say."""
    if sys.platform != "win32":
        return False
    import comtypes

    comtypes.CoInitialize()
    try:
        return _read_mute(windows_endpoint(name))
    except Exception:  # only the wording of a message is at stake
        _logger.warning("Asking Windows whether %r is muted failed.", name, exc_info=True)
        return False
    finally:
        comtypes.CoUninitialize()


def _read_mute(endpoint: str) -> bool:
    import comtypes
    from pycaw.api.endpointvolume import IAudioEndpointVolume
    from pycaw.utils import AudioUtilities

    device = AudioUtilities.GetDeviceEnumerator().GetDevice(endpoint)
    volume = device.Activate(IAudioEndpointVolume._iid_, comtypes.CLSCTX_ALL, None)
    return bool(volume.QueryInterface(IAudioEndpointVolume).GetMute())
