"""What keeps a microphone from being heard, as Windows sees it."""

import logging
import sys

from skryb.recording.input_devices import windows_endpoint

_logger = logging.getLogger(__name__)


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
