import logging

from skryb.output.key_sender import KeySender
from skryb.output.modifier_key_state_reader import ModifierKeyStateReader
from skryb.output.paste_method import PasteMethod
from skryb.output.sleeper import Sleeper


_logger = logging.getLogger(__name__)

# The hotkey that triggered the transcription (e.g. Ctrl+Shift+Alt+M)
# is usually still physically held when the synthetic Ctrl+V goes out
# ~150ms later. The target application then sees Ctrl+Shift+Alt+V and
# drops the paste. Poll until the user's fingers are off the modifiers,
# but never stall the pipeline longer than the timeout - a stuck or
# remapped key must not swallow the transcription entirely. The key sender
# lets go of whatever is still down by then.
_POLL_INTERVAL_SECONDS = 0.01
_MAX_WAIT_SECONDS = 1.0
_MAX_POLLS = int(_MAX_WAIT_SECONDS / _POLL_INTERVAL_SECONDS)


class ModifierReleaseWaitingKeySender(KeySender):

    def __init__(
        self,
        inner: KeySender,
        modifier_state: ModifierKeyStateReader,
        sleeper: Sleeper,
    ) -> None:
        self._inner = inner
        self._modifier_state = modifier_state
        self._sleeper = sleeper

    def send_paste(self, method: PasteMethod, text: str) -> None:
        self._wait_for_modifier_release()
        self._inner.send_paste(method, text)

    def send_backspaces(self, count: int) -> None:
        if count <= 0:
            return
        self._wait_for_modifier_release()
        self._inner.send_backspaces(count)

    def _wait_for_modifier_release(self) -> None:
        for _ in range(_MAX_POLLS):
            if not self._modifier_state.any_modifier_down():
                return
            self._sleeper.sleep(_POLL_INTERVAL_SECONDS)
        _logger.warning(
            "Modifier keys still held after %.1fs; letting go of them to paste.",
            _MAX_WAIT_SECONDS,
        )
