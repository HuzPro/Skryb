import logging

from skryb.output.clipboard_preserver import ClipboardPreserver
from skryb.output.handler import TextOutputHandler
from skryb.output.sleeper import Sleeper


_logger = logging.getLogger(__name__)

# After the wrapped adapter simulates Ctrl+V, the target application reads
# the clipboard asynchronously via its message loop.  We must wait before
# restoring the original clipboard contents.  This is a best-effort
# heuristic - there is no Windows API to detect when a target app has
# finished processing a paste.  50ms was observed losing the race against
# a busy target app, which then pasted the restored OLD clipboard instead
# of the transcription.  The delay only defers when the user's previous
# clipboard returns; it does not delay the paste itself.
_PASTE_CONSUME_DELAY_SECONDS = 0.25


class ClipboardPreservingDecorator(TextOutputHandler):
    """Pastes, then puts back what was on the clipboard before.

    Not after a paste that failed: then the clipboard is where the text waits
    for the person to paste it by hand. A clipboard that can't be saved
    doesn't stop the paste. Holding the text back would lose the words and
    still not bring the old clipboard back.
    """

    def __init__(
        self,
        inner: TextOutputHandler,
        preserver: ClipboardPreserver,
        sleeper: Sleeper,
    ) -> None:
        self._inner = inner
        self._preserver = preserver
        self._sleeper = sleeper

    def output(self, text: str) -> None:
        _logger.debug("clipboard_preserving: save snapshot")
        self._save()
        _logger.debug("clipboard_preserving: inner.output")
        self._inner.output(text)
        _logger.debug("clipboard_preserving: consume sleep")
        self._sleeper.sleep(_PASTE_CONSUME_DELAY_SECONDS)
        _logger.debug("clipboard_preserving: restore snapshot")
        self._restore()
        _logger.debug("clipboard_preserving: done")

    def _save(self) -> None:
        try:
            self._preserver.save()
        except Exception as exc:
            _logger.warning("Clipboard save failed (%s); pasting without it.", exc)

    def _restore(self) -> None:
        try:
            self._preserver.restore()
        except Exception as exc:
            _logger.error(
                "Clipboard restore failed (%s); original clipboard contents lost.",
                exc,
            )
