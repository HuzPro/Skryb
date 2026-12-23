import logging
import time
from collections.abc import Callable

from skryb.output.clipboard_preserver import ClipboardPreserver
from skryb.output.gui_thread_dispatcher import GuiThreadDispatcher
from skryb.output.handler import TextOutputHandler
from skryb.output.sleeper import Sleeper, run_on_its_own_thread


_logger = logging.getLogger(__name__)

# The target app reads the clipboard when its own message loop gets to the
# paste keys, and Windows has no way to say when that was. An app that takes
# longer than this pastes the OLD clipboard instead of the transcription;
# 50 ms and then 250 ms were seen losing that race. Much longer has a price
# of its own: someone who pastes their own copy by hand straight after a
# dictation gets the dictation.
PASTE_CONSUME_DELAY_SECONDS = 0.5


class ClipboardPreservingDecorator(TextOutputHandler):
    """Pastes, then puts back what was on the clipboard before.

    The old clipboard comes back on a timer, so waiting for a slow app holds
    nothing else up. Only a paste close behind waits, because it would take
    the text away before that app has read it.

    Nothing comes back after a paste that failed: then the clipboard is where
    the text waits for the person to paste it by hand. A clipboard that can't
    be saved doesn't stop the paste. Holding the text back would lose the
    words and still not bring the old clipboard back.
    """

    def __init__(
        self,
        inner: TextOutputHandler,
        preserver: ClipboardPreserver,
        gui: GuiThreadDispatcher,
        clock: Callable[[], float] = time.monotonic,
        run_elsewhere: Callable[[Callable[[], None], Sleeper], None] = run_on_its_own_thread,
    ) -> None:
        self._inner = inner
        self._preserver = preserver
        self._gui = gui
        self._clock = clock
        self._run_elsewhere = run_elsewhere
        # When the paste went out whose clipboard is still to come back.
        self._pasted_at: float | None = None

    def output(self, text: str) -> None:
        self._finish_the_paste_before()
        _logger.debug("clipboard_preserving: save snapshot")
        self._save()
        _logger.debug("clipboard_preserving: inner.output")
        self._inner.output(text)
        self._preserver.mark_as_ours()
        pasted_at = self._pasted_at = self._clock()
        self._gui.dispatch_after(PASTE_CONSUME_DELAY_SECONDS, lambda: self._restore_after(pasted_at))

    def _finish_the_paste_before(self) -> None:
        if self._pasted_at is None:
            return
        remaining = self._pasted_at + PASTE_CONSUME_DELAY_SECONDS - self._clock()
        if remaining > 0:
            _logger.debug("clipboard_preserving: the paste before this one gets %.2f s more", remaining)
            self._gui.sleep(remaining)
        self._restore()

    def _restore_after(self, pasted_at: float) -> None:
        # The next paste may have restored it already, and is now waiting for its own app.
        if self._pasted_at == pasted_at:
            self._restore()

    def _save(self) -> None:
        # The app that copied last may still have to hand its data over, and can be slow or frozen.
        try:
            self._run_elsewhere(self._preserver.save, self._gui)
        except Exception as exc:
            _logger.warning("Clipboard save failed (%s); pasting without it.", exc)

    def _restore(self) -> None:
        self._pasted_at = None
        _logger.debug("clipboard_preserving: restore snapshot")
        try:
            self._preserver.restore()
        except Exception as exc:
            _logger.error(
                "Clipboard restore failed (%s); original clipboard contents lost.",
                exc,
            )
