import threading
from collections.abc import Callable
from enum import StrEnum

from skryb.output.dictation_trace import current_trace
from skryb.output.handler import TextOutputHandler
from skryb.output.paste_memory import PasteMemory


class UndoOutcome(StrEnum):
    UNDONE = "undone"
    NO_DICTATION = "no_dictation"
    NOT_IN_PLACE = "not_in_place"


class LastDictation:
    """The latest dictation as it left the text pipeline, ready to send again.

    Thread-safe: dictations are recorded on the transcription worker while
    paste-last, copy-last, undo-last and restore-raw arrive from the hotkey
    and the tray. The output chain in use registers where a repeat goes
    through :meth:`route`, so every action follows the output mode as it is
    configured now.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._text = ""
        self._raw = ""
        self._paste: TextOutputHandler | None = None
        self._copy: TextOutputHandler | None = None
        self._erase: Callable[[int], None] | None = None
        self._paste_memory: PasteMemory | None = None

    def route(
        self,
        paste: TextOutputHandler,
        copy: TextOutputHandler,
        erase: Callable[[int], None] | None = None,
        paste_memory: PasteMemory | None = None,
    ) -> None:
        """Send repeats through *paste* (the chain minus the pipeline) and *copy*."""
        with self._lock:
            self._paste = paste
            self._copy = copy
            self._erase = erase
            self._paste_memory = paste_memory

    def remember(self, text: str, raw: str | None = None) -> None:
        if not text.strip():
            return
        raw_text = (text if raw is None else raw).strip()
        with self._lock:
            self._text = text
            self._raw = raw_text or text.strip()

    def text(self) -> str:
        with self._lock:
            return self._text

    def raw(self) -> str:
        with self._lock:
            return self._raw

    def paste(self, text: str = "") -> bool:
        """Deliver the last dictation again, or the older *text*; ``False`` when there is none."""
        with self._lock:
            text, output = text or self._text, self._paste
        return self._send(text, output)

    def copy(self) -> bool:
        """Put the last dictation on the clipboard; ``False`` when there is none.

        Trimmed: the spaces that fitted it to the caret belong to that paste.
        """
        with self._lock:
            text, output = self._text, self._copy
        return self._send(text.strip(), output)

    def undo(self) -> UndoOutcome:
        """Erase the last paste in place if the caret has not moved since."""
        with self._lock:
            has_dictation = bool(self._text)
            erase, memory = self._erase, self._paste_memory
        if not has_dictation:
            return UndoOutcome.NO_DICTATION
        if erase is None or memory is None:
            return UndoOutcome.NOT_IN_PLACE
        pasted = memory.take_last_paste()
        if not pasted:
            return UndoOutcome.NOT_IN_PLACE
        count = _backspace_count(pasted)
        if count <= 0:
            return UndoOutcome.NOT_IN_PLACE
        erase(count)
        return UndoOutcome.UNDONE

    def restore_raw(self) -> bool:
        """Replace the last paste with the raw transcript, or paste it if moved."""
        with self._lock:
            raw, paste = self._raw, self._paste
            erase, memory = self._erase, self._paste_memory
        if not raw or paste is None:
            return False
        if erase is not None and memory is not None:
            pasted = memory.peek_last_paste()
            if pasted:
                replacement = _fit_raw_to_pasted(raw, pasted)
                if replacement == pasted:
                    return True
                taken = memory.take_last_paste()
                if taken:
                    count = _backspace_count(taken)
                    if count > 0:
                        erase(count)
                    paste.output(_fit_raw_to_pasted(raw, taken))
                    return True
        paste.output(raw)
        return True

    @staticmethod
    def _send(text: str, output: TextOutputHandler | None) -> bool:
        if not text or output is None:
            return False
        output.output(text)
        return True


def _backspace_count(text: str) -> int:
    return len(text.replace("\r\n", "\n"))


def _fit_raw_to_pasted(raw: str, pasted: str) -> str:
    leading = " " if pasted.startswith(" ") and not raw.startswith(" ") else ""
    trailing = " " if pasted.endswith(" ") and not raw.endswith(" ") else ""
    return f"{leading}{raw}{trailing}"


class LastDictationDecorator(TextOutputHandler):
    """Records each dictation's final text on its way to delivery, unless it goes into a password box."""

    def __init__(self, inner: TextOutputHandler, last: LastDictation) -> None:
        self._inner = inner
        self._last = last

    def output(self, text: str) -> None:
        trace = current_trace()
        if trace is None or not trace.secret:
            self._last.remember(text, raw=trace.raw if trace is not None else None)
        self._inner.output(text)
