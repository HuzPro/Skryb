from collections.abc import Callable

from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.gui_thread_dispatcher import GuiThreadDispatcher
from skryb.output.handler import TextOutputHandler


class GuiThreadOutputDecorator(TextOutputHandler):
    """Decorator (GoF) marshaling :meth:`output` onto the GUI thread.

    The use case runs on a daemon worker thread, but Win32 clipboard
    and keyboard simulation calls require a UI thread (one that owns
    a window with a message pump). Wrapping any inner
    :class:`TextOutputHandler` with this decorator keeps the worker
    thread responsible only for inference and hands the actual paste
    to the GUI thread via the injected :class:`GuiThreadDispatcher`.

    The use case is unchanged - it still talks to a
    :class:`TextOutputHandler` and is none the wiser about threading.
    It has gone on by the time the GUI thread gets to the text, so only
    ``on_clipboard_failed`` hears about a clipboard that didn't take it.
    """

    def __init__(
        self,
        inner: TextOutputHandler,
        dispatcher: GuiThreadDispatcher,
        on_clipboard_failed: Callable[[ClipboardWriteError], None] | None = None,
    ) -> None:
        self._inner = inner
        self._dispatcher = dispatcher
        self._on_clipboard_failed = on_clipboard_failed

    def output(self, text: str) -> None:
        self._dispatcher.dispatch(lambda: self._output_on_gui_thread(text))

    def _output_on_gui_thread(self, text: str) -> None:
        try:
            self._inner.output(text)
        except ClipboardWriteError as exc:
            if self._on_clipboard_failed is not None:
                self._on_clipboard_failed(exc)
            raise
