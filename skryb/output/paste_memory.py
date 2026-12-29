import logging
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass

from skryb.output.caret_context import (
    CONTEXT_CHARS,
    NO_CONTEXT,
    PASSWORD_BOX,
    SELECTION_OUTSIDE_FIELD,
    CaretContext,
)
from skryb.output.dictation_trace import current_trace

_logger = logging.getLogger(__name__)

_VK_BACK = 0x08
_VK_CAPITAL = 0x14
_SHIFT_KEYS = frozenset({0x10, 0xA0, 0xA1})
_CTRL_ALT_KEYS = frozenset({0x11, 0x12, 0xA2, 0xA3, 0xA4, 0xA5})
_MODIFIER_KEYS = frozenset({
    *_SHIFT_KEYS, *_CTRL_ALT_KEYS,
    0x5B, 0x5C,  # left and right Windows
    _VK_CAPITAL,
})
_LLKHF_INJECTED = 0x10
# How much of the last paste a reading has to end with to be believed.
_AGREEING_LETTERS = 12

KeyCharacter = Callable[[int, bool], str]
"""The character a key types (vk, shift held), or "" when it types none."""


def _types_nothing(vk: int, shift: bool) -> str:
    return ""


class PasteMemory:
    """The text just before the caret, as far as this app saw it go in.

    The stand-in for reading the text box when the box cannot be read: what
    this app pasted, followed along as the user types characters and
    deletes them with Backspace, or what the user typed since the caret was
    last put somewhere. It only vouches for the caret while nothing could
    have moved it: any other key (Enter, an arrow, a shortcut), any mouse
    click and any change of window forget it, so it can never invent
    context for a caret the user put somewhere else.
    """

    # The box read last hides its letters, so what goes into it is recorded nowhere.
    in_password_box = False

    def __init__(
        self,
        foreground: Callable[[], int],
        click_count: Callable[[], int],
        own_input_tag: int,
        key_character: KeyCharacter = _types_nothing,
    ) -> None:
        self._foreground = foreground
        self._click_count = click_count
        self._own_input_tag = own_input_tag
        self._key_character = key_character
        self._lock = threading.Lock()
        self._text = ""
        self._last_paste = ""
        self._before_last_paste = ""
        self._hwnd = 0
        self._clicks = 0
        self._keys = 0
        self._held: set[int] = set()
        self._hotkeys: tuple[frozenset[int], ...] = ()

    def set_hotkeys(self, key_sets: Iterable[Iterable[int]]) -> None:
        """The shortcuts' keys, whose presses are not typing."""
        with self._lock:
            self._hotkeys = tuple(frozenset(vks) for vks in key_sets)

    def moves(self) -> int:
        """Grows with every key and every click that can put the caret somewhere else."""
        with self._lock:
            return self._keys + self._click_count()

    def remember(self, text: str) -> None:
        """Record a paste that is about to land in the foreground window."""
        hwnd = self._foreground()
        with self._lock:
            follows_last_paste = self._still_in_place(hwnd)
            previous = self._text if follows_last_paste else ""
            self._text = (previous + text)[-CONTEXT_CHARS:]
            self._last_paste = text
            self._before_last_paste = previous
            self._hwnd = hwnd
            self._clicks = self._click_count()

    def peek_last_paste(self) -> str | None:
        """The latest paste if the caret has not moved since, else ``None``."""
        hwnd = self._foreground()
        with self._lock:
            if not self._still_in_place(hwnd):
                self._forget()
                return None
            return self._last_paste or None

    def take_last_paste(self) -> str | None:
        """Claim the latest paste for take-back if the caret is still right after it."""
        hwnd = self._foreground()
        with self._lock:
            if not self._still_in_place(hwnd):
                self._forget()
                return None
            pasted = self._last_paste
            if not pasted:
                return None
            self._text = self._before_last_paste
            self._last_paste = ""
            self._before_last_paste = ""
            return pasted

    def context(self) -> CaretContext:
        hwnd = self._foreground()
        with self._lock:
            if not self._still_in_place(hwnd):
                self._forget()
                return NO_CONTEXT
            return CaretContext(self._text, "", "")

    def sync_clicks(self) -> None:
        """Forget the paste if the mouse was clicked anywhere since last asked.

        Polled every frame while the recording pill is up, so a click
        elsewhere is caught before a click on the pill could be excused
        along with it.
        """
        with self._lock:
            if self._click_count() != self._clicks:
                self._forget()

    def excuse_click(self) -> None:
        """Let a click on the pill itself leave the paste in place.

        The pill never takes the focus, so clicking it cannot move the caret.
        """
        with self._lock:
            if self._text or self._last_paste:
                self._clicks = self._click_count()

    def observe_key(self, is_key_down: bool, vk: int, flags: int, extra: int) -> None:
        if extra == self._own_input_tag:
            return
        with self._lock:
            if not is_key_down:
                self._held.discard(vk)
                return
            if vk in _MODIFIER_KEYS:
                self._held.add(vk)
                return
            if self._is_hotkey_press(vk):
                return
            self._follow_typing(vk, flags)

    def _follow_typing(self, vk: int, flags: int) -> None:
        """Track a character typed or deleted at the caret; forget on anything else.

        Keys another program injects and shortcuts with Ctrl or Alt (paste,
        undo, delete a word) can change the text in ways the memory cannot
        follow. Any manual keystroke also invalidates undo-last-paste so
        take-back never deletes what the user typed since.
        """
        self._keys += 1
        self._last_paste = ""
        self._before_last_paste = ""
        if flags & _LLKHF_INJECTED or self._held & _CTRL_ALT_KEYS:
            self._text = ""
            return
        if vk == _VK_BACK:
            self._text = self._text[:-1]
            return
        typed = self._key_character(vk, bool(self._held & _SHIFT_KEYS))
        if not typed:
            self._text = ""
            return
        hwnd = self._foreground()
        if not self._still_in_place(hwnd):
            # Typing starts a fresh memory: the caret is right after what is typed.
            self._text, self._hwnd, self._clicks = "", hwnd, self._click_count()
        self._text = (self._text + typed)[-CONTEXT_CHARS:]

    def _forget(self) -> None:
        self._text = ""
        self._last_paste = ""
        self._before_last_paste = ""

    def _still_in_place(self, hwnd: int) -> bool:
        return (
            bool(self._text or self._last_paste)
            and hwnd != 0
            and hwnd == self._hwnd
            and self._click_count() == self._clicks
        )

    def _is_hotkey_press(self, vk: int) -> bool:
        return any(
            vk in hotkey and hotkey - {vk} <= self._held for hotkey in self._hotkeys
        )


# Window switches, keypresses and mouse clicks already invalidate immediately via hwnd and moves.
# Keeping a still-valid prefetch for 60 s covers long dictations on NPU/CPU laptops without a redundant UIA stall.
_PREFETCH_MAX_AGE_SECONDS = 60.0
# Long enough for a box that had to be read twice.
_PREFETCH_WAIT_SECONDS = 0.15


@dataclass(frozen=True)
class _PrefetchedContext:
    hwnd: int
    moves: int
    started_at: float
    future: Future[CaretContext]


class CaretContextPrefetcher:
    """Starts reading the focused text box while ASR runs so paste never waits on UI Automation.

    The prefetched reading is used only when the foreground window handle has not changed
    since ASR started, no key or click has moved the caret on, say into the password box
    below, and the reading is still fresh.
    """

    def __init__(
        self,
        read: Callable[[], CaretContext],
        foreground: Callable[[], int],
        moves: Callable[[], int],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read = read
        self._foreground = foreground
        self._moves = moves
        self._clock = clock
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="caret-prefetch")
        self._lock = threading.Lock()
        self._pending: _PrefetchedContext | None = None

    def start(self) -> None:
        hwnd = self._foreground()
        if not hwnd:
            return
        with self._lock:
            self._pending = _PrefetchedContext(
                hwnd=hwnd,
                moves=self._moves(),
                started_at=self._clock(),
                future=self._pool.submit(self._read_safely),
            )

    def forget(self) -> None:
        """The focus went to another box, so what was read is of no use."""
        with self._lock:
            self._pending = None

    def peek(self, current_hwnd: int | None = None, timeout: float = 0.05) -> CaretContext | None:
        """Read the in-flight prefetched context without clearing it, so a later ``consume`` still reuses it."""
        with self._lock:
            pending = self._pending
        if pending is None:
            return None
        hwnd = self._foreground() if current_hwnd is None else current_hwnd
        if hwnd == 0 or hwnd != pending.hwnd or self._moves() != pending.moves:
            return None
        if self._clock() - pending.started_at > _PREFETCH_MAX_AGE_SECONDS:
            return None
        return self._await_prefetched(pending, timeout=timeout)

    def consume(self, current_hwnd: int | None = None) -> CaretContext | None:
        with self._lock:
            pending = self._pending
            self._pending = None
        if pending is None:
            return None
        hwnd = self._foreground() if current_hwnd is None else current_hwnd
        if hwnd == 0 or hwnd != pending.hwnd or self._moves() != pending.moves:
            return None
        if self._clock() - pending.started_at > _PREFETCH_MAX_AGE_SECONDS:
            return None
        return self._await_prefetched(pending)

    def _await_prefetched(
        self, pending: _PrefetchedContext, *, timeout: float = _PREFETCH_WAIT_SECONDS,
    ) -> CaretContext | None:
        try:
            return pending.future.result(timeout=timeout)
        except (FutureTimeoutError, Exception):
            return None

    def _read_safely(self) -> CaretContext:
        try:
            return self._read()
        except Exception:
            _logger.debug("Prefetching caret context failed.", exc_info=True)
            return NO_CONTEXT


def read_twice(read: Callable[[], CaretContext], wait: Callable[[], None]) -> Callable[[], CaretContext]:
    """*read*, and once more after *wait* when it found nothing.

    A selection outside the field gets no second try: in 328 dictations it
    never read differently 100 ms later. Nor does a password box.
    """

    def reading() -> CaretContext:
        found = read()
        if found == NO_CONTEXT and found is not SELECTION_OUTSIDE_FIELD and found is not PASSWORD_BOX:
            wait()
            found = read()
        return found

    return reading


def read_or_remember(
    read: Callable[[], CaretContext],
    memory: PasteMemory,
    wait: Callable[[], None],
    prefetcher: CaretContextPrefetcher | None = None,
) -> Callable[[], CaretContext]:
    """Take the *prefetcher*'s reading or read the text box twice, and check that against the last paste.

    While nothing has moved the caret since this app put text there, that
    text is what stands before it. A box that cannot be read goes by it, and
    so does a reading that does not end with it: Monaco (VS Code) reads as
    an empty box whatever it holds, and a reading like that would start
    every dictation as a new sentence.
    """

    def context() -> CaretContext:
        found = prefetcher.consume() if prefetcher is not None else None
        if found is None:
            found = read_twice(read, wait)()
        trace = current_trace()
        # What was said into a password box stays one when the caret has moved on, so this text goes into another.
        memory.in_password_box = found is PASSWORD_BOX or (trace is not None and trace.secret)
        if trace is not None:
            trace.secret = memory.in_password_box
        remembered = memory.context()
        if remembered == NO_CONTEXT or memory.in_password_box:
            return found
        if found == NO_CONTEXT:
            _logger.debug("Caret context unreadable; using the last paste.")
            return remembered
        if found.selected or _ends_like(found.before, remembered.before):
            return found
        _logger.debug("The text read before the caret does not end with the last paste; using the paste.")
        return remembered

    return context


def _ends_like(read_before: str, pasted: str) -> bool:
    """Whether the text read before the caret ends with the letters just put there.

    Only letters and digits are compared: an editor may hand back other
    spaces, other quotes or none of its invisible markers, and none of that
    makes the reading wrong.
    """
    return _letters(read_before).endswith(_letters(pasted)[-_AGREEING_LETTERS:])


def _letters(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalnum())
