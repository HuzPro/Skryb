"""Reliable paste against a fake of the Win32 clipboard.

The fake keeps what the real clipboard keeps: its formats, its owner, and promised data that
the owner is asked for when somebody reads it. The paste's window procedure is reached
directly, without a message loop; the loop and its thread are only exercised for real by
``scripts/check_reliable_paste.py``.
"""

from types import SimpleNamespace

import pytest

from tests.fakes import InstantSleeper
from skryb.output.clipboard_preserving_decorator import PASTE_CONSUME_DELAY_SECONDS
from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.receipt_paste import (
    QUIET_SECONDS,
    RESTORE_TIMEOUT_SECONDS,
    UNSEEN_READ_WAIT_SECONDS,
    PasteReceipts,
)
from skryb.output.win32_clipboard_writer import Win32ClipboardWriter
from skryb.output.win32_delayed_clipboard import Win32DelayedClipboard

_CF_TEXT = 1
_CF_BITMAP = 2
_CF_UNICODETEXT = 13
_CF_LOCALE = 16
_HTML_FORMAT = 0xC0A1
_WM_TIMER = 0x0113
_WM_RENDERFORMAT = 0x0305
_WM_RENDERALLFORMATS = 0x0306
_WM_DESTROYCLIPBOARD = 0x0307
_PASTE_WINDOW = 0x5001
_ANOTHER_APP = 0xA990
_PROMISE = b"<promised, not yet handed over>"

_DICTATED = "Tell Zoë the Q3 figures are in the “Año Nuevo” sheet, cell B12 — thanks 🙂"


def _utf16(text: str) -> bytes:
    return (text + "\0").encode("utf-16-le")


def _copied_from_a_browser() -> dict[int, bytes]:
    """What a browser leaves on the clipboard: the text three ways, its locale, and a picture handle."""
    return {
        _CF_TEXT: b"Invoice 4471 - due 3 Jan\0",
        _CF_BITMAP: b"<a GDI bitmap handle, not memory>",
        _CF_UNICODETEXT: _utf16("Invoice 4471 – due 3 Jan"),
        _CF_LOCALE: (0x0409).to_bytes(4, "little"),
        _HTML_FORMAT: b"Version:0.9\r\nStartHTML:0000000105\r\n<b>Invoice 4471</b> \xe2\x80\x93 due 3 Jan",
    }


def _what_the_preserver_can_put_back() -> dict[int, bytes]:
    """Everything but the bitmap handle, which the preserver has never copied."""
    return {fmt: data for fmt, data in _copied_from_a_browser().items() if fmt != _CF_BITMAP}


class _FakeWindows:
    def __init__(self, contents: dict[int, bytes]) -> None:
        self.contents = dict(contents)
        self.owner = 0
        self.sequence_number = 88
        self.refuse_open = False
        self.on_open = lambda: None
        self.refuse_promise = False
        self.last_error = 0
        self.now = 100.0
        self.transaction = None
        self.window_alive = False
        self._opened_by = 0
        self._memory: dict[int, bytes] = {}
        self._next_handle = 1
        self._registered: dict[str, int] = {}

    # --- what the paste's thread does around the transaction ---

    def run(self, transaction) -> None:
        self.transaction = transaction
        self.window_alive = True
        try:
            transaction.publish(_PASTE_WINDOW)
        except Exception:
            self._destroy_window()
            raise

    def _deliver(self, message: int, wparam: int = 0) -> None:
        if self.window_alive and self.transaction.handle(message, wparam):
            self._destroy_window()

    def _destroy_window(self) -> None:
        if self.owner == _PASTE_WINDOW:
            if _PROMISE in self.contents.values():
                self.transaction.handle(_WM_RENDERALLFORMATS, 0)
            self.owner = 0
        self.window_alive = False
        self.transaction.finished.set()

    # --- what the world does to the clipboard ---

    def tick(self, seconds: float = 0.0) -> None:
        self.now += seconds
        self._deliver(_WM_TIMER)

    def an_app_reads_the_text(self) -> str:
        self.OpenClipboard(_ANOTHER_APP)
        if self.contents.get(_CF_UNICODETEXT) == _PROMISE:
            self._deliver(_WM_RENDERFORMAT, _CF_UNICODETEXT)
        data = self.contents[_CF_UNICODETEXT]
        self.CloseClipboard()
        return data.decode("utf-16-le").rstrip("\0")

    def another_app_copies(self, text: str) -> None:
        self.OpenClipboard(_ANOTHER_APP)
        self.EmptyClipboard()
        self.contents[_CF_UNICODETEXT] = _utf16(text)
        self.CloseClipboard()

    def marker(self, name: str) -> int | None:
        data = self.contents.get(self._registered.get(name, -1))
        return None if data is None else int.from_bytes(data, "little")

    # --- user32 ---

    def OpenClipboard(self, hwnd) -> int:  # noqa: N802
        self.on_open()
        if self.refuse_open:
            return 0
        self._opened_by = hwnd or 0
        return 1

    def CloseClipboard(self) -> int:  # noqa: N802
        self._opened_by = 0
        return 1

    def GetClipboardSequenceNumber(self) -> int:  # noqa: N802
        return self.sequence_number

    def EmptyClipboard(self) -> int:  # noqa: N802
        self.sequence_number += 1
        previous_owner = self.owner
        self.contents.clear()
        self.owner = self._opened_by
        if previous_owner == _PASTE_WINDOW:
            self._deliver(_WM_DESTROYCLIPBOARD)
        return 1

    def SetClipboardData(self, fmt: int, handle):  # noqa: N802
        self.sequence_number += 1
        if handle is None:
            if self.refuse_promise:
                self.last_error = 5
                return None
            self.contents[fmt] = _PROMISE
            return None
        self.contents[fmt] = self._memory[handle]
        return handle

    def GetClipboardData(self, fmt: int):  # noqa: N802
        if fmt not in self.contents:
            return None
        if self.contents[fmt] == _PROMISE:
            self._deliver(_WM_RENDERFORMAT, fmt)
        return self._remember(self.contents[fmt])

    def EnumClipboardFormats(self, previous: int) -> int:  # noqa: N802
        formats = sorted(self.contents)
        later = [fmt for fmt in formats if fmt > previous]
        return later[0] if later else 0

    def RegisterClipboardFormatW(self, name: str) -> int:  # noqa: N802
        return self._registered.setdefault(name, 0xC100 + len(self._registered))

    def GetClipboardOwner(self):  # noqa: N802
        return self.owner or None

    def SendMessageTimeoutW(self, *_question) -> int:  # noqa: N802
        return 1

    def PostMessageW(self, hwnd, message: int, wparam: int, lparam: int) -> int:  # noqa: N802
        self._deliver(message, wparam)
        return 1

    # --- kernel32 and the ctypes helpers ---

    def GlobalAlloc(self, flags: int, size: int) -> int:  # noqa: N802
        return self._remember(bytes(size))

    def GlobalLock(self, handle):  # noqa: N802
        return handle

    def GlobalUnlock(self, handle) -> int:  # noqa: N802
        return 1

    def GlobalSize(self, handle) -> int:  # noqa: N802
        return len(self._memory[handle])

    def memmove(self, destination, source, size: int) -> None:
        self._memory[destination] = bytes(source)[:size]

    def string_at(self, pointer, size: int) -> bytes:
        return self._memory[pointer][:size]

    def _remember(self, data: bytes) -> int:
        handle = self._next_handle
        self._next_handle += 1
        self._memory[handle] = data
        return handle


@pytest.fixture()
def windows(monkeypatch: pytest.MonkeyPatch) -> _FakeWindows:
    fake = _FakeWindows(_copied_from_a_browser())
    library = SimpleNamespace(**{
        name: getattr(fake, name) for name in dir(fake) if name[0].isupper()
    })
    for module in ("win32_delayed_clipboard", "win32_clipboard_writer", "win32_clipboard_preserver"):
        monkeypatch.setattr(f"skryb.output.{module}._user32", library)
    for module in ("win32_clipboard_writer", "win32_clipboard_preserver"):
        monkeypatch.setattr(f"skryb.output.{module}._kernel32", library)
        monkeypatch.setattr(f"skryb.output.{module}._memmove", fake.memmove)
    monkeypatch.setattr("skryb.output.win32_clipboard_preserver._string_at", fake.string_at)
    monkeypatch.setattr("skryb.output.win32_delayed_clipboard._last_error", lambda: fake.last_error)
    return fake


def _clipboard(windows: _FakeWindows) -> Win32DelayedClipboard:
    return Win32DelayedClipboard(InstantSleeper(), run=windows.run, clock=lambda: windows.now)


def _keys_go_out(windows: _FakeWindows, receipts: PasteReceipts) -> None:
    receipts.paste_sent_at = windows.now


class TestThePromise:
    def test_the_dictation_is_handed_over_only_when_an_app_reads_the_clipboard(self, windows: _FakeWindows) -> None:
        _clipboard(windows).publish(_DICTATED)

        assert windows.contents[_CF_UNICODETEXT] == _PROMISE
        assert windows.owner == _PASTE_WINDOW
        assert windows.an_app_reads_the_text() == _DICTATED

    def test_the_promise_is_marked_so_clipboard_history_and_cloud_sync_skip_it(self, windows: _FakeWindows) -> None:
        _clipboard(windows).publish(_DICTATED)

        assert windows.marker("ExcludeClipboardContentFromMonitorProcessing") == 1
        assert windows.marker("CanIncludeInClipboardHistory") == 0
        assert windows.marker("CanUploadToCloudClipboard") == 0

    def test_a_five_thousand_word_dictation_in_mixed_scripts_reaches_the_reader_whole(self, windows: _FakeWindows) -> None:
        long_dictation = " ".join(
            ("naïve", "東京", "שלום", "مرحبا", "🙂", "O'Brien", "3.14", "—")[index % 8] for index in range(5_000)
        )

        _clipboard(windows).publish(long_dictation)

        assert windows.an_app_reads_the_text() == long_dictation


class TestGivingTheClipboardBack:
    def test_the_old_clipboard_comes_back_once_the_target_has_read_and_gone_quiet(self, windows: _FakeWindows) -> None:
        receipts = _clipboard(windows).publish(_DICTATED)
        _keys_go_out(windows, receipts)

        windows.tick(0.03)
        assert windows.an_app_reads_the_text() == _DICTATED
        windows.tick(QUIET_SECONDS - 0.05)
        assert windows.an_app_reads_the_text() == _DICTATED  # still there for a slow second read
        windows.tick(QUIET_SECONDS + 0.001)

        assert windows.contents == _what_the_preserver_can_put_back()
        assert windows.transaction.finished.is_set()

    def test_when_a_clipboard_manager_reads_first_even_a_slow_target_still_gets_the_dictation(
        self, windows: _FakeWindows,
    ) -> None:
        receipts = _clipboard(windows).publish(_DICTATED)

        windows.an_app_reads_the_text()  # the manager, the moment the clipboard changed
        windows.tick(0.02)
        _keys_go_out(windows, receipts)
        windows.tick(0.9)  # Windows asks for promised text once, so this read by the target goes unseen

        assert windows.an_app_reads_the_text() == _DICTATED
        windows.tick(UNSEEN_READ_WAIT_SECONDS - 0.9 + 0.001)
        assert windows.contents == _what_the_preserver_can_put_back()

    def test_something_copied_in_the_meantime_is_never_overwritten(self, windows: _FakeWindows) -> None:
        receipts = _clipboard(windows).publish(_DICTATED)
        _keys_go_out(windows, receipts)
        windows.tick(0.03)
        windows.an_app_reads_the_text()

        windows.another_app_copies("https://example.org/receipt?id=88213")
        windows.tick(QUIET_SECONDS + 0.001)

        assert windows.contents == {_CF_UNICODETEXT: _utf16("https://example.org/receipt?id=88213")}
        assert windows.transaction.finished.is_set()

    def test_something_being_copied_as_the_old_clipboard_comes_back_is_not_overwritten(self, windows: _FakeWindows) -> None:
        receipts = _clipboard(windows).publish(_DICTATED)
        _keys_go_out(windows, receipts)
        windows.tick(0.03)
        windows.an_app_reads_the_text()

        def another_app_gets_there_first() -> None:
            windows.on_open = lambda: None
            windows.another_app_copies("https://example.org/receipt?id=88213")

        windows.on_open = another_app_gets_there_first
        windows.tick(QUIET_SECONDS + 0.001)

        assert windows.contents == {_CF_UNICODETEXT: _utf16("https://example.org/receipt?id=88213")}

    def test_when_nothing_reads_the_clipboard_it_comes_back_at_the_timeout_and_not_before(self, windows: _FakeWindows) -> None:
        receipts = _clipboard(windows).publish(_DICTATED)
        _keys_go_out(windows, receipts)

        windows.tick(RESTORE_TIMEOUT_SECONDS - 0.1)
        assert windows.contents[_CF_UNICODETEXT] == _PROMISE
        windows.tick(0.1)

        assert windows.contents == _what_the_preserver_can_put_back()

    def test_the_dictation_copied_after_a_paste_that_failed_stays_for_pasting_by_hand(self, windows: _FakeWindows) -> None:
        _clipboard(windows).publish(_DICTATED)  # and the paste keys were refused

        Win32ClipboardWriter(InstantSleeper()).set_text(_DICTATED)
        windows.tick(RESTORE_TIMEOUT_SECONDS)

        assert windows.an_app_reads_the_text() == _DICTATED
        assert windows.transaction.finished.is_set()

    def test_a_clipboard_that_was_empty_keeps_the_dictation_as_the_usual_paste_does(self, windows: _FakeWindows) -> None:
        windows.contents.clear()
        receipts = _clipboard(windows).publish(_DICTATED)
        _keys_go_out(windows, receipts)

        windows.tick(RESTORE_TIMEOUT_SECONDS)

        assert windows.contents[_CF_UNICODETEXT] == _utf16(_DICTATED)
        assert windows.owner == 0


class TestOnePasteAfterAnother:
    def test_a_second_dictation_straight_after_saves_the_users_clipboard_not_the_first_dictation(
        self, windows: _FakeWindows,
    ) -> None:
        clipboard = _clipboard(windows)
        first = clipboard.publish("first sentence of the email.")
        _keys_go_out(windows, first)
        windows.tick(0.01)
        windows.an_app_reads_the_text()

        second = clipboard.publish("second sentence of the email.")
        _keys_go_out(windows, second)
        assert windows.an_app_reads_the_text() == "second sentence of the email."
        windows.tick(QUIET_SECONDS + 0.001)

        assert windows.contents == _what_the_preserver_can_put_back()

    def test_a_dictation_close_behind_waits_for_a_slow_app_to_read_the_one_before(
        self, windows: _FakeWindows,
    ) -> None:
        read_by_the_slow_app: list[str] = []

        class _TimePasses(InstantSleeper):
            def sleep(self, seconds: float) -> None:
                windows.tick(seconds)
                if not read_by_the_slow_app and windows.now >= 100.42:
                    read_by_the_slow_app.append(windows.an_app_reads_the_text())

        clipboard = Win32DelayedClipboard(_TimePasses(), run=windows.run, clock=lambda: windows.now)
        first = clipboard.publish("first sentence of the email.")
        _keys_go_out(windows, first)

        second = clipboard.publish("second sentence of the email.")  # 0 ms later; the app reads at 420 ms
        _keys_go_out(windows, second)

        assert read_by_the_slow_app == ["first sentence of the email."]
        assert windows.now <= 100.0 + PASTE_CONSUME_DELAY_SECONDS + QUIET_SECONDS
        assert windows.an_app_reads_the_text() == "second sentence of the email."
        windows.tick(QUIET_SECONDS + 0.001)
        assert windows.contents == _what_the_preserver_can_put_back()

    def test_a_dictation_close_behind_an_unread_one_is_held_back_no_longer_than_the_usual_half_second(
        self, windows: _FakeWindows,
    ) -> None:
        class _TimePasses(InstantSleeper):
            def sleep(self, seconds: float) -> None:
                windows.tick(seconds)

        clipboard = Win32DelayedClipboard(_TimePasses(), run=windows.run, clock=lambda: windows.now)
        first = clipboard.publish("pasted into a window that ignores Ctrl+V")
        _keys_go_out(windows, first)

        clipboard.publish("the next dictation")

        assert windows.now - 100.0 == pytest.approx(PASTE_CONSUME_DELAY_SECONDS, abs=0.006)
        assert windows.an_app_reads_the_text() == "the next dictation"

    def test_twenty_dictations_in_a_row_each_arrive_and_the_users_clipboard_survives_them_all(
        self, windows: _FakeWindows,
    ) -> None:
        clipboard = _clipboard(windows)
        arrived = []
        for index in range(20):
            receipts = clipboard.publish(f"fragment {index} ")
            _keys_go_out(windows, receipts)
            windows.tick(0.01)
            arrived.append(windows.an_app_reads_the_text())
        windows.tick(QUIET_SECONDS + 0.001)

        assert arrived == [f"fragment {index} " for index in range(20)]
        assert windows.contents == _what_the_preserver_can_put_back()


class TestWhenItCannotStart:
    def test_when_the_clipboard_cannot_be_opened_nothing_is_touched_and_the_caller_is_told(self, windows: _FakeWindows) -> None:
        windows.refuse_open = True

        with pytest.raises(ClipboardWriteError):
            _clipboard(windows).publish(_DICTATED)

        assert windows.contents == _copied_from_a_browser()

    def test_when_windows_refuses_the_promise_the_users_clipboard_is_put_back_for_the_usual_paste(
        self, windows: _FakeWindows,
    ) -> None:
        windows.refuse_promise = True

        with pytest.raises(ClipboardWriteError):
            _clipboard(windows).publish(_DICTATED)

        assert windows.contents == _what_the_preserver_can_put_back()
        assert windows.transaction.finished.is_set()

    def test_a_failed_start_does_not_hold_up_the_next_dictation(self, windows: _FakeWindows) -> None:
        clipboard = _clipboard(windows)
        windows.refuse_open = True
        with pytest.raises(ClipboardWriteError):
            clipboard.publish("lost to a busy clipboard")
        windows.refuse_open = False

        clipboard.publish(_DICTATED)

        assert windows.an_app_reads_the_text() == _DICTATED
