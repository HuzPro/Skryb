"""Tests for :class:`Win32ClipboardWriter`.

Same fake-Win32 strategy as ``test_win32_clipboard_preserver.py``:
an in-memory dict represents the clipboard, method calls are intercepted
via monkeypatch.  We test observable outcomes (what ends up in the
clipboard, what exception is raised) rather than call sequences.
"""

import threading

import pytest

from tests.fakes import InstantSleeper
from skryb.output.clipboard_write_error import ClipboardWriteError
from skryb.output.clipboard_writer import ClipboardWriter
from skryb.output.win32_clipboard_writer import Win32ClipboardWriter


_MODULE = "skryb.output.win32_clipboard_writer"

_CF_UNICODETEXT = 13


# ---------------------------------------------------------------------------
# Fake Win32 clipboard (write-side only)
# ---------------------------------------------------------------------------


class _FakeWin32Clipboard:
    """Minimal fake covering only the operations Win32ClipboardWriter uses."""

    def __init__(self) -> None:
        self.open_should_fail: bool = False
        self.global_alloc_should_fail: bool = False
        self.global_lock_should_fail: bool = False
        self.set_clipboard_data_should_fail: bool = False
        self._next_handle: int = 1
        self._memory: dict[int, bytes] = {}
        self.clipboard: dict[int, bytes] = {}
        self.registered: dict[str, int] = {}
        self.unregistrable: set[str] = set()

    # --- user32 ---

    def OpenClipboard(self, hwnd) -> int:  # noqa: N802
        return 0 if self.open_should_fail else 1

    def CloseClipboard(self) -> int:  # noqa: N802
        return 1

    def EmptyClipboard(self) -> int:  # noqa: N802
        self.clipboard.clear()
        return 1

    def SetClipboardData(self, fmt: int, handle):  # noqa: N802
        if self.set_clipboard_data_should_fail:
            return None
        self.clipboard[fmt] = self._memory.get(handle, b"")
        return handle

    def RegisterClipboardFormatW(self, name: str) -> int:  # noqa: N802
        if name in self.unregistrable:
            return 0
        return self.registered.setdefault(name, 0xC000 + len(self.registered))

    def marker(self, name: str) -> int | None:
        data = self.clipboard.get(self.registered.get(name, -1))
        return None if data is None else int.from_bytes(data, "little")

    # --- kernel32 ---

    def GlobalAlloc(self, flags: int, size: int):  # noqa: N802
        if self.global_alloc_should_fail:
            return 0
        handle = self._next_handle
        self._next_handle += 1
        self._memory[handle] = b"\x00" * size
        return handle

    def GlobalLock(self, handle):  # noqa: N802
        if self.global_lock_should_fail:
            return 0
        return handle

    def GlobalUnlock(self, handle) -> int:  # noqa: N802
        return 1

    # --- ctypes helper ---

    def memmove(self, dest, src, size: int) -> None:
        if isinstance(src, (bytes, bytearray)):
            self._memory[dest] = bytes(src)[:size]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def fake_clipboard(monkeypatch: pytest.MonkeyPatch) -> _FakeWin32Clipboard:
    from types import SimpleNamespace

    fake = _FakeWin32Clipboard()
    fake_user32 = SimpleNamespace(
        OpenClipboard=fake.OpenClipboard,
        CloseClipboard=fake.CloseClipboard,
        EmptyClipboard=fake.EmptyClipboard,
        SetClipboardData=fake.SetClipboardData,
        RegisterClipboardFormatW=fake.RegisterClipboardFormatW,
    )
    fake_kernel32 = SimpleNamespace(
        GlobalAlloc=fake.GlobalAlloc,
        GlobalLock=fake.GlobalLock,
        GlobalUnlock=fake.GlobalUnlock,
    )
    monkeypatch.setattr(f"{_MODULE}._user32", fake_user32)
    monkeypatch.setattr(f"{_MODULE}._kernel32", fake_kernel32)
    monkeypatch.setattr(f"{_MODULE}._memmove", fake.memmove)
    return fake


# ---------------------------------------------------------------------------
# Behavioural tests
# ---------------------------------------------------------------------------


class TestWin32ClipboardWriterSetsText:
    def test_should_write_text_to_clipboard_as_unicodetext(
        self, fake_clipboard: _FakeWin32Clipboard
    ) -> None:
        writer = Win32ClipboardWriter(InstantSleeper())

        writer.set_text("hello")

        assert _CF_UNICODETEXT in fake_clipboard.clipboard
        assert fake_clipboard.clipboard[_CF_UNICODETEXT] == "hello\0".encode("utf-16-le")

    def test_should_write_empty_string_without_crashing(
        self, fake_clipboard: _FakeWin32Clipboard
    ) -> None:
        writer = Win32ClipboardWriter(InstantSleeper())

        writer.set_text("")

        assert _CF_UNICODETEXT in fake_clipboard.clipboard

    def test_should_write_unicode_text_correctly(
        self, fake_clipboard: _FakeWin32Clipboard
    ) -> None:
        writer = Win32ClipboardWriter(InstantSleeper())

        writer.set_text("café ✓")

        assert fake_clipboard.clipboard[_CF_UNICODETEXT] == "café ✓\0".encode("utf-16-le")


class TestAFrozenAppCopiedLast:
    def test_skrybs_windows_stay_alive_while_windows_waits_for_it_to_let_the_clipboard_go(
        self, fake_clipboard: _FakeWin32Clipboard, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        a_window_was_drawn = threading.Event()
        drawn_while_waiting: list[bool] = []

        class _GuiThread(InstantSleeper):
            def sleep(self, seconds: float) -> None:
                a_window_was_drawn.set()

        def empty_once_the_frozen_app_has_had_its_time() -> int:
            drawn_while_waiting.append(a_window_was_drawn.wait(5))
            return fake_clipboard.EmptyClipboard()

        monkeypatch.setattr(f"{_MODULE}._user32.EmptyClipboard", empty_once_the_frozen_app_has_had_its_time)

        Win32ClipboardWriter(_GuiThread()).set_text("Tell Zoë the figures are in cell B12 🙂")

        assert drawn_while_waiting == [True]
        assert fake_clipboard.clipboard == {
            _CF_UNICODETEXT: "Tell Zoë the figures are in cell B12 🙂\0".encode("utf-16-le"),
        }

    def test_when_it_never_lets_go_the_error_says_what_happened_and_what_to_do(
        self, fake_clipboard: _FakeWin32Clipboard, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        app_closed, text_there_after_all = threading.Event(), threading.Event()
        monkeypatch.setattr("skryb.output.sleeper._LONGEST_WAIT_SECONDS", 0.05)
        monkeypatch.setattr(f"{_MODULE}._user32.EmptyClipboard", lambda: app_closed.wait(5))
        monkeypatch.setattr(f"{_MODULE}._user32.CloseClipboard", text_there_after_all.set)

        with pytest.raises(ClipboardWriteError) as refused:
            Win32ClipboardWriter(InstantSleeper()).set_text("Tell Zoë the figures are in cell B12 🙂")
        app_closed.set()

        assert text_there_after_all.wait(5)  # by the thread that stayed behind, which must not outlive this stand-in
        assert str(refused.value) == (
            "The app you copied from last isn't responding, so Skryb couldn't use the clipboard. "
            "Give it a moment or close it, then try again."
        )


class TestWin32ClipboardWriterFailures:
    def test_should_raise_when_open_clipboard_fails(
        self, fake_clipboard: _FakeWin32Clipboard
    ) -> None:
        fake_clipboard.open_should_fail = True
        writer = Win32ClipboardWriter(InstantSleeper())

        with pytest.raises(ClipboardWriteError):
            writer.set_text("text")

    def test_should_raise_when_global_alloc_fails(
        self, fake_clipboard: _FakeWin32Clipboard
    ) -> None:
        fake_clipboard.global_alloc_should_fail = True
        writer = Win32ClipboardWriter(InstantSleeper())

        with pytest.raises(ClipboardWriteError):
            writer.set_text("text")

    def test_should_raise_when_global_lock_fails(
        self, fake_clipboard: _FakeWin32Clipboard
    ) -> None:
        # This is the root cause of the production bug: GlobalLock can return
        # NULL with errno == 0, which pyperclip's CheckedCall does not catch,
        # leading to memmove(NULL, ...) and a silent process-killing segfault.
        # Win32ClipboardWriter must raise ClipboardWriteError instead.
        fake_clipboard.global_lock_should_fail = True
        writer = Win32ClipboardWriter(InstantSleeper())

        with pytest.raises(ClipboardWriteError):
            writer.set_text("text")

    def test_should_raise_when_set_clipboard_data_fails(
        self, fake_clipboard: _FakeWin32Clipboard
    ) -> None:
        fake_clipboard.set_clipboard_data_should_fail = True
        writer = Win32ClipboardWriter(InstantSleeper())

        with pytest.raises(ClipboardWriteError):
            writer.set_text("text")


class TestWin32ClipboardWriterIsAClipboardWriter:
    def test_should_satisfy_clipboard_writer_protocol(self) -> None:
        writer = Win32ClipboardWriter(InstantSleeper())

        assert isinstance(writer, ClipboardWriter)


_DICTATED = "Send Zoë the Q3 figures — “Año Nuevo” sheet, cell B12, by 5 pm 🙂"


class TestKeepingDictationsOutOfClipboardHistory:
    def test_by_default_the_clipboard_carries_the_text_and_no_history_markers(
        self, fake_clipboard: _FakeWin32Clipboard
    ) -> None:
        Win32ClipboardWriter(InstantSleeper()).set_text(_DICTATED)

        assert list(fake_clipboard.clipboard) == [_CF_UNICODETEXT]

    def test_with_the_setting_on_windows_is_told_not_to_keep_or_sync_the_dictation(
        self, fake_clipboard: _FakeWin32Clipboard
    ) -> None:
        Win32ClipboardWriter(InstantSleeper(), keep_out_of_history=lambda: True).set_text(_DICTATED)

        assert fake_clipboard.marker("ExcludeClipboardContentFromMonitorProcessing") == 1
        assert fake_clipboard.marker("CanIncludeInClipboardHistory") == 0
        assert fake_clipboard.marker("CanUploadToCloudClipboard") == 0
        assert fake_clipboard.clipboard[_CF_UNICODETEXT] == (_DICTATED + "\0").encode("utf-16-le")

    def test_each_marker_is_a_four_byte_number_as_windows_expects(
        self, fake_clipboard: _FakeWin32Clipboard
    ) -> None:
        Win32ClipboardWriter(InstantSleeper(), keep_out_of_history=lambda: True).set_text(_DICTATED)

        markers = [data for fmt, data in fake_clipboard.clipboard.items() if fmt != _CF_UNICODETEXT]
        assert sorted(markers) == [bytes(4), bytes(4), b"\x01\x00\x00\x00"]

    def test_the_setting_is_read_at_every_write_so_it_needs_no_restart(
        self, fake_clipboard: _FakeWin32Clipboard
    ) -> None:
        setting = {"on": False}
        writer = Win32ClipboardWriter(InstantSleeper(), keep_out_of_history=lambda: setting["on"])

        writer.set_text("first dictation")
        assert fake_clipboard.marker("CanIncludeInClipboardHistory") is None
        setting["on"] = True
        writer.set_text("second dictation")
        assert fake_clipboard.marker("CanIncludeInClipboardHistory") == 0
        setting["on"] = False
        writer.set_text("third dictation")
        assert list(fake_clipboard.clipboard) == [_CF_UNICODETEXT]

    def test_a_marker_windows_refuses_never_costs_the_dictation(
        self, fake_clipboard: _FakeWin32Clipboard
    ) -> None:
        fake_clipboard.unregistrable.add("CanUploadToCloudClipboard")

        Win32ClipboardWriter(InstantSleeper(), keep_out_of_history=lambda: True).set_text(_DICTATED)

        assert fake_clipboard.clipboard[_CF_UNICODETEXT] == (_DICTATED + "\0").encode("utf-16-le")
        assert fake_clipboard.marker("CanIncludeInClipboardHistory") == 0
        assert fake_clipboard.marker("CanUploadToCloudClipboard") is None
