import ctypes
from collections.abc import Callable, Iterable

from skryb.core.events import SessionChange
from skryb.hotkeys.listener import HotkeyListener


class FakeHotkeyListener(HotkeyListener):
    """In-memory HotkeyListener that counts its lifecycle calls."""

    def __init__(self) -> None:
        self.start_calls: int = 0
        self.stop_calls: int = 0
        self.pause_calls: int = 0
        self.resume_calls: int = 0
        self.heard: list[tuple[bool, tuple[int, ...]]] = []
        self.session_changes: list[SessionChange] = []

    def start(self, take_over: Callable[[], Iterable[int]] = tuple) -> None:
        self.start_calls += 1

    def stop(self) -> None:
        self.stop_calls += 1

    def pause(self) -> None:
        self.pause_calls += 1

    def resume(self) -> None:
        self.resume_calls += 1

    def heard_elsewhere(self, is_key_down: bool, vks: Iterable[int]) -> None:
        self.heard.append((is_key_down, tuple(vks)))

    def session_changed(self, change: SessionChange) -> None:
        self.session_changes.append(change)


def raw_input_says(vk: int, flags: int, place: int, extra: int = 0) -> Callable[..., int]:
    """In place of Windows' GetRawInputData."""
    def get_raw_input_data(_handle: int, _what: int, into: object, _size: object, _header: int) -> int:
        raw = into._obj
        raw.VKey, raw.Flags, raw.MakeCode, raw.ExtraInformation = vk, flags, place, extra
        return ctypes.sizeof(raw)
    return get_raw_input_data


class FakeClock:
    """A monotonic clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakeTimer:
    def __init__(self, cancelled: list[bool]) -> None:
        self._cancelled = cancelled

    def start(self) -> None:
        pass

    def cancel(self) -> None:
        self._cancelled[0] = True


class FakeTimers:
    """Timers that only fire when the test says their time has come."""

    def __init__(self) -> None:
        self.pending: list[tuple[float, list[bool], Callable[[], None]]] = []

    def make(self, seconds: float, action: Callable[[], None]) -> FakeTimer:
        cancelled = [False]
        self.pending.append((seconds, cancelled, action))
        return FakeTimer(cancelled)

    def fire_all(self) -> None:
        pending, self.pending = self.pending, []
        for _seconds, cancelled, action in pending:
            if not cancelled[0]:
                action()
