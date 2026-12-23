"""Keeps the PC awake while Skryb records or transcribes a meeting.

Windows counts only the mouse and keyboard as someone being there, so it would
switch off and lock the screen in the middle of a long dictation, and send the
PC to sleep during a meeting. `powercfg /requests` lists what Skryb asks for.
"""

import ctypes
import functools
import logging
import threading
from ctypes import wintypes

from skryb.core.event_bus import EventBus
from skryb.core.events import (
    DomainEvent,
    RecordingPausedEvent,
    RecordingResumedEvent,
    StateChangedEvent,
)
from skryb.core.state_machine import AppState

_logger = logging.getLogger(__name__)

SCREEN, SYSTEM = 0, 1  # POWER_REQUEST_TYPE
_SIMPLE_STRING = 1


class _ReasonContext(ctypes.Structure):
    _fields_ = [
        ("version", wintypes.ULONG),
        ("flags", wintypes.DWORD),
        ("text", wintypes.LPWSTR),
        ("rest_of_union", ctypes.c_void_p * 2),
    ]


class StayAwake:
    """One reason to stay awake, on or off, from any thread."""

    def __init__(self, reason: str, *kinds: int) -> None:
        self._reason = reason
        self._kinds = kinds
        self._held = False
        self._turn = threading.Lock()

    def hold(self, wanted: bool) -> None:
        with self._turn:
            if wanted == self._held:
                return
            self._held = wanted
            for kind in self._kinds:
                if not _change(self._request, kind, wanted):
                    _logger.warning("Windows refused to %s awake.", "stay" if wanted else "stop staying")

    @functools.cached_property
    def _request(self) -> int:
        return _open_request(self._reason)


def stay_awake_while_dictating(event_bus: EventBus) -> None:
    awake = StayAwake("Skryb is recording what you say.", SYSTEM, SCREEN)

    def on_state(event: DomainEvent) -> None:
        awake.hold(isinstance(event, StateChangedEvent) and event.new_state == AppState.RECORDING.value)

    event_bus.subscribe(StateChangedEvent, on_state)
    event_bus.subscribe(RecordingPausedEvent, lambda _event: awake.hold(False))
    event_bus.subscribe(RecordingResumedEvent, lambda _event: awake.hold(True))


def _open_request(reason: str) -> int:
    create = ctypes.windll.kernel32.PowerCreateRequest
    create.restype = wintypes.HANDLE
    context = _ReasonContext(version=0, flags=_SIMPLE_STRING, text=reason)
    return create(ctypes.byref(context))


def _change(request: int, kind: int, wanted: bool) -> bool:
    kernel32 = ctypes.windll.kernel32
    change = kernel32.PowerSetRequest if wanted else kernel32.PowerClearRequest
    return bool(change(wintypes.HANDLE(request), kind))
