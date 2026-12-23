import itertools
import threading
from enum import Enum

from skryb.core.event_bus import EventBus
from skryb.core.events import StateChangedEvent


class AppState(Enum):
    LOADING = "loading"
    IDLE = "idle"
    RECORDING = "recording"
    TRANSCRIBING = "transcribing"
    ERROR = "error"


_VALID_TRANSITIONS: dict[AppState, set[AppState]] = {
    AppState.LOADING: {AppState.IDLE, AppState.RECORDING, AppState.ERROR},
    AppState.IDLE: {AppState.RECORDING, AppState.ERROR},
    AppState.RECORDING: {AppState.TRANSCRIBING, AppState.IDLE, AppState.ERROR},
    AppState.TRANSCRIBING: {AppState.RECORDING, AppState.IDLE, AppState.ERROR},
    AppState.ERROR: {AppState.IDLE},
}


class AppStateMachine:
    """What the app is doing right now.

    A recording may begin before the first model is there. Until it is, or has
    failed to load, a recording that ends goes back to ``LOADING``, not ``IDLE``.
    """

    def __init__(
        self,
        event_bus: EventBus,
        initial_state: AppState = AppState.IDLE,
    ) -> None:
        self._state = initial_state
        self._event_bus = event_bus
        self._lock = threading.Lock()
        self._loading_over = threading.Event()
        if initial_state is not AppState.LOADING:
            self._loading_over.set()

    @property
    def state(self) -> AppState:
        return self._state

    def is_loading(self) -> bool:
        """Whether the first model is still on its way, whatever else is going on."""
        return not self._loading_over.is_set()

    def wait_until_loaded(self) -> None:
        self._loading_over.wait()

    def end_loading(self, *, failed: bool = False) -> None:
        """The first model is there, or isn't coming. A recording under way goes on."""
        with self._lock:
            self._loading_over.set()
            if self._state is not AppState.LOADING:
                return
            self._state = AppState.IDLE
        steps = [AppState.LOADING, *([AppState.ERROR] if failed else []), AppState.IDLE]
        for old_state, new_state in itertools.pairwise(steps):
            self._publish(old_state, new_state)

    def transition_to(self, new_state: AppState) -> None:
        with self._lock:
            allowed = _VALID_TRANSITIONS.get(self._state, set())
            if new_state not in allowed:
                raise ValueError(
                    f"Invalid transition: {self._state.value} -> {new_state.value}"
                )
            old_state = self._state
            if old_state is AppState.LOADING and new_state is not AppState.RECORDING:
                self._loading_over.set()
            if new_state is AppState.IDLE and self.is_loading():
                new_state = AppState.LOADING
            self._state = new_state
        self._publish(old_state, new_state)

    def _publish(self, old_state: AppState, new_state: AppState) -> None:
        self._event_bus.publish(
            StateChangedEvent(
                old_state=old_state.value,
                new_state=new_state.value,
            )
        )
