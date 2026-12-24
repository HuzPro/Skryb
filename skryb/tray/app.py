import logging
import os
import threading
import time
from collections.abc import Callable
from typing import Protocol

from skryb.core.event_bus import EventBus
from skryb.core.events import (
    EngineLoadCompletedEvent,
    EngineLoadFailedEvent,
    EngineLoadStartedEvent,
    ErrorOccurredEvent,
    MicrophoneConnectedEvent,
    MicrophoneMissingEvent,
    MicrophoneSilentEvent,
    NoLastDictationEvent,
    RecordingCappedEvent,
    RetryStartedEvent,
    SessionChangedEvent,
    StateChangedEvent,
    TranscriptionFailedEvent,
    UndoUnavailableEvent,
)
from skryb.core.startup_log import finish_session_log
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.downloads.download_manager import DownloadManager
from skryb.hotkeys.listener import HotkeyListener
from skryb.recording.input_devices import short_microphone_name
from skryb.tray.duration_format import format_duration
from skryb.transcription import load_mark
from skryb.transcription_use_case import RecordAndTranscribeUseCase


_logger = logging.getLogger(__name__)

_STATE_LABELS = {
    AppState.LOADING: "Loading the model…",
    AppState.IDLE: "Ready",
    AppState.RECORDING: "Recording…",
    AppState.TRANSCRIBING: "Transcribing…",
    AppState.ERROR: "Something went wrong",
}

_QUIT_CLEANUP_TIMEOUT_SECONDS = 3.0


def _exit_now(code: int = 0) -> None:
    """End this process without running its libraries' shutdown code.

    ``os._exit`` still runs every loaded DLL's detach code. With ROCm GPU
    work nobody has waited for, such as a model that is loading or was only
    just loaded, that code spins forever, so the copy never exits and keeps
    the one-copy lock.
    """
    import ctypes
    import ctypes.wintypes as wintypes

    load_mark.clear_all()  # leaving while a model loads isn't a crash
    finish_session_log()
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess(kernel32.GetCurrentProcess(), code)
    os._exit(code)


class TrayIcon(Protocol):
    """Minimal system-tray contract used by :class:`SystemTrayApp`.

    ``run(setup)`` blocks until ``stop()`` is called (or the event loop
    exits). ``update_state`` lets the adapter re-render for the current
    app state; ``visible`` toggles the icon's visibility.
    ``set_elapsed_provider`` swaps in a callable the adapter polls on
    a timer to keep an "elapsed since recording started" indicator
    live; ``None`` clears it.
    """

    visible: bool

    def update_state(self, state: AppState, label: str) -> None: ...
    def set_elapsed_provider(
        self, provider: Callable[[], float] | None,
    ) -> None: ...
    def notify(self, title: str, message: str) -> None: ...
    def set_meeting_recording(self, recording: bool) -> None: ...
    def run(self, setup: Callable[..., None]) -> None: ...
    def stop(self) -> None: ...


class Disposable(Protocol):
    def dispose(self) -> None: ...


TrayIconFactory = Callable[..., TrayIcon]


class SystemTrayApp:
    """Composition root for the tray-resident portion of the app.

    Owns the hotkey listener, state machine wiring, and the settings
    single-instance guard. Delegates all tray-library specifics to an
    injected :class:`TrayIconFactory`, so the tray backend is swappable
    without touching this class.
    """

    def __init__(
        self,
        use_case: RecordAndTranscribeUseCase,
        state_machine: AppStateMachine,
        event_bus: EventBus,
        hotkey_listener: HotkeyListener,
        tray_factory: TrayIconFactory,
        on_open_settings: Callable[[], None] | None = None,
        download_manager: DownloadManager | None = None,
        owned_disposables: tuple[Disposable, ...] = (),
        build_status: Callable[[], str] = str,
        start_replacement: Callable[[], None] = lambda: None,
        on_quit: Callable[[], None] | None = None,
    ) -> None:
        self._use_case = use_case
        self._state_machine = state_machine
        self._event_bus = event_bus
        self._hotkey_listener = hotkey_listener
        self._tray_factory = tray_factory
        self._on_open_settings = on_open_settings
        self._download_manager = download_manager
        self._owned_disposables = owned_disposables
        # The running commit, and the one a restart would pick up.
        self._build_status = build_status
        self._start_replacement = start_replacement
        self._on_quit = on_quit
        self._icon: TrayIcon | None = None
        self._pending_engine_failure: str | None = None
        self._pending_engine_ready = False
        # ``_error_sticky`` keeps the icon in ERROR colour after an
        # error event even once the state machine has cycled back to
        # IDLE. The OS notification balloon can be silenced by Focus
        # Assist, hidden trays, or DND, so the icon is the only
        # guaranteed second channel. Cleared when the user starts a new
        # recording or retries the failed one - the implicit acknowledgement.
        self._error_sticky = False
        self._silence_reported = False
        self._meeting_recording = False
        # A picked model is loading; until it's ready, dictations use the one before.
        self._changing_model = False

        self._event_bus.subscribe(StateChangedEvent, self._handle_state_changed)
        self._event_bus.subscribe(ErrorOccurredEvent, self._handle_error)
        self._event_bus.subscribe(TranscriptionFailedEvent, self._handle_error)
        self._event_bus.subscribe(
            EngineLoadFailedEvent, self._handle_engine_load_failed,
        )
        self._event_bus.subscribe(EngineLoadStartedEvent, self._handle_model_change_started)
        self._event_bus.subscribe(EngineLoadCompletedEvent, self._handle_model_change_completed)
        self._event_bus.subscribe(
            RecordingCappedEvent, self._handle_recording_capped,
        )
        self._event_bus.subscribe(
            MicrophoneMissingEvent, self._handle_microphone_missing,
        )
        self._event_bus.subscribe(
            MicrophoneSilentEvent, self._handle_microphone_silent,
        )
        self._event_bus.subscribe(
            MicrophoneConnectedEvent, self._handle_microphone_connected,
        )
        self._event_bus.subscribe(
            NoLastDictationEvent, self._handle_no_last_dictation,
        )
        self._event_bus.subscribe(
            UndoUnavailableEvent, self._handle_undo_unavailable,
        )
        self._event_bus.subscribe(RetryStartedEvent, self._handle_retry_started)
        self._event_bus.subscribe(SessionChangedEvent, self._handle_session_changed)

    def run(self) -> None:
        self._icon = self._tray_factory(
            initial_state=self._state_machine.state,
            get_state_label=self._current_state_label,
            on_settings_clicked=(
                self._handle_settings_clicked
                if self._on_open_settings is not None
                else None
            ),
            on_quit_clicked=self.quit,
        )
        self._icon.run(setup=self._on_setup)

    def set_hotkey_listener(self, listener: HotkeyListener) -> None:
        self._hotkey_listener.stop()
        self._hotkey_listener = listener
        self._hotkey_listener.start()

    def notify(self, message: str) -> None:
        """A tray balloon, from any thread; nothing before the icon is up."""
        if self._icon is not None:
            self._icon.notify("Skryb", message)

    def meeting_recording_changed(self, recording: bool) -> None:
        """Marks the tray icon while a meeting records, from any thread."""
        self._meeting_recording = recording
        if self._icon is not None:
            self._icon.set_meeting_recording(recording)

    def pause_listener(self) -> None:
        self._hotkey_listener.pause()

    def heard_while_paused(self, is_key_down: bool, vk: int) -> None:
        """Settings keeps the keys to itself while it records a shortcut, and tells the listener of them."""
        self._hotkey_listener.heard_elsewhere(is_key_down, (vk,))

    def resume_listener(self) -> None:
        self._hotkey_listener.resume()

    def _on_setup(self, icon: TrayIcon) -> None:
        from skryb.core.host_bridge import early_held_shortcut, handoff_early_hotkey, handoff_early_tray
        from skryb.core.startup_log import milestone

        handoff_early_tray()
        icon.visible = True
        milestone("tray-visible")
        if self._meeting_recording:
            icon.set_meeting_recording(True)
        self._replay_engine_outcome(icon)
        # A dictation shortcut that is down starts its recording here. The listener has to know its keys
        # before its hook is in: they repeat all the time, and it is the one to hear them come up.
        held = early_held_shortcut()
        self._hotkey_listener.heard_elsewhere(True, held)
        self._hotkey_listener.start()
        self._replay_early_host_input(handoff_early_hotkey(), held)

    def _replay_early_host_input(self, handoff: object, held: tuple[int, ...]) -> None:
        from skryb.core.host_bridge import early_key_is_down

        activations = getattr(handoff, "dictate_activations", 0)
        deactivations = getattr(handoff, "dictate_deactivations", 0)
        if held:
            # Only the C host heard what came up before the hook was in.
            self._hotkey_listener.heard_elsewhere(False, [vk for vk in held if not early_key_is_down(vk)])
        # A dictation shortcut pressed while Skryb was still booting starts a recording now,
        # unless it was let go, or pressed again, before anybody could listen.
        elif activations > deactivations:
            self._use_case.on_hotkey_activated()
        if getattr(handoff, "open_settings_requested", False):
            self._handle_settings_clicked()

    def _replay_engine_outcome(self, icon: TrayIcon) -> None:
        if self._pending_engine_failure is not None:
            self._error_sticky = True
            icon.notify("Skryb", self._pending_engine_failure)
            icon.update_state(AppState.ERROR, _STATE_LABELS[AppState.ERROR])
            return
        if self._pending_engine_ready:
            icon.update_state(AppState.IDLE, _STATE_LABELS[AppState.IDLE])

    def _current_state_label(self) -> str:
        label = self._label_of(self._shown(self._state_machine.state))
        build = self._build_status()
        return f"{label}  ·  {build}" if build else label

    def _label_of(self, state: AppState) -> str:
        if state is AppState.TRANSCRIBING and self._state_machine.is_loading():
            state = AppState.LOADING  # the text waits for the first model
        return _STATE_LABELS.get(state, "Unknown")

    def _shown(self, state: AppState) -> AppState:
        return AppState.LOADING if self._changing_model and state is AppState.IDLE else state

    def _show(self, state: AppState) -> None:
        shown = self._shown(state)
        self._icon.update_state(shown, self._label_of(shown))

    def _handle_settings_clicked(self) -> None:
        if self._on_open_settings is None:
            return
        self._on_open_settings()

    def restart(self, *, close_windows: bool = False) -> None:
        """Quit, with a fresh copy of the app already starting in its place.

        The fresh copy waits for this one to exit, so it starts first and
        loads its libraries while this one cleans up. An open Settings window
        stays, for that copy to use, unless *close_windows*.
        """
        self._start_replacement()
        self._quit(close_windows=close_windows)

    def quit(self) -> None:
        self._quit(close_windows=True)

    def _quit(self, *, close_windows: bool) -> None:
        # Schedule a hard exit FIRST, before any cleanup. Cleanup may
        # hang on cross-thread UI operations or a stuck OS keyboard hook;
        # when that happens the timer kills the process anyway, so the
        # user never sees a "ghost" skryb process after clicking Quit.
        threading.Timer(_QUIT_CLEANUP_TIMEOUT_SECONDS, _exit_now).start()
        self._quit_cleanup(close_windows=close_windows)
        _exit_now()

    def _quit_cleanup(self, *, close_windows: bool = True) -> None:
        steps: list[tuple[str, Callable[[], None]]] = [
            ("hotkey_listener.stop", self._hotkey_listener.stop),
            ("use_case.dispose", self._use_case.dispose),
        ]
        if close_windows and self._on_quit is not None:
            steps.append(("on_quit", self._on_quit))
        steps.extend(
            ("owned_disposable.dispose", item.dispose)
            for item in self._owned_disposables
        )
        steps.extend([
            ("download_manager.shutdown", self._shutdown_download_manager),
            ("icon.stop", self._stop_icon),
            ("host_mutex.release", self._release_host_mutex),
        ])
        for step_name, step in steps:
            self._run_cleanup_step(step_name, step)

    @staticmethod
    def _run_cleanup_step(step_name: str, step: Callable[[], None]) -> None:
        try:
            step()
        except Exception:
            _logger.exception("quit cleanup step '%s' failed", step_name)

    @staticmethod
    def _release_host_mutex() -> None:
        from skryb.core.host_bridge import release_host_mutex

        release_host_mutex()

    def _shutdown_download_manager(self) -> None:
        if self._download_manager is not None:
            self._download_manager.shutdown()

    def _stop_icon(self) -> None:
        if self._icon is not None:
            self._icon.stop()

    def _handle_error(
        self, event: ErrorOccurredEvent | TranscriptionFailedEvent
    ) -> None:
        if self._icon is None:
            return
        failed = "Skryb couldn't turn that into text. " if isinstance(event, TranscriptionFailedEvent) else ""
        self._icon.notify("Skryb", failed + event.error)
        self._mark_error()

    def _mark_error(self) -> None:
        """Turn the icon to ERROR, whatever the state machine says: balloons can be silenced by Focus Assist or DND.

        While somebody dictates it waits for the end of that, so a recording never looks over when it isn't.
        """
        self._error_sticky = True
        if self._state_machine.state not in (AppState.RECORDING, AppState.TRANSCRIBING):
            self._show(AppState.ERROR)

    def _handle_recording_capped(self, event: RecordingCappedEvent) -> None:
        if self._icon is None:
            return
        self._icon.notify(
            "Skryb",
            f"Recording stopped, because it reached your limit of "
            f"{format_duration(event.max_duration_seconds)}.",
        )

    def _handle_microphone_missing(self, event: MicrophoneMissingEvent) -> None:
        if self._icon is None:
            return
        self._icon.notify(
            "Skryb",
            f"Skryb can't use {short_microphone_name(event.name)} right now, "
            "so it's using the same microphone as Windows.",
        )

    def _handle_microphone_silent(self, event: MicrophoneSilentEvent) -> None:
        # Once per recording: a microphone that cuts in and out would
        # otherwise stack up balloons.
        if self._icon is None or self._silence_reported:
            return
        self._silence_reported = True
        self._icon.notify(
            "Skryb",
            f"No sound from {event.device_name}. Check it isn't muted, or pick "
            "another microphone in the tray menu.",
        )

    def _handle_microphone_connected(self, event: MicrophoneConnectedEvent) -> None:
        if self._icon is None:
            return
        if event.will_be_used:
            message = f"Your next dictation will use {event.name}."
        else:
            message = (
                f"Found {event.name}. To use it, pick it under Microphone "
                "in the tray menu."
            )
        self._icon.notify("Skryb", message)

    def _handle_no_last_dictation(self, _event: NoLastDictationEvent) -> None:
        if self._icon is None:
            return
        self._icon.notify("Skryb", "You haven't dictated anything yet.")

    def _handle_undo_unavailable(self, _event: UndoUnavailableEvent) -> None:
        if self._icon is None:
            return
        self._icon.notify("Skryb", "Nothing to undo here.")

    def _handle_retry_started(self, _event: RetryStartedEvent) -> None:
        self._error_sticky = False
        if self._icon is None:
            return
        state = self._state_machine.state
        self._icon.update_state(state, _STATE_LABELS.get(state, "Unknown"))

    def _handle_session_changed(self, event: SessionChangedEvent) -> None:
        self._hotkey_listener.session_changed(event.change)

    def _handle_model_change_started(self, _event: EngineLoadStartedEvent) -> None:
        self._error_sticky = False
        self._changing_model = True
        if self._icon is not None:
            self._show(self._state_machine.state)

    def _handle_model_change_completed(self, event: EngineLoadCompletedEvent) -> None:
        if self._is_about_the_old_model(event):
            return
        if not event.model_name:
            self._error_sticky = False  # the model in use is there again
        self._changing_model = False
        if self._icon is not None and not self._error_sticky:
            self._show(self._state_machine.state)

    def _is_about_the_old_model(self, event: EngineLoadCompletedEvent | EngineLoadFailedEvent) -> bool:
        """While another model loads in its place, how the old one is doing is no news."""
        return self._changing_model and not event.model_name

    def _handle_engine_load_failed(self, event: EngineLoadFailedEvent) -> None:
        if self._is_about_the_old_model(event):
            return
        self._changing_model = False
        message = f"The model didn't load. {event.error}"
        self._pending_engine_failure = message
        self._pending_engine_ready = False
        if self._icon is None:
            return
        self._icon.notify("Skryb", message)
        self._mark_error()

    def _handle_state_changed(self, event: StateChangedEvent) -> None:
        if (
            event.old_state == AppState.LOADING.value
            and event.new_state == AppState.IDLE.value
        ):
            self._pending_engine_ready = True
            self._pending_engine_failure = None
        if self._icon is None:
            return
        new_state = AppState(event.new_state)
        if new_state == AppState.RECORDING:
            self._error_sticky = False
            self._silence_reported = False
        # The elapsed-time provider tracks the domain state, not the
        # icon presentation - install/clear it regardless of whether
        # the error sticky is suppressing the icon update.
        self._update_elapsed_tracking(
            old_state=AppState(event.old_state),
            new_state=new_state,
        )
        if self._error_sticky and new_state == AppState.IDLE:
            if event.old_state == AppState.ERROR.value:
                return
            new_state = AppState.ERROR
        self._show(new_state)

    def _update_elapsed_tracking(
        self, *, old_state: AppState, new_state: AppState,
    ) -> None:
        if new_state == AppState.RECORDING:
            recording_started_at = time.monotonic()
            self._icon.set_elapsed_provider(
                lambda: time.monotonic() - recording_started_at,
            )
            return
        if old_state == AppState.RECORDING:
            self._icon.set_elapsed_provider(None)
