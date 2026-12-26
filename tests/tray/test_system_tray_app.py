from unittest.mock import MagicMock, call, patch

import pytest

from skryb.core import host_bridge
from skryb.core.event_bus import SimpleEventBus
from skryb.core.events import (
    MicrophoneConnectedEvent,
    MicrophoneMissingEvent,
    MicrophoneSilentEvent,
    EngineLoadCompletedEvent,
    EngineLoadFailedEvent,
    EngineLoadStartedEvent,
    ErrorOccurredEvent,
    RecordingCappedEvent,
    SessionChange,
    SessionChangedEvent,
    StateChangedEvent,
    TranscriptionFailedEvent,
)
from skryb.core.host_bridge import EarlyHotkeyHandoff
from skryb.core.state_machine import AppState, AppStateMachine
from skryb.tray.app import SystemTrayApp, format_duration


def _build_app(on_open_settings=None, tray_factory=None):
    use_case = MagicMock()
    event_bus = SimpleEventBus()
    state_machine = AppStateMachine(event_bus=event_bus)
    listener = MagicMock()
    return SystemTrayApp(
        use_case=use_case,
        state_machine=state_machine,
        event_bus=event_bus,
        hotkey_listener=listener,
        tray_factory=tray_factory or (lambda **kwargs: MagicMock()),
        on_open_settings=on_open_settings,
    )


class TestLockUnlockSleepAndWake:
    @pytest.mark.parametrize("change", SessionChange)
    def test_the_shortcuts_in_use_hear_of_it(self, change):
        app = _build_app()
        listener = MagicMock()
        app.set_hotkey_listener(listener)

        app._event_bus.publish(SessionChangedEvent(change=change))

        listener.session_changed.assert_called_once_with(change)


class TestQuitHandling:
    """Quit must reliably terminate the process even when one of the
    cleanup steps hangs. The strategy is to schedule an unconditional
    hard-exit via a timer *before* running cleanup, so the timer fires
    if cleanup itself never finishes. Cleanup also runs inline on the
    GUI thread because the Qt tray icon operations are not safe from
    background threads on Windows.
    """

    def _build_app_with_mocks(self):
        use_case = MagicMock()
        listener = MagicMock()
        download_manager = MagicMock()
        icon = MagicMock()
        app = SystemTrayApp(
            use_case=use_case,
            state_machine=AppStateMachine(event_bus=SimpleEventBus()),
            event_bus=SimpleEventBus(),
            hotkey_listener=listener,
            tray_factory=lambda **kwargs: icon,
            download_manager=download_manager,
        )
        # Inject the icon as if ``run`` had assigned it. This is the
        # state ``quit`` operates in.
        app._icon = icon
        return app, use_case, listener, download_manager, icon

    def test_should_end_the_process_after_cleanup_runs(self):
        with (
            patch("skryb.tray.app.threading.Timer"),
            patch("skryb.tray.app._exit_now") as exit_now,
        ):
            app, *_ = self._build_app_with_mocks()

            app.quit()

            exit_now.assert_called_with()

    def test_should_schedule_hard_exit_timer_before_cleanup_starts(self):
        with (
            patch("skryb.tray.app.threading.Timer") as Timer,
            patch("skryb.tray.app._exit_now") as exit_now,
        ):
            app, *_ = self._build_app_with_mocks()

            app.quit()

            Timer.assert_called_once()
            interval, callback = Timer.call_args.args
            assert interval > 0
            # The timer's job is to force-exit if cleanup hangs.
            # Verify the callback actually terminates by invoking it
            # and confirming ``_exit_now`` fires.
            exit_now.reset_mock()
            callback()
            exit_now.assert_called_with()
            Timer.return_value.start.assert_called_once()

    def test_should_run_cleanup_steps_in_documented_order(self):
        with (
            patch("skryb.tray.app.threading.Timer"),
            patch("skryb.tray.app._exit_now"),
        ):
            app, use_case, listener, download_manager, icon = (
                self._build_app_with_mocks()
            )
            call_order: list[str] = []
            listener.stop.side_effect = lambda: call_order.append("listener")
            use_case.dispose.side_effect = lambda: call_order.append("use_case")
            download_manager.shutdown.side_effect = (
                lambda: call_order.append("downloads")
            )
            icon.stop.side_effect = lambda: call_order.append("icon")

            app.quit()

            assert call_order == ["listener", "use_case", "downloads", "icon"]

    def test_should_continue_remaining_cleanup_when_one_step_raises(self):
        with (
            patch("skryb.tray.app.threading.Timer"),
            patch("skryb.tray.app._exit_now"),
        ):
            app, use_case, listener, download_manager, icon = (
                self._build_app_with_mocks()
            )
            use_case.dispose.side_effect = RuntimeError("dispose broke")

            app.quit()

            # Listener.stop ran (it was step 1, before the raising one).
            listener.stop.assert_called_once()
            # download_manager + icon still ran despite the earlier raise.
            download_manager.shutdown.assert_called_once()
            icon.stop.assert_called_once()

    def test_quitting_closes_open_windows_before_exiting(self):
        closed: list[str] = []
        app = SystemTrayApp(
            use_case=MagicMock(),
            state_machine=AppStateMachine(event_bus=SimpleEventBus()),
            event_bus=SimpleEventBus(),
            hotkey_listener=MagicMock(),
            tray_factory=lambda **kwargs: MagicMock(),
            on_quit=lambda: closed.append("windows"),
        )
        app._icon = MagicMock()
        with (
            patch("skryb.tray.app.threading.Timer"),
            patch("skryb.tray.app._exit_now"),
        ):
            app.quit()

        assert closed == ["windows"]


class TestErrorNotification:
    def test_should_notify_on_error_occurred_event(self):
        icon = MagicMock()

        def factory(**kwargs):
            icon.run.side_effect = lambda setup: setup(icon)
            return icon

        app = _build_app(tray_factory=factory)
        app.run()

        app._event_bus.publish(
            ErrorOccurredEvent(error="Clipboard write failed.")
        )

        icon.notify.assert_called_once_with(
            "Skryb", "Clipboard write failed."
        )

    def test_should_notify_on_transcription_failed_event(self):
        icon = MagicMock()

        def factory(**kwargs):
            icon.run.side_effect = lambda setup: setup(icon)
            return icon

        app = _build_app(tray_factory=factory)
        app.run()

        app._event_bus.publish(
            TranscriptionFailedEvent(error="The disk is full.")
        )

        icon.notify.assert_called_once_with("Skryb", "Skryb couldn't turn that into text. The disk is full.")

    def test_should_notify_user_when_recording_is_auto_capped(self):
        icon = MagicMock()

        def factory(**kwargs):
            icon.run.side_effect = lambda setup: setup(icon)
            return icon

        app = _build_app(tray_factory=factory)
        app.run()

        app._event_bus.publish(
            RecordingCappedEvent(max_duration_seconds=600.0)
        )

        icon.notify.assert_called_once()
        args = icon.notify.call_args.args
        assert args[0] == "Skryb"
        assert "10:00" in args[1] or "10 min" in args[1]


class TestEngineLoadFailureNotification:
    """When the background engine load fails, the user must see the
    actionable reason (e.g. "nano-parakeet not installed: pip install
    nano-parakeet") rather than a silently stuck LOADING icon or an
    empty clipboard on the next hotkey press.
    """

    def _build_app_with_icon(self):
        icon = MagicMock()

        def factory(**kwargs):
            icon.run.side_effect = lambda setup: setup(icon)
            return icon

        app = _build_app(tray_factory=factory)
        app.run()
        return app, icon

    def test_should_notify_user_when_engine_load_fails(self):
        app, icon = self._build_app_with_icon()

        app._event_bus.publish(
            EngineLoadFailedEvent(
                model_name="nemotron-speech-streaming-en-0.6b",
                error="nano-parakeet not installed: pip install nano-parakeet",
            )
        )

        icon.notify.assert_called_once()
        args = icon.notify.call_args.args
        assert args[0] == "Skryb"
        assert "nano-parakeet not installed" in args[1]

    def test_should_flip_icon_to_error_when_engine_load_fails(self):
        # Tray balloons can be silenced by Focus Assist or DND; the
        # icon is the second channel that must reflect the broken
        # state regardless of notification visibility.
        app, icon = self._build_app_with_icon()
        icon.update_state.reset_mock()

        app._event_bus.publish(
            EngineLoadFailedEvent(model_name="parakeet-ultra", error="missing")
        )

        icon.update_state.assert_any_call(AppState.ERROR, "Something went wrong")

    def test_should_replay_failure_that_arrived_before_icon_attachment(self):
        icon = MagicMock()

        def factory(**kwargs):
            icon.run.side_effect = lambda setup: setup(icon)
            return icon

        app = _build_app(tray_factory=factory)
        app._event_bus.publish(
            EngineLoadFailedEvent(model_name="parakeet-ultra", error="load failed early")
        )

        app.run()

        icon.notify.assert_called_once_with("Skryb", "The model didn't load. load failed early")
        icon.update_state.assert_called_with(AppState.ERROR, "Something went wrong")

    def test_should_replay_ready_state_that_arrived_before_icon_attachment(self):
        icon = MagicMock()

        def factory(**kwargs):
            icon.run.side_effect = lambda setup: setup(icon)
            return icon

        app = _build_app(tray_factory=factory)
        app._event_bus.publish(
            StateChangedEvent(old_state="loading", new_state="idle")
        )

        app.run()

        icon.update_state.assert_called_with(AppState.IDLE, "Ready")


class TestAShortcutPressedWhileSkrybWasStillBooting:
    @pytest.mark.parametrize(("presses", "ends", "starts"), [
        pytest.param(1, 0, 1, id="pressed once, or still held"),
        pytest.param(2, 1, 1, id="pressed three times"),
        pytest.param(1, 1, 0, id="held and let go, or pressed twice"),
        pytest.param(0, 0, 0, id="never pressed"),
    ])
    def test_starts_one_recording_unless_it_is_already_over(self, presses, ends, starts, monkeypatch):
        monkeypatch.setattr(
            host_bridge, "handoff_early_hotkey", lambda: EarlyHotkeyHandoff(True, presses, ends, False),
        )
        icon = MagicMock()
        icon.run.side_effect = lambda setup: setup(icon)
        app = _build_app(tray_factory=lambda **_kwargs: icon)

        app.run()

        assert app._use_case.on_hotkey_activated.call_count == starts
        app._use_case.on_hotkey_deactivated.assert_not_called()

    def test_is_the_listeners_when_still_down_before_it_starts_and_comes_up_there_when_let_go_meanwhile(self, monkeypatch):
        ctrl, win = 0xA2, 0x5B
        monkeypatch.setattr(host_bridge, "early_held_shortcut", lambda: (ctrl, win))
        monkeypatch.setattr(host_bridge, "early_key_is_down", lambda vk: vk == win)
        monkeypatch.setattr(
            host_bridge, "handoff_early_hotkey", lambda: EarlyHotkeyHandoff(True, 1, 0, False),
        )
        icon = MagicMock()
        icon.run.side_effect = lambda setup: setup(icon)
        app = _build_app(tray_factory=lambda **_kwargs: icon)

        app.run()

        assert app._hotkey_listener.mock_calls == [
            call.heard_elsewhere(True, (ctrl, win)), call.start(), call.heard_elsewhere(False, [ctrl]),
        ]
        app._use_case.on_hotkey_activated.assert_not_called()


class TestChangingTheModel:
    _LOADING = (AppState.LOADING, "Loading the model…")

    def _build_app_with_icon(self):
        icon = MagicMock()
        icon.run.side_effect = lambda setup: setup(icon)
        app = _build_app(tray_factory=lambda **_kwargs: icon)
        app.run()
        return app, app._event_bus.publish, lambda: icon.update_state.call_args.args

    def test_the_icon_and_the_menu_say_loading_until_the_picked_model_is_ready(self):
        app, publish, shown = self._build_app_with_icon()

        publish(EngineLoadStartedEvent(model_name="qwen3-asr-1.7b"))

        assert shown() == self._LOADING
        assert app._current_state_label() == "Loading the model…"

        publish(EngineLoadCompletedEvent(model_name="qwen3-asr-1.7b"))

        assert shown() == (AppState.IDLE, "Ready")
        assert app._current_state_label() == "Ready"

    def test_a_dictation_meanwhile_shows_as_always_and_then_it_is_loading_again(self):
        app, publish, shown = self._build_app_with_icon()
        publish(EngineLoadStartedEvent(model_name="qwen3-asr-1.7b"))

        app._state_machine.transition_to(AppState.RECORDING)
        assert shown() == (AppState.RECORDING, "Recording…")
        assert app._current_state_label() == "Recording…"

        app._state_machine.transition_to(AppState.TRANSCRIBING)
        app._state_machine.transition_to(AppState.IDLE)
        assert shown() == self._LOADING

    def test_a_model_that_does_not_load_shows_the_error_until_another_one_is_picked(self):
        app, publish, shown = self._build_app_with_icon()
        publish(EngineLoadStartedEvent(model_name="qwen3-asr-1.7b"))

        publish(EngineLoadFailedEvent(model_name="qwen3-asr-1.7b", error="Not enough graphics memory."))

        assert shown() == (AppState.ERROR, "Something went wrong")
        assert app._current_state_label() == "Ready"

        publish(EngineLoadStartedEvent(model_name="parakeet-ultra"))
        assert shown() == self._LOADING

    def test_an_error_while_a_model_loads_stays_on_the_icon_when_the_model_is_ready(self):
        _app, publish, shown = self._build_app_with_icon()
        publish(EngineLoadStartedEvent(model_name="qwen3-asr-1.7b"))
        publish(ErrorOccurredEvent(error="Clipboard write failed."))

        publish(EngineLoadCompletedEvent(model_name="qwen3-asr-1.7b"))

        assert shown() == (AppState.ERROR, "Something went wrong")

    def test_an_old_model_that_cannot_come_back_from_its_rest_says_nothing_about_the_new_one(self):
        app, publish, shown = self._build_app_with_icon()
        publish(EngineLoadStartedEvent(model_name="parakeet-ultra"))

        publish(EngineLoadFailedEvent(error="Not enough graphics memory."))
        assert shown() == self._LOADING
        app._icon.notify.assert_not_called()

        publish(EngineLoadCompletedEvent())
        assert shown() == self._LOADING

        publish(EngineLoadCompletedEvent(model_name="parakeet-ultra"))
        assert shown() == (AppState.IDLE, "Ready")

    def test_the_icon_is_as_always_once_the_model_in_use_is_back_from_a_rest_it_could_not_end(self):
        _app, publish, shown = self._build_app_with_icon()
        publish(EngineLoadFailedEvent(error="Not enough graphics memory."))
        assert shown() == (AppState.ERROR, "Something went wrong")

        publish(EngineLoadCompletedEvent())

        assert shown() == (AppState.IDLE, "Ready")

    def test_a_model_change_before_the_icon_is_up_is_no_problem(self):
        app = _build_app()

        app._event_bus.publish(EngineLoadStartedEvent(model_name="qwen3-asr-1.7b"))
        assert app._current_state_label() == "Loading the model…"
        app._event_bus.publish(EngineLoadCompletedEvent(model_name="qwen3-asr-1.7b"))
        assert app._current_state_label() == "Ready"


class TestErrorIconStickiness:
    """The tray balloon notification can be silently suppressed by
    Focus Assist, Do Not Disturb, or a hidden notification area. A
    second, persistent visual channel - the tray icon itself - must
    keep the ERROR state visible until the user acknowledges it by
    starting a new recording.
    """

    def _build_app_with_icon(self):
        icon = MagicMock()

        def factory(**kwargs):
            icon.run.side_effect = lambda setup: setup(icon)
            return icon

        app = _build_app(tray_factory=factory)
        app.run()
        return app, icon

    def test_should_set_icon_to_error_on_error_event(self):
        # Errors that don't go through ``_report_error`` (e.g.
        # ``_start_recording`` failures, clipboard write errors)
        # publish ``ErrorOccurredEvent`` without ever transitioning
        # the state machine to ERROR. The tray must still flip the
        # icon - relying on the balloon alone is unreliable.
        app, icon = self._build_app_with_icon()
        icon.update_state.reset_mock()

        app._event_bus.publish(ErrorOccurredEvent(error="boom"))

        icon.update_state.assert_any_call(AppState.ERROR, "Something went wrong")

    def test_should_keep_error_icon_after_state_reverts_to_idle(self):
        # ``_report_error`` runs ERROR → IDLE back-to-back; without
        # stickiness the red icon would flash for ~10ms and the
        # user would miss it whenever the OS notification was
        # suppressed.
        app, icon = self._build_app_with_icon()
        app._event_bus.publish(ErrorOccurredEvent(error="boom"))
        icon.update_state.reset_mock()

        app._event_bus.publish(
            StateChangedEvent(
                old_state=AppState.ERROR.value,
                new_state=AppState.IDLE.value,
            )
        )

        icon.update_state.assert_not_called()

    def test_should_clear_error_icon_when_user_starts_recording(self):
        # The user pressing the hotkey to start a new recording is
        # an implicit acknowledgement of the previous error. From
        # that point on the icon tracks the state machine again.
        app, icon = self._build_app_with_icon()
        app._event_bus.publish(ErrorOccurredEvent(error="boom"))
        app._event_bus.publish(
            StateChangedEvent(
                old_state=AppState.ERROR.value,
                new_state=AppState.IDLE.value,
            )
        )
        icon.update_state.reset_mock()

        app._event_bus.publish(
            StateChangedEvent(
                old_state=AppState.IDLE.value,
                new_state=AppState.RECORDING.value,
            )
        )

        icon.update_state.assert_called_with(AppState.RECORDING, "Recording…")

    @pytest.mark.parametrize("error", [
        TranscriptionFailedEvent(error="Out of graphics memory."), ErrorOccurredEvent(error="Clipboard write failed."),
        EngineLoadFailedEvent(model_name="parakeet-ultra", error="missing"),
    ], ids=lambda error: type(error).__name__)
    def test_an_error_told_while_somebody_dictates_waits_until_nobody_does(self, error):
        app, icon = self._build_app_with_icon()
        app._state_machine.transition_to(AppState.RECORDING)

        app._event_bus.publish(error)

        icon.notify.assert_called_once()
        assert icon.update_state.call_args.args == (AppState.RECORDING, "Recording…")
        app._state_machine.transition_to(AppState.TRANSCRIBING)
        assert icon.update_state.call_args.args == (AppState.TRANSCRIBING, "Transcribing…")
        app._state_machine.transition_to(AppState.IDLE)
        assert icon.update_state.call_args.args == (AppState.ERROR, "Something went wrong")

    def test_should_still_update_elapsed_provider_while_sticky(self):
        # The icon is decoupled from the state machine while sticky,
        # but the elapsed-time provider must still install on entry
        # to RECORDING and clear on exit - those drive the live
        # tooltip, which is a separate channel from the icon colour.
        app, icon = self._build_app_with_icon()
        app._event_bus.publish(ErrorOccurredEvent(error="boom"))
        icon.set_elapsed_provider.reset_mock()

        app._event_bus.publish(
            StateChangedEvent(
                old_state=AppState.IDLE.value,
                new_state=AppState.RECORDING.value,
            )
        )

        icon.set_elapsed_provider.assert_called_once()
        provider = icon.set_elapsed_provider.call_args.args[0]
        assert callable(provider)


class TestRestart:
    def _app(self, call_order: list[str], start_replacement):
        listener = MagicMock()
        listener.stop.side_effect = lambda: call_order.append("cleanup")
        app = SystemTrayApp(
            use_case=MagicMock(),
            state_machine=AppStateMachine(event_bus=SimpleEventBus()),
            event_bus=SimpleEventBus(),
            hotkey_listener=listener,
            tray_factory=lambda **kwargs: MagicMock(),
            start_replacement=start_replacement,
        )
        app._icon = MagicMock()
        return app

    def test_restart_starts_the_replacement_before_cleaning_up_and_exiting(self):
        call_order: list[str] = []
        app = self._app(call_order, lambda: call_order.append("replacement"))
        with (
            patch("skryb.tray.app.threading.Timer"),
            patch(
                "skryb.tray.app._exit_now",
                side_effect=lambda: call_order.append("exit"),
            ),
        ):
            app.restart()

        assert call_order == ["replacement", "cleanup", "exit"]

    def test_a_replacement_that_cannot_start_leaves_this_copy_running(self):
        call_order: list[str] = []

        def cannot_start():
            raise FileNotFoundError("skryb-gui.exe")

        app = self._app(call_order, cannot_start)
        with (
            patch("skryb.tray.app.threading.Timer"),
            patch("skryb.tray.app._exit_now") as exit_now,
            pytest.raises(FileNotFoundError),
        ):
            app.restart()

        exit_now.assert_not_called()
        assert call_order == []

    def test_restart_leaves_open_windows_alone_for_the_copy_that_takes_over_unless_it_is_asked_to_close_them(self):
        closed: list[str] = []
        app = SystemTrayApp(
            use_case=MagicMock(),
            state_machine=AppStateMachine(event_bus=SimpleEventBus()),
            event_bus=SimpleEventBus(),
            hotkey_listener=MagicMock(),
            tray_factory=lambda **kwargs: MagicMock(),
            start_replacement=lambda: None,
            on_quit=lambda: closed.append("windows"),
        )
        app._icon = MagicMock()
        with (
            patch("skryb.tray.app.threading.Timer"),
            patch("skryb.tray.app._exit_now"),
        ):
            app.restart()

            assert closed == []

            app.restart(close_windows=True)

        assert closed == ["windows"]
