"""Tests for the native tray adapter's orchestration.

The :class:`Win32TrayBackend` (message window, ``Shell_NotifyIcon``, menu)
needs a live shell and is covered by the manual Windows smoke test. Here
the orchestration is driven with a fake backend and a fake dispatcher;
``create_hicons`` is exercised against real GDI (this module is win32-only).
"""

import functools
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from skryb.core.events import SessionChange
from skryb.core.state_machine import AppState
from skryb.tray import win32_tray_adapter as mod
from skryb.tray.win32_tray_adapter import (
    Win32TrayAdapter,
    build_win32_tray_adapter,
    create_hicons,
)


class SyncDispatcher:
    def dispatch(self, action) -> None:
        action()


class RecordingDispatcher:
    def __init__(self) -> None:
        self.actions: list = []

    def dispatch(self, action) -> None:
        self.actions.append(action)


def _make_adapter(*, root, dispatcher, backend, label="Idle - ready"):
    return Win32TrayAdapter(
        initial_state=AppState.IDLE,
        initial_label=label,
        get_state_label=lambda: label,
        on_settings_clicked=lambda: None,
        on_quit_clicked=lambda: None,
        root=root,
        dispatcher=dispatcher,
        backend=backend,
    )


@pytest.fixture
def backend():
    return MagicMock()


@pytest.fixture
def adapter(tk_root, backend):
    a = _make_adapter(root=tk_root, dispatcher=SyncDispatcher(), backend=backend)
    yield a
    a.set_elapsed_provider(None)  # cancel any pending after-timer


class TestCreateHicons:
    def test_should_build_a_non_null_handle_for_every_frame(self):
        hicons = create_hicons(AppState.RECORDING)

        assert len(hicons) > 1 and all(hicons)

        for hicon in hicons:
            mod._user32.DestroyIcon(hicon)


class TestInitial:
    def test_should_set_icon_on_backend(self, adapter, backend):
        assert backend.set_icon.call_count == 1

    def test_should_set_tooltip_with_title_prefix(self, adapter, backend):
        backend.set_tooltip.assert_called_with("Skryb - Idle - ready")


class TestVisible:
    def test_should_start_invisible(self, adapter):
        assert adapter.visible is False

    def test_should_show_backend_when_set_visible_true(self, adapter, backend):
        adapter.visible = True

        assert adapter.visible is True
        backend.show.assert_called()

    def test_should_hide_backend_when_set_visible_false(self, adapter, backend):
        adapter.visible = True
        adapter.visible = False

        backend.hide.assert_called()


class TestUpdateState:
    def test_should_set_new_icon_and_tooltip(self, adapter, backend):
        backend.reset_mock()

        adapter.update_state(AppState.RECORDING, "Recording...")

        backend.set_icon.assert_called_once()
        backend.set_tooltip.assert_called_with("Skryb - Recording...")

    def test_should_marshal_state_update_through_dispatcher(self, tk_root, backend):
        dispatcher = RecordingDispatcher()
        adapter = _make_adapter(
            root=tk_root, dispatcher=dispatcher, backend=backend,
        )
        backend.reset_mock()

        adapter.update_state(AppState.RECORDING, "Recording...")

        backend.set_icon.assert_not_called()  # deferred
        dispatcher.actions[0]()
        backend.set_icon.assert_called_once()


class TestAnimation:
    def _adapter(self, backend):
        root = MagicMock()
        root.after.return_value = "after-id"
        adapter = _make_adapter(root=root, dispatcher=SyncDispatcher(), backend=backend)
        return adapter, root

    def test_an_idle_icon_stands_still(self, backend):
        _adapter, root = self._adapter(backend)

        root.after.assert_not_called()

    def test_a_recording_icon_steps_to_its_next_frame_on_each_tick(self, backend):
        adapter, root = self._adapter(backend)
        adapter.update_state(AppState.RECORDING, "Recording...")
        first = backend.set_icon.call_args.args[0]

        root.after.call_args.args[1]()

        assert backend.set_icon.call_args.args[0] != first
        assert root.after.call_count == 2

    def test_going_back_to_idle_stops_the_animation(self, backend):
        adapter, root = self._adapter(backend)
        adapter.update_state(AppState.TRANSCRIBING, "Transcribing...")

        adapter.update_state(AppState.IDLE, "Idle - ready")

        root.after_cancel.assert_called_once_with("after-id")
        assert root.after.call_count == 1


class TestNotify:
    def test_should_forward_notification_to_backend(self, adapter, backend):
        adapter.notify("Skryb", "Clipboard write failed.")

        backend.notify.assert_called_once_with(
            "Skryb", "Clipboard write failed.",
        )


class TestElapsedProvider:
    def test_should_render_elapsed_in_tooltip(self, adapter, backend):
        adapter.set_elapsed_provider(lambda: 47.9)
        backend.reset_mock()

        adapter._refresh_elapsed_tooltip()

        backend.set_tooltip.assert_called_with("Skryb - Recording 0:47")

    def test_should_restore_static_tooltip_when_cleared(self, adapter, backend):
        adapter.set_elapsed_provider(lambda: 10.0)
        backend.reset_mock()

        adapter.set_elapsed_provider(None)

        backend.set_tooltip.assert_called_with("Skryb - Idle - ready")

    def test_should_no_op_refresh_after_provider_cleared(self, adapter, backend):
        adapter.set_elapsed_provider(lambda: 99.0)
        adapter.set_elapsed_provider(None)
        backend.reset_mock()

        adapter._refresh_elapsed_tooltip()

        backend.set_tooltip.assert_not_called()


class TestRunAndStop:
    def test_should_invoke_setup_with_self_then_run_loop(self, backend):
        root = MagicMock()
        adapter = _make_adapter(
            root=root, dispatcher=SyncDispatcher(), backend=backend,
        )
        received: list = []

        adapter.run(received.append)

        assert received == [adapter]
        root.mainloop.assert_called_once()

    def test_should_destroy_backend_and_quit_loop_on_stop(self, backend):
        root = MagicMock()
        adapter = _make_adapter(
            root=root, dispatcher=SyncDispatcher(), backend=backend,
        )

        adapter.stop()

        backend.destroy.assert_called_once()
        root.quit.assert_called_once()


class TestFactory:
    def test_should_build_adapter_with_state_label_title(self, tk_root):
        dispatcher = SyncDispatcher()
        adapter = build_win32_tray_adapter(
            initial_state=AppState.IDLE,
            get_state_label=lambda: "Idle - ready",
            on_settings_clicked=None,
            on_quit_clicked=lambda: None,
            root=tk_root,
            dispatcher=dispatcher,
        )

        assert adapter.current_title() == "Skryb - Idle - ready"

        adapter.stop()  # tears down the real backend window


class TestExplorerRestartRecovery:
    """Explorer restarting silently drops every tray icon it was hosting."""

    def _backend(self, *, added: bool) -> mod.Win32TrayBackend:
        backend = mod.Win32TrayBackend.__new__(mod.Win32TrayBackend)
        backend._added = added
        backend._nid = mod._NOTIFYICONDATAW()
        return backend

    def test_should_readd_a_shown_icon_when_the_shell_says_taskbar_created(
        self, monkeypatch,
    ) -> None:
        backend = self._backend(added=True)
        shell = MagicMock()
        monkeypatch.setattr(mod, "_shell32", shell)

        backend._window_proc(0, mod._WM_TASKBAR_CREATED, 0, 0)

        assert shell.Shell_NotifyIconW.call_args.args[0] == mod._NIM_ADD
        assert backend._added is True

    def test_should_leave_a_hidden_icon_hidden_when_taskbar_created(
        self, monkeypatch,
    ) -> None:
        backend = self._backend(added=False)
        shell = MagicMock()
        monkeypatch.setattr(mod, "_shell32", shell)

        backend._window_proc(0, mod._WM_TASKBAR_CREATED, 0, 0)

        shell.Shell_NotifyIconW.assert_not_called()


class TestDeviceChanges:
    def _backend(
        self, changes: list[str], dispatcher: RecordingDispatcher,
    ) -> mod.Win32TrayBackend:
        backend = mod.Win32TrayBackend.__new__(mod.Win32TrayBackend)
        backend._on_devices_changed = lambda: changes.append("changed")
        backend._dispatcher = dispatcher
        return backend

    def test_a_device_plugged_in_or_out_is_handled_on_the_next_gui_drain_not_inside_the_window_procedure(
        self, monkeypatch,
    ) -> None:
        changes: list[str] = []
        dispatcher = RecordingDispatcher()
        monkeypatch.setattr(mod, "_user32", MagicMock())
        backend = self._backend(changes, dispatcher)

        for _ in range(3):
            backend._window_proc(0, 0x0219, 0x0007, 0)

        assert changes == []
        for action in dispatcher.actions:
            action()
        assert changes == ["changed"] * 3

    def test_other_device_messages_are_left_to_windows(self, monkeypatch) -> None:
        changes: list[str] = []
        dispatcher = RecordingDispatcher()
        user32 = MagicMock()
        monkeypatch.setattr(mod, "_user32", user32)

        self._backend(changes, dispatcher)._window_proc(0, 0x0219, 0x8000, 1234)

        assert changes == []
        assert dispatcher.actions == []
        user32.DefWindowProcW.assert_called_once_with(0, 0x0219, 0x8000, 1234)


class TestLockUnlockSleepAndWake:
    _SESSION = 0x02B1
    _POWER = 0x0218

    @pytest.fixture
    def windows(self, monkeypatch) -> MagicMock:
        windows = MagicMock()
        monkeypatch.setattr(mod, "_user32", windows)
        monkeypatch.setattr(mod, "_wtsapi32", windows)
        return windows

    def _backend(
        self, changes: list[SessionChange], dispatcher: RecordingDispatcher,
    ) -> mod.Win32TrayBackend:
        backend = mod.Win32TrayBackend.__new__(mod.Win32TrayBackend)
        backend._hwnd = 77
        backend._on_devices_changed = None
        backend._on_session_change = changes.append
        backend._dispatcher = dispatcher
        return backend

    def test_each_is_passed_on_at_the_next_gui_drain_not_inside_the_window_procedure(self, windows):
        changes: list[SessionChange] = []
        dispatcher = RecordingDispatcher()
        backend = self._backend(changes, dispatcher)

        for message, w_param in [
            (self._SESSION, 7), (self._POWER, 4), (self._POWER, 0x12), (self._SESSION, 8),
        ]:
            backend._window_proc(77, message, w_param, 1)

        assert changes == []
        for action in dispatcher.actions:
            action()
        assert changes == [
            SessionChange.LOCKED, SessionChange.ASLEEP, SessionChange.AWAKE, SessionChange.UNLOCKED,
        ]

    @pytest.mark.parametrize(("message", "w_param"), [
        (_SESSION, 1),  # this user is at the screen again
        (_SESSION, 5),  # somebody signed in
        (_POWER, 0x7),  # somebody woke the PC, always after 0x12
        (_POWER, 0xA),  # it runs on battery now
        (_POWER, 0x8013),  # a power setting changed
        (0x0219, 7),
        (0x0100, 4),
    ])
    def test_other_messages_are_left_to_windows(self, windows, message, w_param):
        dispatcher = RecordingDispatcher()

        self._backend([], dispatcher)._window_proc(77, message, w_param, 0)

        assert dispatcher.actions == []
        windows.DefWindowProcW.assert_called_once_with(77, message, w_param, 0)

    def test_the_tray_window_asks_windows_to_be_told(self, windows, app_caplog):
        self._backend([], RecordingDispatcher())._ask_for_session_changes()

        windows.WTSRegisterSessionNotification.assert_called_once_with(77, 0)
        windows.RegisterSuspendResumeNotification.assert_called_once_with(77, 0)
        assert app_caplog.messages == []

    def test_the_log_says_so_when_windows_refuses(self, windows, app_caplog):
        windows.WTSRegisterSessionNotification.return_value = 0
        windows.RegisterSuspendResumeNotification.return_value = None

        self._backend([], RecordingDispatcher())._ask_for_session_changes()

        assert app_caplog.messages == [
            "Windows won't tell Skryb when the PC is locked.",
            "Windows won't tell Skryb when the PC sleeps.",
        ]


class TestMicrophoneMenu:
    def _backend(self, connected, chosen, chosen_log):
        from skryb.tray import win32_tray_adapter as tray

        backend = tray.Win32TrayBackend.__new__(tray.Win32TrayBackend)
        backend._on_settings_clicked = None
        backend._on_quit_clicked = lambda: None
        backend._on_history_clicked = None
        backend._list_microphones = lambda: (connected, chosen)
        backend._on_microphone_chosen = chosen_log.append
        backend._choices = []
        backend._dispatcher = SyncDispatcher()
        return tray, backend

    def _menu_items(self, tray, backend, monkeypatch):
        items = []
        user32 = MagicMock()
        user32.CreatePopupMenu.return_value = 55
        user32.AppendMenuW.side_effect = (
            lambda menu, flags, item, label: items.append((menu, flags, item, label))
        )
        monkeypatch.setattr(tray, "_user32", user32)
        backend._append_microphone_menu(1)
        return items

    def test_lists_the_default_then_each_microphone_by_its_full_name(self, monkeypatch):
        tray, backend = self._backend(
            [("Microphone (Maono PD300X Microp", "Microphone (Maono PD300X Microphone)")],
            "",
            [],
        )

        items = self._menu_items(tray, backend, monkeypatch)

        labels = [label for menu, _flags, _item, label in items if menu == 55]
        assert labels == ["Windows default", "Microphone (Maono PD300X Microphone)"]
        assert items[-1][3] == "Microphone"

    def test_ticks_the_chosen_microphone(self, monkeypatch):
        tray, backend = self._backend([("Mic A", "Mic A"), ("Mic B", "Mic B")], "Mic B", [])

        items = self._menu_items(tray, backend, monkeypatch)

        ticked = [label for _menu, flags, _item, label in items if flags & tray._MF_CHECKED]
        assert ticked == ["Mic B"]

    def test_keeps_an_unplugged_choice_visible_and_ticked(self, monkeypatch):
        tray, backend = self._backend([("Mic A", "Mic A")], "USB Mic", [])

        items = self._menu_items(tray, backend, monkeypatch)

        ticked = [label for _menu, flags, _item, label in items if flags & tray._MF_CHECKED]
        assert ticked == ["USB Mic (not connected)"]

    def test_choosing_an_entry_saves_that_microphone(self, monkeypatch):
        chosen = []
        tray, backend = self._backend([("Mic A", "Mic A"), ("Mic B", "Mic B")], "", chosen)
        self._menu_items(tray, backend, monkeypatch)

        backend._dispatch_menu_command(tray._ID_FIRST_CHOICE + 2)
        backend._dispatch_menu_command(tray._ID_FIRST_CHOICE)

        assert chosen == ["Mic B", ""]

    def test_a_broken_device_list_still_leaves_the_rest_of_the_menu(self, monkeypatch):
        tray, backend = self._backend([], "", [])

        def broken():
            raise OSError("PortAudio not initialized")

        backend._list_microphones = broken

        assert self._menu_items(tray, backend, monkeypatch) == []


class TestLanguageAndModelMenus:
    _LANGUAGES = [("en", "English"), ("ar", "Arabic")]
    _MODELS = [
        ("phonon-2.5-english", "Phonon 2.5 English"), ("parakeet-ultra", "Parakeet Ultra"), ("jais-asr", "Jais-ASR"),
    ]

    def _backend(self, picked, languages=lambda: ([], "en"), models=lambda: ([], "parakeet-ultra")):
        backend = mod.Win32TrayBackend.__new__(mod.Win32TrayBackend)
        backend._get_state_label = lambda: "Ready"
        backend._on_settings_clicked = lambda: picked.append("settings")
        backend._on_quit_clicked = lambda: picked.append("quit")
        backend._on_history_clicked = lambda: picked.append("history")
        backend._on_paste_last_clicked = None
        backend._on_copy_last_clicked = None
        backend._list_microphones = lambda: ([("Mic A", "Mic A"), ("Mic Été", "Mic Été")], "")
        backend._on_microphone_chosen = lambda name: picked.append(("microphone", name))
        backend._choice_menus = (
            mod.ChoiceMenu("Language", languages, lambda language: picked.append(("language", language))),
            mod.ChoiceMenu("Model", models, lambda name: picked.append(("model", name))),
        )
        backend._hwnd = 0
        backend._dispatcher = SyncDispatcher()
        return backend

    def _open(self, monkeypatch, backend, pick: str = "") -> tuple[list[str], dict[str, list[str]]]:
        """Opens the menu and picks the entry *pick*; the menu's lines, and each list's with "✓" at the ticked one."""
        lines: dict[int, list[tuple[int, int, str]]] = {}
        user32 = MagicMock()

        def new_menu() -> int:
            lines[len(lines) + 1] = []
            return len(lines)

        def pick_by_label(*_args) -> int:
            return next((item for menu in lines.values() for _flags, item, label in menu if label == pick), 0)

        user32.CreatePopupMenu.side_effect = new_menu
        user32.AppendMenuW.side_effect = lambda menu, flags, item, label: lines[menu].append((flags, item, label))
        user32.TrackPopupMenu.side_effect = pick_by_label
        monkeypatch.setattr(mod, "_user32", user32)
        backend._show_context_menu()
        return [label for _flags, _item, label in lines[1] if label], {
            label: [("✓ " if ticked & mod._MF_CHECKED else "") + name for ticked, _item, name in lines[item]]
            for flags, item, label in lines[1] if flags & mod._MF_POPUP
        }

    def test_the_languages_and_the_models_sit_below_the_microphones_with_a_tick_at_the_one_in_use(self, monkeypatch):
        backend = self._backend([], lambda: (self._LANGUAGES, "ar"), lambda: (self._MODELS, "jais-asr"))

        menu, lists = self._open(monkeypatch, backend)

        assert menu == ["Ready", "History", "Microphone", "Language", "Model", "Settings", "Quit"]
        assert lists == {
            "Microphone": ["✓ Windows default", "Mic A", "Mic Été"],
            "Language": ["English", "✓ Arabic"],
            "Model": ["Phonon 2.5 English", "Parakeet Ultra", "✓ Jais-ASR"],
        }

    @pytest.mark.parametrize(("pick", "expected"), [
        ("Windows default", ("microphone", "")),
        ("Mic Été", ("microphone", "Mic Été")),
        ("English", ("language", "en")),
        ("Arabic", ("language", "ar")),
        ("Phonon 2.5 English", ("model", "phonon-2.5-english")),
        ("Jais-ASR", ("model", "jais-asr")),
        ("Quit", "quit"),
    ])
    def test_a_pick_reaches_its_own_list_and_no_other(self, monkeypatch, pick, expected):
        picked: list = []
        backend = self._backend(picked, lambda: (self._LANGUAGES, "en"), lambda: (self._MODELS, "jais-asr"))

        self._open(monkeypatch, backend, pick)

        assert picked == [expected]

    @pytest.mark.parametrize("languages", [[], [("en", "English")]])
    def test_a_list_with_fewer_than_two_to_pick_from_stays_out(self, monkeypatch, languages):
        backend = self._backend([], lambda: (languages, "en"), lambda: (self._MODELS[:2], "parakeet-ultra"))

        menu, _lists = self._open(monkeypatch, backend)

        assert menu == ["Ready", "History", "Microphone", "Model", "Settings", "Quit"]

    def test_a_list_that_cannot_be_read_leaves_the_rest_of_the_menu(self, monkeypatch, app_caplog):
        def broken():
            raise OSError("The models folder is on a drive that is gone")

        backend = self._backend([], broken, lambda: (self._MODELS, "parakeet-ultra"))

        menu, _lists = self._open(monkeypatch, backend)

        assert menu == ["Ready", "History", "Microphone", "Model", "Settings", "Quit"]
        assert app_caplog.messages == ["Listing the choices for Language failed."]

    def test_a_menu_opened_again_picks_from_what_is_there_now(self, monkeypatch):
        picked: list = []
        models = [self._MODELS]
        backend = self._backend(picked, models=lambda: (models[0], "parakeet-ultra"))
        self._open(monkeypatch, backend)
        models[0] = self._MODELS[1:]

        self._open(monkeypatch, backend, "Jais-ASR")

        assert picked == [("model", "jais-asr")]


class TestRepeatLastDictationMenu:
    def _backend(self, calls):
        from skryb.tray import win32_tray_adapter as tray

        backend = tray.Win32TrayBackend.__new__(tray.Win32TrayBackend)
        backend._get_state_label = lambda: "Idle - ready"
        backend._on_settings_clicked = lambda: calls.append("settings")
        backend._on_quit_clicked = lambda: calls.append("quit")
        backend._on_history_clicked = lambda: calls.append("history")
        backend._on_paste_last_clicked = lambda: calls.append("paste last")
        backend._on_copy_last_clicked = lambda: calls.append("copy last")
        backend._list_microphones = None
        backend._on_microphone_chosen = None
        backend._hwnd = 0
        backend._dispatcher = SyncDispatcher()
        return tray, backend

    def test_paste_and_copy_last_sit_above_history_in_the_menu(self, monkeypatch):
        tray, backend = self._backend([])
        labels: list[str] = []
        user32 = MagicMock()
        user32.AppendMenuW.side_effect = (
            lambda menu, flags, item, label: labels.append(label)
        )
        user32.TrackPopupMenu.return_value = 0
        monkeypatch.setattr(tray, "_user32", user32)

        backend._show_context_menu()

        items = [label for label in labels if label]
        assert items[1:4] == ["Paste the last dictation again", "Copy the last dictation", "History"]

    def test_a_ready_update_sits_first_and_installs_when_chosen(self, monkeypatch):
        calls: list = []
        tray, backend = self._backend(calls)
        backend._update_offer = lambda: "0.3.0"
        backend._on_update_clicked = lambda: calls.append("update")
        labels: list[str] = []
        user32 = MagicMock()
        user32.AppendMenuW.side_effect = (
            lambda menu, flags, item, label: labels.append(label)
        )
        user32.TrackPopupMenu.return_value = tray._ID_UPDATE
        monkeypatch.setattr(tray, "_user32", user32)

        backend._show_context_menu()

        items = [label for label in labels if label]
        assert items[1:3] == ["Restart and update to 0.3.0", "Paste the last dictation again"]
        assert calls == ["update"]

    def test_no_update_item_while_nothing_is_ready(self, monkeypatch):
        tray, backend = self._backend([])
        backend._update_offer = lambda: ""
        backend._on_update_clicked = lambda: None
        labels: list[str] = []
        user32 = MagicMock()
        user32.AppendMenuW.side_effect = (
            lambda menu, flags, item, label: labels.append(label)
        )
        user32.TrackPopupMenu.return_value = 0
        monkeypatch.setattr(tray, "_user32", user32)

        backend._show_context_menu()

        assert not any("update" in (label or "").lower() for label in labels)

    def _open_menu_and_choose(self, monkeypatch, desktop, command, calls):
        tray, backend = self._backend(calls)
        backend._hwnd = _TRAY
        backend._on_paste_last_clicked = (
            lambda: calls.append(("paste last", desktop.foreground))
        )
        desktop.choice = command
        monkeypatch.setattr(tray, "_user32", desktop)
        monkeypatch.setattr(tray, "_dwmapi", desktop)
        monkeypatch.setattr(tray, "_run_in_background", lambda work: work())
        monkeypatch.setattr(tray, "_FOCUS_RESTORE_SECONDS", 0.05)
        backend._show_context_menu()
        return tray

    def test_paste_last_hands_the_focus_back_to_the_app_the_user_was_in(
        self, monkeypatch,
    ):
        desktop = FakeDesktop([_window(_NOTEPAD, "Notepad")], foreground=_NOTEPAD)
        calls: list = []

        tray = self._open_menu_and_choose(monkeypatch, desktop, mod._ID_PASTE_LAST, calls)

        assert desktop.focus_requests == [_TRAY, _NOTEPAD]
        assert calls == [("paste last", _NOTEPAD)]
        assert tray is mod

    def test_when_the_taskbar_took_the_click_the_app_below_it_gets_the_focus(
        self, monkeypatch,
    ):
        desktop = FakeDesktop(
            [
                _window(_TASKBAR, "Shell_TrayWnd"),
                _window(0x201, "tooltips_class32", exstyle=0x80),
                _window(0x202, "Hidden", visible=False),
                _window(0x203, "Chrome_WidgetWin_1", iconic=True),
                _window(0x204, "#32770", owner=0x999),
                _window(0x205, "ApplicationFrameWindow", cloaked=True),
                _window(_NOTEPAD, "Notepad"),
                _window(0x300, "Chrome_WidgetWin_1"),
            ],
            foreground=_TASKBAR,
        )
        calls: list = []

        self._open_menu_and_choose(monkeypatch, desktop, mod._ID_PASTE_LAST, calls)

        assert desktop.focus_requests == [_TRAY, _NOTEPAD]
        assert calls == [("paste last", _NOTEPAD)]

    def test_when_the_focus_cannot_be_handed_back_paste_last_still_runs(
        self, monkeypatch,
    ):
        desktop = FakeDesktop(
            [_window(_NOTEPAD, "Notepad")], foreground=_NOTEPAD, refuses_focus=True,
        )
        calls: list = []

        self._open_menu_and_choose(monkeypatch, desktop, mod._ID_PASTE_LAST, calls)

        assert calls == [("paste last", _TRAY)]

    def test_copy_last_leaves_the_focus_alone(self, monkeypatch):
        desktop = FakeDesktop([_window(_NOTEPAD, "Notepad")], foreground=_NOTEPAD)
        calls: list = []

        self._open_menu_and_choose(monkeypatch, desktop, mod._ID_COPY_LAST, calls)

        assert desktop.focus_requests == [_TRAY]
        assert calls == ["copy last"]


class TestWindowProcedureNeverRunsAppCode:
    """The tray window procedure runs inside Tk's event loop; a Tk call made
    there aborts the process at the next Python callback Tk runs."""

    def _backend(self, calls: list[str], dispatcher) -> mod.Win32TrayBackend:
        backend = mod.Win32TrayBackend.__new__(mod.Win32TrayBackend)
        backend._dispatcher = dispatcher
        backend._get_state_label = lambda: "Idle - ready"
        backend._on_settings_clicked = lambda: calls.append("settings")
        backend._on_quit_clicked = lambda: calls.append("quit")
        backend._on_history_clicked = lambda: calls.append("history")
        backend._on_paste_last_clicked = None
        backend._on_copy_last_clicked = lambda: calls.append("copy last")
        backend._on_microphone_chosen = lambda name: calls.append(f"mic {name}")
        backend._on_devices_changed = lambda: calls.append("devices changed")
        backend._list_microphones = None
        backend._choices = [
            functools.partial(backend._on_microphone_chosen, name)
            for name in ("", "Microphone (Maono PD300X Microphone)", "Mic Été")
        ]
        backend._hwnd = 0
        return backend

    def test_menu_choices_run_on_the_next_gui_drain_not_inside_the_window_procedure(self):
        calls: list[str] = []
        dispatcher = RecordingDispatcher()
        backend = self._backend(calls, dispatcher)

        for command in (
            mod._ID_SETTINGS, mod._ID_HISTORY, mod._ID_COPY_LAST,
            mod._ID_FIRST_CHOICE + 2, mod._ID_FIRST_CHOICE, mod._ID_QUIT,
            0, mod._ID_STATE, mod._ID_FIRST_CHOICE + 3,
        ):
            backend._dispatch_menu_command(command)

        assert calls == []
        for action in dispatcher.actions:
            action()
        assert calls == ["settings", "history", "copy last", "mic Mic Été", "mic ", "quit"]

    # What Windows sends for the left button: 0x0201 down, 0x0202 up, 0x0203 the second press of a double click.
    @pytest.mark.parametrize(("clicks", "mouse_messages"), [
        ("one click", [0x0201, 0x0202]),
        ("a double click", [0x0201, 0x0202, 0x0203, 0x0202]),
        ("a double click let go of elsewhere", [0x0201, 0x0202, 0x0203]),
        ("a click whose press never arrived", [0x0202]),
    ])
    def test_a_click_or_a_double_click_on_the_icon_opens_skryb_once_on_the_next_gui_drain(
        self, monkeypatch, clicks, mouse_messages,
    ):
        calls: list[str] = []
        dispatcher = RecordingDispatcher()
        monkeypatch.setattr(mod, "_user32", MagicMock())
        backend = self._backend(calls, dispatcher)

        for opened in (1, 2):
            for mouse_message in mouse_messages:
                backend._window_proc(0, mod._WM_APP_TRAY, 1, mouse_message)

            assert calls == ["settings"] * (opened - 1), clicks
            for action in dispatcher.actions:
                action()
            dispatcher.actions.clear()
            assert calls == ["settings"] * opened, clicks

    def test_moving_over_the_icon_or_only_pressing_it_opens_nothing(self, monkeypatch):
        dispatcher = RecordingDispatcher()
        monkeypatch.setattr(mod, "_user32", MagicMock())
        backend = self._backend([], dispatcher)

        for mouse_message in (0x0200, 0x0200, 0x0201, 0x0200):
            backend._window_proc(0, mod._WM_APP_TRAY, 1, mouse_message)

        assert dispatcher.actions == []

    def test_odd_and_failing_messages_never_raise_into_windows(
        self, monkeypatch, app_caplog,
    ):
        calls: list[str] = []
        reported: list[object] = []
        user32 = MagicMock()
        user32.DefWindowProcW.return_value = 0
        monkeypatch.setattr(mod, "_user32", user32)
        monkeypatch.setattr(sys, "unraisablehook", reported.append)
        backend = self._backend(calls, RecordingDispatcher())

        def broken_label() -> str:
            raise RuntimeError("state label is broken")

        backend._get_state_label = broken_label
        proc = mod._WNDPROC(backend._window_proc)

        results = [
            proc(None, message, w_param, l_param)
            for message, w_param, l_param in [
                (mod._WM_APP_TRAY, 0, 0),
                (mod._WM_DEVICECHANGE, 0x0007, 0),
                (0x0100, 0xE7, 0),
                (0x0102, 0, 0),
                (mod._WM_APP_TRAY, 1, 0x0205),
                (mod._WM_APP_TRAY, 1, 0x007B),
            ]
        ]

        assert reported == []
        assert results == [0, 0, 0, 0, 0, 0]
        failures = [r for r in app_caplog.records if "tray window failed" in r.getMessage()]
        assert len(failures) == 1
        assert calls == []


_DEVICE_BROADCAST_WHILE_TK_RUNS = """
import ctypes
import threading
import time
import tkinter

ctypes.windll.kernel32.WerSetFlags(0x20)
ctypes.windll.kernel32.SetErrorMode(0x8003)

from skryb.output.tk_gui_thread_dispatcher import TkGuiThreadDispatcher
from skryb.tray.win32_tray_adapter import Win32TrayBackend

root = tkinter.Tk()
root.withdraw()
dispatcher = TkGuiThreadDispatcher(root)
settles = []


def devices_changed():
    settles.append(root.after(1000, lambda: None))


backend = Win32TrayBackend(
    lambda: "Idle", None, root.quit,
    on_devices_changed=devices_changed, dispatcher=dispatcher,
)
send = ctypes.windll.user32.SendNotifyMessageW
send.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]


def broadcast():
    for _ in range(12):
        time.sleep(0.04)
        send(backend._hwnd, 0x0219, 0x0007, 0)


threading.Thread(target=broadcast, daemon=True).start()
root.after(1200, root.quit)
root.mainloop()
backend.destroy()
print(len(settles))
"""


def test_devices_plugged_in_while_tk_runs_its_timers_no_longer_abort_the_process():
    """Windows broadcasts a device change to every top-level window; handling
    it with a Tk call inside the window procedure killed the process with
    0xc0000409 at Tk's next Python callback. Runs in a child process, with no
    visible window and no crash dialog, because that failure is an abort."""
    completed = subprocess.run(
        [sys.executable, "-c", _DEVICE_BROADCAST_WHILE_TK_RUNS],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=60,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "12"


_TRAY = 0x10
_TASKBAR = 0x20
_NOTEPAD = 0x100


def _window(hwnd, cls, *, visible=True, iconic=False, owner=0, exstyle=0, cloaked=False):
    return {
        "hwnd": hwnd, "cls": cls, "visible": visible, "iconic": iconic,
        "owner": owner, "exstyle": exstyle, "cloaked": cloaked,
    }


class FakeDesktop:
    """The windows on screen in Z order, and a foreground that can be refused."""

    def __init__(self, windows, *, foreground, refuses_focus=False) -> None:
        self.windows = windows
        self.foreground = foreground
        self.refuses_focus = refuses_focus
        self.focus_requests: list[int] = []
        self.choice = 0

    def _find(self, hwnd):
        return next((w for w in self.windows if w["hwnd"] == hwnd), _window(hwnd, "?"))

    def CreatePopupMenu(self):  # noqa: N802 (Win32 name)
        return 55

    def AppendMenuW(self, *_args):  # noqa: N802
        return 1

    def GetCursorPos(self, _point):  # noqa: N802
        return 1

    def TrackPopupMenu(self, *_args):  # noqa: N802
        return self.choice

    def DestroyMenu(self, _menu):  # noqa: N802
        return 1

    def GetForegroundWindow(self):  # noqa: N802
        return self.foreground

    def SetForegroundWindow(self, hwnd):  # noqa: N802
        self.focus_requests.append(hwnd)
        if hwnd == _TRAY or not self.refuses_focus:
            self.foreground = hwnd
        return 1

    def GetClassNameW(self, hwnd, buffer, _length):  # noqa: N802
        buffer.value = self._find(hwnd)["cls"]
        return len(buffer.value)

    def GetTopWindow(self, _parent):  # noqa: N802
        return self.windows[0]["hwnd"] if self.windows else 0

    def GetWindow(self, hwnd, command):  # noqa: N802
        if command == mod._GW_OWNER:
            return self._find(hwnd)["owner"]
        order = [w["hwnd"] for w in self.windows]
        position = order.index(hwnd) + 1
        return order[position] if position < len(order) else 0

    def IsWindowVisible(self, hwnd):  # noqa: N802
        return self._find(hwnd)["visible"]

    def IsIconic(self, hwnd):  # noqa: N802
        return self._find(hwnd)["iconic"]

    def GetWindowLongW(self, hwnd, _index):  # noqa: N802
        return self._find(hwnd)["exstyle"]

    def DwmGetWindowAttribute(self, hwnd, _attribute, value, _size):  # noqa: N802
        value._obj.value = 1 if self._find(hwnd)["cloaked"] else 0
        return 0


class TestMeetingRecording:
    """Starting and stopping a meeting from the tray, and the icon showing one records."""

    def _backend(self, calls: list, recording: list[bool]):
        backend = mod.Win32TrayBackend.__new__(mod.Win32TrayBackend)
        backend._get_state_label = lambda: "Idle - ready"
        backend._on_settings_clicked = lambda: calls.append("settings")
        backend._on_quit_clicked = lambda: calls.append("quit")
        backend._on_history_clicked = lambda: calls.append("history")
        backend._on_paste_last_clicked = None
        backend._on_copy_last_clicked = None
        backend._list_microphones = None
        backend._on_microphone_chosen = None
        backend._hwnd = 0
        backend._dispatcher = SyncDispatcher()
        backend._meeting_recording = lambda: recording[0]
        backend._on_meeting_clicked = lambda: calls.append("meeting")
        backend._on_meetings_clicked = lambda: calls.append("meetings window")
        return backend

    def _menu(self, monkeypatch, backend, chosen: int = 0) -> list[str]:
        labels: list[str] = []
        user32 = MagicMock()
        user32.AppendMenuW.side_effect = lambda menu, flags, item, label: labels.append(label)
        user32.TrackPopupMenu.return_value = chosen
        monkeypatch.setattr(mod, "_user32", user32)
        backend._show_context_menu()
        return [label for label in labels if label]

    def test_the_menu_offers_to_start_a_meeting_recording_near_the_top(self, monkeypatch):
        items = self._menu(monkeypatch, self._backend([], [False]))

        assert items[1:3] == ["Start meeting", "Meetings"]

    def test_while_a_meeting_records_the_menu_offers_to_stop_it(self, monkeypatch):
        items = self._menu(monkeypatch, self._backend([], [True]))

        assert items[1] == "Stop recording the meeting"

    def test_choosing_the_item_starts_or_stops_and_meetings_opens_the_window(self, monkeypatch):
        calls: list = []
        backend = self._backend(calls, [False])

        self._menu(monkeypatch, backend, mod._ID_MEETING)
        self._menu(monkeypatch, backend, mod._ID_MEETINGS)

        assert calls == ["meeting", "meetings window"]

    def test_without_meetings_the_menu_has_no_meeting_items(self, monkeypatch):
        backend = self._backend([], [False])
        backend._on_meeting_clicked = None

        assert not any("eeting" in item for item in self._menu(monkeypatch, backend))

    def test_the_icon_gets_its_badge_and_the_tooltip_says_a_meeting_is_recording(self, adapter, backend, monkeypatch):
        rendered: list[bool] = []
        monkeypatch.setattr(mod, "create_hicons", lambda state, size=32, meeting=False: rendered.append(meeting) or [1])
        monkeypatch.setattr(mod._user32, "DestroyIcon", lambda hicon: True)

        adapter.set_meeting_recording(True)
        adapter.update_state(AppState.RECORDING, "Recording...")
        adapter.set_meeting_recording(False)

        assert rendered == [True, True, False]
        tooltips = [call.args[0] for call in backend.set_tooltip.call_args_list]
        assert "Skryb - Idle - ready  ·  Recording a meeting" in tooltips
        assert "Skryb - Recording...  ·  Recording a meeting" in tooltips
        assert tooltips[-1] == "Skryb - Recording..."
