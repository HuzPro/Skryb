"""Core Win32 tray adapter tests: GDI handles, thread marshalling, and Explorer recovery."""

from unittest.mock import MagicMock

from skryb.core.state_machine import AppState
from skryb.tray import win32_tray_adapter as mod
from skryb.tray.win32_tray_adapter import (
    Win32TrayAdapter,
    build_win32_tray_adapter,
    create_hicons,
)


class RecordingDispatcher:
    def __init__(self) -> None:
        self.actions: list = []

    def dispatch(self, action) -> None:
        self.actions.append(action)


def test_create_hicons_builds_valid_handles() -> None:
    hicons = create_hicons(AppState.RECORDING)

    assert len(hicons) > 1 and all(hicons)
    for hicon in hicons:
        mod._user32.DestroyIcon(hicon)


def test_state_updates_marshal_through_dispatcher(tk_root) -> None:
    backend = MagicMock()
    dispatcher = RecordingDispatcher()
    adapter = Win32TrayAdapter(
        initial_state=AppState.IDLE,
        initial_label="Idle - ready",
        get_state_label=lambda: "Idle - ready",
        on_settings_clicked=lambda: None,
        on_quit_clicked=lambda: None,
        root=tk_root,
        dispatcher=dispatcher,
        backend=backend,
    )
    backend.reset_mock()

    adapter.update_state(AppState.RECORDING, "Recording...")

    backend.set_icon.assert_not_called()
    dispatcher.actions[0]()
    backend.set_icon.assert_called_once()
    backend.set_tooltip.assert_called_with("Skryb - Recording...")


def test_factory_builds_and_stops_real_backend(tk_root) -> None:
    adapter = build_win32_tray_adapter(
        initial_state=AppState.IDLE,
        get_state_label=lambda: "Idle - ready",
        on_settings_clicked=None,
        on_quit_clicked=lambda: None,
        root=tk_root,
        dispatcher=RecordingDispatcher(),
    )

    assert adapter.current_title() == "Skryb - Idle - ready"
    adapter.stop()


def test_taskbar_created_readds_shown_icon_and_ignores_hidden(monkeypatch) -> None:
    shell = MagicMock()
    monkeypatch.setattr(mod, "_shell32", shell)

    shown = mod.Win32TrayBackend.__new__(mod.Win32TrayBackend)
    shown._added = True
    shown._nid = mod._NOTIFYICONDATAW()
    shown._window_proc(0, mod._WM_TASKBAR_CREATED, 0, 0)
    assert shell.Shell_NotifyIconW.call_args.args[0] == mod._NIM_ADD

    shell.reset_mock()
    hidden = mod.Win32TrayBackend.__new__(mod.Win32TrayBackend)
    hidden._added = False
    hidden._nid = mod._NOTIFYICONDATAW()
    hidden._window_proc(0, mod._WM_TASKBAR_CREATED, 0, 0)
    shell.Shell_NotifyIconW.assert_not_called()


def test_device_change_dispatches_outside_wndproc(monkeypatch) -> None:
    changes: list[str] = []
    dispatcher = RecordingDispatcher()
    monkeypatch.setattr(mod, "_user32", MagicMock())
    backend = mod.Win32TrayBackend.__new__(mod.Win32TrayBackend)
    backend._on_devices_changed = lambda: changes.append("changed")
    backend._dispatcher = dispatcher

    backend._window_proc(0, 0x0219, 0x0007, 0)

    assert changes == []
    dispatcher.actions[0]()
    assert changes == ["changed"]
