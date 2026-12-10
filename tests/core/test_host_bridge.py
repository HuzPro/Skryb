from pathlib import Path
from unittest.mock import patch

from skryb.core import host_bridge
from skryb.core.host_bridge import EarlyHotkeyHandoff, PreloadedQasr


def test_host_bridge_returns_safe_defaults_when_not_running_inside_native_host() -> None:
    with patch.object(host_bridge, "_host_module", return_value=None):
        assert host_bridge.host_start_elapsed_seconds() is None
        assert host_bridge.early_tray_ms() is None
        assert host_bridge.host_owns_mutex() is False
        assert host_bridge.handoff_early_hotkey() == EarlyHotkeyHandoff(False, 0, 0, False)
        assert host_bridge.take_preloaded_qasr(Path("C:/models/qwen3-asr.bin")) is None
        host_bridge.handoff_early_tray()
        host_bridge.release_host_mutex()


def test_take_preloaded_qasr_and_hotkey_handoff_parse_native_exports() -> None:
    class _FakeExe:
        def skryb_host_start_qpc(self) -> int:
            return 10_000_000

        def skryb_host_qpc_freq(self) -> int:
            return 10_000_000

        def skryb_host_early_tray_qpc(self) -> int:
            return 10_250_000

        def skryb_host_owns_mutex(self) -> int:
            return 1

        def skryb_host_handoff_hotkey(self, act_ptr, deact_ptr, settings_ptr) -> int:
            act_ptr._obj.value = 2
            deact_ptr._obj.value = 1
            settings_ptr._obj.value = 1
            return 1

        def skryb_host_take_preloaded_qasr(self, path_bytes, dll_ptr, handle_ptr, ms_ptr) -> int:
            assert b"qwen3-asr.bin" in path_bytes
            dll_ptr._obj.value = 0x12340000
            handle_ptr._obj.value = 0x56780000
            ms_ptr._obj.value = 682.5
            return 1

    with patch.object(host_bridge, "_host_module", return_value=_FakeExe()):
        assert host_bridge.early_tray_ms() == 25.0
        assert host_bridge.host_owns_mutex() is True
        assert host_bridge.handoff_early_hotkey() == EarlyHotkeyHandoff(True, 2, 1, True)
        assert host_bridge.take_preloaded_qasr(Path("C:/models/qwen3-asr.bin")) == PreloadedQasr(
            dll_handle=0x12340000,
            engine_handle=0x56780000,
            load_ms=682.5,
        )
