import re
from pathlib import Path
from unittest.mock import patch

from skryb.core import host_bridge
from skryb.core.host_bridge import EarlyHotkeyHandoff, PreloadedQasr


def test_host_bridge_returns_safe_defaults_when_not_running_inside_native_host() -> None:
    with patch.object(host_bridge, "_host_module", return_value=None):
        assert host_bridge.host_start_elapsed_seconds() is None
        assert host_bridge.early_tray_ms() is None
        assert host_bridge.host_owns_mutex() is False
        assert host_bridge.early_held_shortcut() == ()
        assert host_bridge.early_key_is_down(0x78) is False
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


def test_the_keys_of_a_shortcut_that_is_down_come_in_the_order_the_host_gives_them() -> None:
    class _FakeExe:
        def skryb_host_held_shortcut(self, vks) -> int:
            vks[0], vks[1] = 0xA2, 0x5B
            return 2

        def skryb_host_key_is_down(self, vk: int) -> int:
            return int(vk == 0x5B)

    with patch.object(host_bridge, "_host_module", return_value=_FakeExe()):
        assert host_bridge.early_held_shortcut() == (0xA2, 0x5B)
        assert host_bridge.early_key_is_down(0x5B) is True
        assert host_bridge.early_key_is_down(0xA2) is False


def test_skryb_exe_has_every_function_python_asks_for_and_no_longer_shortcut_than_python_has_room_for() -> None:
    """Without one of them Python would take Skryb.exe for a plain Python, and a longer shortcut would write past the end."""
    repo = Path(__file__).resolve().parents[2]
    host = (repo / "native" / "host" / "skryb_host.c").read_text(encoding="utf-8")
    bridge = (repo / "skryb" / "core" / "host_bridge.py").read_text(encoding="utf-8")

    asked_for = set(re.findall(r"exe\.(skryb_host_\w+)", bridge))
    assert "skryb_host_held_shortcut" in asked_for
    assert asked_for <= set(re.findall(r"^HOST_EXPORT .*?(skryb_host_\w+)\(", host, re.MULTILINE))
    assert f"#define MAX_KEYS_PER_BINDING {host_bridge._MOST_KEYS_IN_A_SHORTCUT}\n" in host


def test_a_start_notes_its_number_even_while_another_start_reads_the_last_one() -> None:
    """Windows opens no file for writing that somebody reads, unless the one who writes shares it. Then nobody could end this Skryb if it hangs."""
    host = (Path(__file__).resolve().parents[2] / "native" / "host" / "skryb_host.c").read_text(encoding="utf-8")
    assert "CreateFileW(pid_path, GENERIC_WRITE, FILE_SHARE_READ, " in host
