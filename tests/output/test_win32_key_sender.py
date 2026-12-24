import ctypes
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from skryb.core.exceptions import OutputError
from skryb.hotkeys import keys, win32_keyboard_hook as wkh
from skryb.output import win32_key_sender as wks
from skryb.output.key_sender import KeySender
from skryb.output.paste_method import PasteMethod
from skryb.output.win32_key_sender import Win32KeySender


_VK_SHIFT = 0x10
_VK_CONTROL = 0x11
_VK_V = 0x56
_VK_NONE = 0xFF
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002


@pytest.fixture(autouse=True)
def held(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The modifier keys still down when the paste goes out. None, unless a test adds some."""
    keys: list[int] = []
    monkeypatch.setattr(wks, "_held_modifiers", lambda: keys)
    return keys


class TestWin32KeySenderSendCtrlV:
    @patch.object(wks, "_user32")
    def test_should_inject_ctrl_down_v_down_v_up_ctrl_up(self, mock_user32):
        mock_user32.SendInput.return_value = 4

        Win32KeySender().send_paste(PasteMethod.CTRL_V, "")

        mock_user32.SendInput.assert_called_once()
        count, events, _ = mock_user32.SendInput.call_args.args
        assert count == 4
        sequence = [
            (events[i].union.ki.wVk, events[i].union.ki.dwFlags) for i in range(4)
        ]
        assert sequence == [
            (_VK_CONTROL, 0),
            (_VK_V, 0),
            (_VK_V, _KEYEVENTF_KEYUP),
            (_VK_CONTROL, _KEYEVENTF_KEYUP),
        ]

    @patch.object(wks, "_user32")
    def test_should_tag_every_injected_event_as_ours(self, mock_user32):
        mock_user32.SendInput.return_value = 4

        Win32KeySender().send_paste(PasteMethod.CTRL_V, "")

        _, events, _ = mock_user32.SendInput.call_args.args
        tags = [events[i].union.ki.dwExtraInfo for i in range(4)]
        assert tags == [wks.SKRYB_INPUT_TAG] * 4

    def test_should_keep_the_tag_inside_thirty_two_bits(self):
        # dwExtraInfo is an ULONG_PTR; a wider value would not survive a
        # 32-bit build.
        assert 0 < wks.SKRYB_INPUT_TAG <= 0xFFFFFFFF

    @patch.object(wks, "_user32")
    def test_should_pass_the_real_input_struct_size(self, mock_user32):
        mock_user32.SendInput.return_value = 4

        Win32KeySender().send_paste(PasteMethod.CTRL_V, "")

        _, _, size = mock_user32.SendInput.call_args.args
        assert size == ctypes.sizeof(wks._Input)

    @patch.object(wks, "_user32")
    def test_should_raise_when_send_input_injects_nothing(self, mock_user32):
        mock_user32.SendInput.return_value = 0

        with pytest.raises(OutputError):
            Win32KeySender().send_paste(PasteMethod.CTRL_V, "")


class TestABatchWindowsTakesOnlyPartOf:
    @pytest.mark.parametrize("at_a_time", [1, 2, 3])
    @patch.object(wks, "_user32")
    def test_the_rest_follows_so_ctrl_never_stays_down(self, mock_user32, at_a_time):
        arrived: list[tuple[int, int]] = []

        def take_a_few(count, events, size):
            taken = min(count, at_a_time)
            arrived.extend((events[i].union.ki.wVk, events[i].union.ki.dwFlags) for i in range(taken))
            return taken

        mock_user32.SendInput.side_effect = take_a_few

        Win32KeySender().send_paste(PasteMethod.CTRL_V, "")

        assert arrived == [
            (_VK_CONTROL, 0), (_VK_V, 0), (_VK_V, _KEYEVENTF_KEYUP), (_VK_CONTROL, _KEYEVENTF_KEYUP),
        ]

    @patch.object(wks, "_user32")
    def test_when_the_rest_is_refused_the_paste_counts_as_failed(self, mock_user32):
        mock_user32.SendInput.side_effect = [2, 0]

        with pytest.raises(OutputError, match="2 of 4"):
            Win32KeySender().send_paste(PasteMethod.CTRL_V, "")


class TestKeysStillHeldDown:
    """A shortcut held past the wait, or a key Windows wrongly believes is down."""

    @patch.object(wks, "_user32")
    def test_held_keys_are_let_go_behind_the_menu_mask_in_the_same_batch_as_the_paste(self, mock_user32, held):
        held.extend([keys.VK_LCONTROL, keys.VK_LMENU])
        mock_user32.SendInput.side_effect = lambda count, events, size: count

        Win32KeySender().send_paste(PasteMethod.CTRL_V, "")

        mock_user32.SendInput.assert_called_once()
        count, events, _ = mock_user32.SendInput.call_args.args
        sent = [(events[i].union.ki.wVk, events[i].union.ki.dwFlags) for i in range(count)]
        assert sent == [
            (_VK_NONE, 0),
            (_VK_NONE, _KEYEVENTF_KEYUP),
            (keys.VK_LCONTROL, _KEYEVENTF_KEYUP),
            (keys.VK_LMENU, _KEYEVENTF_KEYUP),
            (_VK_CONTROL, 0),
            (_VK_V, 0),
            (_VK_V, _KEYEVENTF_KEYUP),
            (_VK_CONTROL, _KEYEVENTF_KEYUP),
        ]
        assert {events[i].union.ki.dwExtraInfo for i in range(count)} == {wks.SKRYB_INPUT_TAG}

    @pytest.mark.parametrize("vk", [keys.VK_RCONTROL, keys.VK_RMENU, keys.VK_LWIN, keys.VK_RWIN])
    @patch.object(wks, "_user32")
    def test_a_right_hand_or_win_key_is_let_go_as_itself_and_not_as_its_left_twin(self, mock_user32, held, vk):
        held.append(vk)
        mock_user32.SendInput.side_effect = lambda count, events, size: count

        Win32KeySender().send_paste(PasteMethod.CTRL_V, "")

        _, events, _ = mock_user32.SendInput.call_args.args
        release = events[2].union.ki
        assert (release.wVk, release.dwFlags) == (vk, _KEYEVENTF_KEYUP | _KEYEVENTF_EXTENDEDKEY)

    @pytest.mark.parametrize("send", [
        lambda sender: sender.send_paste(PasteMethod.TYPE, "Zoë 🙂"),
        lambda sender: sender.send_backspaces(3),
    ])
    @patch.object(wks, "_user32")
    def test_typed_text_and_backspaces_never_go_out_with_ctrl_held(self, mock_user32, held, send):
        held.append(keys.VK_LCONTROL)
        mock_user32.SendInput.side_effect = lambda count, events, size: count

        send(Win32KeySender())

        _, events, _ = mock_user32.SendInput.call_args.args
        assert (events[2].union.ki.wVk, events[2].union.ki.dwFlags) == (keys.VK_LCONTROL, _KEYEVENTF_KEYUP)

    def test_every_modifier_that_is_down_is_found_and_no_other(self, monkeypatch):
        monkeypatch.undo()
        down = {keys.VK_RMENU, keys.VK_LSHIFT, _VK_V}
        monkeypatch.setattr(
            wks, "_user32", SimpleNamespace(GetAsyncKeyState=lambda vk: -0x8000 if vk in down else 1),
        )

        assert set(wks._held_modifiers()) == {keys.VK_RMENU, keys.VK_LSHIFT}


class TestAWindowThatRunsAboveSkryb:
    @pytest.mark.parametrize(("window", "posted", "error", "refused"), [
        (0x20A4C, 0, 5, True),  # access denied: a program run as administrator
        (0x20A4C, 1, 0, False),
        (0x20A4C, 0, 1816, False),  # its message queue is full
        (0x20A4C, 0, 1400, False),  # it closed in the meantime
        (None, 0, 5, False),  # nothing in front, such as on the lock screen
    ])
    def test_only_a_refusal_by_windows_counts(
        self, monkeypatch: pytest.MonkeyPatch, window: int | None, posted: int, error: int, refused: bool,
    ) -> None:
        monkeypatch.setattr(wks, "_last_error", lambda: error)
        monkeypatch.setattr(wks, "_user32", SimpleNamespace(
            GetForegroundWindow=lambda: window,
            RegisterWindowMessageW=lambda _name: 0xC123,
            PostMessageW=lambda hwnd, message, wparam, lparam: posted,
        ))

        assert wks.window_in_front_refuses_keys() is refused

    @pytest.mark.parametrize("refused", [True, False])
    def test_windows_tells_skryb_of_no_key_while_it_denies_that_as_well(self, monkeypatch: pytest.MonkeyPatch, refused: bool) -> None:
        def state(_vk: int) -> int:
            if refused:
                ctypes.set_last_error(5)
            return 0

        monkeypatch.setattr(wks, "_user32", SimpleNamespace(GetAsyncKeyState=state))
        ctypes.set_last_error(5)  # by something else, before

        assert wks.windows_tells_of_keys() is not refused


class TestMenuMask:
    @patch.object(wks, "_user32")
    def test_the_menu_mask_taps_the_no_key_code_once_tagged_as_ours(self, mock_user32):
        mock_user32.SendInput.return_value = 2

        wks.send_menu_mask()

        count, events, _ = mock_user32.SendInput.call_args.args
        sent = [
            (events[i].union.ki.wVk, events[i].union.ki.dwFlags, events[i].union.ki.dwExtraInfo)
            for i in range(count)
        ]
        assert sent == [
            (0xFF, 0, wks.SKRYB_INPUT_TAG),
            (0xFF, _KEYEVENTF_KEYUP, wks.SKRYB_INPUT_TAG),
        ]

    def test_the_shortcut_hook_never_offers_the_mask_key_to_a_shortcut(self):
        assert wks._VK_NONE in wkh._NOT_KEYS

    @patch.object(wks, "_user32")
    def test_a_refused_menu_mask_raises(self, mock_user32):
        mock_user32.SendInput.return_value = 0

        with pytest.raises(OutputError):
            wks.send_menu_mask()


class TestWin32KeySenderIsAKeySender:
    def test_should_satisfy_key_sender_protocol(self):
        assert isinstance(Win32KeySender(), KeySender)


class TestWin32KeySenderPasteMethods:
    @patch.object(wks, "_user32")
    def test_shift_insert_marks_insert_as_the_navigation_key(self, mock_user32):
        mock_user32.SendInput.return_value = 4

        Win32KeySender().send_paste(PasteMethod.SHIFT_INSERT, "")

        _, events, _ = mock_user32.SendInput.call_args.args
        sequence = [
            (events[i].union.ki.wVk, events[i].union.ki.dwFlags) for i in range(4)
        ]
        assert sequence == [
            (0x10, 0),
            (0x2D, 0x0001),
            (0x2D, 0x0001 | _KEYEVENTF_KEYUP),
            (0x10, _KEYEVENTF_KEYUP),
        ]

    @patch.object(wks, "_user32")
    def test_typing_sends_characters_as_tagged_unicode_keystrokes_and_presses_the_keys_for_breaks_and_tabs(
        self, mock_user32,
    ):
        text = ("Grüße 🎙️ naïve café,\t東京 → done.\n\n" * 120)[:5000]
        typed: list[int] = []
        character_of_key = {0x0D: ord("\n"), 0x09: ord("\t")}

        def send_input(count, events, size):
            for index in range(count):
                ki = events[index].union.ki
                assert ki.dwExtraInfo == wks.SKRYB_INPUT_TAG
                if ki.wVk == 0:
                    assert ki.dwFlags & 0x0004
                    assert ki.wScan not in character_of_key.values()
                if not ki.dwFlags & _KEYEVENTF_KEYUP and ki.wVk != _VK_SHIFT:
                    typed.append(character_of_key[ki.wVk] if ki.wVk else ki.wScan)
            return count

        mock_user32.SendInput.side_effect = send_input

        Win32KeySender().send_paste(PasteMethod.TYPE, text)

        units = b"".join(unit.to_bytes(2, "little") for unit in typed)
        assert units.decode("utf-16-le") == text

    @pytest.mark.parametrize("line_break", ["\n", "\r\n"])
    @patch.object(wks, "_user32")
    def test_a_line_break_is_one_enter_with_shift_held_so_a_chat_never_sends_half_the_message(
        self, mock_user32, line_break,
    ):
        mock_user32.SendInput.side_effect = lambda count, events, size: count

        Win32KeySender().send_paste(PasteMethod.TYPE, line_break)

        count, events, _ = mock_user32.SendInput.call_args.args
        assert [(events[i].union.ki.wVk, events[i].union.ki.dwFlags) for i in range(count)] == [
            (_VK_SHIFT, 0), (0x0D, 0), (0x0D, _KEYEVENTF_KEYUP), (_VK_SHIFT, _KEYEVENTF_KEYUP),
        ]


class TestWin32KeySenderBackspaces:
    @patch.object(wks, "_user32")
    def test_sends_thousands_of_tagged_backspaces_in_bounded_batches(self, mock_user32):
        batches: list[int] = []

        def send_input(count, events, size):
            assert size == ctypes.sizeof(wks._Input)
            assert count <= 128
            for index in range(count):
                ki = events[index].union.ki
                assert ki.wVk == 0x08
                assert ki.dwExtraInfo == wks.SKRYB_INPUT_TAG
                expected_flag = _KEYEVENTF_KEYUP if index % 2 else 0
                assert ki.dwFlags == expected_flag
            batches.append(count // 2)
            return count

        mock_user32.SendInput.side_effect = send_input

        Win32KeySender().send_backspaces(2500)

        assert sum(batches) == 2500
        assert len(batches) == 40

    @patch.object(wks, "_user32")
    def test_zero_or_negative_backspaces_call_send_input_zero_times(self, mock_user32):
        Win32KeySender().send_backspaces(0)
        Win32KeySender().send_backspaces(-5)

        mock_user32.SendInput.assert_not_called()

    @patch.object(wks, "_user32")
    def test_refused_backspace_injection_raises(self, mock_user32):
        mock_user32.SendInput.return_value = 0

        with pytest.raises(OutputError):
            Win32KeySender().send_backspaces(3)
