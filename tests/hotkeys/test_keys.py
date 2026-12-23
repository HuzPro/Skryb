import pytest

from skryb.hotkeys import keys
from skryb.hotkeys.key_parser import parse_hotkey_combo
from skryb.hotkeys.keys import HotkeyKey


class TestHotkeyKeyEquality:
    def test_should_be_equal_when_vk_matches_regardless_of_name(self):
        assert HotkeyKey(0x11, "ctrl") == HotkeyKey(0x11, "something else")

    def test_should_not_be_equal_when_vk_differs(self):
        assert HotkeyKey(0x11) != HotkeyKey(0x12)

    def test_should_hash_by_vk_only(self):
        assert hash(HotkeyKey(0x4D, "m")) == hash(HotkeyKey(0x4D, None))

    def test_should_be_usable_as_a_set_member_by_vk(self):
        held = {HotkeyKey(0x4D, "m")}

        assert HotkeyKey(0x4D, "ignored") in held


class TestFromVk:
    def test_should_carry_the_given_vk(self):
        assert keys.from_vk(0xA2).vk == 0xA2


class TestFromChar:
    def test_should_map_lowercase_letter_to_its_virtual_key(self):
        assert keys.from_char("a").vk == 0x41

    def test_should_map_uppercase_letter_to_the_same_virtual_key(self):
        assert keys.from_char("A").vk == keys.from_char("a").vk

    def test_should_map_letter_m_to_0x4d(self):
        assert keys.from_char("m").vk == 0x4D

    def test_should_map_digit_to_its_virtual_key(self):
        assert keys.from_char("1").vk == 0x31


class TestNameForVk:
    def test_should_name_left_control_as_ctrl(self):
        assert keys.name_for_vk(keys.VK_LCONTROL) == "ctrl"

    def test_the_right_hand_modifiers_keep_their_side_so_a_recorded_shortcut_fires(self):
        right_hand = (keys.VK_RCONTROL, keys.VK_RMENU, keys.VK_RSHIFT, keys.VK_RWIN)
        assert [keys.name_for_vk(vk) for vk in right_hand] == ["ctrl_r", "alt_r", "shift_r", "cmd_r"]

    @pytest.mark.parametrize("vk", sorted(keys.MODIFIER_VKS))
    def test_a_recorded_modifier_reads_back_as_the_key_that_was_pressed(self, vk):
        assert parse_hotkey_combo(keys.name_for_vk(vk)) == (keys.from_vk(vk),)

    def test_should_name_the_left_hand_modifiers_plainly(self):
        left_hand = (keys.VK_LMENU, keys.VK_LSHIFT, keys.VK_LWIN)
        assert [keys.name_for_vk(vk) for vk in left_hand] == ["alt", "shift", "cmd"]

    def test_should_name_space_and_escape(self):
        assert keys.name_for_vk(keys.VK_SPACE) == "space"
        assert keys.name_for_vk(keys.VK_ESCAPE) == "esc"

    def test_should_name_function_keys(self):
        assert keys.name_for_vk(0x70) == "f1"
        assert keys.name_for_vk(0x7B) == "f12"

    def test_should_name_letters_lowercase(self):
        assert keys.name_for_vk(0x41) == "a"
        assert keys.name_for_vk(0x4D) == "m"

    def test_should_name_digits(self):
        assert keys.name_for_vk(0x31) == "1"

    def test_should_return_none_for_unrecognized_key(self):
        assert keys.name_for_vk(0x2C) is None  # Print Screen

    def test_should_return_none_outside_alphanumeric_range(self):
        assert keys.name_for_vk(0x100) is None
