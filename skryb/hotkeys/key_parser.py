from string import ascii_lowercase, digits

from skryb.hotkeys.keys import (
    VK_F1,
    VK_LCONTROL,
    VK_LMENU,
    VK_LSHIFT,
    VK_LWIN,
    VK_MBUTTON,
    VK_RCONTROL,
    VK_RMENU,
    VK_RSHIFT,
    VK_SPACE,
    VK_XBUTTON1,
    VK_XBUTTON2,
    PUNCTUATION_KEYS,
    HotkeyKey,
    from_char,
)


# A generic modifier name resolves to the LEFT virtual key; the explicit
# ``_l``/``_r`` forms let a config pin a specific side. Both display as the
# same generic name (see ``keys.name_for_vk``).
_MODIFIER_MAP: dict[str, HotkeyKey] = {
    "ctrl": HotkeyKey(VK_LCONTROL, "ctrl"),
    "ctrl_l": HotkeyKey(VK_LCONTROL, "ctrl"),
    "ctrl_r": HotkeyKey(VK_RCONTROL, "ctrl"),
    "alt": HotkeyKey(VK_LMENU, "alt"),
    "alt_l": HotkeyKey(VK_LMENU, "alt"),
    "alt_r": HotkeyKey(VK_RMENU, "alt"),
    "shift": HotkeyKey(VK_LSHIFT, "shift"),
    "shift_l": HotkeyKey(VK_LSHIFT, "shift"),
    "shift_r": HotkeyKey(VK_RSHIFT, "shift"),
    "cmd": HotkeyKey(VK_LWIN, "cmd"),
    "space": HotkeyKey(VK_SPACE, "space"),
    "mouse_middle": HotkeyKey(VK_MBUTTON, "mouse_middle"),
    "mouse4": HotkeyKey(VK_XBUTTON1, "mouse4"),
    "mouse5": HotkeyKey(VK_XBUTTON2, "mouse5"),
    **{f"f{n}": HotkeyKey(VK_F1 + n - 1, f"f{n}") for n in range(1, 25)},
    **{name: HotkeyKey(vk, name) for vk, name in PUNCTUATION_KEYS.items()},
}

_SINGLE_CHARACTER_KEYS = frozenset(ascii_lowercase + digits)

# What a key cap reads where that isn't the key's own name.
_CAPS = {
    "cmd": "Win", "mouse_middle": "Middle mouse", "mouse4": "Mouse 4", "mouse5": "Mouse 5",
    "semicolon": ";", "equals": "=", "comma": ",", "minus": "-", "period": ".", "slash": "/",
    "backtick": "`", "bracket_left": "[", "backslash": "\\", "bracket_right": "]", "quote": "'",
}


def shown_combination(combo: str) -> str:
    """``"ctrl_r+shift+m"`` as the key caps read: ``"Right Ctrl + Shift + M"``; the window's ``keyCaps`` says the same."""
    return " + ".join(_cap(part.strip().lower()) for part in combo.split("+") if part.strip())


def _cap(key: str) -> str:
    name, _, side = key.rpartition("_")
    if name in ("ctrl", "alt", "shift") and side in ("l", "r"):
        return f"{'Left' if side == 'l' else 'Right'} {name.capitalize()}"
    return _CAPS.get(key) or key.capitalize()


def parse_hotkey_combo(combo_string: str) -> tuple[HotkeyKey, ...]:
    parsed: list[HotkeyKey] = []
    for raw_part in combo_string.lower().split("+"):
        part = raw_part.strip()
        if part in _MODIFIER_MAP:
            parsed.append(_MODIFIER_MAP[part])
        elif part in _SINGLE_CHARACTER_KEYS:
            parsed.append(from_char(part))
        else:
            raise ValueError(f"Unknown key: {part}")
    return tuple(parsed)
