from enum import Enum

from skryb.core.config import ConfigurationStore


class PasteMethod(Enum):
    """How the text is put into the target app once it is on the clipboard."""

    CTRL_V = "ctrl_v"
    CTRL_SHIFT_V = "ctrl_shift_v"
    SHIFT_INSERT = "shift_insert"
    # Keystrokes instead of a paste, for apps that block pasting.
    TYPE = "type"


_BY_VALUE = {method.value: method for method in PasteMethod}

# Terminals that send Ctrl+V to the shell as a raw ^V, by how their name starts: Alacritty's
# portable download has its version in it. mintty is Git Bash, MSYS2 and Cygwin.
_AUTOMATIC = {
    "mintty": PasteMethod.SHIFT_INSERT,
    "putty": PasteMethod.SHIFT_INSERT,
    "alacritty": PasteMethod.CTRL_SHIFT_V,
    "wezterm-gui": PasteMethod.CTRL_SHIFT_V,
}

# SendInput takes a batch at a time; smaller batches let other input
# interleave instead of freezing the queue behind a long dictation.
TYPE_CHUNK_UNITS = 64


def normalized_process_name(name: str) -> str:
    """``"Mintty"`` and ``" mintty.EXE "`` both become ``"mintty.exe"``."""
    process = name.strip().lower()
    if process and not process.endswith(".exe"):
        process += ".exe"
    return process


def paste_method_overrides(configured: object) -> dict[str, PasteMethod]:
    """The valid entries of ``output.paste_method_overrides``; the rest is ignored."""
    if not isinstance(configured, dict):
        return {}
    overrides: dict[str, PasteMethod] = {}
    for process, method in configured.items():
        name = normalized_process_name(process) if isinstance(process, str) else ""
        if name and isinstance(method, str) and method in _BY_VALUE:
            overrides[name] = _BY_VALUE[method]
    return overrides


def paste_rule_for(process: str, configured_overrides: object) -> PasteMethod | None:
    """The user's choice for *process*, else the automatic rule, else none."""
    name = normalized_process_name(process)
    chosen = paste_method_overrides(configured_overrides).get(name)
    return chosen or next((method for start, method in _AUTOMATIC.items() if name.startswith(start)), None)


def paste_method_for(process: str, configured_overrides: object) -> PasteMethod:
    return paste_rule_for(process, configured_overrides) or PasteMethod.CTRL_V


def with_rule_to_paste_in(process: str, configured_overrides: object) -> dict[str, str]:
    """``output.paste_method_overrides`` with *process* pasted into with Ctrl+V."""
    rules = paste_method_overrides(configured_overrides)
    rules[normalized_process_name(process)] = PasteMethod.CTRL_V
    return {name: method.value for name, method in rules.items()}


def waits_for_slow_apps(config: ConfigurationStore) -> bool:
    return config.get("output.wait_for_slow_apps", True) is not False


def utf16_chunks(text: str, max_units: int = TYPE_CHUNK_UNITS) -> list[list[int]]:
    """*text* as UTF-16 code units, in batches that never split a character.

    ``KEYEVENTF_UNICODE`` takes one code unit per key event, so a character
    outside the Basic Multilingual Plane (most emoji) is two events that
    must reach the target together.
    """
    chunks: list[list[int]] = []
    current: list[int] = []
    for character in text:
        encoded = character.encode("utf-16-le")
        units = [
            int.from_bytes(encoded[offset:offset + 2], "little")
            for offset in range(0, len(encoded), 2)
        ]
        if current and len(current) + len(units) > max_units:
            chunks.append(current)
            current = []
        current.extend(units)
    if current:
        chunks.append(current)
    return chunks
