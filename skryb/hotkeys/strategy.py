import itertools
from abc import ABC, abstractmethod
from collections.abc import Callable

from skryb.hotkeys.keys import MODIFIER_VKS, HotkeyKey


class HotkeyStrategy(ABC):

    @abstractmethod
    def on_key_press(self, key: HotkeyKey) -> bool:
        """Handle a key going down; True when it completed the combination."""

    @abstractmethod
    def on_key_release(self, key: HotkeyKey) -> None:
        pass

    @abstractmethod
    def set_callbacks(
        self,
        on_activate: Callable[[], None],
        on_deactivate: Callable[[], None],
    ) -> None:
        pass


class ComboMatcher:
    """Follows one combination: the modifiers it starts with in any order, then its other keys in theirs.

    The matched keys are exactly the combination keys still held, so a
    repeated key-down of one of them is autorepeat and changes nothing.
    Releasing a held key drops the match back to just before it, which lets
    the last key be tapped again while the others stay down. Any other key
    pressed mid-sequence starts the match over; once the whole combination
    is down, other keys are ignored until it breaks.

    ponytail: a foreign modifier held first doesn't count, so of Ctrl+Shift+M
    and Ctrl+Alt+Shift+M both fire when Alt goes down first. Telling them
    apart needs every held modifier tracked, and Windows asked which are
    really down, because a key let go over an administrator window is never
    seen.
    """

    def __init__(self, keys: tuple[HotkeyKey, ...]) -> None:
        self._keys = tuple(keys)
        self._modifiers = tuple(itertools.takewhile(lambda key: key.vk in MODIFIER_VKS, self._keys))
        self._held: list[HotkeyKey] = []

    def press(self, key: HotkeyKey) -> bool:
        """True when *key* completes the combination."""
        if self.is_complete() or key in self._held:
            return False
        if key in self._expected():
            self._held.append(key)
            return self.is_complete()
        self._held.clear()
        return False

    def release(self, key: HotkeyKey) -> bool:
        """True when releasing *key* breaks a fully held combination."""
        if key not in self._held:
            return False
        was_complete = self.is_complete()
        if key in self._modifiers:
            self._held = [held for held in self._held if held in self._modifiers and held != key]
        else:
            del self._held[self._held.index(key):]
        return was_complete

    def is_complete(self) -> bool:
        return len(self._held) == len(self._keys)

    def _expected(self) -> tuple[HotkeyKey, ...]:
        held = len(self._held)
        return self._modifiers if held < len(self._modifiers) else self._keys[held:held + 1]
