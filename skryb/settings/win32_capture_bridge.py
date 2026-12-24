from collections.abc import Callable

from skryb.hotkeys import keys
from skryb.hotkeys.win32_keyboard_hook import Win32KeyboardHook
from skryb.hotkeys.win32_mouse_hook import Win32MouseHook
from skryb.settings.signal import Signal


def _nobody_else(is_key_down: bool, vk: int) -> None:
    return None


class Win32CaptureBridge:
    """Suppressing key-capture bridge used while recording a shortcut.

    Installs native low-level keyboard and mouse hooks that swallow every
    key and mouse buttons 3-5 (so OS shortcuts and a browser's back button
    cannot fire mid-recording; left and right clicks still reach the Stop
    button), and emits the canonical name of each one pressed and let go
    through a callback-list :class:`Signal`. The emission runs on a hook's
    worker thread; the consuming widget marshals it onto the GUI thread.

    Several capture widgets share one bridge, so the hooks stay installed
    until every ``start`` has been matched by a ``stop``.

    The app's own listener hears nothing of a swallowed key, so ``heard`` is
    told of each one that goes down or comes up. Of a mouse button it is only
    told that it comes up: one that goes down never repeats.
    """

    def __init__(self, heard: Callable[[bool, int], None] = _nobody_else) -> None:
        self._heard = heard
        self.key_pressed = Signal()
        self.key_released = Signal()
        self._hook = Win32KeyboardHook(self._handle_key)
        self._mouse_hook = Win32MouseHook(self._handle_key)
        self._users = 0

    def start(self) -> None:
        self._users += 1
        if self._users > 1:
            return
        try:
            self._start_both_hooks()
        except Exception:
            # The keyboard hook on its own would go on keeping every key to itself.
            self.stop()
            raise

    def _start_both_hooks(self) -> None:
        self._hook.start()
        self._mouse_hook.start()

    def stop(self) -> None:
        if self._users == 0:
            return
        self._users -= 1
        if self._users:
            return
        # A keyboard hook stuck on its thread must not leave the mouse hook
        # swallowing the side buttons for good.
        try:
            self._hook.stop()
        finally:
            self._mouse_hook.stop()

    def _handle_key(self, is_key_down: bool, vk: int, _late_by: float = 0.0) -> bool:
        if not is_key_down or vk not in keys.MOUSE_BUTTON_VKS:
            self._heard(is_key_down, vk)
        name = keys.name_for_vk(vk)
        if name is not None:
            (self.key_pressed if is_key_down else self.key_released).emit(name)
        return True  # suppress every key while recording
