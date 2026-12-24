"""What Skryb does once the graphics card has stopped answering it.

When a card's driver has to start anew, the programs that were using the card are refused everything from then on, and only a
new process has it again. So Skryb restarts, and the next one offers the recording that this one couldn't turn into text.
"""

import contextlib
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_logger = logging.getLogger(__name__)

_TOO_SOON_SECONDS = 600.0
_TIME_TO_READ_SECONDS = 4.0


@dataclass(frozen=True)
class LostCard:
    last_restart: Path  # a file as old as the last restart for this
    is_busy: Callable[[], bool]
    restart: Callable[[], None]
    use_the_processor: Callable[[], None]
    tell: Callable[[str], None]
    on_gui_thread: Callable[[Callable[[], None]], None]
    sleep: Callable[[float], None] = time.sleep

    def a_restart_helps(self) -> bool:
        """Not right after the last one, nor where none can be noted, or Skryb would restart over and over.

        The processor takes over instead.
        """
        try:
            too_soon = abs(time.time() - self._last_time()) < _TOO_SOON_SECONDS
        except OSError as exc:
            _logger.warning("Skryb couldn't note a restart, so it goes on without one: %s", exc)
            too_soon = True
        if too_soon:
            self._hand_over_to_the_processor()
        return not too_soon

    def _last_time(self) -> float:
        """When it was, or 0. Noted once more on the way, to see that the next one can be."""
        last = self.last_restart.stat().st_mtime if self.last_restart.exists() else 0.0
        self.last_restart.parent.mkdir(parents=True, exist_ok=True)
        self.last_restart.touch()
        os.utime(self.last_restart, (last, last))
        return last

    def _hand_over_to_the_processor(self) -> None:
        try:
            self.use_the_processor()
        except Exception as exc:  # noqa: BLE001 - whatever it is, the dictation that failed has to end
            _logger.warning("The processor couldn't take over: %s", exc)

    def restart_soon(self, recording_is_saved: bool) -> None:
        """Say so and restart, or leave that to the user while anything goes on that it would end."""
        if not self._is_left_to_the_user(recording_is_saved):
            self._say(", so Skryb is restarting.", recording_is_saved)
            self.sleep(_TIME_TO_READ_SECONDS)
            self.on_gui_thread(lambda: self._restart_unless_busy(recording_is_saved))

    def _restart_unless_busy(self, recording_is_saved: bool) -> None:
        if not self._is_left_to_the_user(recording_is_saved):
            with contextlib.suppress(OSError):  # it could be noted 4 seconds ago, and the restart is announced
                self.last_restart.touch()
            self.restart()

    def _is_left_to_the_user(self, recording_is_saved: bool) -> bool:
        if busy := self.is_busy():
            self._say(". Restart Skryb when you can.", recording_is_saved)
        return busy

    def _say(self, what_now: str, recording_is_saved: bool) -> None:
        news = f"Your graphics card stopped answering{what_now}{' Your recording is saved.' if recording_is_saved else ''}"
        _logger.warning(news)
        self.tell(news)
