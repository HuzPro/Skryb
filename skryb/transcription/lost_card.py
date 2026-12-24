"""What Skryb does once the graphics card has stopped answering it.

When a card's driver has to start anew, the programs that were using the card are refused everything from then on, and only a
new process has it again. So Skryb restarts, and the next one offers the recording that this one couldn't turn into text.
"""

import logging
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
        """Not right after the last one, or Skryb would restart over and over. The processor takes over instead."""
        if self.last_restart.exists() and abs(time.time() - self.last_restart.stat().st_mtime) < _TOO_SOON_SECONDS:
            self.use_the_processor()
            return False
        return True

    def restart_soon(self, recording_is_saved: bool) -> None:
        """Say so and restart, or leave that to the user while anything goes on that it would end."""
        busy = self.is_busy()
        what_now = ". Restart Skryb when you can." if busy else ", so Skryb is restarting."
        news = f"Your graphics card stopped answering{what_now}{' Your recording is saved.' if recording_is_saved else ''}"
        _logger.warning(news)
        self.tell(news)
        if not busy:
            self.sleep(_TIME_TO_READ_SECONDS)
            self.on_gui_thread(self._restart_unless_busy)

    def _restart_unless_busy(self) -> None:
        if not self.is_busy():  # with a dictation, which fails like the last one and then comes here itself
            self.last_restart.touch()
            self.restart()
