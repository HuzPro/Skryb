"""Tells when an input hook has to be put in afresh, because Windows no longer calls it."""
import time
from collections.abc import Callable

_PRESSED_SINCE_LAST_LOOK = 0x0001
_FIRST_RETRY_SECONDS = 1.0
_LONGEST_RETRY_SECONDS = 60.0


class HookWatch:
    """Compares what a hook heard with what Windows itself noted down.

    Windows drops a hook that answered too slowly, and skips every hook behind one
    it won't call, and tells nobody. Silence alone doesn't show it: nobody may be
    typing, or another program may keep the keys to itself. But Windows notes a key
    only after every hook has let it through, so a key it noted and the hook never
    heard was missed.

    ``noted`` gives Windows' own state for each key that is down or was pressed
    since the last look, or None while Windows won't say.
    """

    def __init__(
        self,
        noted: Callable[[], dict[int, int] | None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._noted = noted
        self._clock = clock
        self.fresh_hook_wanted = False
        self._start_over()

    def look(self, *, holding: bool) -> str:
        """Why the hook should be put in afresh now, or nothing; asked once a second.

        ``holding`` says the hook believes a key is down, and only a wanted fresh
        hook waits for that: one that hears nothing won't hear the key come up either.
        """
        if self.heard:
            self._start_over()
            return ""
        before, self._last = self._last, self._noted()
        if before is None or self._last is None:
            return ""
        if any(state & _PRESSED_SINCE_LAST_LOOK or key not in before for key, state in self._last.items()):
            reason = "after missed input" if self.may_try_again() else ""
        else:
            quiet = not self._last and not holding
            reason = "after a lock or sleep" if self.fresh_hook_wanted and quiet else ""
        if reason:
            self.fresh_hook_wanted = False
        return reason

    def _start_over(self) -> None:
        # Windows' notes still hold what the hook did hear, so the next look only clears them.
        self.heard = False
        self._last: dict[int, int] | None = None
        self._retry_at = 0.0
        self._retry_wait = _FIRST_RETRY_SECONDS

    def may_try_again(self) -> bool:
        """Less and less often while a fresh hook doesn't help."""
        now = self._clock()
        if now < self._retry_at:
            return False
        self._retry_at = now + self._retry_wait
        self._retry_wait = min(2 * self._retry_wait, _LONGEST_RETRY_SECONDS)
        return True
