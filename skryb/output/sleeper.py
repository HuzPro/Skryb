import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import Future

_POLL_SECONDS = 0.001
# Nobody waits longer than this for a paste.
_LONGEST_WAIT_SECONDS = 10.0


class Sleeper(ABC):

    @abstractmethod
    def sleep(self, seconds: float) -> None:
        pass


class TimeSleeper(Sleeper):

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def run_on_its_own_thread(action: Callable[[], None], sleeper: Sleeper) -> None:
    """Run *action* elsewhere, so a program it waits for can't freeze the windows of the calling thread.

    Raises ``TimeoutError`` when that program takes too long. The thread then
    stays behind and ends once the program answers or closes.
    """
    outcome: Future[None] = Future()
    threading.Thread(target=_settle, args=(outcome, action), daemon=True).start()
    give_up_at = time.perf_counter() + _LONGEST_WAIT_SECONDS
    while not outcome.done():
        if time.perf_counter() >= give_up_at:
            raise TimeoutError(f"no answer within {_LONGEST_WAIT_SECONDS:g} seconds")
        sleeper.sleep(_POLL_SECONDS)
    outcome.result()


def _settle(outcome: Future[None], action: Callable[[], None]) -> None:
    try:
        outcome.set_result(action())
    except Exception as exc:  # noqa: BLE001 - raised again on the thread that waits
        outcome.set_exception(exc)
