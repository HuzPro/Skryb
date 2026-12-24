import _thread
import functools
import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from queue import SimpleQueue


_logger = logging.getLogger(__name__)


class ActionDispatcher(ABC):

    @abstractmethod
    def dispatch(self, action: Callable[[], None]) -> None:
        pass


class ThreadedActionDispatcher(ActionDispatcher):
    """Each action has a thread to itself, and that one is waiting already.

    On a busy PC a new one can take longer to begin than Windows waits for the keyboard hook.
    """

    def __init__(self) -> None:
        self._actions = _actions()

    def dispatch(self, action: Callable[[], None]) -> None:
        self._actions.put(functools.partial(self._run, action))

    @staticmethod
    def _run(action: Callable[[], None]) -> None:
        # Top-level catch so an unhandled exception in a dispatched
        # action can't slip past Python's default thread excepthook (which
        # only prints to stderr - easily missed when the log file is the
        # canonical record). Native crashes still bypass this; for those
        # the only signal is the absence of further log output.
        try:
            action()
        except Exception:
            _logger.exception("dispatched action failed")


@functools.cache
def _actions() -> "SimpleQueue[Callable[[], None]]":
    """What the waiting thread takes the next one from, for every dispatcher in the process."""
    actions: SimpleQueue[Callable[[], None]] = SimpleQueue()
    _thread.start_new_thread(_work, (actions,))
    return actions


def _work(actions: "SimpleQueue[Callable[[], None]]") -> None:
    another_one_waits = False
    while not another_one_waits:
        action = actions.get()
        another_one_waits = _let_another_one_wait(actions)
        action()
    # Python lists every thread that logs something, and by itself only takes off those that threading started.
    threading._active.pop(_thread.get_ident(), None)


def _let_another_one_wait(actions: "SimpleQueue[Callable[[], None]]") -> bool:
    try:
        _thread.start_new_thread(_work, (actions,))  # a threading.Thread only returns from start() once it runs
    except RuntimeError:
        _logger.exception("Windows gave no thread for the next action")
        return False
    return True
