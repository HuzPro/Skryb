"""Why something failed, for the code that has to react and in the words the window shows."""

import errno
import logging
from collections.abc import Callable, Iterator

from skryb.core.exceptions import EngineDependencyMissingError, GpuEngineError

_logger = logging.getLogger(__name__)

IN_THE_LOGS = "What went wrong is in Skryb's logs. You can open them in Settings."
# What Skryb goes online with, and what that calls a connection that failed or broke. By name, so none of it is imported here.
_NETWORK = ("requests", "httpx", "httpx2", "socket")
_UNREACHABLE = (
    "ConnectError", "ConnectionError", "ProxyError", "ChunkedEncodingError", "RemoteProtocolError", "ReadError", "WriteError",
    "gaierror",
)


def disk_is_full(exc: BaseException | None) -> bool:
    return isinstance(exc, OSError) and exc.errno == errno.ENOSPC


def graphics_memory_is_full(exc: BaseException | None) -> bool:
    """PyTorch and Skryb's own engines only say it in their text."""
    return isinstance(exc, RuntimeError) and _says(exc, "out of memory")


def graphics_driver_refused(exc: BaseException | None) -> bool:
    """Whether the driver turned down a call of Skryb's own engines, and not for want of memory, which a game gives back.

    AMD's and NVIDIA's reasons read the same, and before them is the call by AMD's name for it.
    """
    refused = (error for error in _with_causes(exc) if isinstance(error, GpuEngineError) and _says(error, " hip"))
    return any(not graphics_memory_is_full(error) for error in refused)


def could_not_connect(exc: BaseException | None) -> bool:
    """Whether *exc*, or what caused it, is a failure to reach the network at all.

    Python's own TimeoutError and ConnectionError don't say so: a wait or a pipe on this PC raises them too.
    """
    return any(
        _package(error) in _NETWORK and type(error).__name__ in _UNREACHABLE and not _took_too_long(error) for error in _with_causes(exc)
    )


def in_words(exc: BaseException) -> str:
    """Why *exc* came about and what to do about it, to follow what failed.

    Skryb's own errors are whole sentences and stay as they are. The text of any other goes to the log.
    """
    said = next(filter(None, map(_said_of, _with_causes(exc))), "")
    if not said and could_not_connect(exc):
        said = "Skryb couldn't reach the internet. Check your connection, then try again."
    if not said:
        _logger.warning("No words for this error.", exc_info=exc)
        return IN_THE_LOGS
    if said != str(exc) or exc.__cause__ is not None:
        _logger.warning("%s It was %s", said, ", from ".join(f"{type(error).__name__}: {error}" for error in _with_causes(exc)))
    return said


def _with_causes(error: BaseException | None) -> Iterator[BaseException]:
    for _ in range(10):
        if error is None:
            return
        yield error
        error = error.__cause__


def _package(error: BaseException) -> str:
    return type(error).__module__.partition(".")[0]


def _said_of(error: BaseException) -> str:
    return next((words for is_it, words in _KINDS if is_it(error)), "") or _own_sentence(error)


def _own_sentence(error: BaseException) -> str:
    """The text of *error* if Skryb wrote it for people, else ""."""
    text = str(error)
    from_a_library = _package(error) not in ("builtins", "skryb")
    from_the_system = isinstance(error, ConnectionError) or getattr(error, "errno", None) is not None
    # An error that passes on what another one said has a colon before it. No sentence for people has one.
    is_a_sentence = text.endswith(".") and ": " not in text and "\n" not in text
    return text if is_a_sentence and not from_a_library and not from_the_system else ""


def _took_too_long(error: BaseException) -> bool:
    """Whether the server was silent for too long. To ``requests``, one that stops in the middle of its answer is a
    ConnectionError, made from the timeout."""
    timed_out = type(error).__name__ in ("ReadTimeout", "ConnectTimeout")
    return timed_out or any(type(inner).__name__ == "ReadTimeoutError" for inner in error.args)


def _windows_said(*codes: int) -> Callable[[BaseException], bool]:
    return lambda error: getattr(error, "winerror", None) in codes


def _says(error: BaseException, *parts: str) -> bool:
    return any(part in str(error).lower() for part in parts)


def _status(error: BaseException) -> int:
    """The HTTP status of the server's answer, 0 when there was none."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    return status if isinstance(status, int) else 0


# What each kind of error is told as, the first that fits. Windows gives 32, 33 and 1224 for a file that another program
# has open, 21, 59, 64, 1117 and 1167 for a drive or a network folder that went away, and 1455 for a full page file.
_KINDS: tuple[tuple[Callable[[BaseException], bool], str], ...] = (
    (disk_is_full, "The disk is full. Free up some space, then try again."),
    (_windows_said(32, 33, 1224), "Another program is using the file. Close that program, then try again."),
    (
        # An engine without its library names the file and how to build it. Python calls such a file a module.
        lambda error: isinstance(error, ImportError | EngineDependencyMissingError)
        or _says(error, "part of skryb is missing (", "could not find module '"),
        "Part of Skryb is missing. Install Skryb again to get it back.",
    ),
    (
        lambda error: (isinstance(error, FileNotFoundError) and not _own_sentence(error))
        or _windows_said(21, 59, 64, 1117, 1167)(error),
        "That file or folder isn't there. It may have been moved or deleted, or its drive is unplugged.",
    ),
    (
        lambda error: isinstance(error, PermissionError),
        "Windows won't let Skryb use that file or folder. Close any program that has it open, or pick another folder.",
    ),
    (
        # The reader of model files only says it in its text.
        lambda error: isinstance(error, MemoryError) or _windows_said(8, 14, 1455)(error)
        or _says(error, "not enough memory", "bad allocation", "os error 1455"),
        "There isn't enough memory. Close a few programs, then try again.",
    ),
    (graphics_memory_is_full, "There isn't enough graphics memory. Close a game or another program that uses it, then try again."),
    (_took_too_long, "The server took too long to answer. Try again in a moment."),
    (
        lambda error: type(error).__name__.startswith("SSL"),
        "Skryb couldn't make a secure connection. Check your PC's clock and antivirus, or try another network.",
    ),
    (
        lambda error: _status(error) in (408, 429) or _status(error) >= 500,
        "The server is too busy or has a problem. Try again in a few minutes.",
    ),
    (lambda error: _status(error) >= 400, "The server refused. Try again later."),
)
