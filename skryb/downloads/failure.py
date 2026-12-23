"""Why a download failed, for the code that has to react and in the words the window shows."""

import errno
import socket

# The HTTP clients' own names for "could not connect", matched by name so this module does not import them.
_UNREACHABLE = ("ConnectError", "ConnectionError", "ConnectTimeout")


def disk_is_full(exc: BaseException | None) -> bool:
    return isinstance(exc, OSError) and exc.errno == errno.ENOSPC


def could_not_connect(exc: BaseException | None) -> bool:
    """Whether *exc*, or what caused it, is a failure to reach the network at all."""
    for _ in range(10):
        if exc is None:
            return False
        if isinstance(exc, ConnectionError | TimeoutError | socket.gaierror) or type(exc).__name__ in _UNREACHABLE:
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def in_words(exc: BaseException) -> str:
    """What follows "The download stopped."."""
    if disk_is_full(exc):
        return "The disk is full. Free up some space, then try again."
    if could_not_connect(exc):
        return "Skryb couldn't reach the internet. Check your connection, then try again."
    return str(exc)
