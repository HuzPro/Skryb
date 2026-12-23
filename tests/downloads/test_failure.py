"""Which failures a download can explain, and what it says for each."""

import errno
import socket

import pytest
import requests

from skryb.downloads.failure import could_not_connect, disk_is_full, in_words

OFFLINE = "Skryb couldn't reach the internet. Check your connection, then try again."
FULL = "The disk is full. Free up some space, then try again."


class ConnectError(Exception):
    """Named as the HTTP client behind the model hub names its own failure to connect."""


@pytest.mark.parametrize(
    ("error", "unreachable"),
    [
        (ConnectError("All connection attempts failed"), True),
        (requests.ConnectionError("Failed to establish a new connection: [WinError 10051]"), True),
        (TimeoutError("timed out"), True),
        (ConnectionResetError(10054, "An existing connection was forcibly closed"), True),
        (socket.gaierror(11001, "getaddrinfo failed"), True),
        (RuntimeError("wrapped"), False),
        (ValueError("404 Client Error: Not Found for url"), False),
        (PermissionError(13, "Access is denied"), False),
        (None, False),
    ],
)
def test_only_a_failure_to_reach_the_network_counts_as_no_connection(error: BaseException | None, unreachable: bool) -> None:
    assert could_not_connect(error) is unreachable


def test_a_connection_failure_is_found_under_the_errors_that_wrap_it() -> None:
    try:
        try:
            raise socket.gaierror(11001, "getaddrinfo failed")
        except OSError as inner:
            raise RuntimeError("Could not resolve the repository") from inner
    except RuntimeError as wrapped:
        assert could_not_connect(wrapped) and in_words(wrapped) == OFFLINE


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (OSError(errno.ENOSPC, "No space left on device"), FULL),
        (requests.ConnectionError("HTTPSConnectionPool(host='example.com', port=443): Max retries exceeded"), OFFLINE),
        (PermissionError(13, "Access is denied"), "[Errno 13] Access is denied"),
        (RuntimeError("The download was damaged. Try again."), "The download was damaged. Try again."),
    ],
)
def test_a_failure_with_a_known_remedy_is_said_in_plain_words_and_any_other_as_it_came(error: Exception, said: str) -> None:
    assert in_words(error) == said
    assert disk_is_full(error) is (said == FULL)
