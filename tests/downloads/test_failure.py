"""What people read when something fails, and that the error's own text stays in the log."""

import contextlib
import errno
import logging
import socket
import struct
import sys
import tarfile
import threading
import time
from collections.abc import Callable, Iterator

import pytest
import requests
from huggingface_hub import HfApi
from huggingface_hub.utils import get_session
from urllib3.exceptions import ReadTimeoutError

from skryb.core.exceptions import ConfigurationError, EngineDependencyMissingError, GpuEngineError, ModelReloadError
from skryb.downloads import hf_repo_resolver
from skryb.downloads.chunked_file_downloader import FileDownloadError
from skryb.downloads.failure import IN_THE_LOGS, could_not_connect, disk_is_full, graphics_driver_refused, in_words
from skryb.downloads.hf_repo_resolver import HfRepoResolver
from skryb.downloads.model_download_job import ModelDownloadError

OFFLINE = "Skryb couldn't reach the internet. Check your connection, then try again."
FULL = "The disk is full. Free up some space, then try again."
IN_USE = "Another program is using the file. Close that program, then try again."
NOT_THERE = "That file or folder isn't there. It may have been moved or deleted, or its drive is unplugged."
NOT_ALLOWED = "Windows won't let Skryb use that file or folder. Close any program that has it open, or pick another folder."
NO_MEMORY = "There isn't enough memory. Close a few programs, then try again."
NO_GRAPHICS_MEMORY = "There isn't enough graphics memory. Close a game or another program that uses it, then try again."
PART_MISSING = "Part of Skryb is missing. Install Skryb again to get it back."
TOO_SLOW = "The server took too long to answer. Try again in a moment."
NOT_SECURE = "Skryb couldn't make a secure connection. Check your PC's clock and antivirus, or try another network."
BUSY = "The server is too busy or has a problem. Try again in a few minutes."
REFUSED = "The server refused. Try again later."


class ConnectError(Exception):
    """Named as the HTTP client behind the model hub names its own failure to connect."""

    __module__ = "httpx2"


class SSLCertVerificationError(OSError):
    """Named as Python names a certificate it doesn't trust."""


class LibsndfileError(RuntimeError):
    """Named as the reader of sound files names its own; its texts are whole sentences too."""


def windows_error(number: int, text: str, kind: type[OSError] = OSError) -> OSError:
    error = kind(errno.EACCES if kind is PermissionError else errno.EINVAL, text)
    error.winerror = number  # Python on other systems leaves it out
    return error


def answered(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code, response.url, response.reason = status, "https://huggingface.co/api/models/example", "for some reason"
    with pytest.raises(requests.HTTPError) as refused:
        response.raise_for_status()
    return refused.value


def caused_by(error: Exception, cause: BaseException) -> Exception:
    error.__cause__ = cause
    return error


@pytest.mark.parametrize(
    ("error", "unreachable"),
    [
        (ConnectError("All connection attempts failed"), True),
        (requests.ConnectionError("Failed to establish a new connection: [WinError 10051]"), True),
        (requests.exceptions.ProxyError("Unable to connect to proxy: Tunnel connection failed: 407 Proxy Authentication Required"), True),
        (requests.exceptions.ChunkedEncodingError("('Connection broken: IncompleteRead(4096 bytes read, 8192 more expected)')"), True),
        (socket.gaierror(11001, "getaddrinfo failed"), True),
        (requests.ReadTimeout("HTTPSConnectionPool(host='example.com', port=443): Read timed out. (read timeout=15)"), False),
        (requests.ConnectTimeout("Connection to example.com timed out. (connect timeout=15)"), False),
        (requests.ConnectionError(ReadTimeoutError(None, "/model.safetensors", "Read timed out.")), False),
        # What a wait in Skryb, another program on the same PC, a pipe and a damaged file raise.
        (TimeoutError("no answer within 10 seconds"), False),
        (ConnectionResetError(10054, "An existing connection was forcibly closed by the remote host"), False),
        (BrokenPipeError(32, "The pipe has been ended"), False),
        (tarfile.ReadError("not a gzip file"), False),
        (RuntimeError("wrapped"), False),
        (ValueError("404 Client Error: Not Found for url"), False),
        (PermissionError(13, "Access is denied"), False),
        (None, False),
    ],
)
def test_only_a_failure_to_reach_the_network_counts_as_no_connection(error: BaseException | None, unreachable: bool) -> None:
    assert could_not_connect(error) is unreachable


@contextlib.contextmanager
def server_that_breaks_off(after: bytes, *, reset: bool = False, silent_seconds: float = 0) -> Iterator[str]:
    """The address of a server on this PC that takes one request, sends *after* of its answer, says nothing for a while and is gone."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        def serve() -> None:
            connection, _address = server.accept()
            with connection:
                connection.recv(65536)
                connection.sendall(after)
                time.sleep(silent_seconds)
                if reset:
                    at_once = struct.pack("hh" if sys.platform == "win32" else "ii", 1, 0)
                    connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, at_once)

        threading.Thread(target=serve, daemon=True).start()
        yield f"http://127.0.0.1:{server.getsockname()[1]}/api/models/example"


@pytest.mark.parametrize("ask", [requests.get, lambda url: get_session().get(url)], ids=["requests", "the model hub's client"])
@pytest.mark.parametrize(("after", "reset"), [
    (b"", False), (b"", True), (b"HTTP/1.1 200 OK\r\nContent-Length: 8192\r\n\r\n" + bytes(4096), False),
], ids=["no answer", "a reset", "half an answer"])
def test_a_connection_that_really_breaks_is_no_connection_in_whichever_client_it_breaks(
    ask: Callable[[str], object], after: bytes, reset: bool,
) -> None:
    with server_that_breaks_off(after, reset=reset) as url, pytest.raises(Exception) as broken:
        ask(url)

    assert could_not_connect(broken.value) and in_words(broken.value) == OFFLINE


@pytest.mark.parametrize("ask", [
    lambda url: requests.get(url, timeout=0.3),
    lambda url: get_session().get(url, timeout=0.3),
    lambda url: HfRepoResolver(HfApi(endpoint=url.partition("/api/")[0])).resolve("example"),
], ids=["requests", "the model hub's client", "the list of a model's files"])
@pytest.mark.parametrize(("scheme", "after"), [
    ("https", b""), ("http", b""), ("http", b"HTTP/1.1 200 OK\r\nContent-Length: 8192\r\n\r\n" + bytes(4096)),
], ids=["no secure connection", "no answer", "half an answer"])
def test_a_server_that_goes_silent_is_told_as_slow_and_not_as_a_missing_connection(
    ask: Callable[[str], object], scheme: str, after: bytes, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hf_repo_resolver, "_LONGEST_WAIT_SECONDS", 0.3)
    with server_that_breaks_off(after, silent_seconds=3) as url, pytest.raises(Exception) as silent:
        ask(url.replace("http:", f"{scheme}:"))

    assert not could_not_connect(silent.value) and in_words(silent.value) == TOO_SLOW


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
        (caused_by(
            FileDownloadError("Chunk download failed: The connection was closed."),
            requests.exceptions.ChunkedEncodingError("The connection was closed."),
        ), OFFLINE),
        (requests.ReadTimeout("HTTPSConnectionPool(host='example.com', port=443): Read timed out. (read timeout=15)"), TOO_SLOW),
        (requests.exceptions.SSLError("certificate verify failed: unable to get local issuer certificate"), NOT_SECURE),
        (caused_by(ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED]"), SSLCertVerificationError(1, "certificate has expired")), NOT_SECURE),
        (answered(403), REFUSED), (answered(404), REFUSED), (answered(451), REFUSED),
        (answered(408), BUSY), (answered(429), BUSY), (answered(500), BUSY), (answered(503), BUSY),
        (windows_error(32, "The process cannot access the file because it is being used by another process", PermissionError), IN_USE),
        (windows_error(1224, "The requested operation cannot be performed on a file with a user-mapped section open"), IN_USE),
        (PermissionError(13, "Permission denied", "D:\\Übersicht\\history.csv"), NOT_ALLOWED),
        (windows_error(5, "Access is denied", PermissionError), NOT_ALLOWED),
        (FileNotFoundError(2, "No such file or directory", "E:\\Meetings\\notes.md"), NOT_THERE),
        (windows_error(21, "The device is not ready", PermissionError), NOT_THERE),
        (windows_error(64, "The specified network name is no longer available"), NOT_THERE),
        (MemoryError(), NO_MEMORY),
        (windows_error(1455, "The paging file is too small for this operation to complete"), NO_MEMORY),
        (OSError("The paging file is too small for this operation to complete. (os error 1455)"), NO_MEMORY),
        (RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 25165824 bytes."), NO_MEMORY),
        (GpuEngineError("Qwen3-ASR stopped with an error. bad allocation"), NO_MEMORY),
        (RuntimeError("HIP out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 15.92 GiB"), NO_GRAPHICS_MEMORY),
        (GpuEngineError("Qwen3-ASR stopped with an error. hipMalloc(&p, bytes): out of memory"), NO_GRAPHICS_MEMORY),
        (ImportError("DLL load failed while importing _C: The specified module could not be found."), PART_MISSING),
        (EngineDependencyMissingError("openvino is installed but failed to load. Pin both to the versions in INSTALL.md."), PART_MISSING),
        (FileNotFoundError("Could not find module 'D:\\Skryb\\qasr.dll' (or one of its dependencies). Try using the full path with constructor syntax."), PART_MISSING),
        (GpuEngineError("Part of Skryb is missing (D:\\Skryb\\qasr.dll). Reinstall Skryb, or in a source checkout run native/engine/build.sh."), PART_MISSING),
    ],
)
def test_a_failure_with_a_remedy_is_told_in_a_sentence_and_its_own_text_goes_to_the_log(
    error: Exception, said: str, app_caplog: pytest.LogCaptureFixture,
) -> None:
    assert in_words(error) == said
    assert str(error) in app_caplog.text and type(error).__name__ in app_caplog.text
    assert disk_is_full(error) is (said == FULL)


def _after_a_rest(why: str) -> Exception:
    return caused_by(ModelReloadError(IN_THE_LOGS), GpuEngineError(f"Qwen3-ASR didn't start on your graphics card. {why}"))


# After the call come the words of hipGetErrorString on an AMD card, and of cudaGetErrorString on an NVIDIA one.
@pytest.mark.parametrize(("error", "refused"), [
    pytest.param(GpuEngineError(f"Cohere Transcribe stopped with an error. {said}"), refused, id=f"{maker}, {said}")
    for maker, said, refused in (
        ("AMD", "hipMemcpyAsync(to, from, count * sizeof(T), hipMemcpyHostToDevice, s): unspecified launch failure", True),
        ("AMD", "hipMalloc(&p, count * sizeof(T)): out of memory", False),
        ("NVIDIA", "hipStreamSynchronize(s): unspecified launch failure", True),
        ("NVIDIA", "hipStreamSynchronize(s): the launch timed out and was terminated", True),
        ("NVIDIA", "hipStreamSynchronize(s): an illegal memory access was encountered", True),
        ("NVIDIA", "hipMalloc(&p, count * sizeof(T)): out of memory", False),
    )
] + [
    (_after_a_rest("hipStreamCreateWithFlags(&s, hipStreamNonBlocking): unspecified launch failure"), True),
    (_after_a_rest("weights.allocate(spans): out of memory"), False),
    (_after_a_rest("cannot open D:\\Skryb\\models\\qasr.bin"), False),
    (GpuEngineError("Qwen3-ASR stopped with an error. bad allocation"), False),
    (GpuEngineError("Parakeet didn't start on your graphics card. GPU self-check failed: gemm 600x64x64 off by 0.31"), False),
    (RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB."), False),
    (OSError(22, "Invalid argument"), False),
    (None, False),
])
def test_a_card_that_stopped_answering_is_told_from_one_that_is_only_full_and_from_all_else(
    error: Exception | None, refused: bool,
) -> None:
    assert graphics_driver_refused(error) is refused


@pytest.mark.parametrize("error", [
    OSError(22, "Invalid argument", "D:\\Meetings\\a:b.txt"),
    KeyError("assets"),
    RuntimeError("Exception from src\\plugins\\npu.cpp:53:\n[ NOT_FOUND ] ZE_RESULT_ERROR_UNSUPPORTED."),
    LibsndfileError("Error opening 'D:\\Meetings\\them.flac': System error."),
    TimeoutError("no answer within 10 seconds"),
    BrokenPipeError(32, "The pipe has been ended"),
    windows_error(1400, "Invalid window handle."),
    FileDownloadError("Downloaded size 1048576 != expected 2097152"),
    ModelDownloadError("Failed to download model.safetensors: The file changed on the server."),
    ValueError(""),
])
def test_any_other_failure_points_to_the_logs_where_its_text_and_where_it_happened_are(
    error: Exception, app_caplog: pytest.LogCaptureFixture,
) -> None:
    assert in_words(error) == IN_THE_LOGS
    (record,) = app_caplog.records
    assert record.levelno == logging.WARNING and record.exc_info is not None and record.exc_info[1] is error


@pytest.mark.parametrize("error", [
    RuntimeError("The download was damaged. Try again."),
    OSError("Windows couldn't move Übersicht Q3 to the Recycle Bin, error 0x20. Close anything that's using it and try again."),
    TimeoutError("It took longer than 120 seconds, so Skryb stopped waiting."),
    FileNotFoundError("That meeting isn't in your meetings folder any more."),
    ConfigurationError("The Urdu model isn't downloaded yet. You can download it on the Model page."),
])
def test_an_error_that_skryb_wrote_for_people_is_told_as_it_is(error: Exception, app_caplog: pytest.LogCaptureFixture) -> None:
    assert in_words(error) == str(error)
    assert not app_caplog.records


def test_the_nearest_error_that_has_words_wins_over_what_wraps_it_and_what_is_under_it(app_caplog: pytest.LogCaptureFixture) -> None:
    reset = ConnectionResetError(10054, "An existing connection was forcibly closed by the remote host")
    held = caused_by(windows_error(32, "The process cannot access the file", PermissionError), reset)
    told = caused_by(FileDownloadError("Chunk download failed: [WinError 32] The process cannot access the file"), held)
    outer = caused_by(ModelDownloadError("Failed to download model.safetensors: Chunk download failed"), told)

    assert in_words(outer) == IN_USE
    assert all(str(error) in app_caplog.text for error in (outer, told, held, reset))


@pytest.mark.parametrize("before", [
    FileNotFoundError(2, "No such file or directory", "D:\\Skryb\\models\\encoder.pack"),
    requests.ConnectionError("HTTPSConnectionPool(host='example.com', port=443): Max retries exceeded"),
    TimeoutError("no answer within 10 seconds"),
])
def test_what_went_wrong_before_something_else_failed_is_not_the_reason_but_it_is_in_the_log(
    before: Exception, app_caplog: pytest.LogCaptureFixture,
) -> None:
    try:
        try:
            raise before
        except type(before):
            raise RuntimeError("the packed weights are 12 bytes short")
    except RuntimeError as later:
        assert in_words(later) == IN_THE_LOGS
    assert str(before) in app_caplog.text and "12 bytes short" in app_caplog.text


def test_an_error_that_names_itself_as_its_cause_still_gets_an_answer() -> None:
    error = RuntimeError("the driver was reset")
    error.__cause__ = error

    assert in_words(error) == IN_THE_LOGS
