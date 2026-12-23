"""The loopback HTTP server the UI shell talks to.

Standard library only. Every request carries the bearer token the shell was
started with; the event stream and a meeting's sound, which ``EventSource``
and ``<audio>`` cannot add a header to, take it as ``?token=``. The shell's
page is served from its own origin, so responses allow any origin: the
token, not the origin, is what grants access. Handlers run on the server's
threads, never on the GUI thread.
"""

import hmac
import json
import logging
import queue
import re
import secrets
import socket
import threading
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from skryb.ui.event_hub import EventHub

_logger = logging.getLogger(__name__)

_HOST = "127.0.0.1"
_EVENTS_PATH = "/api/events"
_MEDIA_PATH = re.compile(r"/api/meetings/[^/]+/(?:audio\.wav|thumbnail)")
_MAX_BODY_BYTES = 8 * 1024 * 1024
_PARAMETER = re.compile(r"\{(\w+)\}")
# The event stream's and a meeting's sound's request lines carry the token,
# and the session log keeps debug lines.
_TOKEN_IN_QUERY = re.compile(r"token=[^&\s]*")
_CORS_HEADERS = (
    ("Access-Control-Allow-Origin", "*"),
    ("Access-Control-Allow-Methods", "GET, PUT, POST, DELETE, OPTIONS"),
    ("Access-Control-Allow-Headers", "Authorization, Content-Type"),
    ("Access-Control-Allow-Private-Network", "true"),
    ("Access-Control-Max-Age", "7200"),
)


@dataclass(frozen=True)
class ApiRequest:
    params: dict[str, str]
    query: dict[str, str]
    body: object = None
    # Named in lower case.
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ApiResponse:
    status: int = 204
    # ``bytes`` go out as is; a generator of byte chunks goes out as it is read, ``length`` bytes in all;
    # anything else goes out as JSON.
    body: object = None
    # The type of a ``bytes`` or generator body.
    content_type: str = "application/octet-stream"
    headers: tuple[tuple[str, str], ...] = ()
    length: int = 0


# The HTTP client's own names for "could not connect", matched by name so this module does not import it.
_UNREACHABLE = ("ConnectError", "ConnectTimeout")


def could_not_connect(exc: BaseException | None) -> bool:
    """Whether *exc*, or what caused it, is a failure to reach the network at all."""
    for _ in range(10):
        if exc is None:
            return False
        if isinstance(exc, ConnectionError | TimeoutError | socket.gaierror) or type(exc).__name__ in _UNREACHABLE:
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def download_refusal(what: str, exc: Exception) -> "ApiError":
    """Why the download of *what* did not start, in words a person can act on."""
    if could_not_connect(exc):
        return ApiError(
            400,
            f"Skryb couldn't reach the internet to download {what}. "
            "Check your connection and try again.",
            str(exc),
        )
    return ApiError(400, f"Couldn't start downloading {what}. {exc}")


class ApiError(Exception):
    """A request the API refuses; ``error`` is a sentence the shell shows as is."""

    def __init__(
        self,
        status: int,
        error: str,
        detail: str = "",
        extra: dict[str, object] | None = None,
    ) -> None:
        super().__init__(error)
        self.status = status
        self.error = error
        self.detail = detail
        self.extra = extra or {}

    def body(self) -> dict[str, object]:
        body: dict[str, object] = {"error": self.error, **self.extra}
        if self.detail:
            body["detail"] = self.detail
        return body


Handler = Callable[[ApiRequest], ApiResponse]
# Method, path with ``{name}`` parameters, handler.
Route = tuple[str, str, Handler]
_CompiledRoute = tuple[str, re.Pattern[str], Handler]


def sse_frame(name: str, data: object) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def _media_token(method: str, path: str, query: dict[str, str]) -> str:
    """The ``?token=`` of a request for a meeting's sound or thumbnail, which ``<audio>``/``<img>`` make with no header."""
    return query.get("token", "") if method == "GET" and _MEDIA_PATH.fullmatch(path) else ""


class ApiServer:
    def __init__(
        self, hub: EventHub, token: str | None = None, *, poll_seconds: float = 0.5,
    ) -> None:
        self.hub = hub
        self.token = token or secrets.token_urlsafe(32)
        # How long ``stop`` can wait for the serving loop to notice.
        self._poll_seconds = poll_seconds
        self._static_routes: dict[tuple[str, str], Handler] = {}
        self._routes: tuple[_CompiledRoute, ...] = ()
        self._httpd: _Server | None = None

    @property
    def port(self) -> int:
        return 0 if self._httpd is None else int(self._httpd.server_address[1])

    def start(self) -> None:
        """Bind a free loopback port and serve on a daemon thread."""
        httpd = _Server((_HOST, 0), _RequestHandler, self)
        threading.Thread(
            target=httpd.serve_forever, args=(self._poll_seconds,), name="ui-api", daemon=True,
        ).start()
        self._httpd = httpd
        _logger.info("UI API listening on %s:%d", _HOST, self.port)

    def bind(self, routes: Iterable[Route]) -> None:
        """Serve *routes* from now on, in place of whatever was bound before."""
        static: dict[tuple[str, str], Handler] = {}
        dynamic: list[_CompiledRoute] = []
        for method, path, handler in routes:
            if "{" not in path:
                static.setdefault((method, path), handler)
            else:
                dynamic.append(
                    (method, re.compile(_PARAMETER.sub(r"(?P<\1>[^/]+)", path) + "$"), handler),
                )
        self._static_routes = static
        self._routes = tuple(dynamic)

    def stop(self) -> None:
        self.hub.close()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def token_matches(self, given: str) -> bool:
        return hmac.compare_digest(given.encode(), self.token.encode())

    def handle(
        self, method: str, path: str, query: dict[str, str], body: object, headers: dict[str, str],
    ) -> ApiResponse:
        static_handler = self._static_routes.get((method, path))
        if static_handler is not None:
            return static_handler(ApiRequest({}, query, body, headers))
        for route_method, pattern, handler in self._routes:
            if route_method != method:
                continue
            match = pattern.match(path)
            if match:
                params = {key: unquote(value) for key, value in match.groupdict().items()}
                return handler(ApiRequest(params, query, body, headers))
        raise ApiError(404, "There is nothing at that address.")


class _Server(ThreadingHTTPServer):
    # An event stream only ends when its client goes; stopping must not wait on it.
    block_on_close = False
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        api: ApiServer,
    ) -> None:
        super().__init__(address, handler)
        self.api = api


class _RequestHandler(BaseHTTPRequestHandler):
    server: _Server
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self._serve("GET")

    def do_PUT(self) -> None:
        self._serve("PUT")

    def do_POST(self) -> None:
        self._serve("POST")

    def do_DELETE(self) -> None:
        self._serve("DELETE")

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        # The windowless app has no stderr for the default to write to.
        _logger.debug("UI API: %s", _TOKEN_IN_QUERY.sub("token=***", format % args))

    def _serve(self, method: str) -> None:
        url = urlsplit(self.path)
        query = {key: values[-1] for key, values in parse_qs(url.query).items()}
        api = self.server.api
        if method == "GET" and url.path == _EVENTS_PATH:
            if not api.token_matches(query.get("token", "")):
                self._send_json(401, {"error": "The events stream needs the app's token."})
                return
            self._stream_events()
            return
        if not api.token_matches(self._bearer_token() or _media_token(method, url.path, query)):
            self._ignore_body()
            self._send_json(401, {"error": "This request needs the app's token."})
            return
        headers = {name.lower(): value for name, value in self.headers.items()}
        try:
            response = api.handle(method, url.path, query, self._read_body(), headers)
        except ApiError as error:
            self._send_json(error.status, error.body())
            return
        except Exception as exc:  # the shell gets a sentence, the log the traceback
            _logger.exception("UI API %s %s failed", method, url.path)
            self._send_json(500, {"error": "Something went wrong.", "detail": str(exc)})
            return
        if isinstance(response.body, Generator):
            self._stream(response, response.body)
        elif isinstance(response.body, bytes):
            self._send(response.status, response.body, response.content_type, response.headers)
        else:
            self._send_json(response.status, response.body)

    def _bearer_token(self) -> str:
        scheme, _space, token = self.headers.get("Authorization", "").partition(" ")
        return token.strip() if scheme.lower() == "bearer" else ""

    def _stream(self, response: ApiResponse, chunks: Generator[bytes, None, None]) -> None:
        """Send a body read as it goes. A player that seeks hangs up part way through, which is normal."""
        try:
            self._send_chunks(response, chunks)
        except ConnectionError:
            self.close_connection = True
            _logger.debug("UI API: the client stopped reading part way.")
        except Exception:  # the status has gone out; the log gets the traceback
            self.close_connection = True
            _logger.exception("UI API: an answer stopped part way")
        finally:
            chunks.close()

    def _send_chunks(self, response: ApiResponse, chunks: Generator[bytes, None, None]) -> None:
        self.send_response(response.status)
        self._send_cors()
        self.send_header("Content-Type", response.content_type)
        self.send_header("Content-Length", str(response.length))
        for name, value in response.headers:
            self.send_header(name, value)
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(chunk)

    def _ignore_body(self) -> None:
        """Take in what the client is still sending. Else it finds the connection gone, and never sees the answer."""
        length = self.headers.get("Content-Length") or ""
        if length.isdecimal():
            self.rfile.read(min(int(length), _MAX_BODY_BYTES))

    def _read_body(self) -> object:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError(400, "The request has an unreadable length.") from None
        if length <= 0:
            return None
        if length > _MAX_BODY_BYTES:
            raise ApiError(400, "The request is too large.")
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ApiError(400, "The request body is not valid JSON.", str(exc)) from None

    def _send_json(self, status: int, body: object) -> None:
        payload = b"" if body is None else json.dumps(body, ensure_ascii=False).encode()
        self._send(status, payload, "application/json; charset=utf-8")

    def _send(self, status: int, payload: bytes, content_type: str, headers: Iterable[tuple[str, str]] = ()) -> None:
        self.send_response(status)
        self._send_cors()
        if payload:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)

    def _send_cors(self) -> None:
        for name, value in _CORS_HEADERS:
            self.send_header(name, value)

    def _stream_events(self) -> None:
        # Joined before the headers go out, so nothing published after the
        # shell sees the stream open can be missed.
        hub = self.server.api.hub
        client = hub.connect()
        try:
            self._write_events(client, hub.heartbeat_seconds)
        except OSError:
            _logger.debug("UI event stream closed by the client.")
        finally:
            hub.disconnect(client)

    def _write_events(
        self, client: "queue.Queue[tuple[str, object] | None]", heartbeat: float,
    ) -> None:
        self.close_connection = True
        self.send_response(200)
        self._send_cors()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        while True:
            try:
                event = client.get(timeout=heartbeat)
            except queue.Empty:
                event = ("heartbeat", {})
            if event is None:
                return
            self.wfile.write(sse_frame(*event))
            self.wfile.flush()
