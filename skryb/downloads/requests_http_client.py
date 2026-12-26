import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from typing import Protocol

from skryb.downloads.chunked_file_downloader import ChunkedFileDownloader, HeadResult


_REQUEST_TIMEOUT_SECONDS = 60
_STREAM_CHUNK_BYTES = 256 * 1024
# On a slow line that much takes each of eight connections half a minute, so there less is passed on at a time. Reading in
# even smaller parts than this slows a fast line down.
_READ_BYTES = 64 * 1024
_PASSED_ON_AFTER_SECONDS = 1.0
_POOL_CONNECTIONS = 16
_POOL_MAXSIZE = 32
_REDIRECT_CACHE_TTL_SECONDS = 120.0
_EXPIRED_REDIRECT_STATUSES = frozenset((401, 403, 404, 410))


def _configure_session(session: object) -> None:
    """Size a ``requests.Session`` connection pool for multi-chunk and parallel downloads."""
    adapters = getattr(session, "adapters", None)
    mount = getattr(session, "mount", None)
    if not isinstance(adapters, Mapping) or not callable(mount):
        return
    from requests.adapters import HTTPAdapter

    for scheme in ("https://", "http://"):
        adapter = adapters.get(scheme)
        if isinstance(adapter, HTTPAdapter) and getattr(adapter, "_pool_maxsize", 0) < _POOL_MAXSIZE:
            mount(scheme, HTTPAdapter(pool_connections=_POOL_CONNECTIONS, pool_maxsize=_POOL_MAXSIZE))


class _Response(Protocol):
    status_code: int
    headers: Mapping[str, str]
    content: bytes

    def raise_for_status(self) -> None: ...
    def iter_content(self, chunk_size: int = ...) -> Iterator[bytes]: ...
    def close(self) -> None: ...


class _Session(Protocol):
    def head(self, url: str, *, allow_redirects: bool, timeout: float) -> _Response: ...
    def get(self, url: str, *, headers: dict[str, str], stream: bool, timeout: float) -> _Response: ...


class RequestsHttpClient:
    """:class:`HttpClient` implementation backed by a ``requests.Session``.

    Owns a single session so HTTP/1.1 keep-alive is reused across chunks -
    this is what actually makes multi-chunk downloads fast against HF.
    """

    def __init__(self, session: _Session) -> None:
        self._session = session
        self._session_configured = False
        self._config_lock = threading.Lock()
        self._redirect_cache: dict[str, tuple[str, float]] = {}
        self._redirect_lock = threading.Lock()

    def _ensure_session_configured(self) -> None:
        if self._session_configured:
            return
        with self._config_lock:
            if self._session_configured:
                return
            _configure_session(self._session)
            self._session_configured = True

    def _cached_url(self, url: str) -> str | None:
        with self._redirect_lock:
            entry = self._redirect_cache.get(url)
            if entry is None:
                return None
            resolved_url, cached_at = entry
            if time.monotonic() - cached_at > _REDIRECT_CACHE_TTL_SECONDS:
                self._redirect_cache.pop(url, None)
                return None
            return resolved_url

    def _store_redirect(self, url: str, resolved_url: str) -> None:
        with self._redirect_lock:
            self._redirect_cache[url] = (resolved_url, time.monotonic())

    def _evict_redirect(self, url: str, cached_url: str) -> None:
        with self._redirect_lock:
            entry = self._redirect_cache.get(url)
            if entry is not None and entry[0] == cached_url:
                self._redirect_cache.pop(url, None)

    def _fetch_get(self, url: str, *, headers: dict[str, str], stream: bool) -> _Response:
        return self._session.get(
            url, headers=headers, stream=stream, timeout=_REQUEST_TIMEOUT_SECONDS,
        )

    def _try_cached_get(
        self, original_url: str, cached_url: str, *, headers: dict[str, str], stream: bool,
    ) -> _Response | None:
        try:
            response = self._fetch_get(cached_url, headers=headers, stream=stream)
        except Exception:
            self._evict_redirect(original_url, cached_url)
            return None
        if response.status_code in _EXPIRED_REDIRECT_STATUSES:
            response.close()
            self._evict_redirect(original_url, cached_url)
            return None
        return response

    def _get_with_redirect_fallback(
        self, url: str, *, headers: dict[str, str], stream: bool,
    ) -> _Response:
        cached = self._cached_url(url)
        if cached is not None:
            response = self._try_cached_get(url, cached, headers=headers, stream=stream)
            if response is not None:
                return response
        return self._fetch_get(url, headers=headers, stream=stream)

    def head(self, url: str) -> HeadResult:
        self._ensure_session_configured()
        response = self._session.head(
            url, allow_redirects=True, timeout=_REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        resolved_url = getattr(response, "url", None)
        if isinstance(resolved_url, str) and resolved_url and resolved_url != url:
            self._store_redirect(url, resolved_url)
        content_length = int(response.headers.get("Content-Length", "0"))
        return HeadResult(
            content_length=content_length,
            etag=response.headers.get("ETag"),
            accept_ranges=response.headers.get("Accept-Ranges"),
        )

    def stream_range(self, url: str, start: int, end: int) -> Iterable[bytes]:
        self._ensure_session_configured()
        response = self._get_with_redirect_fallback(
            url,
            headers={"Range": f"bytes={start}-{end}"},
            stream=True,
        )
        if response.status_code != 206:
            response.close()
            response.raise_for_status()
            raise RuntimeError(
                f"Expected 206 Partial Content for {url}, got {response.status_code}"
            )
        return _StreamingBody(response, _STREAM_CHUNK_BYTES)

    def get_full(self, url: str) -> bytes:
        self._ensure_session_configured()
        response = self._get_with_redirect_fallback(url, headers={}, stream=False)
        response.raise_for_status()
        return response.content


def chunked_downloader() -> ChunkedFileDownloader:
    """A file downloader on a ``requests`` session of its own."""
    import requests

    session = requests.Session()
    _configure_session(session)
    return ChunkedFileDownloader(http=RequestsHttpClient(session=session))


class _StreamingBody:
    """Closeable iterator adapter around a streaming ``requests`` response."""

    def __init__(self, response: _Response, chunk_bytes: int) -> None:
        self._response = response
        self._chunk_bytes = chunk_bytes

    def __iter__(self) -> Iterator[bytes]:
        parts: list[bytes] = []
        buffered = 0
        began = time.monotonic()
        for part in self._response.iter_content(chunk_size=_READ_BYTES):
            if not part:
                continue
            parts.append(part)
            buffered += len(part)
            if buffered >= self._chunk_bytes or time.monotonic() - began >= _PASSED_ON_AFTER_SECONDS:
                yield parts[0] if len(parts) == 1 else b"".join(parts)
                parts, buffered, began = [], 0, time.monotonic()
        if parts:
            yield parts[0] if len(parts) == 1 else b"".join(parts)

    def close(self) -> None:
        self._response.close()
