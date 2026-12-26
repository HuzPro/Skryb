

from types import SimpleNamespace

import pytest
import requests
from requests.adapters import HTTPAdapter

from skryb.downloads import requests_http_client
from skryb.downloads.requests_http_client import RequestsHttpClient, chunked_downloader


class _FakeResponse:
    def __init__(self, status_code=200, headers=None, content=b"", url=None) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self._content = content
        if url is not None:
            self.url = url
        self.closed = False

    @property
    def content(self):
        return self._content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=65536):
        if self._content:
            yield self._content

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class _FakeSession:
    def __init__(self) -> None:
        self.head_calls = []
        self.get_calls = []
        self.head_response = _FakeResponse(
            status_code=200,
            headers={
                "Content-Length": "1000",
                "Accept-Ranges": "bytes",
                "ETag": '"abc123"',
            },
        )
        self.get_response = _FakeResponse(status_code=206, content=b"RANGE-DATA")

    def head(self, url, allow_redirects=True, timeout=None):
        self.head_calls.append((url, allow_redirects))
        return self.head_response

    def get(self, url, headers=None, stream=False, timeout=None):
        self.get_calls.append((url, dict(headers or {}), stream))
        return self.get_response


class TestRequestsHttpClientHead:
    def test_should_return_content_length_etag_and_accept_ranges(self):
        session = _FakeSession()
        client = RequestsHttpClient(session=session)

        result = client.head("https://example.com/file")

        assert result.content_length == 1000
        assert result.etag == '"abc123"'
        assert result.accept_ranges == "bytes"

    def test_should_follow_redirects_on_head(self):
        session = _FakeSession()
        client = RequestsHttpClient(session=session)

        client.head("https://example.com/file")

        assert session.head_calls[0][1] is True

    def test_should_return_none_etag_when_absent(self):
        session = _FakeSession()
        session.head_response = _FakeResponse(
            status_code=200,
            headers={"Content-Length": "100", "Accept-Ranges": "bytes"},
        )
        client = RequestsHttpClient(session=session)

        result = client.head("u")

        assert result.etag is None


class TestRequestsHttpClientGetFull:
    def test_should_return_body_with_no_range_header(self):
        session = _FakeSession()
        session.get_response = _FakeResponse(status_code=200, content=b"FULL-BODY")
        client = RequestsHttpClient(session=session)

        data = client.get_full("u")

        assert data == b"FULL-BODY"
        assert "Range" not in session.get_calls[0][1]


class TestRequestsHttpClientStreamRange:
    @pytest.mark.parametrize(("status", "said"), [
        (503, "HTTP 503"),  # what the server said about it, for whoever has to put it in words
        (200, "Expected 206 Partial Content"),
    ])
    def test_a_piece_that_does_not_come_says_what_the_server_answered(self, status: int, said: str) -> None:
        session = _FakeSession()
        session.get_response = _FakeResponse(status_code=status)

        with pytest.raises(RuntimeError, match=said):
            RequestsHttpClient(session=session).stream_range("https://example.com/file", 0, 1023)

    @pytest.mark.parametrize(("bytes_a_second", "longest_wait", "pieces"), [
        (8_000, 9, 16), (20_000, 4, 16), (100_000, 2, 8), (12_000_000, 1, 4), (300_000_000, 1, 4),
    ])
    def test_what_has_come_is_passed_on_soon_on_a_slow_line_and_in_large_pieces_on_a_fast_one(
        self, monkeypatch, bytes_a_second: int, longest_wait: float, pieces: int,
    ) -> None:
        now = 100.0
        body = bytes(i % 251 for i in range(1_000_003))

        class _Line(_FakeResponse):
            def iter_content(self, chunk_size):
                nonlocal now
                for at in range(0, len(body), chunk_size):
                    part = body[at:at + chunk_size]
                    now += len(part) / bytes_a_second
                    yield part

        monkeypatch.setattr(requests_http_client, "time", SimpleNamespace(monotonic=lambda: now), raising=False)
        session = _FakeSession()
        session.get_response = _Line(status_code=206)

        came = [(now, piece) for piece in RequestsHttpClient(session=session).stream_range("u", 0, len(body) - 1)]

        times = [100.0] + [at for at, _piece in came]
        assert b"".join(piece for _at, piece in came) == body
        assert max(later - earlier for earlier, later in zip(times, times[1:])) < longest_wait
        assert len(came) == pytest.approx(pieces, abs=1)


class TestSessionPoolSizing:
    def test_should_not_touch_lazy_session_in_init(self) -> None:
        class _LazyGuard:
            def __getattr__(self, name: str) -> object:
                raise AssertionError(f"touched {name!r} eagerly in __init__")

        client = RequestsHttpClient(session=_LazyGuard())  # type: ignore[arg-type]
        assert client is not None

    def test_should_upgrade_default_requests_session_pool_on_first_request(self) -> None:
        session = requests.Session()
        assert session.adapters["https://"]._pool_maxsize < 32
        client = RequestsHttpClient(session=session)
        # Still untouched before the first request.
        assert session.adapters["https://"]._pool_maxsize < 32

        session.head = lambda *_a, **_kw: _FakeResponse(  # type: ignore[method-assign]
            status_code=200, headers={"Content-Length": "10"},
        )
        client.head("https://example.com/file")

        assert session.adapters["https://"]._pool_maxsize >= 32
        assert session.adapters["http://"]._pool_maxsize >= 32

    def test_should_preserve_larger_pool_maxsize(self) -> None:
        session = requests.Session()
        session.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=64))
        client = RequestsHttpClient(session=session)
        session.head = lambda *_a, **_kw: _FakeResponse(  # type: ignore[method-assign]
            status_code=200, headers={"Content-Length": "10"},
        )

        client.head("https://example.com/file")

        assert session.adapters["https://"]._pool_maxsize == 64

    def test_chunked_downloader_configures_session_pool_immediately(self) -> None:
        downloader = chunked_downloader()
        session = downloader._http._session  # type: ignore[attr-defined]
        assert session.adapters["https://"]._pool_maxsize >= 32
        assert session.adapters["http://"]._pool_maxsize >= 32


class TestRedirectCaching:
    def test_should_reuse_redirected_url_from_head_for_range_and_full_gets(self) -> None:
        orig = "https://huggingface.co/org/repo/resolve/main/model.bin"
        cdn = "https://cdn-lfs.example.com/signed-token-1"
        session = _FakeSession()
        session.head_response = _FakeResponse(
            status_code=200,
            headers={"Content-Length": "100", "Accept-Ranges": "bytes"},
            url=cdn,
        )
        client = RequestsHttpClient(session=session)

        client.head(orig)
        body = b"".join(client.stream_range(orig, 0, 9))
        session.get_response = _FakeResponse(status_code=200, content=b"FULL")
        full = client.get_full(orig)

        assert body == b"RANGE-DATA"
        assert full == b"FULL"
        assert [call[0] for call in session.get_calls] == [cdn, cdn]

    @pytest.mark.parametrize("expired_status", [401, 403, 404, 410])
    def test_should_evict_and_retry_original_url_when_cached_redirect_expires(self, expired_status: int) -> None:
        orig = "https://huggingface.co/org/repo/resolve/main/model.bin"
        cdn = "https://cdn-lfs.example.com/expired-token"
        expired_resp = _FakeResponse(status_code=expired_status)
        fresh_resp = _FakeResponse(status_code=206, content=b"FRESH")

        class _ExpiringSession(_FakeSession):
            def get(self, url, headers=None, stream=False, timeout=None):
                self.get_calls.append((url, dict(headers or {}), stream))
                return expired_resp if url == cdn else fresh_resp

        session = _ExpiringSession()
        session.head_response = _FakeResponse(
            status_code=200,
            headers={"Content-Length": "100", "Accept-Ranges": "bytes"},
            url=cdn,
        )
        client = RequestsHttpClient(session=session)
        client.head(orig)

        first = b"".join(client.stream_range(orig, 0, 4))
        second = b"".join(client.stream_range(orig, 5, 9))

        assert first == b"FRESH"
        assert second == b"FRESH"
        assert expired_resp.closed is True
        # First request tries cached CDN, fails, retries orig; second request goes straight to orig.
        assert [call[0] for call in session.get_calls] == [cdn, orig, orig]

    def test_should_evict_and_retry_original_url_when_cached_redirect_raises(self) -> None:
        orig = "https://huggingface.co/org/repo/resolve/main/model.bin"
        cdn = "https://cdn-lfs.example.com/unreachable"
        fresh_resp = _FakeResponse(status_code=200, content=b"RECOVERED")

        class _RaisingCdnSession(_FakeSession):
            def get(self, url, headers=None, stream=False, timeout=None):
                self.get_calls.append((url, dict(headers or {}), stream))
                if url == cdn:
                    raise ConnectionError("cdn refused")
                return fresh_resp

        session = _RaisingCdnSession()
        session.head_response = _FakeResponse(
            status_code=200,
            headers={"Content-Length": "9", "Accept-Ranges": "bytes"},
            url=cdn,
        )
        client = RequestsHttpClient(session=session)
        client.head(orig)

        assert client.get_full(orig) == b"RECOVERED"
        assert [call[0] for call in session.get_calls] == [cdn, orig]

    def test_should_expire_cached_redirect_after_ttl(self, monkeypatch: pytest.MonkeyPatch) -> None:
        now = 100.0
        monkeypatch.setattr(requests_http_client, "time", SimpleNamespace(monotonic=lambda: now), raising=False)
        orig = "https://huggingface.co/org/repo/resolve/main/model.bin"
        cdn = "https://cdn-lfs.example.com/token"
        session = _FakeSession()
        session.head_response = _FakeResponse(
            status_code=200,
            headers={"Content-Length": "10", "Accept-Ranges": "bytes"},
            url=cdn,
        )
        client = RequestsHttpClient(session=session)
        client.head(orig)

        now += requests_http_client._REDIRECT_CACHE_TTL_SECONDS + 1.0
        b"".join(client.stream_range(orig, 0, 9))

        assert [call[0] for call in session.get_calls] == [orig]
