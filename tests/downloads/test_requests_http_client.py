

from types import SimpleNamespace

import pytest

from skryb.downloads import requests_http_client
from skryb.downloads.requests_http_client import RequestsHttpClient


class _FakeResponse:
    def __init__(self, status_code=200, headers=None, content=b""):
        self.status_code = status_code
        self.headers = headers or {}
        self._content = content

    @property
    def content(self):
        return self._content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class _FakeSession:
    def __init__(self):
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
