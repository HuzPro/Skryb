"""Pluggable LLM provider protocol and Anthropic Messages API adapter."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Protocol

from skryb.coach.models import CoachReply, SummaryReply, TokenUsage, effort_for_model
from skryb.coach.prompt import parse_coach_reply

_logger = logging.getLogger(__name__)
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
_CHECK_TIMEOUT_SECONDS = 25.0
_SUMMARY_TIMEOUT_SECONDS = 75.0
_TEST_TIMEOUT_SECONDS = 15.0
_CHECK_MAX_TOKENS = 2048
_SUMMARY_MAX_TOKENS = 8192
_UNREADABLE = "Skryb couldn't read Claude's answer. It will ask again at the next check."


class CoachProviderError(Exception):
    """A provider call failed; *message* is safe to show to the user, *usage* is what the failed answer still cost."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        auth_failed: bool = False,
        status_code: int | None = None,
        usage: TokenUsage | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.auth_failed = auth_failed
        self.status_code = status_code
        self.usage = usage


class CoachProvider(Protocol):
    def check(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, str]],
        schema: dict[str, object],
        model: str,
    ) -> CoachReply: ...

    def summarize(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
    ) -> SummaryReply: ...

    def test_connection(self, *, model: str) -> str: ...


PostFn = Callable[..., Any]


class AnthropicApiProvider:
    """Direct Anthropic Messages API client with ephemeral prompt caching and structured JSON outputs."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = ANTHROPIC_MESSAGES_URL,
        post: PostFn | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._session = _new_session() if post is None else None
        self._post: PostFn = post or self._session.post  # type: ignore[union-attr]

    def check(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, str]],
        schema: dict[str, object],
        model: str,
    ) -> CoachReply:
        payload: dict[str, object] = {
            "model": model,
            "max_tokens": _CHECK_MAX_TOKENS,
            "system": [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                },
            ],
            "messages": _with_cache_breakpoint(messages),
            "output_config": {
                "effort": effort_for_model(model),
                "format": {
                    "type": "json_schema",
                    "schema": schema,
                },
            },
        }
        data = self._send(payload, timeout=_CHECK_TIMEOUT_SECONDS, again="Skryb will try again by itself.")
        usage = _extract_usage(data)
        if data.get("stop_reason") == "refusal":
            raise CoachProviderError(
                "Claude refused to answer this time.",
                retryable=False,
                usage=usage,
            )
        if data.get("stop_reason") == "schema_enforcement_failed":
            raise CoachProviderError(_UNREADABLE, retryable=True, usage=usage)
        raw_text = _extract_text(data)
        try:
            updates, suggestions = parse_coach_reply(raw_text)
        except (ValueError, KeyError) as exc:
            if data.get("stop_reason") == "max_tokens":
                raise CoachProviderError(
                    "Claude's answer was cut off. Skryb will ask again at the next check.",
                    retryable=True,
                    usage=usage,
                ) from exc
            raise CoachProviderError(_UNREADABLE, retryable=True, usage=usage) from exc
        return CoachReply(
            raw_text=raw_text,
            point_updates=updates,
            suggestions=suggestions,
            usage=usage,
            model=model,
        )

    def summarize(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
    ) -> SummaryReply:
        payload: dict[str, object] = {
            "model": model,
            "max_tokens": _SUMMARY_MAX_TOKENS,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "output_config": {"effort": effort_for_model(model)},
        }
        data = self._send(payload, timeout=_SUMMARY_TIMEOUT_SECONDS)
        if data.get("stop_reason") == "refusal":
            raise CoachProviderError("Claude refused to summarise this meeting.", retryable=False)
        markdown = _extract_text(data).strip()
        if not markdown:
            raise CoachProviderError("Claude sent back an empty summary. Try again.", retryable=True)
        return SummaryReply(
            markdown=markdown,
            usage=_extract_usage(data),
            model=model,
        )

    def test_connection(self, *, model: str) -> str:
        payload: dict[str, object] = {
            "model": model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "output_config": {"effort": "low"},
        }
        self._send(payload, timeout=_TEST_TIMEOUT_SECONDS)
        return "It works. Skryb can reach Claude."

    def close(self) -> None:
        if self._session is not None:
            self._session.close()

    def _send(self, payload: dict[str, object], *, timeout: float, again: str = "Try again in a moment.") -> dict[str, object]:
        """Claude's answer; *again* is what to expect or do when it is too busy to give one."""
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        import requests

        try:
            response = self._post_request(headers, payload, timeout)
        except requests.Timeout as exc:
            raise CoachProviderError(
                "Claude took too long to answer. Try again in a moment.",
                retryable=True,
            ) from exc
        except requests.RequestException as exc:
            raise CoachProviderError(
                "Couldn't reach Claude. Check your internet connection.",
                retryable=True,
            ) from exc
        return _decode_response(response, again)

    def _post_request(
        self,
        headers: dict[str, str],
        payload: dict[str, object],
        timeout: float,
    ) -> Any:
        return self._post(
            self._base_url,
            headers=headers,
            json=payload,
            timeout=timeout,
        )


def _new_session() -> Any:
    import requests

    return requests.Session()


def _with_cache_breakpoint(messages: list[dict[str, str]]) -> list[dict[str, object]]:
    """Place one ephemeral cache breakpoint on the final user turn (total 2 breakpoints with system)."""
    last_user = -1
    for index, message in enumerate(messages):
        if message.get("role") == "user":
            last_user = index
    formatted: list[dict[str, object]] = []
    for index, message in enumerate(messages):
        content = message.get("content", "")
        if index == last_user:
            formatted.append({
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": content,
                        "cache_control": {"type": "ephemeral"},
                    },
                ],
            })
        else:
            formatted.append({"role": message.get("role", "user"), "content": content})
    return formatted


def _decode_response(response: Any, again: str) -> dict[str, object]:
    status = int(getattr(response, "status_code", 0))
    body = _safe_json(response)
    if status == 200 and isinstance(body, dict):
        return body
    detail = _error_message(body)
    if status in (401, 403):
        raise CoachProviderError(
            "Claude didn't accept your API key. Check it in Settings.",
            retryable=False,
            auth_failed=True,
            status_code=status,
        )
    if status == 429:
        raise CoachProviderError(
            f"Claude is asking Skryb to slow down. {again}",
            retryable=True,
            status_code=status,
        )
    if status in (500, 502, 503, 529):
        raise CoachProviderError(
            f"Claude is busy. {again}",
            retryable=True,
            status_code=status,
        )
    if status == 400 and "credit" in detail.casefold():
        raise CoachProviderError(
            "Your Anthropic account has run out of credit. Add some there to carry on.",
            retryable=False,
            auth_failed=True,
            status_code=status,
        )
    _logger.warning("Claude answered with error %d: %s", status, detail)
    raise CoachProviderError(f"Claude answered with error {status}. Try again in a moment.", retryable=False, status_code=status)


def _safe_json(response: Any) -> object:
    try:
        return _read_response_json(response)
    except ValueError:
        return None


def _read_response_json(response: Any) -> object:
    return response.json()


def _error_message(body: object) -> str:
    if not isinstance(body, dict):
        return ""
    err = body.get("error")
    if isinstance(err, dict):
        msg = err.get("message")
        if isinstance(msg, str):
            return msg.strip()
    return ""


def _extract_text(body: dict[str, object]) -> str:
    content = body.get("content")
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "\n".join(parts)


def _extract_usage(body: dict[str, object]) -> TokenUsage:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return TokenUsage()
    return TokenUsage(
        input_tokens=_as_int(usage.get("input_tokens")),
        cache_write_tokens=_as_int(usage.get("cache_creation_input_tokens")),
        cache_read_tokens=_as_int(usage.get("cache_read_input_tokens")),
        output_tokens=_as_int(usage.get("output_tokens")),
    )


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value
