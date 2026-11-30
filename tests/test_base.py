# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Tests for API base class and helpers."""

import asyncio
import random
import time
from dataclasses import FrozenInstanceError

import httpx
import pytest
from aiolimiter import AsyncLimiter

from reqadence.api.base import (
    DEFAULT_RATE_PER_SECOND,
    APIResponseType,
    BaseAPI,
    ClientConfig,
    _Action,
    gather_settled,
)
from reqadence.api.errors import APIError, PermanentAPIError, TransientAPIError
from reqadence.api.retry import RetryPolicy

_BASE_URL = "https://example.test"

SECRET = "sk-test-0123456789"


class _CountingHandler:
    """A MockTransport handler that counts how many times it was called."""

    def __init__(self, respond) -> None:
        self.calls = {"n": 0}
        self._respond = respond

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls["n"] += 1
        return self._respond(self.calls["n"], request)


def _fail_then_succeed(
    fail_times: int, status: int | type[Exception] = 429, *, headers=None
) -> _CountingHandler:
    """Fail the first `fail_times` calls, then return 200.
    Args:
        fail_times: The number of times to fail before succeeding.
        status: The HTTP status to return, or an httpx exception class to raise.
        headers: The headers to include in the response.
    Returns:
        A _CountingHandler that implements the behavior."""

    def respond(n: int, request: httpx.Request) -> httpx.Response:
        if n <= fail_times:
            if isinstance(status, int):
                return httpx.Response(status, headers=headers)
            raise status("simulated transport failure", request=request)
        return httpx.Response(200, json={"ok": True})

    return _CountingHandler(respond)


def _raise_connect_error() -> _CountingHandler:
    """Handler that always raises a transport error and counts the calls."""

    def respond(n: int, request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("booo", request=request)

    return _CountingHandler(respond)


def _mock_factory(handler):
    """A client_factory that routes every request through `handler`."""

    def factory(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), **kwargs)

    return factory


def _det_config(**retry_overrides) -> ClientConfig:
    """ClientConfig whose retry policy uses a seeded RNG for reproducible jitter."""
    return ClientConfig(
        retry_policy=RetryPolicy(random_gen=random.Random(0), **retry_overrides)
    )


def _api(handler=None, *, config=None, sleep=None) -> BaseAPI:
    """Build a BaseAPI over a mock transport routing every request to `handler`.
    If `sleep` is provided, it is called instead of `asyncio.sleep` to record the sleep times.
    """
    extra = {"sleep": sleep} if sleep is not None else {}
    return BaseAPI(
        _BASE_URL,
        config=config,
        client_factory=_mock_factory(handler or (lambda request: httpx.Response(200))),
        **extra,
    )


def _bare(config=None) -> BaseAPI:
    """A BaseAPI on a trivial 200 handler, for pure-helper assertions."""
    return _api(config=config)


def _client(handler, sleep, **retry_overrides) -> BaseAPI:
    """A BaseAPI driven by a scripted handler with seeded jitter and recording sleep."""
    return _api(handler, config=_det_config(**retry_overrides), sleep=sleep)


def test_client_config_defaults():
    """Test that ClientConfig has the expected default values."""
    cfg = ClientConfig()
    assert cfg.response_format is APIResponseType.JSON
    assert cfg.timeout == 30.0
    assert isinstance(cfg.retry_policy, RetryPolicy)
    assert cfg.headers is None


@pytest.mark.parametrize("bad", [0, -1, -0.5])
def test_client_config_rejects_nonpositive_timeout(bad):
    """Test that ClientConfig raises ValueError for non-positive timeout values."""
    with pytest.raises(ValueError):
        ClientConfig(timeout=bad)


def test_client_config_is_frozen():
    """Test that ClientConfig is frozen and cannot be modified after creation."""
    cfg = ClientConfig()
    with pytest.raises(FrozenInstanceError):
        cfg.timeout = 10  # type: ignore[misc]


def test_defaults():
    """Test that the constants and enums have the expected values."""
    assert APIResponseType.JSON == "json"
    assert APIResponseType.XML == "xml"
    assert DEFAULT_RATE_PER_SECOND == 5.0


@pytest.mark.parametrize(
    "given, expected",
    [
        ("https://x.com", "https://x.com/"),
        ("https://x.com/", "https://x.com/"),
        ("https://x.com/api", "https://x.com/api/"),
        ("https://x.com/api/", "https://x.com/api/"),
    ],
)
async def test_base_url_is_normalized(given, expected):
    """Test that BaseAPI normalizes the base_url to always end with a slash."""
    async with BaseAPI(
        given, client_factory=_mock_factory(lambda r: httpx.Response(200))
    ) as api:
        assert api.base_url == expected


async def test_defaults_created_when_none():
    """Test that BaseAPI creates default config and rate limiter when not provided."""
    async with _bare() as api:
        assert isinstance(api.config, ClientConfig)
        assert api.rate_limiter is not None


async def test_default_headers():
    """Test that BaseAPI returns the correct default Accept header based on config."""
    async with _bare(ClientConfig(response_format=APIResponseType.JSON)) as api:
        assert api._default_headers()["accept"] == "application/json"
    async with _bare(ClientConfig(response_format=APIResponseType.XML)) as api:
        assert api._default_headers()["accept"] == "application/xml, text/xml"


async def test_default_headers_merge():
    """Test that BaseAPI merges user-specified headers with the default headers and override them if they conflict."""
    cfg = ClientConfig(headers={"user-agent": "reqadence/1.0", "accept": "text/plain"})
    async with _bare(cfg) as api:
        h = api._default_headers()
        assert h["user-agent"] == "reqadence/1.0"
        # The user-specified header override the default Accept header.
        assert h["accept"] == "text/plain"


_CLASSIFY_CASES = {
    200: _Action.RETURN,
    302: _Action.RETURN,
    400: _Action.FAIL,
    404: _Action.FAIL,
    429: _Action.RETRY,
    500: _Action.RETRY,
    503: _Action.RETRY,
}


@pytest.mark.parametrize("status, expected", _CLASSIFY_CASES.items())
async def test_classify(status, expected):
    """Test that BaseAPI classifies HTTP status codes into the correct _Action enum."""
    async with _bare() as api:
        assert api._classify(httpx.Response(status)) == expected


async def test_retry_delay():
    """Test that BaseAPI uses the Retry-After header to determine the retry delay if present."""
    async with _bare() as api:
        resp = httpx.Response(503, headers={"retry-after": "2.5"})
        assert api._retry_delay(resp, attempt=1) == 2.5


async def test_retry_delay_falls_back_to_backoff(sleep_recorder):
    """Test that BaseAPI falls back to the retry policy's backoff delay if Retry-After header is invalid or missing."""
    cfg = ClientConfig(retry_policy=RetryPolicy(random_gen=random.Random(42)))
    mirror = RetryPolicy(random_gen=random.Random(42))

    async with _bare(cfg) as api:
        invalid = httpx.Response(503, headers={"retry-after": "soon"})
        assert api._retry_delay(invalid, attempt=1) == mirror.backoff_delay(1)

        assert api._retry_delay(None, attempt=2) == mirror.backoff_delay(2)


async def test_success_return(sleep_recorder):
    """Test that BaseAPI._get returns successfully on the first attempt without retries."""
    handler = _fail_then_succeed(0)
    async with _client(handler, sleep_recorder) as api:
        resp = await api._get("thing")
    assert resp.status_code == 200
    assert handler.calls["n"] == 1
    assert sleep_recorder.calls == []


async def test_retries_transient_then_succeeds(sleep_recorder):
    """Test that BaseAPI._get retries on transient errors and eventually succeeds."""
    handler = _fail_then_succeed(1, 429)
    async with _client(handler, sleep_recorder) as api:
        resp = await api._get("thing")
    assert resp.status_code == 200
    assert handler.calls["n"] == 2
    assert len(sleep_recorder.calls) == 1


async def test_retry_after_header_drives_delay(sleep_recorder):
    """Test that BaseAPI._get respects the Retry-After header for retry delays."""
    handler = _fail_then_succeed(1, 503, headers={"retry-after": "0"})
    async with _client(handler, sleep_recorder) as api:
        await api._get("thing")
    assert sleep_recorder.calls == [0.0]


async def test_exhausts_retries(sleep_recorder):
    """Test that BaseAPI._get exhausts retryable errors and raises a TransientAPIError."""
    handler = _fail_then_succeed(99, 503)
    with pytest.raises(TransientAPIError) as exc:
        async with _client(handler, sleep_recorder, max_attempts=3) as api:
            await api._get("thing")
    assert handler.calls["n"] == 3
    assert len(sleep_recorder.calls) == 2
    assert exc.value.status_code == 503


async def test_transport_error(sleep_recorder):
    """Test that BaseAPI._get raises a TransientAPIError on transport errors and respects max_attempts."""
    handler = _raise_connect_error()
    with pytest.raises(TransientAPIError) as exc:
        async with _client(handler, sleep_recorder, max_attempts=3) as api:
            await api._get("thing")
    assert handler.calls["n"] == 3
    assert exc.value.status_code is None


async def test_permanent_status_raises_immediately(sleep_recorder):
    """Test that BaseAPI._get raises a PermanentAPIError immediately on non-retryable status codes ignoring retries."""
    handler = _fail_then_succeed(99, 404)
    with pytest.raises(PermanentAPIError) as exc:
        async with _client(handler, sleep_recorder) as api:
            await api._get("thing")
    assert handler.calls["n"] == 1
    assert sleep_recorder.calls == []
    assert exc.value.status_code == 404


async def test_post_format(sleep_recorder):
    """Test that BaseAPI._post sends the correct method and JSON body."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["body"] = request.content
        return httpx.Response(200, json={"ok": True})

    async with _client(handler, sleep_recorder) as api:
        await api._post("thing", json={"a": 1})
    assert seen["method"] == "POST"
    assert b"a" in seen["body"]


async def test_get_json_parse(sleep_recorder):
    """Test that BaseAPI._get_json parses the JSON body of the response."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"k": "v"})

    async with _client(handler, sleep_recorder) as api:
        assert await api._get_json("thing") == {"k": "v"}


async def test_get_json_returns_none(sleep_recorder):
    """Test that BaseAPI._get_json returns None when the response is invalid JSON."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    async with _client(handler, sleep_recorder) as api:
        assert await api._get_json("thing") is None


async def test_context_manager_enters_self_and_closes():
    api = _bare()
    assert api._client.is_closed is False
    async with api as entered:
        assert entered is api
        assert api._client.is_closed is False
    assert api._client.is_closed is True


def test_authorization_leakage():
    """Test that the authorization header is not leaked in the repr of ClientConfig."""
    assert SECRET not in repr(
        ClientConfig(headers={"authorization": f"Bearer {SECRET}"})
    )


async def test_logs_credential_leakage(sleep_recorder, log_lines):
    """Test that the authorization header is not leaked in logs when a request fails."""

    def respond(n: int, request: httpx.Request) -> httpx.Response:
        if n == 1:
            raise httpx.ConnectError("refused", request=request)
        if n == 2:
            return httpx.Response(503, headers={"retry-after": "nonsense"})
        return httpx.Response(404, json={"error": "not found"})

    cfg = ClientConfig(
        headers={"Authorization": f"Bearer {SECRET}"},
        retry_policy=RetryPolicy(random_gen=random.Random(0)),
    )
    with pytest.raises(PermanentAPIError):
        async with _api(
            _CountingHandler(respond), config=cfg, sleep=sleep_recorder
        ) as api:
            await api._get("entry/1", params={"api_key": SECRET})
    assert log_lines, "expected retry and failure logs"
    assert not any(SECRET in line for line in log_lines)


@pytest.mark.parametrize(
    "location, key_kept",
    [
        ("https://other.test/end", False),
        ("http://example.test/end", False),
        ("/end", True),
    ],
)
async def test_credentials_url_behavior(location, key_kept):
    """Test that credentials are only sent to the same origin or relative URLs, not to other domains."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": location})
        seen.update(request.headers)
        return httpx.Response(200)

    cfg = ClientConfig(
        headers={"Authorization": f"Bearer {SECRET}", "X-Api-Key": SECRET}
    )
    async with _api(handler, config=cfg) as api:
        await api._get("start")
    assert seen, "redirect was not followed"
    assert ("x-api-key" in seen) is key_kept
    assert ("authorization" in seen) is key_kept


async def test_default_headers_merge_ignores_case():
    """Test headers are case-insensitive when merging user-specified headers with default headers."""
    async with _bare(ClientConfig(headers={"Accept": "text/plain"})) as api:
        assert api._default_headers() == {"accept": "text/plain"}


@pytest.mark.parametrize(
    "value, expected",
    [
        ("inf", "backoff"),
        ("nan", "backoff"),
        ("-5", "backoff"),
        ("Wed, 21 Oct 2026 07:28:00 GMT", "backoff"),
        ("3600", 30.0),
    ],
)
async def test_retry_after_parsing(value, expected):
    """Test the retry after parsing behavior"""
    mirror = RetryPolicy(random_gen=random.Random(42))
    cfg = ClientConfig(
        retry_policy=RetryPolicy(random_gen=random.Random(42), max_backoff=30.0)
    )
    async with _bare(cfg) as api:
        delay = api._retry_delay(
            httpx.Response(503, headers={"retry-after": value}), attempt=1
        )
    assert delay == (mirror.backoff_delay(1) if expected == "backoff" else expected)


@pytest.mark.parametrize(
    "failure, resent",
    [
        (httpx.ReadTimeout, False),
        (httpx.RemoteProtocolError, False),
        (500, False),
        (503, False),
        (httpx.ConnectError, True),
        (httpx.PoolTimeout, True),
        (429, True),
    ],
)
async def test_post_retry_rules(sleep_recorder, failure, resent):
    """Test that POST requests are resent only for certain transient errors."""
    handler = _fail_then_succeed(1, failure)
    async with _client(handler, sleep_recorder) as api:
        if resent:
            assert (await api._post("jobs", json={"a": 1})).status_code == 200
        else:
            with pytest.raises(TransientAPIError):
                await api._post("jobs", json={"a": 1})
    assert handler.calls["n"] == (2 if resent else 1)


async def test_idempotent_post_behavior(sleep_recorder):
    """Test that idempotent POST requests are resent on failure."""
    handler = _fail_then_succeed(1, 503)
    async with _client(handler, sleep_recorder) as api:
        resp = await api._post("search", json={"q": "x"}, idempotent=True)
    assert resp.status_code == 200 and handler.calls["n"] == 2


@pytest.mark.parametrize(
    "method, resent", [("POST", False), ("GET", True), ("PUT", True), ("DELETE", True)]
)
async def test_request_idempotency_inference(sleep_recorder, method, resent):
    """Test that the _request method infers idempotency based on the HTTP method and retries accordingly."""
    handler = _fail_then_succeed(1, 503)
    async with _client(handler, sleep_recorder) as api:
        if resent:
            assert (await api._request(method, "thing")).status_code == 200
        else:
            with pytest.raises(TransientAPIError):
                await api._request(method, "thing")
    assert handler.calls["n"] == (2 if resent else 1)


async def test_error_reporting(sleep_recorder, log_lines):
    """Test that error causes are reported correctly."""

    def respond(n: int, request: httpx.Request) -> httpx.Response:
        if n == 1:
            raise httpx.ConnectError("booo", request=request)
        return httpx.Response(503)

    with pytest.raises(TransientAPIError) as exc:
        async with _client(
            _CountingHandler(respond), sleep_recorder, max_attempts=3
        ) as api:
            await api._get("thing")
    assert exc.value.status_code == 503 and exc.value.__cause__ is None
    final = [line for line in log_lines if "attempts failed" in line]
    assert final and "booo" not in final[-1]


@pytest.mark.parametrize("last_failure", ["503", "connect_error"])
async def test_error_tracing(sleep_recorder, last_failure):
    """Test that the last failure is preserved in the TransientAPIError."""
    handler = (
        _fail_then_succeed(99, 503) if last_failure == "503" else _raise_connect_error()
    )
    with pytest.raises(TransientAPIError) as exc:
        async with _client(handler, sleep_recorder, max_attempts=2) as api:
            await api._get("thing")
    if last_failure == "503":
        assert exc.value.response is not None and exc.value.response.status_code == 503
    else:
        assert exc.value.response is None
        assert isinstance(exc.value.__cause__, httpx.ConnectError)


async def test_permanent_error_keeps_response(sleep_recorder):
    """Test that PermanentAPIError preserves the response object for inspection."""
    handler = _CountingHandler(
        lambda n, r: httpx.Response(404, json={"error": "no entry 9XYZ"})
    )
    with pytest.raises(PermanentAPIError) as exc:
        async with _client(handler, sleep_recorder) as api:
            await api._get("entry/9XYZ")
    assert exc.value.response is not None
    assert exc.value.response.json() == {"error": "no entry 9XYZ"}


async def test_rate_limiter_pacing():
    """Test that the rate limiter enforces the expected pacing of requests."""
    api = _api(lambda r: httpx.Response(200, json={}))
    api.rate_limiter = AsyncLimiter(4, 0.2)
    async with api:
        start = time.perf_counter()
        await asyncio.gather(*(api._get(f"item/{i}") for i in range(12)))
    assert time.perf_counter() - start >= 0.3


async def test_gather_settled_behavior(sleep_recorder):
    """Test that gather_settled collects results and exceptions from multiple concurrent calls correctly."""

    def respond(n: int, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/bad":
            return httpx.Response(404)
        return httpx.Response(200, json={"path": request.url.path})

    async with _client(_CountingHandler(respond), sleep_recorder) as api:
        results = await gather_settled(
            api._get_json("a"), api._get_json("bad"), api._get_json("c")
        )
    assert results[0] == {"path": "/a"}
    assert isinstance(results[1], PermanentAPIError) and results[1].status_code == 404
    assert results[2] == {"path": "/c"}


async def test_gather_settled_non_api_errors():
    """Test that gather_settled still raises exceptions that are not API errors."""

    async def buggy() -> None:
        raise RuntimeError("a bug, not an API failure")

    with pytest.raises(RuntimeError):
        await gather_settled(buggy())


async def test_gather_settled_concurrent_load(sleep_recorder):
    """Test that gather_settled can handle a large number of concurrent requests where failed ones are handled correctly."""

    def respond(n: int, request: httpx.Request) -> httpx.Response:
        i = int(request.url.path.rsplit("/", 1)[1])
        return httpx.Response(404 if i % 10 == 0 else 200, json={"i": i})

    api = _client(_CountingHandler(respond), sleep_recorder)
    api.rate_limiter = AsyncLimiter(10_000, 1)  # don't throttle the load test
    async with api:
        results = await gather_settled(
            *(api._get_json(f"item/{i}") for i in range(200))
        )
    assert sum(isinstance(r, APIError) for r in results) == 20
    assert [r["i"] for r in results if not isinstance(r, APIError)] == [
        i for i in range(200) if i % 10
    ]


async def test_concurrent_retries_behavior(sleep_recorder):
    """Test that concurrent requests with retries behave correctly and each request is retried independently based on its own failure count."""
    sends: dict[int, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        i = int(request.url.path.rsplit("/", 1)[1])
        sends[i] = sends.get(i, 0) + 1
        if sends[i] <= i % 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"i": i})

    api = _client(handler, sleep_recorder)
    api.rate_limiter = AsyncLimiter(10_000, 1)  # don't throttle the load test
    async with api:
        results = await gather_settled(
            *(api._get_json(f"item/{i}") for i in range(200))
        )
    assert [r["i"] for r in results] == list(range(200))
    assert all(sends[i] == i % 3 + 1 for i in range(200))


@pytest.mark.parametrize("path", ["entry/1", "/entry/1"])
async def test_paths_join_the_base_path(path):
    """Test that BaseAPI correctly joins relative paths to the base URL, regardless of leading slashes."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        return httpx.Response(200)

    async with BaseAPI(
        "https://example.test/api/v1", client_factory=_mock_factory(handler)
    ) as api:
        await api._get(path)
    assert seen["path"] == "/api/v1/entry/1"


_ENTITY_XML = (
    b'<?xml version="1.0"?><!DOCTYPE l [<!ENTITY a "aaaaaaaaaa">'
    + b"".join(
        f'<!ENTITY {chr(98 + i)} "{("&" + chr(97 + i) + ";") * 10}">'.encode()
        for i in range(9)
    )
    + b"]><l>&j;</l>"
)


@pytest.mark.parametrize(
    "content, expected_id",
    [
        (b"<entry><id>6OAV</id></entry>", "6OAV"),
        (b"<entry><id>6OAV</entry>", None),  # broken structure
        (b"", None),  # empty body
        (b"<html><body>Service down<br></body></html>", None),  # HTML error page
        (
            b'<!DOCTYPE r [<!ENTITY x SYSTEM "file:///etc/passwd">]><r>&x;</r>',
            None,
        ),  # XXE
        (_ENTITY_XML, None),  # billion laughs
    ],
)
async def test_get_xml(sleep_recorder, content, expected_id):
    """Test that BaseAPI parses XML correctly and handles malformed or malicious content safely."""
    async with _client(
        lambda r: httpx.Response(200, content=content), sleep_recorder
    ) as api:
        root = await api._get_xml("thing")
    assert (root.findtext("id") if root is not None else None) == expected_id


@pytest.mark.parametrize("parse", ["json", "xml"])
async def test_parsing_of_malformed_content(sleep_recorder, parse):
    """A Latin-1 byte in a UTF-8 body is replaced; the rest of the data survives."""
    if parse == "json":
        content, read = b'{"names": ["aspirin", "M\xfcller"]}', lambda d: d["names"]
    else:
        content, read = (
            b"<names><n>aspirin</n><n>M\xfcller</n></names>",
            lambda r: [n.text for n in r],
        )
    async with _client(
        lambda r: httpx.Response(200, content=content), sleep_recorder
    ) as api:
        data = await (
            api._get_json("thing") if parse == "json" else api._get_xml("thing")
        )
    assert data is not None and read(data) == ["aspirin", "M\ufffdller"]
