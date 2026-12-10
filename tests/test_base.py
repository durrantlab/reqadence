# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Tests for API base class and helpers."""

import asyncio
import email.utils
import json
import random
import time
import traceback
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from aiolimiter import AsyncLimiter

from reqadence.api import parsing
from reqadence.api.base import (
    DEFAULT_RATE_PER_SECOND,
    APIResponseType,
    BaseAPI,
    ClientConfig,
    _Action,
    gather_settled,
)
from reqadence.api.errors import (
    APIError,
    PermanentAPIError,
    ResponseParseError,
    TransientAPIError,
    UnknownOutcomeError,
)
from reqadence.api.retry import RetryPolicy

BASE_URL = "https://example.test"
SECRET = "sk-test-0123456789"


async def test_defaults(make_api):
    """Preserve documented defaults and construct missing dependencies."""
    cfg = ClientConfig()
    assert cfg.response_format is APIResponseType.JSON
    assert cfg.timeout == 30.0
    assert isinstance(cfg.retry_policy, RetryPolicy)
    assert cfg.headers is None
    assert APIResponseType.JSON == "json"
    assert APIResponseType.XML == "xml"
    assert DEFAULT_RATE_PER_SECOND == 5.0
    async with make_api() as api:
        assert isinstance(api.config, ClientConfig)
        assert api.rate_limiter is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"timeout": value}, id=f"timeout-{value}")
        for value in (0, -1, -0.5, float("nan"), float("inf"))
    ]
    + [
        pytest.param({"total_timeout": value}, id=f"total-timeout-{value}")
        for value in (0, -1, float("nan"), float("inf"))
    ]
    + [
        pytest.param({"decode_errors": "ignore"}, id="decode-errors"),
        pytest.param({"response_format": "yaml"}, id="response-format"),
        pytest.param(
            {"query_credentials": {"api_key": 123}}, id="query-credential-not-str"
        ),
        pytest.param(
            {"query_credentials": "api_key"},
            id="query-credentials-not-mapping",
        ),
        pytest.param(
            {"query_credentials": {123: "secret"}},
            id="query-credential-key-not-str",
        ),
        pytest.param(
            {"query_credentials": ["secret"]},
            id="query-credentials-list",
        ),
    ],
)
def test_client_config_rejects_invalid_values(kwargs):
    """Test that invalid ClientConfig values raise ValueError."""
    with pytest.raises(ValueError):
        ClientConfig(**kwargs)


def test_client_config_is_frozen():
    """Test that ClientConfig is frozen and cannot be modified after creation."""
    cfg = ClientConfig()
    with pytest.raises(FrozenInstanceError):
        cfg.timeout = 10  # type: ignore[misc]


@pytest.mark.parametrize(
    "given, expected",
    [
        ("https://x.com", "https://x.com/"),
        ("https://x.com/", "https://x.com/"),
        ("https://x.com/api", "https://x.com/api/"),
        ("https://x.com/api/", "https://x.com/api/"),
    ],
)
async def test_base_url_is_normalized(given, expected, make_api):
    """Test that BaseAPI normalizes the base_url to always end with a slash."""
    async with make_api(base_url=given) as api:
        assert api.base_url == expected


@pytest.mark.parametrize(
    "response_format, member, headers, expected",
    [
        (
            APIResponseType.JSON,
            APIResponseType.JSON,
            None,
            {"accept": "application/json"},
        ),
        (
            APIResponseType.XML,
            APIResponseType.XML,
            None,
            {"accept": "application/xml, text/xml"},
        ),
        ("json", APIResponseType.JSON, None, {"accept": "application/json"}),
        ("xml", APIResponseType.XML, None, {"accept": "application/xml, text/xml"}),
        (
            APIResponseType.JSON,
            APIResponseType.JSON,
            {"user-agent": "reqadence/1.0", "accept": "text/plain"},
            {"user-agent": "reqadence/1.0", "accept": "text/plain"},
        ),
        (
            APIResponseType.JSON,
            APIResponseType.JSON,
            {"Accept": "text/plain"},
            {"accept": "text/plain"},
        ),
    ],
    ids=[
        "json-enum",
        "xml-enum",
        "json-string",
        "xml-string",
        "override",
        "mixed-case",
    ],
)
async def test_default_headers(
    response_format,
    member,
    headers,
    expected,
    mock_origin,
    make_api,
):
    """Test that the default Accept header matches the response format and permits
    overrides.
    """
    config = ClientConfig(response_format=response_format, headers=headers)
    assert config.response_format is member
    origin = mock_origin.reply()
    async with make_api(origin, config=config) as api:
        assert api._default_headers() == expected
        await api._get("thing")
    assert all(
        origin.requests[0].headers[name] == value for name, value in expected.items()
    )


_CLASSIFY_CASES = {
    200: _Action.RETURN,
    204: _Action.RETURN,
    302: _Action.FAIL,
    304: _Action.FAIL,
    400: _Action.FAIL,
    404: _Action.FAIL,
    429: _Action.RETRY,
    500: _Action.RETRY,
    503: _Action.RETRY,
}


@pytest.mark.parametrize("status, expected", _CLASSIFY_CASES.items())
async def test_classify(status, expected, make_api):
    """Test that BaseAPI classifies HTTP status codes into the correct _Action enum."""
    async with make_api() as api:
        assert api._classify(httpx.Response(status)) == expected


async def test_retry_delay_advances_rng_in_order(make_api):
    """Test that retry delays advance the seeded random generator in attempt order."""
    mirror = RetryPolicy(random_gen=random.Random(42))
    config = ClientConfig(retry_policy=RetryPolicy(random_gen=random.Random(42)))
    async with make_api(config=config) as api:
        invalid = httpx.Response(503, headers={"retry-after": "soon"})
        assert api._retry_delay(invalid, attempt=1) == mirror.backoff_delay(1)
        assert api._retry_delay(None, attempt=2) == mirror.backoff_delay(2)


@pytest.mark.parametrize(
    "fail_times, status",
    [(0, 429), (1, 429), (1, 408)],
    ids=["success", "429", "408"],
)
async def test_get_success_after_optional_retry(
    sleep_recorder,
    fail_times,
    status,
    mock_origin,
    retrying_api,
):
    """Test that a GET succeeds after the expected number of transient failures."""
    origin = mock_origin.fail_then_succeed(fail_times, status)
    async with retrying_api(origin) as api:
        resp = await api._get("thing")
    assert resp.status_code == 200
    assert origin.calls == fail_times + 1
    assert len(sleep_recorder.calls) == fail_times


@pytest.mark.parametrize("header_kind", ["seconds", "http-date"])
async def test_retry_after_drives_delay(
    header_kind, sleep_recorder, mock_origin, retrying_api
):
    """Honor numeric and HTTP-date Retry-After headers (with jitter)."""
    value = (
        "0"
        if header_kind == "seconds"
        else email.utils.format_datetime(
            datetime.now(UTC) + timedelta(seconds=10), usegmt=True
        )
    )
    origin = mock_origin.fail_then_succeed(1, 503, headers={"retry-after": value})
    async with retrying_api(origin) as api:
        assert (await api._get("thing")).status_code == 200
    assert origin.calls == 2
    assert len(sleep_recorder.calls) == 1
    if header_kind == "seconds":
        assert sleep_recorder.calls == [0.0]
    else:
        assert 5 < sleep_recorder.calls[0] <= 11.0


@pytest.mark.parametrize(
    "method, max_attempts, failure",
    [
        ("GET", 2, 503),
        ("GET", 3, 503),
        ("GET", 2, httpx.ConnectError),
        ("GET", 3, httpx.ConnectError),
        ("POST", 2, httpx.ConnectError),
    ],
    ids=[
        "get-503-2",
        "get-503-3",
        "get-connect-2",
        "get-connect-3",
        "post-connect-2",
    ],
)
async def test_retry_exhaustion(
    method, max_attempts, failure, sleep_recorder, mock_origin, retrying_api
):
    """Exhaust retries and preserve the final failure details."""
    origin = mock_origin.fail_then_succeed(99, failure)
    async with retrying_api(origin, max_attempts=max_attempts) as api:
        with pytest.raises(TransientAPIError) as exc:
            if method == "POST":
                await api._post("jobs", json={"a": 1})
            else:
                await api._get("thing")
    assert not isinstance(exc.value, UnknownOutcomeError)
    assert origin.calls == max_attempts
    assert len(sleep_recorder.calls) == max_attempts - 1
    if isinstance(failure, int):
        assert exc.value.status_code == failure
        assert exc.value.response is not None
        assert exc.value.response.status_code == failure
        assert exc.value.__cause__ is None
    else:
        assert exc.value.status_code is None
        assert exc.value.response is None
        assert isinstance(exc.value.original_error, failure)


async def test_permanent_error_raises_immediately_and_keeps_response(
    sleep_recorder,
    mock_origin,
    retrying_api,
):
    """Test that permanent errors preserve the response and are not retried."""
    payload = {"error": "no entry 9XYZ"}
    handler = mock_origin.reply(404, json=payload)
    async with retrying_api(handler) as api:
        with pytest.raises(PermanentAPIError) as exc:
            await api._get("entry/9XYZ")
    assert handler.calls == 1
    assert sleep_recorder.calls == []
    assert exc.value.status_code == 404
    assert exc.value.response is not None
    assert exc.value.response.json() == payload


async def test_post_format(mock_origin, retrying_api):
    """Test that BaseAPI._post sends the correct method and JSON body."""
    origin = mock_origin.reply(json={"ok": True})
    async with retrying_api(origin) as api:
        await api._post("thing", json={"a": 1})
    (request,) = origin.requests
    assert request.method == "POST"
    assert json.loads(request.content) == {"a": 1}


async def test_get_json_parse(mock_origin, retrying_api):
    """Test that BaseAPI._get_json parses the JSON body of the response."""
    async with retrying_api(mock_origin.reply(json={"k": "v"})) as api:
        assert await api._get_json("thing") == {"k": "v"}


async def test_context_manager_enters_self_and_closes(make_api):
    """Test that the context manager returns the API and closes its HTTP client."""
    api = make_api()
    assert api._client.is_closed is False
    async with api as entered:
        assert entered is api
        assert api._client.is_closed is False
    assert api._client.is_closed is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"headers": {"authorization": f"Bearer {SECRET}"}},
        {"query_credentials": {"api_key": SECRET}},
    ],
    ids=["authorization-header", "query-credential"],
)
def test_credentials_hidden_from_repr(kwargs):
    """Test that configured credentials do not appear in the config representation."""
    assert SECRET not in repr(ClientConfig(**kwargs))


async def test_logs_credential_leakage(
    sleep_recorder,
    log_lines,
    mock_origin,
    make_api,
):
    """Test that the authorization header is not leaked in logs when a request fails."""

    origin = mock_origin.sequence(
        httpx.ConnectError,
        httpx.Response(503, headers={"retry-after": "nonsense"}),
        httpx.Response(404, json={"error": "not found"}),
    )

    cfg = ClientConfig(
        headers={"Authorization": f"Bearer {SECRET}"},
        retry_policy=RetryPolicy(random_gen=random.Random(0)),
    )
    with pytest.raises(PermanentAPIError):
        async with make_api(origin, config=cfg, sleep=sleep_recorder) as api:
            await api._get("entry/1", params={"api_key": SECRET})
    assert log_lines, "expected retry and failure logs"
    assert not any(SECRET in line for line in log_lines)


@pytest.mark.parametrize(
    "location, private_kept",
    [
        ("https://other.test/end", False),
        ("http://example.test/end", False),
        ("/end", True),
    ],
    ids=["different-host", "different-scheme", "same-origin"],
)
async def test_private_headers_stay_on_origin(
    location,
    private_kept,
    mock_origin,
    make_api,
):
    """Test that private headers are forwarded only to the configured origin."""
    private = {
        "Authorization": f"Bearer {SECRET}",
        "X-Api-Key": SECRET,
        "X-Tenant": "acme",
    }
    config = ClientConfig(headers={**private, "user-agent": "reqadence-test"})
    origin = mock_origin.routes(
        {
            "/start": httpx.Response(302, headers={"location": location}),
            "/end": httpx.Response(200),
        },
    )
    requests = origin.requests

    async with make_api(origin, config=config) as api:
        await api._get("start")
    assert len(requests) == 2
    for name, value in private.items():
        assert requests[0].headers[name] == value
        assert (name in requests[1].headers) is private_kept
        if private_kept:
            assert requests[1].headers[name] == value
    assert requests[1].headers["user-agent"] == "reqadence-test"


@pytest.mark.parametrize(
    "value, attempt, expected",
    [
        ("2.5", 1, "jittered_2.5"),
        ("inf", 1, "backoff"),
        ("nan", 1, "backoff"),
        ("-5", 1, "backoff"),
        ("soon", 1, "backoff"),
        ("Wed, 21 Oct 2015 07:28:00 GMT", 1, 0.0),
        ("30", 1, 30.0),
        ("3600", 1, None),
        (None, 2, "backoff"),
    ],
)
async def test_retry_delay_policy(value, attempt, expected, make_api):
    """Test that retry delays honor valid Retry-After values, jitter, and backoff limits."""
    mirror = RetryPolicy(random_gen=random.Random(42))
    cfg = ClientConfig(
        retry_policy=RetryPolicy(random_gen=random.Random(42), max_backoff=30.0)
    )
    response = (
        None if value is None else httpx.Response(503, headers={"retry-after": value})
    )
    async with make_api(config=cfg) as api:
        delay = api._retry_delay(response, attempt=attempt)
    if expected == "backoff":
        expected = mirror.backoff_delay(attempt)
    elif expected == "jittered_2.5":
        expected = 2.5 + mirror.random_gen.uniform(0.0, min(1.0, 2.5 * 0.1))
    assert delay == expected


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
        (408, True),
    ],
)
async def test_post_retry_rules(
    sleep_recorder,
    failure,
    resent,
    mock_origin,
    retrying_api,
):
    """Test that POST retries depend on whether the server may have processed the
    request.
    """
    handler = mock_origin.fail_then_succeed(1, failure)
    async with retrying_api(handler) as api:
        if resent:
            assert (await api._post("jobs", json={"a": 1})).status_code == 200
        else:
            with pytest.raises(UnknownOutcomeError):
                await api._post("jobs", json={"a": 1})
    assert handler.calls == (2 if resent else 1)
    assert len(sleep_recorder.calls) == int(resent)


async def test_idempotent_post_behavior(mock_origin, retrying_api):
    """Test that idempotent POST requests are resent on failure."""
    handler = mock_origin.fail_then_succeed(1, 503)
    async with retrying_api(handler) as api:
        resp = await api._post("search", json={"q": "x"}, idempotent=True)
    assert resp.status_code == 200 and handler.calls == 2


@pytest.mark.parametrize(
    "method, resent", [("POST", False), ("GET", True), ("PUT", True), ("DELETE", True)]
)
async def test_request_infers_idempotency_from_the_method(
    method,
    resent,
    mock_origin,
    retrying_api,
):
    """_request(..., idempotent=None) decides from the method (what subclasses calling it get)."""
    handler = mock_origin.fail_then_succeed(1, 503)
    async with retrying_api(handler) as api:
        if resent:
            assert (await api._request(method, "thing")).status_code == 200
        else:
            with pytest.raises(UnknownOutcomeError):
                await api._request(method, "thing")
    assert handler.calls == (2 if resent else 1)


# --- Errors report the right thing --------------------------------


async def test_final_error_does_not_blame_earlier_attempt(
    log_lines,
    mock_origin,
    retrying_api,
):
    """Test that the final error and log describe the last attempt rather than an
    earlier failure.
    """

    def respond(n: int, request: httpx.Request) -> httpx.Response:
        if n == 1:
            raise httpx.ConnectError("booo", request=request)
        return httpx.Response(503)

    with pytest.raises(TransientAPIError) as exc:
        async with retrying_api(mock_origin(respond), max_attempts=3) as api:
            await api._get("thing")
    assert exc.value.status_code == 503 and exc.value.__cause__ is None
    final = [line for line in log_lines if "attempts failed" in line]
    assert final and "booo" not in final[-1]


async def test_rate_limiter_paces_requests(mock_origin, make_api):
    """4 requests per 0.2 s: 12 requests can't finish in under ~0.4 s."""
    api = make_api(mock_origin.reply(json={}))
    api.rate_limiter = AsyncLimiter(4, 0.2)
    async with api:
        start = time.perf_counter()
        await asyncio.gather(*(api._get(f"item/{i}") for i in range(12)))
    assert time.perf_counter() - start >= 0.3


@pytest.mark.parametrize(
    "count, failed_indices",
    [(3, {1}), (200, set(range(0, 200, 10)))],
    ids=["small-batch", "under-load"],
)
async def test_gather_settled_preserves_results(count, failed_indices, retrying_api):
    """Preserve result order and isolate API failures at different batch sizes."""

    async def respond(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        i = int(request.url.path.rsplit("/", 1)[1])
        return httpx.Response(404 if i in failed_indices else 200, json={"i": i})

    async with retrying_api(respond) as api:
        api.rate_limiter = AsyncLimiter(10_000, 1)
        results = await gather_settled(
            *(api._get_json(f"item/{i}") for i in range(count))
        )
    assert len(results) == count
    assert sum(isinstance(r, APIError) for r in results) == len(failed_indices)
    for i, result in enumerate(results):
        if i in failed_indices:
            assert isinstance(result, PermanentAPIError)
            assert result.status_code == 404
        else:
            assert result == {"i": i}


async def test_gather_settled_still_raises_bugs():
    """Test that gather_settled propagates exceptions that are not API errors."""

    async def buggy() -> None:
        raise RuntimeError("a bug, not an API failure")

    with pytest.raises(RuntimeError):
        await gather_settled(buggy())


async def test_concurrent_retries_keep_their_own_state(retrying_api):
    """200 concurrent GETs; item i fails i % 3 times first. Every one still succeeds."""
    sends: dict[int, int] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)  # allow other requests to run
        i = int(request.url.path.rsplit("/", 1)[1])
        sends[i] = sends.get(i, 0) + 1
        if sends[i] <= i % 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"i": i})

    api = retrying_api(handler)
    api.rate_limiter = AsyncLimiter(10_000, 1)  # don't throttle the load test
    async with api:
        results = await gather_settled(
            *(api._get_json(f"item/{i}") for i in range(200))
        )
    assert [r["i"] for r in results] == list(range(200))
    assert all(sends[i] == i % 3 + 1 for i in range(200))


@pytest.mark.parametrize("path", ["entry/1", "/entry/1"])
async def test_paths_join_the_base_path(path, mock_origin, make_api):
    """Test that relative paths preserve the configured base URL path."""
    origin = mock_origin.reply()
    async with make_api(origin, base_url=f"{BASE_URL}/api/v1") as api:
        await api._get(path)
    assert origin.requests[0].url.path == "/api/v1/entry/1"


_ENTITY_BOMB = (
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
        (_ENTITY_BOMB, None),  # billion laughs
        (b'<?xml version="1.0" encoding="unknown-encoding"?><r/>', None),
        (b'<?xml version="1.0" encoding="shift_jis"?><r/>', None),
    ],
)
async def test_get_xml(content, expected_id, mock_origin, retrying_api):
    """Test that valid XML is parsed and unusable or unsafe XML is rejected."""

    async with retrying_api(mock_origin.reply(content=content)) as api:
        if expected_id is None:
            with pytest.raises(ResponseParseError):
                await api._get_xml("thing")
        else:
            root = await api._get_xml("thing")
            assert root is not None and root.findtext("id") == expected_id


@pytest.mark.parametrize("decode_errors", ["strict", "replace"])
@pytest.mark.parametrize("parse", ["json", "xml"])
async def test_one_bad_byte_keeps_the_response(
    sleep_recorder,
    parse,
    decode_errors,
    mock_origin,
    make_api,
):
    """A Latin-1 byte in a UTF-8 body raises, or is replaced if the client asks for it."""
    if parse == "json":
        content, read = b'{"names": ["aspirin", "M\xfcller"]}', lambda d: d["names"]
    else:
        content, read = (
            b"<names><n>aspirin</n><n>M\xfcller</n></names>",
            lambda r: [n.text for n in r],
        )
    api = make_api(
        mock_origin.reply(content=content),
        config=ClientConfig(decode_errors=decode_errors),
        sleep=sleep_recorder,
    )
    async with api:
        call = api._get_json("thing") if parse == "json" else api._get_xml("thing")
        if decode_errors == "strict":
            with pytest.raises(ResponseParseError):
                await call
            return
        data = await call
    assert data is not None and read(data) == ["aspirin", "M\ufffdller"]


async def test_invalid_url_is_a_permanent_error(mock_origin, retrying_api):
    """Test that an invalid URL produces a permanent error without losing other
    results.
    """
    async with retrying_api(mock_origin.reply(json={"ok": True})) as api:
        results = await gather_settled(api._get_json("a"), api._get_json("b\n"))
    assert results[0] == {"ok": True}
    assert isinstance(results[1], PermanentAPIError)


_TOO_DEEP = b"[" * 10_000 + b"0" + b"]" * 10_000


@pytest.mark.parametrize("body", [b"not json", b"", b'{"id":', _TOO_DEEP])
async def test_bad_json_body_keeps_the_batch(
    monkeypatch,
    body,
    mock_origin,
    retrying_api,
):
    """Test that unusable JSON produces a parse error while other requests still
    succeed.
    """
    if body == _TOO_DEEP:
        real_loads = json.loads

        def loads(data, *args, **kwargs):
            if data == _TOO_DEEP:
                raise RecursionError(
                    "maximum recursion depth exceeded while decoding a JSON array"
                )
            return real_loads(data, *args, **kwargs)

        monkeypatch.setattr(json, "loads", loads)

    origin = mock_origin.routes(
        {
            "/a": httpx.Response(200, json={"ok": True}),
            "/bad": httpx.Response(200, content=body),
            "/c": httpx.Response(200, json={"ok": True}),
        }
    )
    async with retrying_api(origin) as api:
        results = await gather_settled(
            api._get_json("a"), api._get_json("bad"), api._get_json("c")
        )
    assert results[0] == results[2] == {"ok": True}
    assert isinstance(results[1], ResponseParseError)
    assert results[1].response is not None
    assert results[1].response.content == body


async def test_null_and_no_content_return_none(mock_origin, retrying_api):
    """None now means only a JSON null or 204 No Content."""

    origin = mock_origin.routes(
        {
            "/null": httpx.Response(200, content=b"null"),
            "/empty": httpx.Response(204),
        },
    )
    async with retrying_api(origin) as api:
        assert await api._get_json("null") is None
        assert await api._get_json("empty") is None
        assert await api._get_xml("empty") is None


@pytest.mark.parametrize(
    "parse, content_type, namespaced",
    [
        ("json", "text/html; charset=utf-8", False),
        ("xml", "text/html; charset=utf-8", False),
        ("xml", "application/xml", False),
        ("xml", "application/xml", True),
        ("xml", None, False),
        ("xml", None, True),
    ],
    ids=[
        "json-html",
        "xml-html",
        "xml-plain",
        "xml-xhtml",
        "no-type-plain",
        "no-type-xhtml",
    ],
)
async def test_html_page_is_not_data(
    parse, content_type, namespaced, mock_origin, retrying_api
):
    """Reject HTML even when the content type is missing or misleading."""
    page = (
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body>Down</body></html>'
        if namespaced
        else b"<html><body><h1>Down for maintenance</h1></body></html>"
    )
    headers = {"content-type": content_type} if content_type else None
    origin = mock_origin.reply(content=page, headers=headers)
    async with retrying_api(origin) as api:
        get = api._get_json if parse == "json" else api._get_xml
        with pytest.raises(ResponseParseError):
            await get("thing")


async def test_total_timeout_stops_a_slow_call_and_keeps_the_batch(
    sleep_recorder,
    make_api,
):
    """Test that a total timeout stops a slow request without discarding successful
    results.
    """

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slow":
            await asyncio.sleep(5)  # the server hangs
        return httpx.Response(200, json={"ok": True})

    api = make_api(
        handler, config=ClientConfig(total_timeout=0.2), sleep=sleep_recorder
    )
    async with api:
        start = time.perf_counter()
        results = await gather_settled(api._get_json("fast"), api._get_json("slow"))
    assert time.perf_counter() - start < 2
    assert results[0] == {"ok": True}
    assert isinstance(results[1], TransientAPIError)


async def test_total_timeout_includes_the_waits_between_retries(mock_origin, make_api):
    """Always 503 with a real ~0.84 s first backoff (seeded): the limit hits during the wait."""
    cfg = ClientConfig(
        retry_policy=RetryPolicy(random_gen=random.Random(0)), total_timeout=0.3
    )
    api = make_api(
        mock_origin.fail_then_succeed(99, 503), config=cfg
    )  # real asyncio.sleep
    async with api:
        start = time.perf_counter()
        with pytest.raises(TransientAPIError):
            await api._get("thing")
    assert time.perf_counter() - start < 0.8


async def test_expectation_reaches_only_its_own_request(retrying_api):
    """Test that parsing expectations are isolated across concurrent requests."""
    seen: dict = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)  # allow other requests to run
        seen[request.url.path] = parsing.current_expectation()
        return httpx.Response(200, json={})

    async with retrying_api(handler) as api:
        await asyncio.gather(api._get_json("parsed"), api._get("raw"))
    assert seen["/parsed"] == parsing.Expectation("json", "strict")
    assert seen["/raw"] is None
    assert parsing.current_expectation() is None


async def test_retry_after_longer_than_max_backoff_gives_up(
    sleep_recorder,
    mock_origin,
    retrying_api,
):
    """Test that a Retry-After delay above max_backoff ends retries without sleeping."""
    handler = mock_origin.fail_then_succeed(99, 503, headers={"retry-after": "3600"})
    async with retrying_api(handler) as api:
        with pytest.raises(TransientAPIError) as exc:
            await api._get("thing")
    assert handler.calls == 1 and sleep_recorder.calls == []
    assert exc.value.status_code == 503
    assert exc.value.response is not None
    assert exc.value.response.headers["retry-after"] == "3600"


@pytest.mark.parametrize(
    "error",
    [httpx.UnsupportedProtocol, httpx.TooManyRedirects, httpx.LocalProtocolError],
)
async def test_requests_that_cannot_succeed_are_not_retried(
    sleep_recorder,
    error,
    mock_origin,
    retrying_api,
):
    """Test that permanent request errors are raised without retries."""
    handler = mock_origin.fail_then_succeed(99, error)
    async with retrying_api(handler) as api:
        with pytest.raises(PermanentAPIError) as exc:
            await api._get("thing")
    assert handler.calls == 1 and sleep_recorder.calls == []
    assert isinstance(exc.value.original_error, error)


@pytest.mark.parametrize("loop", [False, True], ids=["success", "loop"])
async def test_redirect_rate_limiting(
    loop, sleep_recorder, mock_origin, counting_limiter, retrying_api
):
    """Take one token per redirect hop and never retry redirect loops."""
    if loop:
        origin = mock_origin.reply(302, headers={"location": "/loop"})
    else:
        origin = mock_origin.sequence(
            httpx.Response(302, headers={"location": "/hop/1"}),
            httpx.Response(302, headers={"location": "/hop/2"}),
            httpx.Response(200, json={}),
        )
    async with retrying_api(origin) as api:
        api.rate_limiter = counting_limiter
        if loop:
            with pytest.raises(PermanentAPIError):
                await api._get("loop")
        else:
            assert (await api._get("start")).status_code == 200
    assert sleep_recorder.calls == []
    assert counting_limiter.taken == origin.calls
    if loop:
        assert origin.calls > 1
    else:
        assert origin.calls == 3


async def test_unresolved_redirect_is_a_permanent_error(mock_origin, retrying_api):
    """Test that an unresolved redirect raises a permanent API error."""
    handler = mock_origin.reply(302)  # no Location
    async with retrying_api(handler) as api:
        with pytest.raises(PermanentAPIError) as exc:
            await api._get_json("thing")
    assert exc.value.status_code == 302 and handler.calls == 1


@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectError, 429, 404, "redirect-loop"],
    ids=["connect-error", "429", "404", "redirect-loop"],
)
async def test_post_failure_after_redirect_has_unknown_outcome(
    sleep_recorder,
    failure,
    mock_origin,
    counting_limiter,
    retrying_api,
):
    """An answered POST must not be repeated when its follow-up fails."""
    if failure == "redirect-loop":
        followup = httpx.Response(302, headers={"location": "/jobs/42"})
    elif isinstance(failure, int):
        followup = httpx.Response(failure)
    else:
        followup = failure
    origin = mock_origin.routes(
        {
            "/jobs": httpx.Response(303, headers={"location": "/jobs/42"}),
            "/jobs/42": followup,
        },
    )
    api = retrying_api(origin)
    api.rate_limiter = counting_limiter
    async with api:
        with pytest.raises(UnknownOutcomeError) as exc:
            await api._post("jobs", json={"a": 1})
    methods = [r.method for r in origin.requests]
    assert methods.count("POST") == 1 and sleep_recorder.calls == []
    if failure != "redirect-loop":
        assert methods == ["POST", "GET"]
    if failure == 404:
        assert exc.value.status_code == 404


async def test_post_that_runs_out_of_time_has_an_unknown_outcome(
    sleep_recorder,
    make_api,
):
    """The POST may have been in flight when total_timeout ran out."""

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)  # the server is still working on it
        return httpx.Response(200)

    api = make_api(
        handler, config=ClientConfig(total_timeout=0.2), sleep=sleep_recorder
    )
    async with api:
        with pytest.raises(UnknownOutcomeError):
            await api._post("jobs", json={"a": 1})


@pytest.mark.parametrize("factory_hooks", ["dropped", "replaced"])
async def test_factory_cannot_lose_reqadence_hooks(
    sleep_recorder,
    factory_hooks,
    mock_origin,
    counting_limiter,
    mock_factory,
):
    """A client_factory that drops or replaces event_hooks still gets reqadence's:
    rate limiting, credential stripping and the POST resend rule keep working."""
    origin = mock_origin.routes(
        {
            "/jobs": httpx.Response(
                303, headers={"location": "https://other.test/jobs/42"}
            ),
            "/jobs/42": httpx.ConnectError,
        },
    )
    requests = origin.requests
    own_hook_calls: list[str] = []

    async def own_hook(request: httpx.Request) -> None:
        own_hook_calls.append(request.url.path)

    def factory(**kwargs):
        kwargs.pop("event_hooks")
        if factory_hooks == "replaced":
            kwargs["event_hooks"] = {"request": [own_hook]}
        return mock_factory(origin)(**kwargs)

    limiter = counting_limiter
    config = ClientConfig(
        headers={"X-Api-Key": SECRET},
        retry_policy=RetryPolicy(random_gen=random.Random(0)),
    )
    api = BaseAPI(
        BASE_URL,
        config=config,
        client_factory=factory,
        rate_limiter=limiter,
        sleep=sleep_recorder,
    )
    async with api:
        with pytest.raises(UnknownOutcomeError):
            await api._post("jobs", json={"a": 1})
    assert [r.method for r in requests] == ["POST", "GET"]  # not resent
    assert limiter.taken == 2  # one token per request
    assert requests[0].headers["x-api-key"] == SECRET
    assert "x-api-key" not in requests[1].headers  # stripped on the cross-origin hop
    if factory_hooks == "replaced":
        assert own_hook_calls == ["/jobs", "/jobs/42"]  # the factory's hook still runs


async def test_credentials_are_stripped_after_the_factorys_own_hooks(
    sleep_recorder,
    mock_origin,
    mock_factory,
):
    """A factory hook that adds credentials to every request, placed after
    reqadence's hooks, still can't send them to another origin."""
    origin = mock_origin.routes(
        {
            "example.test": httpx.Response(
                302, headers={"location": "https://other.test/end"}
            ),
            "other.test": httpx.Response(200),
        },
        key=lambda r: r.url.host,
    )
    requests = origin.requests

    async def add_auth(request: httpx.Request) -> None:
        request.headers["Authorization"] = f"Bearer {SECRET}"

    def factory(**kwargs):
        hooks = kwargs.pop("event_hooks")
        hooks["request"] = [*hooks["request"], add_auth]  # after reqadence's
        return mock_factory(origin)(event_hooks=hooks, **kwargs)

    async with BaseAPI(BASE_URL, client_factory=factory, sleep=sleep_recorder) as api:
        await api._get("start")
    assert [r.url.host for r in requests] == ["example.test", "other.test"]
    assert requests[0].headers["authorization"] == f"Bearer {SECRET}"
    assert "authorization" not in requests[1].headers


@pytest.mark.parametrize(
    "location, kept",
    [("/end", True), ("https://other.test/end", False)],
    ids=["same-origin", "different-host"],
)
async def test_query_credentials_stay_on_origin(location, kept, mock_origin, make_api):
    """Query credentials reach every request to base_url's origin, redirect hops
    included, exactly once, and never another origin."""
    origin = mock_origin.routes(
        {
            "/start": httpx.Response(302, headers={"location": location}),
            "/end": httpx.Response(200),
        },
    )
    requests = origin.requests

    config = ClientConfig(query_credentials={"api_key": SECRET})
    async with make_api(origin, config=config) as api:
        await api._get("start", params={"term": "pdb"})
    assert len(requests) == 2
    assert requests[0].url.params.get_list("api_key") == [SECRET]
    assert requests[0].url.params["term"] == "pdb"
    assert requests[1].url.params.get_list("api_key") == ([SECRET] if kept else [])


async def test_query_credentials_never_reach_another_service(mock_origin, make_api):
    """An absolute URL to another service doesn't get our key, and keeps its own."""
    origin = mock_origin.reply()
    requests = origin.requests

    config = ClientConfig(query_credentials={"api_key": SECRET})
    async with make_api(origin, config=config) as api:
        await api._get("https://other.test/data", params={"q": "1"})
        await api._get("https://other.test/data?api_key=theirs")
    assert "api_key" not in requests[0].url.params
    assert requests[0].url.params["q"] == "1"
    assert requests[1].url.params.get_list("api_key") == ["theirs"]


@pytest.mark.parametrize(
    "failure", [httpx.ConnectError, httpx.UnsupportedProtocol, httpx.InvalidURL]
)
async def test_transport_error_diagnostics_redact_credentials(
    failure, retrying_api, log_lines
):
    """Test that request failures hide secrets in messages, logs and tracebacks."""

    def respond(request):
        assert request.url.params["api_key"] == SECRET
        raise failure(f"Request failed at {request.url}")

    url = f"https://example.test/entry?api_key={SECRET}"
    async with retrying_api(respond, max_attempts=2) as api:
        with pytest.raises(APIError) as exc:
            await api._get(url)
    assert isinstance(exc.value.original_error, failure)
    assert exc.value.url == "https://example.test/entry"
    assert SECRET not in str(exc.value) and SECRET not in repr(exc.value)
    assert SECRET not in "".join(traceback.format_exception(exc.value))
    assert all(SECRET not in line for line in log_lines)
    assert exc.value.__cause__ is None


async def test_retry_after_diagnostics_redact_untrusted_header(
    mock_origin, retrying_api, log_lines
):
    """Test that an invalid Retry-After header is not copied into logs."""
    origin = mock_origin.fail_then_succeed(1, 429, headers={"retry-after": SECRET})
    async with retrying_api(origin) as api:
        assert await api._get_json("entry") == {"ok": True}
    assert any("Invalid Retry-After" in line for line in log_lines)
    assert all(SECRET not in line for line in log_lines)


async def test_parse_error_diagnostics_redact_credentials(
    mock_origin, make_api, log_lines
):
    """Test that parser failures hide credentials while retaining diagnostics."""
    origin = mock_origin.reply(200, content=b"not json")
    async with make_api(origin) as api:
        with pytest.raises(ResponseParseError) as exc:
            await api._get_json(f"entry?api_key={SECRET}")
    assert exc.value.url == "entry"
    assert isinstance(exc.value.original_error, json.JSONDecodeError)
    assert SECRET not in "".join(traceback.format_exception(exc.value))
    assert all(SECRET not in line for line in log_lines)
