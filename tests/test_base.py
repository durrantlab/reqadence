# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Tests for API base class and helpers."""

import asyncio
import email.utils
import json
import random
import time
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
)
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
    """Fail the first `fail_times` calls, then return 200. `status` is an HTTP status
    to return, or an httpx exception class to raise (e.g. httpx.ReadTimeout)."""

    def respond(n: int, request: httpx.Request) -> httpx.Response:
        if n <= fail_times:
            if isinstance(status, int):
                return httpx.Response(status, headers=headers)
            raise status("simulated transport failure", request=request)
        return httpx.Response(200, json={"ok": True})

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


def _client(handler, sleep, **retry_overrides) -> BaseAPI:
    """A BaseAPI driven by a scripted handler with seeded jitter and recording sleep."""
    return _api(handler, config=_det_config(**retry_overrides), sleep=sleep)


async def test_defaults():
    """Preserve documented defaults and construct missing dependencies."""
    cfg = ClientConfig()
    assert cfg.response_format is APIResponseType.JSON
    assert cfg.timeout == 30.0
    assert isinstance(cfg.retry_policy, RetryPolicy)
    assert cfg.headers is None
    assert APIResponseType.JSON == "json"
    assert APIResponseType.XML == "xml"
    assert DEFAULT_RATE_PER_SECOND == 5.0
    async with _api() as api:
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
    ],
)
def test_client_config_rejects_invalid_values(kwargs):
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
async def test_base_url_is_normalized(given, expected):
    """Test that BaseAPI normalizes the base_url to always end with a slash."""
    async with BaseAPI(
        given, client_factory=_mock_factory(lambda r: httpx.Response(200))
    ) as api:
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
async def test_default_headers(response_format, member, headers, expected):
    config = ClientConfig(response_format=response_format, headers=headers)
    assert config.response_format is member
    seen = {}

    def handler(request):
        seen.update(request.headers)
        return httpx.Response(200)

    async with _api(handler, config=config) as api:
        assert api._default_headers() == expected
        await api._get("thing")
    assert all(seen[name] == value for name, value in expected.items())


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
async def test_classify(status, expected):
    """Test that BaseAPI classifies HTTP status codes into the correct _Action enum."""
    async with _api() as api:
        assert api._classify(httpx.Response(status)) == expected


async def test_retry_delay_advances_rng_in_order():
    mirror = RetryPolicy(random_gen=random.Random(42))
    config = ClientConfig(retry_policy=RetryPolicy(random_gen=random.Random(42)))
    async with _api(config=config) as api:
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


@pytest.mark.parametrize("max_attempts", [2, 3])
@pytest.mark.parametrize(
    "failure", [503, httpx.ConnectError], ids=["http-503", "connect-error"]
)
async def test_retry_exhaustion(sleep_recorder, failure, max_attempts):
    handler = _fail_then_succeed(99, failure)
    async with _client(handler, sleep_recorder, max_attempts=max_attempts) as api:
        with pytest.raises(TransientAPIError) as exc:
            await api._get("thing")
    assert handler.calls["n"] == max_attempts
    assert len(sleep_recorder.calls) == max_attempts - 1
    if isinstance(failure, int):
        assert exc.value.status_code == failure
        assert exc.value.response is not None
        assert exc.value.response.status_code == failure
        assert exc.value.__cause__ is None
    else:
        assert exc.value.status_code is None
        assert exc.value.response is None
        assert isinstance(exc.value.__cause__, failure)


async def test_permanent_error_raises_immediately_and_keeps_response(sleep_recorder):
    payload = {"error": "no entry 9XYZ"}
    handler = _CountingHandler(lambda n, r: httpx.Response(404, json=payload))
    async with _client(handler, sleep_recorder) as api:
        with pytest.raises(PermanentAPIError) as exc:
            await api._get("entry/9XYZ")
    assert handler.calls["n"] == 1
    assert sleep_recorder.calls == []
    assert exc.value.status_code == 404
    assert exc.value.response is not None
    assert exc.value.response.json() == payload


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
    assert json.loads(seen["body"]) == {"a": 1}


async def test_get_json_parse(sleep_recorder):
    """Test that BaseAPI._get_json parses the JSON body of the response."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"k": "v"})

    async with _client(handler, sleep_recorder) as api:
        assert await api._get_json("thing") == {"k": "v"}


async def test_get_json_raises_on_invalid_json(sleep_recorder):
    """Test that BaseAPI._get_json raises ResponseParseError when the response is invalid JSON."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    async with _client(handler, sleep_recorder) as api:
        with pytest.raises(ResponseParseError) as exc:
            await api._get_json("thing")
    assert exc.value.response is not None and exc.value.response.text == "not json"


async def test_context_manager_enters_self_and_closes():
    api = _api()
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
    "location, private_kept",
    [
        ("https://other.test/end", False),
        ("http://example.test/end", False),
        ("/end", True),
    ],
    ids=["different-host", "different-scheme", "same-origin"],
)
async def test_private_headers_stay_on_origin(location, private_kept):
    private = {
        "Authorization": f"Bearer {SECRET}",
        "X-Api-Key": SECRET,
        "X-Tenant": "acme",
    }
    config = ClientConfig(headers={**private, "user-agent": "reqadence-test"})
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": location})
        return httpx.Response(200)

    async with _api(handler, config=config) as api:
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
        ("2.5", 1, 2.5),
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
async def test_retry_delay_policy(value, attempt, expected):
    mirror = RetryPolicy(random_gen=random.Random(42))
    cfg = ClientConfig(
        retry_policy=RetryPolicy(random_gen=random.Random(42), max_backoff=30.0)
    )
    response = (
        None if value is None else httpx.Response(503, headers={"retry-after": value})
    )
    async with _api(config=cfg) as api:
        delay = api._retry_delay(response, attempt=attempt)
    if expected == "backoff":
        expected = mirror.backoff_delay(attempt)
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
async def test_post_retry_rules(sleep_recorder, failure, resent):
    handler = _fail_then_succeed(1, failure)
    async with _client(handler, sleep_recorder) as api:
        if resent:
            assert (await api._post("jobs", json={"a": 1})).status_code == 200
        else:
            with pytest.raises(TransientAPIError):
                await api._post("jobs", json={"a": 1})
    assert handler.calls["n"] == (2 if resent else 1)
    assert len(sleep_recorder.calls) == int(resent)


async def test_idempotent_post_behavior(sleep_recorder):
    """Test that idempotent POST requests are resent on failure."""
    handler = _fail_then_succeed(1, 503)
    async with _client(handler, sleep_recorder) as api:
        resp = await api._post("search", json={"q": "x"}, idempotent=True)
    assert resp.status_code == 200 and handler.calls["n"] == 2


@pytest.mark.parametrize(
    "method, resent", [("POST", False), ("GET", True), ("PUT", True), ("DELETE", True)]
)
async def test_request_infers_idempotency_from_the_method(
    sleep_recorder, method, resent
):
    """_request(..., idempotent=None) decides from the method (what subclasses calling it get)."""
    handler = _fail_then_succeed(1, 503)
    async with _client(handler, sleep_recorder) as api:
        if resent:
            assert (await api._request(method, "thing")).status_code == 200
        else:
            with pytest.raises(TransientAPIError):
                await api._request(method, "thing")
    assert handler.calls["n"] == (2 if resent else 1)


# --- Errors report the right thing --------------------------------


async def test_final_error_does_not_blame_earlier_attempt(sleep_recorder, log_lines):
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


async def test_rate_limiter_paces_requests():
    """4 requests per 0.2 s: 12 requests can't finish in under ~0.4 s."""
    api = _api(lambda r: httpx.Response(200, json={}))
    api.rate_limiter = AsyncLimiter(4, 0.2)
    async with api:
        start = time.perf_counter()
        await asyncio.gather(*(api._get(f"item/{i}") for i in range(12)))
    assert time.perf_counter() - start >= 0.3


async def test_gather_settled_keeps_other_results(sleep_recorder):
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


async def test_gather_settled_still_raises_bugs():
    async def buggy() -> None:
        raise RuntimeError("a bug, not an API failure")

    with pytest.raises(RuntimeError):
        await gather_settled(buggy())


async def test_gather_settled_under_load(sleep_recorder):
    """200 concurrent calls, every 10th fails: 180 results and 20 errors, in order."""

    async def respond(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)  # allow other requests to run
        i = int(request.url.path.rsplit("/", 1)[1])
        return httpx.Response(404 if i % 10 == 0 else 200, json={"i": i})

    api = _client(respond, sleep_recorder)
    api.rate_limiter = AsyncLimiter(10_000, 1)  # don't throttle the load test
    async with api:
        results = await gather_settled(
            *(api._get_json(f"item/{i}") for i in range(200))
        )
    assert sum(isinstance(r, APIError) for r in results) == 20
    assert all(isinstance(results[i], PermanentAPIError) for i in range(0, 200, 10))
    assert [r["i"] for r in results if not isinstance(r, APIError)] == [
        i for i in range(200) if i % 10
    ]


async def test_concurrent_retries_keep_their_own_state(sleep_recorder):
    """200 concurrent GETs; item i fails i % 3 times first. Every one still succeeds."""
    sends: dict[int, int] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)  # allow other requests to run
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
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        return httpx.Response(200)

    async with BaseAPI(
        "https://example.test/api/v1", client_factory=_mock_factory(handler)
    ) as api:
        await api._get(path)
    assert seen["path"] == "/api/v1/entry/1"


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
async def test_get_xml(sleep_recorder, content, expected_id):

    async with _client(
        lambda r: httpx.Response(200, content=content), sleep_recorder
    ) as api:
        if expected_id is None:
            with pytest.raises(ResponseParseError):
                await api._get_xml("thing")
        else:
            root = await api._get_xml("thing")
            assert root is not None and root.findtext("id") == expected_id


@pytest.mark.parametrize("decode_errors", ["strict", "replace"])
@pytest.mark.parametrize("parse", ["json", "xml"])
async def test_one_bad_byte_keeps_the_response(sleep_recorder, parse, decode_errors):
    """A Latin-1 byte in a UTF-8 body raises, or is replaced if the client asks for it."""
    if parse == "json":
        content, read = b'{"names": ["aspirin", "M\xfcller"]}', lambda d: d["names"]
    else:
        content, read = (
            b"<names><n>aspirin</n><n>M\xfcller</n></names>",
            lambda r: [n.text for n in r],
        )
    api = _api(
        lambda r: httpx.Response(200, content=content),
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


async def test_invalid_url_is_a_permanent_error(sleep_recorder):
    async with _client(
        lambda r: httpx.Response(200, json={"ok": True}), sleep_recorder
    ) as api:
        results = await gather_settled(api._get_json("a"), api._get_json("b\n"))
    assert results[0] == {"ok": True}
    assert isinstance(results[1], PermanentAPIError)


_TOO_DEEP = b"[" * 10_000 + b"0" + b"]" * 10_000


@pytest.mark.parametrize("body", [b"not json", b"", b'{"id":', _TOO_DEEP])
async def test_bad_json_body_keeps_the_batch(sleep_recorder, monkeypatch, body):
    if body == _TOO_DEEP:
        real_loads = json.loads

        def loads(data, *args, **kwargs):
            if data == _TOO_DEEP:
                raise RecursionError(
                    "maximum recursion depth exceeded while decoding a JSON array"
                )
            return real_loads(data, *args, **kwargs)

        monkeypatch.setattr(json, "loads", loads)

    def respond(n: int, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/bad":
            return httpx.Response(200, content=body)
        return httpx.Response(200, json={"ok": True})

    async with _client(_CountingHandler(respond), sleep_recorder) as api:
        results = await gather_settled(
            api._get_json("a"), api._get_json("bad"), api._get_json("c")
        )
    assert results[0] == results[2] == {"ok": True}
    assert isinstance(results[1], ResponseParseError)
    assert results[1].response is not None


async def test_null_and_no_content_return_none(sleep_recorder):
    """None now means only a JSON null or 204 No Content."""

    def respond(n: int, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/null":
            return httpx.Response(200, content=b"null")
        return httpx.Response(204)

    async with _client(_CountingHandler(respond), sleep_recorder) as api:
        assert await api._get_json("null") is None
        assert await api._get_json("empty") is None
        assert await api._get_xml("empty") is None


@pytest.mark.parametrize("parse", ["json", "xml"])
async def test_html_page_is_not_data(sleep_recorder, parse):
    page = b"<html><body><h1>Service temporarily unavailable</h1></body></html>"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=page, headers={"content-type": "text/html; charset=utf-8"}
        )

    async with _client(handler, sleep_recorder) as api:
        with pytest.raises(ResponseParseError):
            await (api._get_json("thing") if parse == "json" else api._get_xml("thing"))


async def test_get_retries_408(sleep_recorder):
    handler = _fail_then_succeed(1, 408)
    async with _client(handler, sleep_recorder) as api:
        assert (await api._get("thing")).status_code == 200
    assert handler.calls["n"] == 2


async def test_total_timeout_stops_a_slow_call_and_keeps_the_batch(sleep_recorder):
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slow":
            await asyncio.sleep(5)  # the server hangs
        return httpx.Response(200, json={"ok": True})

    api = _api(handler, config=ClientConfig(total_timeout=0.2), sleep=sleep_recorder)
    async with api:
        start = time.perf_counter()
        results = await gather_settled(api._get_json("fast"), api._get_json("slow"))
    assert time.perf_counter() - start < 2
    assert results[0] == {"ok": True}
    assert isinstance(results[1], TransientAPIError)


async def test_total_timeout_includes_the_waits_between_retries():
    """Always 503 with a real ~0.84 s first backoff (seeded): the limit hits during the wait."""
    cfg = ClientConfig(
        retry_policy=RetryPolicy(random_gen=random.Random(0)), total_timeout=0.3
    )
    api = _api(_fail_then_succeed(99, 503), config=cfg)  # real asyncio.sleep
    async with api:
        start = time.perf_counter()
        with pytest.raises(TransientAPIError):
            await api._get("thing")
    assert time.perf_counter() - start < 0.8


async def test_expectation_reaches_only_its_own_request(sleep_recorder):
    seen: dict = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)  # allow other requests to run
        seen[request.url.path] = parsing.current_expectation()
        return httpx.Response(200, json={})

    async with _client(handler, sleep_recorder) as api:
        await asyncio.gather(api._get_json("parsed"), api._get("raw"))
    assert seen["/parsed"] == parsing.Expectation("json", "strict")
    assert seen["/raw"] is None
    assert parsing.current_expectation() is None


async def test_retry_after_http_date_drives_delay(sleep_recorder):
    when = email.utils.format_datetime(
        datetime.now(UTC) + timedelta(seconds=10), usegmt=True
    )
    handler = _fail_then_succeed(1, 503, headers={"retry-after": when})
    async with _client(handler, sleep_recorder) as api:
        await api._get("thing")
    assert len(sleep_recorder.calls) == 1 and 5 < sleep_recorder.calls[0] <= 10


async def test_retry_after_longer_than_max_backoff_gives_up(sleep_recorder):
    handler = _fail_then_succeed(99, 503, headers={"retry-after": "3600"})
    async with _client(handler, sleep_recorder) as api:
        with pytest.raises(TransientAPIError) as exc:
            await api._get("thing")
    assert handler.calls["n"] == 1 and sleep_recorder.calls == []
    assert exc.value.status_code == 503
    assert exc.value.response is not None
    assert exc.value.response.headers["retry-after"] == "3600"


@pytest.mark.parametrize("error", [httpx.UnsupportedProtocol, httpx.TooManyRedirects])
async def test_requests_that_cannot_succeed_are_not_retried(sleep_recorder, error):
    handler = _fail_then_succeed(99, error)
    async with _client(handler, sleep_recorder) as api:
        with pytest.raises(PermanentAPIError) as exc:
            await api._get("thing")
    assert handler.calls["n"] == 1 and sleep_recorder.calls == []
    assert isinstance(exc.value.__cause__, error)


async def test_redirect_loop_is_not_retried(sleep_recorder):
    handler = _CountingHandler(
        lambda n, r: httpx.Response(302, headers={"location": "/loop"})
    )
    async with _client(handler, sleep_recorder) as api:
        with pytest.raises(PermanentAPIError):
            await api._get("loop")
    assert sleep_recorder.calls == []


async def test_unresolved_redirect_is_a_permanent_error(sleep_recorder):
    handler = _CountingHandler(lambda n, r: httpx.Response(302))  # no Location
    async with _client(handler, sleep_recorder) as api:
        with pytest.raises(PermanentAPIError) as exc:
            await api._get_json("thing")
    assert exc.value.status_code == 302 and handler.calls["n"] == 1


@pytest.mark.parametrize(
    "page",
    [
        b"<html><body><h1>Down for maintenance</h1></body></html>",
        b'<html xmlns="http://www.w3.org/1999/xhtml"><body>Down</body></html>',
    ],
)
@pytest.mark.parametrize("content_type", ["application/xml", None])
async def test_html_page_labelled_xml_is_not_data(sleep_recorder, page, content_type):
    headers = {"content-type": content_type} if content_type else None
    handler = _CountingHandler(
        lambda n, r: httpx.Response(200, content=page, headers=headers)
    )
    async with _client(handler, sleep_recorder) as api:
        with pytest.raises(ResponseParseError):
            await api._get_xml("thing")
