# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Tests for caching policies and their integration with BaseAPI."""

import asyncio
import gzip
import sqlite3
from collections.abc import Callable

import httpx
import pytest
from aiolimiter import AsyncLimiter
from hishel import AsyncSqliteStorage, FilterPolicy, SpecificationPolicy
from hishel.httpx import AsyncCacheTransport

import reqadence.api.parsing as parsing_module
from reqadence.api import _call_context
from reqadence.api.base import APIResponseType, ClientConfig, gather_settled
from reqadence.api.cache import (
    AlwaysCachePolicy,
    CachePolicy,
    CacheStorageError,
    RFCCachePolicy,
    _AddCredentials,
    _StorageErrorsInBody,
)
from reqadence.api.errors import (
    PermanentAPIError,
    ResponseParseError,
    TransientAPIError,
)

BASE_URL = "https://example.test"
SECRET = "sk-test-0123456789"


def test_classes_built():
    """Cache policy classes instantiate (except the ABC) and build the right hishel policies."""
    with pytest.raises(TypeError):
        CachePolicy()  # type: ignore[abstract]
    assert isinstance(RFCCachePolicy()._build_hishel_policy(), SpecificationPolicy)
    assert isinstance(AlwaysCachePolicy()._build_hishel_policy(), FilterPolicy)


async def test_build_client_factory(mock_origin, cache_factory):
    """Test that the client factory builds an AsyncClient with caching enabled."""
    factory = cache_factory(
        mock_origin.sequence(httpx.Response(200)),
        RFCCachePolicy,
    )
    client = factory(base_url=BASE_URL)
    try:
        assert isinstance(client, httpx.AsyncClient)
        assert isinstance(client._transport._inner, AsyncCacheTransport)
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "policy, expected_calls",
    [(AlwaysCachePolicy, 1), (RFCCachePolicy, 2)],
    ids=["always-cache", "rfc-without-cache-headers"],
)
async def test_repeat_get_without_cache_headers(
    policy,
    expected_calls,
    mock_origin,
    cached_api,
):
    """Test that repeated GETs respect the selected policy when cache headers are
    absent.
    """
    origin = mock_origin.counting()
    async with cached_api(origin, policy) as api:
        a = await api._get_json("entry/6OAV")
        b = await api._get_json("entry/6OAV")
    assert origin.calls == expected_calls
    assert a == {"call": 1} and b == {"call": expected_calls}


async def test_rfc_policy_revalidates_behavior(mock_origin, cached_api):
    """Test that RFCCachePolicy revalidates a stale entry with its ETag and, on a 304,
    serves the stored body, which the client then parses."""
    headers = {"cache-control": "max-age=0", "etag": '"v1"'}
    responses = [
        httpx.Response(200, json={"id": "6OAV"}, headers=headers),
        httpx.Response(304, headers=headers),
    ]
    origin = mock_origin.sequence(*responses)
    async with cached_api(origin, RFCCachePolicy) as api:
        assert await api._get_json("entry/6OAV") == {"id": "6OAV"}
        assert await api._get_json("entry/6OAV") == {"id": "6OAV"}  # the stored body
    assert origin.calls == 2
    assert origin.requests[1].headers.get("if-none-match") == '"v1"'


async def test_always_policy_respects_ttl(mock_origin, cached_api):
    """Test that AlwaysCachePolicy respects the TTL and expires cached responses after the specified time."""
    origin = mock_origin.counting()
    async with cached_api(origin, cache_options={"default_ttl": 1}) as api:
        await api._get_json("entry/6OAV")
        assert origin.calls == 1
        await asyncio.sleep(1.5)
        await api._get_json("entry/6OAV")
    assert origin.calls == 2


@pytest.mark.parametrize("cls", [RFCCachePolicy, AlwaysCachePolicy])
async def test_method_caching(cls, mock_origin, cached_api):
    """Test that GETs are cached but POSTs are not, for both cache policies."""
    origin = mock_origin.counting({"cache-control": "max-age=60"})
    async with cached_api(origin, cls) as api:
        await api._get_json("entry/6OAV")
        await api._get_json("entry/6OAV")
        assert origin.calls == 1
        await api._post("search", json={"q": "a"})
        await api._post("search", json={"q": "b"})
    assert origin.calls == 3


@pytest.mark.parametrize(
    "header, credentials, owners",
    [
        ("X-Api-Key", ("sk-bill", "sk-bob"), ("bill", "bob")),
        ("X-Tenant", ("tid-acme-7f3a", "tid-globex-91c2"), ("acme", "globex")),
    ],
    ids=["api-key", "custom-tenant"],
)
async def test_private_headers_partition_cache_protection(
    header,
    credentials,
    owners,
    mock_origin,
    make_api,
    cache_factory,
    assert_secrets_not_cached,
):
    """Test that private headers isolate cached responses without storing credentials."""
    responses = {
        credential: httpx.Response(200, json={"owner": owner})
        for credential, owner in zip(credentials, owners, strict=True)
    }
    origin = mock_origin.routes(responses, key=lambda r: r.headers[header])
    factory = cache_factory(origin)
    first, second = [
        make_api(
            config=ClientConfig(headers={header: value}),
            client_factory=factory,
        )
        for value in credentials
    ]
    async with first, second:
        for _ in range(2):
            assert await first._get_json("me") == {"owner": owners[0]}
            assert await second._get_json("me") == {"owner": owners[1]}
    assert [r.headers.get(header) for r in origin.requests] == list(credentials)
    assert_secrets_not_cached(credentials)


@pytest.mark.parametrize("header", ["X-Api-Key", "X-Tenant"])
async def test_redirect_credentials_protection(header, mock_origin, cached_api):
    """A redirect to another origin must not forward configured private headers."""
    responses = {
        "example.test": httpx.Response(
            302, headers={"location": "https://other.test/end"}
        ),
        "other.test": httpx.Response(200, json={}),
    }

    origin = mock_origin.routes(responses, key=lambda r: r.url.host)
    config = ClientConfig(headers={header: SECRET})
    async with cached_api(origin, config=config) as api:
        await api._get_json("start")
    assert [r.url.host for r in origin.requests] == ["example.test", "other.test"]
    assert origin.requests[0].headers.get(header) == SECRET
    assert header not in origin.requests[-1].headers


@pytest.mark.parametrize(
    "same_factory", [True, False], ids=["one-factory", "two-factories"]
)
async def test_multiple_clients_share_cache(
    sleep_recorder,
    same_factory,
    mock_origin,
    make_api,
    cache_factory,
):
    """Test that clients on one cache file share it without lock errors (nothing is
    retried), whether they come from one factory or two, and that closing one client
    leaves the other's cache working."""
    origin = mock_origin.counting()

    def make_factory() -> Callable[..., httpx.AsyncClient]:
        return cache_factory(origin)

    first_factory = make_factory()
    second_factory = first_factory if same_factory else make_factory()
    first = make_api(
        client_factory=first_factory,
        rate_limiter=AsyncLimiter(10_000, 1),
        sleep=sleep_recorder,
    )
    second = make_api(
        client_factory=second_factory,
        rate_limiter=AsyncLimiter(10_000, 1),
        sleep=sleep_recorder,
    )
    async with first, second:  # both are closed even if a step below fails
        await asyncio.gather(
            *(first._get_json(f"a/{i}") for i in range(25)),
            *(second._get_json(f"b/{i}") for i in range(25)),
        )
        await asyncio.gather(
            *(first._get_json(f"b/{i}") for i in range(25))
        )  # written by `second`
        assert origin.calls == 50
        await first.aclose()  # closing one client must not break the other's cache
        assert await second._get_json("c/1") == {"call": 51}
    assert sleep_recorder.calls == []  # no lock errors, so nothing was retried


async def test_storage_error_keeps_the_batch(
    monkeypatch,
    sleep_recorder,
    mock_origin,
    cached_api,
):
    """Test that a cache storage error becomes a TransientAPIError, so gather_settled
    keeps every call's result instead of losing the batch."""

    async def locked(self, *args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(AsyncSqliteStorage, "get_entries", locked)
    origin = mock_origin.counting()
    async with cached_api(origin, sleep=sleep_recorder) as api:
        results = await gather_settled(api._get_json("a"), api._get_json("b"))
    assert len(results) == 2
    assert all(isinstance(r, TransientAPIError) for r in results)
    assert origin.calls == 0  # the lookup failed each time, before the network


async def test_storage_error_is_retried(
    monkeypatch,
    sleep_recorder,
    mock_origin,
    cached_api,
):
    """Test that a storage error that clears up (another process held the lock) is
    retried, and the call then succeeds."""
    real_get_entries = AsyncSqliteStorage.get_entries
    failures = {"left": 1}

    async def locked_once(self, *args, **kwargs):
        if failures["left"]:
            failures["left"] -= 1
            raise sqlite3.OperationalError("database is locked")
        return await real_get_entries(self, *args, **kwargs)

    monkeypatch.setattr(AsyncSqliteStorage, "get_entries", locked_once)
    origin = mock_origin.counting()
    async with cached_api(origin, sleep=sleep_recorder) as api:
        assert await api._get_json("entry/6OAV") == {"call": 1}
    assert len(sleep_recorder.calls) == 1  # one retry
    assert origin.calls == 1


async def test_timeout_survives_the_cache(mock_origin, cached_api):
    """The configured timeout reaches the upstream transport on a cache miss."""
    responses = [httpx.Response(200, json={})]

    origin = mock_origin.sequence(*responses)
    config = ClientConfig(timeout=12.0)
    async with cached_api(origin, config=config) as api:
        await api._get_json("entry/6OAV")
    assert len(origin.requests) == 1
    timeout = origin.requests[0].extensions.get("timeout")
    assert timeout is not None and timeout["read"] == 12.0


async def test_transient_error_not_cached(sleep_recorder, mock_origin, cached_api):
    """A 503 must be retried and only the recovered 200 must be cached."""
    responses = [
        httpx.Response(503),
        httpx.Response(200, json={"ok": True}),
    ]
    origin = mock_origin.sequence(*responses)
    async with cached_api(origin, sleep=sleep_recorder) as api:
        assert await api._get_json("flaky") == {"ok": True}
        assert origin.calls == 2
        assert await api._get_json("flaky") == {"ok": True}
        assert origin.calls == 2


@pytest.mark.parametrize("cache_404", [False, True], ids=["default", "explicit-404"])
async def test_permanent_error_caching_policy(cache_404, mock_origin, cached_api):
    """A 404 always raises; only an explicitly cacheable 404 is reused."""
    responses = [httpx.Response(404) for _ in range(1 if cache_404 else 2)]
    options = {"cacheable_status_codes": frozenset({200, 404})} if cache_404 else {}
    origin = mock_origin.sequence(*responses)
    async with cached_api(origin, cache_options=options) as api:
        for attempt in (1, 2):
            with pytest.raises(PermanentAPIError) as exc:
                await api._get_json("missing")
            assert exc.value.status_code == 404
            assert origin.calls == (1 if cache_404 else attempt)


async def test_concurrent_queries_caching(mock_origin, cached_api):
    """Test that concurrent queries for different parameters are cached independently."""
    origin = mock_origin.counting()
    async with cached_api(origin, rate_limiter=AsyncLimiter(10_000, 1)) as api:
        first = await asyncio.gather(
            *(api._get_json("search", params={"q": i}) for i in range(50))
        )
        again = await asyncio.gather(
            *(api._get_json("search", params={"q": i}) for i in range(50))
        )
    assert origin.calls == 50
    assert again == first and len({r["call"] for r in first}) == 50


async def test_mixed_format_endpoints(mock_origin, cached_api):
    """Preserve support for JSON and XML at different URLs on one client."""
    responses = {
        "/compound/cid/2244/JSON": httpx.Response(200, json={"CID": 2244}),
        "/compound/cid/2244/XML": httpx.Response(
            200,
            content=b"<CID>2244</CID>",
            headers={"content-type": "application/xml"},
        ),
    }

    origin = mock_origin.routes(responses)
    async with cached_api(origin) as api:
        for _ in range(2):  # the second round comes from the cache
            assert await api._get_json("compound/cid/2244/JSON") == {"CID": 2244}
            root = await api._get_xml("compound/cid/2244/XML")
            assert root is not None and root.text == "2244"
    assert len(origin.requests) == 2


@pytest.mark.parametrize("cls", [AlwaysCachePolicy, RFCCachePolicy])
async def test_caching_format_behavior(cls, mock_origin, make_api, cache_factory):
    """Different Accept headers must isolate cache entries for the same URL."""
    json_accept = "application/json"
    xml_accept = "application/xml, text/xml"
    endpoint = "compound/cid/2244"
    headers = {"cache-control": "max-age=60"}
    responses = {
        json_accept: httpx.Response(200, json={"CID": 2244}, headers=headers),
        xml_accept: httpx.Response(
            200,
            content=b"<CID>2244</CID>",
            headers={**headers, "content-type": "application/xml"},
        ),
    }

    origin = mock_origin.routes(responses, key=lambda r: r.headers["accept"])
    factory = cache_factory(origin, cls)
    json_api = make_api(
        config=ClientConfig(response_format=APIResponseType.JSON),
        client_factory=factory,
    )
    xml_api = make_api(
        config=ClientConfig(response_format=APIResponseType.XML),
        client_factory=factory,
    )
    async with json_api, xml_api:
        for _ in range(2):
            assert await json_api._get_json(endpoint) == {"CID": 2244}
            root = await xml_api._get_xml(endpoint)
            assert root is not None
            assert root.tag == "CID" and root.text == "2244"
            assert [r.headers["accept"] for r in origin.requests] == [
                json_accept,
                xml_accept,
            ]
            assert all(r.url.path == f"/{endpoint}" for r in origin.requests)


@pytest.mark.parametrize("header", ["x-api-key", "X-Tenant"])
async def test_credentials_need_base_url(header, mock_origin, cache_factory):
    """Test that a cached client that sends private headers raises an error if no base_url is provided."""
    factory = cache_factory(
        mock_origin.sequence(httpx.Response(200)),
    )
    with pytest.raises(ValueError, match="base_url"):
        factory(headers={header: SECRET})


@pytest.mark.parametrize("cls", [AlwaysCachePolicy, RFCCachePolicy])
@pytest.mark.parametrize(
    "parse, body, content_type, response_format",
    [
        pytest.param(
            "json",
            b"<html><body>Down for maintenance</body></html>",
            "text/html",
            "json",
            id="html-error-page",
        ),
        pytest.param(
            "json", b'{"id":', "application/json", "json", id="truncated-json"
        ),
        pytest.param(
            "json", b'{"id": 123,}', "application/json", "json", id="trailing-comma"
        ),
        pytest.param("json", b"", "application/json", "json", id="empty-json"),
        pytest.param(
            "json", b'{"id": 123', "application/json", "json", id="missing-brace"
        ),
        pytest.param(
            "xml",
            b"<record><id>6OAV</id>",
            "application/xml",
            "xml",
            id="missing-closing-tag",
        ),
        pytest.param(
            "xml", b"<record></entry>", "application/xml", "xml", id="mismatched-tags"
        ),
        pytest.param("xml", b"", "application/xml", "xml", id="empty-xml"),
        pytest.param(
            "xml", b"<record/><entry/>", "application/xml", "xml", id="multiple-roots"
        ),
        pytest.param(
            "xml",
            b"<record>&undefined;</record>",
            "application/xml",
            "xml",
            id="undefined-entity",
        ),
        pytest.param(
            "xml",
            b'<?xml version="1.0" encoding="does-not-exist"?><record/>',
            "application/xml",
            "xml",
            id="unknown-encoding",
        ),
        pytest.param(
            "json",
            b'{"compound_id":',
            "application/json",
            "json",
            id="json-labelled-json",
        ),
        pytest.param(
            "json", b'{"compound_id":', "text/plain", "json", id="json-labelled-text"
        ),
        pytest.param(
            "json",
            b'{"compound_id":',
            "application/octet-stream",
            "json",
            id="json-labelled-binary",
        ),
        pytest.param(
            "json",
            b'{"compound_id":',
            "application/xml",
            "json",
            id="json-labelled-xml",
        ),
        pytest.param("json", b'{"compound_id":', "", "json", id="json-empty-type"),
        pytest.param(
            "json",
            b"<error>Service unavailable</error>",
            "application/xml",
            "json",
            id="valid-xml-to-json",
        ),
        pytest.param(
            "xml", b'{"id": 1}', "application/json", "json", id="valid-json-to-xml"
        ),
        pytest.param(
            "xml",
            b"<html><body>Down</body></html>",
            "text/html",
            "json",
            id="html-page-to-xml",
        ),
        pytest.param(
            "xml",
            b"<html><body>Down</body></html>",
            "application/xhtml+xml",
            "json",
            id="xhtml-page-to-xml",
        ),
        pytest.param("json", b'{"id":', None, "json", id="missing-content-type"),
    ],
)
async def test_unusable_body_not_cached(
    cls,
    parse,
    body,
    content_type,
    response_format,
    mock_origin,
    cached_api,
):
    """Reject unusable data, recover on the next request, then cache the valid body."""
    headers = {"cache-control": "max-age=60"}
    bad_headers = dict(headers)
    if content_type is not None:
        bad_headers["content-type"] = content_type
    if parse == "json":
        valid = httpx.Response(200, json={"id": "6OAV"}, headers=headers)
    else:
        valid = httpx.Response(
            200,
            content=b"<record><id>6OAV</id></record>",
            headers={**headers, "content-type": "application/xml"},
        )
    responses = [httpx.Response(200, content=body, headers=bad_headers), valid]
    origin = mock_origin.sequence(*responses)
    config = ClientConfig(response_format=APIResponseType(response_format))
    async with cached_api(origin, cls, config=config) as api:
        get = api._get_json if parse == "json" else api._get_xml
        with pytest.raises(ResponseParseError):
            await get("entry/6OAV")
        assert origin.calls == 1
        for _ in range(2):
            result = await get("entry/6OAV")
            if parse == "json":
                assert result == {"id": "6OAV"}
            else:
                assert result is not None
                assert result.tag == "record" and result.findtext("id") == "6OAV"
            assert origin.calls == 2


async def test_raw_get_of_an_html_page_is_cached(mock_origin, cached_api):
    """An HTML page fetched on purpose with _get isn't judged: it's cached as usual."""
    responses = [
        httpx.Response(
            200,
            content=b"<html><body>Docs</body></html>",
            headers={"content-type": "text/html"},
        )
    ]
    origin = mock_origin.sequence(*responses)
    async with cached_api(origin) as api:
        for _ in range(2):  # the second call comes from the cache
            resp = await api._get("docs")
            assert resp.text == "<html><body>Docs</body></html>"
            assert "x-reqadence-unusable" not in resp.headers
    assert origin.calls == 1


async def test_post_response_is_not_touched(mock_origin, cached_api):
    """POST responses can't be cached, so they're passed on exactly as received."""
    responses = [
        httpx.Response(
            200, content=b'{"id":', headers={"content-type": "application/json"}
        )
    ]

    async with cached_api(mock_origin.sequence(*responses)) as api:
        resp = await api._post("search", json={"q": "a"})
    assert resp.content == b'{"id":' and "x-reqadence-unusable" not in resp.headers


async def test_compressed_body_is_stored_decoded(mock_origin, cached_api):
    """Test that a gzip body is checked, stored decoded without its encoding and digest
    headers, and replayed from the cache."""
    responses = [
        httpx.Response(
            200,
            content=gzip.compress(b'{"id": "6OAV"}'),
            headers={
                "content-type": "application/json",
                "content-encoding": "gzip",
                "content-md5": "describes-the-gzip-bytes",
                "content-digest": "sha-256=:ZGVzY3JpYmVzLXRoZS1nemlwLWJ5dGVz:",
            },
        )
    ]
    origin = mock_origin.sequence(*responses)
    async with cached_api(origin) as api:
        for _ in range(2):  # a miss, then a hit replayed from the cache
            with parsing_module.expecting("json", "strict"):  # as _get_json does
                resp = await api._get("entry/6OAV")
            assert resp.json() == {"id": "6OAV"}
            for name in ("content-encoding", "content-md5", "content-digest"):
                assert name not in resp.headers
        assert await api._get_json("entry/6OAV") == {"id": "6OAV"}
    assert origin.calls == 1


async def test_parse_counts(monkeypatch, mock_origin, cached_api):
    """A miss is parsed twice (the cache layer's check, then the client); a hit once.
    The cache layer never parses on a hit."""
    calls = []
    real_parse = parsing_module.parse_body

    def counting_parse(*args):
        calls.append(args[0])
        return real_parse(*args)

    monkeypatch.setattr(parsing_module, "parse_body", counting_parse)
    origin = mock_origin.counting()
    async with cached_api(origin) as api:
        assert await api._get_json("entry/6OAV") == {"call": 1}  # miss
        assert calls == ["json", "json"]
        assert await api._get_json("entry/6OAV") == {"call": 1}  # hit
        assert calls == ["json", "json", "json"]
    assert origin.calls == 1


async def test_repaired_body_is_cached_for_replace_clients(mock_origin, cached_api):
    """With decode_errors="replace" the cache uses the same setting, so a body it
    can repair is cached instead of being fetched again on every call."""
    responses = [
        httpx.Response(
            200,
            content=b'{"name": "M\xfcller"}',
            headers={"content-type": "application/json"},
        )
    ]

    origin = mock_origin.sequence(*responses)
    config = ClientConfig(decode_errors="replace")
    async with cached_api(origin, config=config) as api:
        for _ in range(2):
            assert await api._get_json("entry/6OAV") == {"name": "M\ufffdller"}
    assert origin.calls == 1


async def test_cache_hits_take_no_rate_limit_token(
    mock_origin,
    counting_limiter,
    cached_api,
):
    """A fully cached rerun isn't slowed down by the rate limiter."""
    limiter = counting_limiter
    origin = mock_origin.counting()
    async with cached_api(origin, rate_limiter=limiter) as api:
        for _ in range(3):
            assert await api._get_json("entry/6OAV") == {"call": 1}
    assert origin.calls == 1 and limiter.taken == 1


async def test_tokens_match_requests_that_reach_the_network(
    mock_origin,
    counting_limiter,
    cached_api,
):
    """Redirect hops through the cache each take a token, unless the cache answers."""
    responses = {
        "/start": httpx.Response(302, headers={"location": "/end"}),
        "/end": httpx.Response(200, json={"id": "6OAV"}),
    }
    origin = mock_origin.routes(responses)
    limiter = counting_limiter
    async with cached_api(origin, rate_limiter=limiter) as api:
        for _ in range(2):
            assert await api._get_json("start") == {"id": "6OAV"}
    # The 302 isn't cacheable, so it's fetched twice; /end comes from the cache.
    assert [r.url.path for r in origin.requests] == ["/start", "/end", "/start"]
    assert limiter.taken == len(origin.requests)


@pytest.mark.parametrize("cls", [AlwaysCachePolicy, RFCCachePolicy])
async def test_unusable_cached_body_is_replaced(cls, mock_origin, cached_api):
    """A raw _get caches an error page as-is. A later _get_json of the same URL drops
    that entry and fetches again instead of failing until it expires, and the fresh
    body takes its place in the cache."""
    headers = {"cache-control": "max-age=60"}
    responses = [
        httpx.Response(
            200,
            content=b"<html><body>Down for maintenance</body></html>",
            headers={**headers, "content-type": "text/html"},
        ),
        httpx.Response(200, json={"id": "6OAV"}, headers=headers),
    ]
    origin = mock_origin.sequence(*responses)
    async with cached_api(origin, cls) as api:
        await api._get("entry/6OAV")  # stored as-is, like any raw _get
        assert await api._get_json("entry/6OAV") == {"id": "6OAV"}
        # The fresh body replaced the bad entry, so this one comes from the cache.
        assert await api._get_json("entry/6OAV") == {"id": "6OAV"}
    assert origin.calls == 2


async def test_cache_recovery_shares_one_total_timeout(
    monkeypatch,
    mock_origin,
    cached_api,
):
    """The first fetch and the one after a bad cached body share total_timeout."""
    real_get_entries = AsyncSqliteStorage.get_entries

    async def slow_get_entries(self, *args, **kwargs):
        await asyncio.sleep(0.2)
        return await real_get_entries(self, *args, **kwargs)

    monkeypatch.setattr(AsyncSqliteStorage, "get_entries", slow_get_entries)

    async def respond(n: int, request: httpx.Request) -> httpx.Response:
        if n == 1:
            return httpx.Response(
                200,
                content=b"<html><body>Down for maintenance</body></html>",
                headers={"content-type": "text/html"},
            )
        await asyncio.sleep(0.2)
        return httpx.Response(200, json={"id": "6OAV"})

    config = ClientConfig(total_timeout=0.5)
    async with cached_api(mock_origin(respond), config=config) as api:
        await api._get("entry/6OAV")  # stores the error page as-is
        # A 0.2 s lookup finds the bad page; the refetch is another 0.2 s lookup and
        # a 0.2 s server. Each fetch fits in 0.5 s alone, but not both together.
        with pytest.raises(TransientAPIError):
            await api._get_json("entry/6OAV")


async def test_refresh_keeps_a_replacement_stored_after_the_bad_entry(
    mock_origin,
    cached_api,
):
    """Two calls see the same bad entry. The first replaces it; the second's refresh
    keeps that newer entry and is served from it, instead of deleting it and fetching
    again."""
    responses = [
        httpx.Response(
            200,
            content=b"<html><body>Down for maintenance</body></html>",
            headers={"content-type": "text/html"},
        ),
        httpx.Response(200, json={"id": "6OAV"}),
    ]
    origin = mock_origin.sequence(*responses)
    async with cached_api(origin) as api:
        await api._get("entry/6OAV")  # stores the error page as-is
        bad = await api._get("entry/6OAV")  # what the second call saw
        assert (
            _call_context.came_from_cache(bad)
            and _call_context.cached_at(bad) is not None
        )
        assert await api._get_json("entry/6OAV") == {"id": "6OAV"}  # first call
        # The second call's refresh, using the entry it saw:
        with (
            parsing_module.expecting("json", "strict"),
            _call_context.refreshing_cache(_call_context.cached_at(bad)),
        ):
            resp = await api._get("entry/6OAV")
        assert resp.json() == {"id": "6OAV"} and _call_context.came_from_cache(resp)
    assert origin.calls == 2


async def test_query_credentials_partition_cache_without_persisting_secrets(
    mock_origin,
    make_api,
    cache_factory,
    assert_secrets_not_cached,
):
    """Keys passed as ClientConfig.query_credentials reach the server, give each key
    its own cache, and are never written to the cache files."""
    keys = ("sk-bill-0123456789", "sk-bob-9876543210")
    responses = {
        key: httpx.Response(200, json={"owner": owner})
        for key, owner in zip(keys, ("bill", "bob"), strict=True)
    }
    origin = mock_origin.routes(responses, key=lambda r: r.url.params["api_key"])
    factory = cache_factory(origin)
    first, second = [
        make_api(
            config=ClientConfig(query_credentials={"api_key": key}),
            client_factory=factory,
        )
        for key in keys
    ]
    async with first, second:
        for _ in range(2):  # the second round comes from each client's own cache
            assert await first._get_json("esearch", params={"term": "pdb"}) == {
                "owner": "bill"
            }
            assert await second._get_json("esearch", params={"term": "pdb"}) == {
                "owner": "bob"
            }
    assert [r.url.params["api_key"] for r in origin.requests] == list(keys)
    assert all(r.url.params["term"] == "pdb" for r in origin.requests)
    assert_secrets_not_cached(keys)


async def test_redirect_credential_forwarding(mock_origin, cached_api):
    """Test that a redirect to another origin must not forward configured query credentials."""
    responses = {
        "example.test": httpx.Response(
            302, headers={"location": "https://other.test/end"}
        ),
        "other.test": httpx.Response(200, json={}),
    }
    origin = mock_origin.routes(responses, key=lambda r: r.url.host)
    config = ClientConfig(query_credentials={"api_key": SECRET})
    async with cached_api(origin, config=config) as api:
        await api._get_json("start")
    assert [r.url.host for r in origin.requests] == ["example.test", "other.test"]
    assert origin.requests[0].url.params["api_key"] == SECRET
    assert "api_key" not in origin.requests[1].url.params


class _BrokenStream(httpx.AsyncByteStream):
    """Simulate a SQLite error after a partial response has been streamed."""

    async def __aiter__(self):
        yield b"partial response"
        raise sqlite3.OperationalError("database is locked")


async def test_storage_error():
    """Test that SQLite errors during streaming are handled and wrapped in a CacheStorageError with the request attached."""
    request = httpx.Request("GET", BASE_URL)
    stream = _StorageErrorsInBody(
        _BrokenStream(),
        request,
    )

    with pytest.raises(CacheStorageError) as exc:
        async for _ in stream:
            pass

    assert exc.value.request is request
    assert isinstance(
        exc.value.__cause__,
        sqlite3.OperationalError,
    )


@pytest.mark.parametrize("query_credentials", [{}, {"api_key": SECRET}])
async def test_credential_transport_preserves_original_request(query_credentials):
    """Test that private headers and query keys are attached to a separate request."""
    original = httpx.Request("GET", BASE_URL + "/entry")
    seen = []

    def respond(request):
        seen.append(request)
        return httpx.Response(200)

    transport = _AddCredentials(
        httpx.MockTransport(respond),
        {"x-api-key": SECRET},
        query_credentials,
        ("https", "example.test", None),
    )
    try:
        await transport.handle_async_request(original)
    finally:
        await transport.aclose()
    assert len(seen) == 1 and seen[0] is not original
    assert seen[0].headers["x-api-key"] == SECRET
    assert dict(seen[0].url.params) == query_credentials
    assert "x-api-key" not in original.headers
    assert not original.url.query


async def test_unclosed_client_gc(tmp_path, mock_origin, make_api):
    """Test that garbage-collecting an unclosed cached client frees the DB slot for a new TTL."""
    import gc

    db_path = str(tmp_path / "gc.db")
    origin = mock_origin.counting()
    factory_60 = AlwaysCachePolicy(
        database_path=db_path, default_ttl=60
    ).build_client_factory(next_transport=httpx.MockTransport(origin))
    leaked = make_api(client_factory=factory_60)
    assert await leaked._get_json("item") == {"call": 1}

    del leaked
    with pytest.warns(ResourceWarning, match="Unclosed cached client"):
        gc.collect()

    factory_120 = AlwaysCachePolicy(
        database_path=db_path, default_ttl=120
    ).build_client_factory(next_transport=httpx.MockTransport(origin))
    async with make_api(client_factory=factory_120) as api:
        assert await api._get_json("item") == {"call": 1}


async def test_cross_behaviors(tmp_path, mock_origin, make_api):
    """Test that awaiting a pending close started on another event loop uses thread-safe waiting."""
    import threading

    from reqadence.api.cache import _CLOSING_TASKS, _ClosingState

    db_path = str(tmp_path / "cross_loop.db")
    key = str((tmp_path / "cross_loop.db").resolve())
    gate = threading.Event()
    registered = threading.Event()

    def run_other_loop() -> None:
        async def fake_close() -> None:
            await asyncio.to_thread(gate.wait)

        async def main() -> None:
            task = asyncio.create_task(fake_close())
            done = threading.Event()
            _CLOSING_TASKS[key] = _ClosingState(task=task, done=done)
            registered.set()
            try:
                await task
            finally:
                done.set()
                _CLOSING_TASKS.pop(key, None)

        asyncio.run(main())

    thread = threading.Thread(target=run_other_loop)
    thread.start()
    try:
        assert registered.wait(timeout=5)
        origin = mock_origin.counting()
        factory = AlwaysCachePolicy(database_path=db_path).build_client_factory(
            next_transport=httpx.MockTransport(origin)
        )
        async with make_api(client_factory=factory) as api:
            call = asyncio.create_task(api._get_json("item"))
            await asyncio.sleep(0.05)
            assert not call.done()
            gate.set()
            assert await call == {"call": 1}
    finally:
        gate.set()
        thread.join(timeout=5)


async def test_shared_next_transport_closure(tmp_path, mock_origin, make_api):
    """Test that sharing a single next_transport instance across factory clients keeps it open until the last client closes."""

    class _TrackingTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.closed = False
            self.calls = 0

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            assert not self.closed
            self.calls += 1
            return httpx.Response(200, json={"call": self.calls})

        async def aclose(self) -> None:
            self.closed = True

    transport = _TrackingTransport()
    factory = AlwaysCachePolicy(
        database_path=str(tmp_path / "shared_t.db")
    ).build_client_factory(next_transport=transport)
    c1 = make_api(client_factory=factory)
    c2 = make_api(client_factory=factory)
    assert await c1._get_json("a") == {"call": 1}
    await c1.aclose()
    assert not transport.closed
    assert await c2._get_json("b") == {"call": 2}
    await c2.aclose()
    assert transport.closed
