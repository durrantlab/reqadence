# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Tests for caching policies and their integration with BaseAPI."""

import asyncio
import gzip
import sqlite3
from collections.abc import Callable, Mapping, Sequence

import httpx
import pytest
from aiolimiter import AsyncLimiter
from hishel import AsyncSqliteStorage, FilterPolicy, SpecificationPolicy
from hishel.httpx import AsyncCacheTransport

import reqadence.api.parsing as parsing_module
from reqadence.api.base import APIResponseType, BaseAPI, ClientConfig, gather_settled
from reqadence.api.cache import AlwaysCachePolicy, CachePolicy, RFCCachePolicy
from reqadence.api.errors import (
    PermanentAPIError,
    ResponseParseError,
    TransientAPIError,
)

SECRET = "sk-test-0123456789"


def _cache_factory(tmp_path, handler, policy=AlwaysCachePolicy, **options):
    """Build a cached client factory using the test's isolated SQLite database."""
    return policy(database_path=str(tmp_path / "c.db"), **options).build_client_factory(
        next_transport=httpx.MockTransport(handler)
    )


def _counting_origin(
    counter: dict[str, int], headers: dict[str, str] | None = None
) -> Callable[[httpx.Request], httpx.Response]:
    """Mock origin that returns a fresh response each time,
    counting how many times it was called. `headers` are added to every response."""

    def handler(_request: httpx.Request) -> httpx.Response:
        counter["n"] += 1
        return httpx.Response(200, json={"call": counter["n"]}, headers=headers)

    return handler


def _sequence_origin(
    counter: dict[str, int],
    responses: Sequence[httpx.Response],
    *,
    requests: list[httpx.Request] | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    """Return each response once and optionally record requests; reject extra calls."""

    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        index = counter["n"]
        counter["n"] += 1
        assert index < len(responses), (
            f"Unexpected origin request #{index + 1}: {request.method} {request.url}"
        )
        return responses[index]

    return handler


def _routing_origin(
    requests: list[httpx.Request],
    responses: Mapping[str, httpx.Response],
    key: Callable[[httpx.Request], str],
) -> Callable[[httpx.Request], httpx.Response]:
    """Record requests and return a response selected by a request attribute."""

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        route = key(request)
        assert route in responses, (
            f"Unexpected origin route {route!r}: {request.method} {request.url}"
        )
        # Return a fresh response, even if the same route is requested again.
        response = responses[route]
        return httpx.Response(
            response.status_code, content=response.content, headers=response.headers
        )

    return handler


def test_classes_built():
    """Cache policy classes instantiate (except the ABC) and build the right hishel policies."""
    with pytest.raises(TypeError):
        CachePolicy()  # type: ignore[abstract]
    assert isinstance(RFCCachePolicy()._build_hishel_policy(), SpecificationPolicy)
    assert isinstance(AlwaysCachePolicy()._build_hishel_policy(), FilterPolicy)


async def test_build_client_factory(tmp_path):
    """Test that the client factory builds an AsyncClient with caching enabled."""
    factory = _cache_factory(
        tmp_path,
        _sequence_origin({"n": 0}, [httpx.Response(200)]),
        RFCCachePolicy,
    )
    client = factory(base_url="https://example.test")
    try:
        assert isinstance(client, httpx.AsyncClient)
        assert isinstance(client._transport._inner, AsyncCacheTransport)
    finally:
        await client.aclose()


async def test_always_policy_caches_repeat_get(tmp_path):
    """Test that AlwaysCachePolicy caches a second identical GET."""
    counter = {"n": 0}
    factory = _cache_factory(tmp_path, _counting_origin(counter))
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        a = await api._get_json("entry/6OAV")
        b = await api._get_json("entry/6OAV")
    assert counter["n"] == 1
    assert a == b == {"call": 1}


async def test_rfc_policy_does_not_cache_without_headers(tmp_path):
    """Test that RFC 9111 caching does not cache a second identical GET if the response has no cache headers."""
    counter = {"n": 0}
    factory = _cache_factory(tmp_path, _counting_origin(counter), RFCCachePolicy)
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        await api._get_json("entry/6OAV")
        await api._get_json("entry/6OAV")
    assert counter["n"] == 2


async def test_rfc_policy_revalidates_stale_entry(tmp_path):
    """Test that RFCCachePolicy revalidates a stale entry with its ETag and, on a 304,
    serves the stored body, which the client then parses."""
    requests: list[httpx.Request] = []
    counter = {"n": 0}
    headers = {"cache-control": "max-age=0", "etag": '"v1"'}
    responses = [
        httpx.Response(200, json={"id": "6OAV"}, headers=headers),
        httpx.Response(304, headers=headers),
    ]
    factory = _cache_factory(
        tmp_path,
        _sequence_origin(counter, responses, requests=requests),
        RFCCachePolicy,
    )
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        assert await api._get_json("entry/6OAV") == {"id": "6OAV"}
        assert await api._get_json("entry/6OAV") == {"id": "6OAV"}  # the stored body
    assert counter["n"] == 2
    assert requests[1].headers.get("if-none-match") == '"v1"'


async def test_always_policy_respects_ttl(tmp_path):
    """Test that AlwaysCachePolicy respects the TTL and expires cached responses after the specified time."""
    counter = {"n": 0}
    factory = _cache_factory(tmp_path, _counting_origin(counter), default_ttl=1)
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        await api._get_json("entry/6OAV")
        assert counter["n"] == 1
        await asyncio.sleep(1.5)
        await api._get_json("entry/6OAV")
    assert counter["n"] == 2


@pytest.mark.parametrize("cls", [RFCCachePolicy, AlwaysCachePolicy])
async def test_method_caching(cls, tmp_path):
    """Test that GETs are cached but POSTs are not, for both cache policies."""
    counter = {"n": 0}
    factory = _cache_factory(
        tmp_path,
        _counting_origin(counter, {"cache-control": "max-age=60"}),
        cls,
    )
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        await api._get_json("entry/6OAV")
        await api._get_json("entry/6OAV")
        assert counter["n"] == 1
        await api._post("search", json={"q": "a"})
        await api._post("search", json={"q": "b"})
    assert counter["n"] == 3


@pytest.mark.parametrize(
    "header, credentials, owners",
    [
        ("X-Api-Key", ("sk-bill", "sk-bob"), ("bill", "bob")),
        ("X-Tenant", ("tid-acme-7f3a", "tid-globex-91c2"), ("acme", "globex")),
    ],
    ids=["api-key", "custom-tenant"],
)
async def test_private_headers_partition_cache_without_persisting_secrets(
    tmp_path, header, credentials, owners
):
    requests = []
    responses = {
        credential: httpx.Response(200, json={"owner": owner})
        for credential, owner in zip(credentials, owners, strict=True)
    }
    factory = _cache_factory(
        tmp_path,
        _routing_origin(requests, responses, lambda r: r.headers[header]),
    )
    first, second = [
        BaseAPI(
            "https://example.test",
            config=ClientConfig(headers={header: value}),
            client_factory=factory,
        )
        for value in credentials
    ]
    async with first, second:
        for _ in range(2):
            assert await first._get_json("me") == {"owner": owners[0]}
            assert await second._get_json("me") == {"owner": owners[1]}
    assert [r.headers.get(header) for r in requests] == list(credentials)
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files
    for path in files:
        contents = path.read_bytes()
        assert all(value.encode() not in contents for value in credentials)


@pytest.mark.parametrize("header", ["X-Api-Key", "X-Tenant"])
async def test_redirect_does_not_forward_credentials(tmp_path, header):
    """A redirect to another origin must not forward configured private headers."""
    requests: list[httpx.Request] = []
    responses = {
        "example.test": httpx.Response(
            302, headers={"location": "https://other.test/end"}
        ),
        "other.test": httpx.Response(200, json={}),
    }

    factory = _cache_factory(
        tmp_path,
        _routing_origin(requests, responses, lambda r: r.url.host),
    )
    config = ClientConfig(headers={header: SECRET})
    async with BaseAPI(
        "https://example.test", config=config, client_factory=factory
    ) as api:
        await api._get_json("start")
    assert [r.url.host for r in requests] == ["example.test", "other.test"]
    assert requests[0].headers.get(header) == SECRET
    assert header not in requests[-1].headers


@pytest.mark.parametrize(
    "same_factory", [True, False], ids=["one-factory", "two-factories"]
)
async def test_multiple_clients_share_cache(tmp_path, sleep_recorder, same_factory):
    """Test that clients on one cache file share it without lock errors (nothing is
    retried), whether they come from one factory or two, and that closing one client
    leaves the other's cache working."""
    counter = {"n": 0}

    def make_factory() -> Callable[..., httpx.AsyncClient]:
        return _cache_factory(tmp_path, _counting_origin(counter))

    first_factory = make_factory()
    second_factory = first_factory if same_factory else make_factory()
    first = BaseAPI(
        "https://example.test",
        client_factory=first_factory,
        rate_limiter=AsyncLimiter(10_000, 1),
        sleep=sleep_recorder,
    )
    second = BaseAPI(
        "https://example.test",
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
        assert counter["n"] == 50
        await first.aclose()  # closing one client must not break the other's cache
        assert await second._get_json("c/1") == {"call": 51}
    assert sleep_recorder.calls == []  # no lock errors, so nothing was retried


async def test_storage_error_keeps_the_batch(tmp_path, monkeypatch, sleep_recorder):
    """Test that a cache storage error becomes a TransientAPIError, so gather_settled
    keeps every call's result instead of losing the batch."""

    async def locked(self, *args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(AsyncSqliteStorage, "get_entries", locked)
    counter = {"n": 0}
    factory = _cache_factory(tmp_path, _counting_origin(counter))
    async with BaseAPI(
        "https://example.test", client_factory=factory, sleep=sleep_recorder
    ) as api:
        results = await gather_settled(api._get_json("a"), api._get_json("b"))
    assert len(results) == 2
    assert all(isinstance(r, TransientAPIError) for r in results)
    assert counter["n"] == 0  # the lookup failed each time, before the network


async def test_storage_error_is_retried(tmp_path, monkeypatch, sleep_recorder):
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
    counter = {"n": 0}
    factory = _cache_factory(tmp_path, _counting_origin(counter))
    async with BaseAPI(
        "https://example.test", client_factory=factory, sleep=sleep_recorder
    ) as api:
        assert await api._get_json("entry/6OAV") == {"call": 1}
    assert len(sleep_recorder.calls) == 1  # one retry
    assert counter["n"] == 1


async def test_timeout_survives_the_cache(tmp_path):
    """The configured timeout reaches the upstream transport on a cache miss."""
    requests: list[httpx.Request] = []
    counter = {"n": 0}
    responses = [httpx.Response(200, json={})]

    factory = _cache_factory(
        tmp_path,
        _sequence_origin(counter, responses, requests=requests),
    )
    config = ClientConfig(timeout=12.0)
    async with BaseAPI(
        "https://example.test", config=config, client_factory=factory
    ) as api:
        await api._get_json("entry/6OAV")
    assert len(requests) == 1
    timeout = requests[0].extensions.get("timeout")
    assert timeout is not None and timeout["read"] == 12.0


async def test_transient_error_not_cached(tmp_path, sleep_recorder):
    """A 503 must be retried and only the recovered 200 must be cached."""
    counter = {"n": 0}
    responses = [
        httpx.Response(503),
        httpx.Response(200, json={"ok": True}),
    ]
    factory = _cache_factory(tmp_path, _sequence_origin(counter, responses))
    async with BaseAPI(
        "https://example.test", client_factory=factory, sleep=sleep_recorder
    ) as api:
        assert await api._get_json("flaky") == {"ok": True}
        assert counter["n"] == 2
        assert await api._get_json("flaky") == {"ok": True}
        assert counter["n"] == 2


@pytest.mark.parametrize("cache_404", [False, True], ids=["default", "explicit-404"])
async def test_permanent_error_caching_policy(tmp_path, cache_404):
    """A 404 always raises; only an explicitly cacheable 404 is reused."""
    counter = {"n": 0}
    responses = [httpx.Response(404) for _ in range(1 if cache_404 else 2)]
    options = {"cacheable_status_codes": frozenset({200, 404})} if cache_404 else {}
    factory = _cache_factory(tmp_path, _sequence_origin(counter, responses), **options)
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        for attempt in (1, 2):
            with pytest.raises(PermanentAPIError) as exc:
                await api._get_json("missing")
            assert exc.value.status_code == 404
            assert counter["n"] == (1 if cache_404 else attempt)


async def test_concurrent_queries_caching(tmp_path):
    """Test that concurrent queries for different parameters are cached independently."""
    counter = {"n": 0}
    factory = _cache_factory(tmp_path, _counting_origin(counter))
    async with BaseAPI(
        "https://example.test",
        client_factory=factory,
        rate_limiter=AsyncLimiter(10_000, 1),
    ) as api:
        first = await asyncio.gather(
            *(api._get_json("search", params={"q": i}) for i in range(50))
        )
        again = await asyncio.gather(
            *(api._get_json("search", params={"q": i}) for i in range(50))
        )
    assert counter["n"] == 50
    assert again == first and len({r["call"] for r in first}) == 50


async def test_mixed_format_endpoints(tmp_path):
    """Preserve support for JSON and XML at different URLs on one client."""
    requests: list[httpx.Request] = []
    responses = {
        "/compound/cid/2244/JSON": httpx.Response(200, json={"CID": 2244}),
        "/compound/cid/2244/XML": httpx.Response(
            200,
            content=b"<CID>2244</CID>",
            headers={"content-type": "application/xml"},
        ),
    }

    factory = _cache_factory(
        tmp_path,
        _routing_origin(requests, responses, lambda r: r.url.path),
    )
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        for _ in range(2):  # the second round comes from the cache
            assert await api._get_json("compound/cid/2244/JSON") == {"CID": 2244}
            root = await api._get_xml("compound/cid/2244/XML")
            assert root is not None and root.text == "2244"
    assert len(requests) == 2


@pytest.mark.parametrize("cls", [AlwaysCachePolicy, RFCCachePolicy])
async def test_caching_format_behavior(cls, tmp_path):
    """Different Accept headers must isolate cache entries for the same URL."""
    requests: list[httpx.Request] = []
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

    factory = _cache_factory(
        tmp_path,
        _routing_origin(requests, responses, lambda r: r.headers["accept"]),
        cls,
    )
    json_api = BaseAPI(
        "https://example.test",
        config=ClientConfig(response_format=APIResponseType.JSON),
        client_factory=factory,
    )
    xml_api = BaseAPI(
        "https://example.test",
        config=ClientConfig(response_format=APIResponseType.XML),
        client_factory=factory,
    )
    async with json_api, xml_api:
        for _ in range(2):
            assert await json_api._get_json(endpoint) == {"CID": 2244}
            root = await xml_api._get_xml(endpoint)
            assert root is not None
            assert root.tag == "CID" and root.text == "2244"
            assert [r.headers["accept"] for r in requests] == [json_accept, xml_accept]
            assert all(r.url.path == f"/{endpoint}" for r in requests)


@pytest.mark.parametrize("header", ["x-api-key", "X-Tenant"])
async def test_credentials_need_base_url(tmp_path, header):
    """Test that a cached client that sends private headers raises an error if no base_url is provided."""
    factory = _cache_factory(
        tmp_path,
        _sequence_origin({"n": 0}, [httpx.Response(200)]),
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
    cls, tmp_path, parse, body, content_type, response_format
):
    """Reject unusable data, recover on the next request, then cache the valid body."""
    counter = {"n": 0}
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
    factory = _cache_factory(tmp_path, _sequence_origin(counter, responses), cls)
    config = ClientConfig(response_format=APIResponseType(response_format))
    async with BaseAPI(
        "https://example.test", config=config, client_factory=factory
    ) as api:
        get = api._get_json if parse == "json" else api._get_xml
        with pytest.raises(ResponseParseError):
            await get("entry/6OAV")
        assert counter["n"] == 1
        for _ in range(2):
            result = await get("entry/6OAV")
            if parse == "json":
                assert result == {"id": "6OAV"}
            else:
                assert result is not None
                assert result.tag == "record" and result.findtext("id") == "6OAV"
            assert counter["n"] == 2


async def test_raw_get_of_an_html_page_is_cached(tmp_path):
    """An HTML page fetched on purpose with _get isn't judged: it's cached as usual."""
    counter = {"n": 0}
    responses = [
        httpx.Response(
            200,
            content=b"<html><body>Docs</body></html>",
            headers={"content-type": "text/html"},
        )
    ]
    factory = _cache_factory(tmp_path, _sequence_origin(counter, responses))
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        for _ in range(2):  # the second call comes from the cache
            resp = await api._get("docs")
            assert resp.text == "<html><body>Docs</body></html>"
            assert "x-reqadence-unusable" not in resp.headers
    assert counter["n"] == 1


async def test_post_response_is_not_touched(tmp_path):
    """POST responses can't be cached, so they're passed on exactly as received."""
    counter = {"n": 0}
    responses = [
        httpx.Response(
            200, content=b'{"id":', headers={"content-type": "application/json"}
        )
    ]

    factory = _cache_factory(tmp_path, _sequence_origin(counter, responses))
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        resp = await api._post("search", json={"q": "a"})
    assert resp.content == b'{"id":' and "x-reqadence-unusable" not in resp.headers


async def test_compressed_body_is_stored_decoded(tmp_path):
    """Test that a gzip body is checked, stored decoded without its encoding and digest
    headers, and replayed from the cache."""
    counter = {"n": 0}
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
    factory = _cache_factory(tmp_path, _sequence_origin(counter, responses))
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        for _ in range(2):  # a miss, then a hit replayed from the cache
            with parsing_module.expecting("json", "strict"):  # as _get_json does
                resp = await api._get("entry/6OAV")
            assert resp.json() == {"id": "6OAV"}
            for name in ("content-encoding", "content-md5", "content-digest"):
                assert name not in resp.headers
        assert await api._get_json("entry/6OAV") == {"id": "6OAV"}
    assert counter["n"] == 1


async def test_parse_counts(tmp_path, monkeypatch):
    """A miss is parsed twice (the cache layer's check, then the client); a hit once.
    The cache layer never parses on a hit."""
    calls = []
    real_parse = parsing_module.parse_body

    def counting_parse(*args):
        calls.append(args[0])
        return real_parse(*args)

    monkeypatch.setattr(parsing_module, "parse_body", counting_parse)
    counter = {"n": 0}
    factory = _cache_factory(tmp_path, _counting_origin(counter))
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        assert await api._get_json("entry/6OAV") == {"call": 1}  # miss
        assert calls == ["json", "json"]
        assert await api._get_json("entry/6OAV") == {"call": 1}  # hit
        assert calls == ["json", "json", "json"]
    assert counter["n"] == 1


async def test_repaired_body_is_cached_for_replace_clients(tmp_path):
    """With decode_errors="replace" the cache uses the same setting, so a body it
    can repair is cached instead of being fetched again on every call."""
    counter = {"n": 0}
    responses = [
        httpx.Response(
            200,
            content=b'{"name": "M\xfcller"}',
            headers={"content-type": "application/json"},
        )
    ]

    factory = _cache_factory(tmp_path, _sequence_origin(counter, responses))
    config = ClientConfig(decode_errors="replace")
    async with BaseAPI(
        "https://example.test", config=config, client_factory=factory
    ) as api:
        for _ in range(2):
            assert await api._get_json("entry/6OAV") == {"name": "M\ufffdller"}
    assert counter["n"] == 1
