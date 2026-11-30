# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Tests for caching policies and their integration with BaseAPI."""

import asyncio

import httpx
import pytest
from aiolimiter import AsyncLimiter
from hishel import FilterPolicy, SpecificationPolicy

from reqadence.api.base import APIResponseType, BaseAPI, ClientConfig
from reqadence.api.cache import AlwaysCachePolicy, CachePolicy, RFCCachePolicy
from reqadence.api.errors import PermanentAPIError

SECRET = "sk-test-0123456789"


def _counting_origin(counter: dict[str, int], headers: dict[str, str] | None = None):
    """Mock origin that returns a fresh response each time,
    counting how many times it was called. `headers` are added to every response."""

    def handler(_request: httpx.Request) -> httpx.Response:
        counter["n"] += 1
        return httpx.Response(200, json={"call": counter["n"]}, headers=headers)

    return handler


def test_classes_built():
    """Cache policy classes instantiate (except the ABC) and build the right hishel policies."""
    with pytest.raises(TypeError):
        CachePolicy()  # type: ignore[abstract]
    assert isinstance(RFCCachePolicy()._build_hishel_policy(), SpecificationPolicy)
    assert isinstance(AlwaysCachePolicy()._build_hishel_policy(), FilterPolicy)


async def test_build_client_factory(tmp_path):
    """Test that the client factory builds an AsyncClient with caching enabled."""
    factory = RFCCachePolicy(database_path=str(tmp_path / "c.db")).build_client_factory(
        next_transport=httpx.MockTransport(lambda r: httpx.Response(200))
    )
    client = factory(base_url="https://example.test")
    try:
        assert isinstance(client, httpx.AsyncClient)
    finally:
        await client.aclose()


async def test_always_policy_caches_repeat_get(tmp_path):
    """Test that AlwaysCachePolicy caches a second identical GET."""
    counter = {"n": 0}
    factory = AlwaysCachePolicy(
        database_path=str(tmp_path / "c.db")
    ).build_client_factory(
        next_transport=httpx.MockTransport(_counting_origin(counter))
    )
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        a = await api._get_json("entry/6OAV")
        b = await api._get_json("entry/6OAV")
    assert counter["n"] == 1
    assert a == b == {"call": 1}


async def test_rfc_policy_does_not_cache_without_headers(tmp_path):
    """Test that RFC 9111 caching does not cache a second identical GET if the response has no cache headers."""
    counter = {"n": 0}
    factory = RFCCachePolicy(database_path=str(tmp_path / "c.db")).build_client_factory(
        next_transport=httpx.MockTransport(_counting_origin(counter))
    )
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        await api._get_json("entry/6OAV")
        await api._get_json("entry/6OAV")
    assert counter["n"] == 2


async def test_always_policy_respects_ttl(tmp_path):
    """Test that AlwaysCachePolicy respects the TTL and expires cached responses after the specified time."""
    counter = {"n": 0}
    factory = AlwaysCachePolicy(
        default_ttl=1, database_path=str(tmp_path / "c.db")
    ).build_client_factory(
        next_transport=httpx.MockTransport(_counting_origin(counter))
    )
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
    factory = cls(database_path=str(tmp_path / "c.db")).build_client_factory(
        next_transport=httpx.MockTransport(
            _counting_origin(counter, {"cache-control": "max-age=60"})
        )
    )
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        await api._get_json("entry/6OAV")
        await api._get_json("entry/6OAV")
        assert counter["n"] == 1
        await api._post("search", json={"q": "a"})
        await api._post("search", json={"q": "b"})
    assert counter["n"] == 3


async def test_keys_protection(tmp_path):
    """Test that keys are not cached in the HTTP cache."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.headers.get("x-api-key")
        seen.append(key)
        return httpx.Response(
            200, json={"owner": "bill" if key == "sk-bill" else "bob"}
        )

    factory = AlwaysCachePolicy(
        database_path=str(tmp_path / "c.db")
    ).build_client_factory(next_transport=httpx.MockTransport(handler))
    bill = BaseAPI(
        "https://example.test",
        config=ClientConfig(headers={"X-Api-Key": "sk-bill"}),
        client_factory=factory,
    )
    bob = BaseAPI(
        "https://example.test",
        config=ClientConfig(headers={"X-Api-Key": "sk-bob"}),
        client_factory=factory,
    )
    async with bill, bob:
        for _ in range(2):
            assert await bill._get_json("me") == {"owner": "bill"}
            assert await bob._get_json("me") == {"owner": "bob"}
    assert seen == ["sk-bill", "sk-bob"]
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files and not any(
        b"sk-bill" in p.read_bytes() or b"sk-bob" in p.read_bytes() for p in files
    )


async def test_cached_results(tmp_path):
    """Test that API keys are not sent to another host when a redirect occurs."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "example.test":
            return httpx.Response(302, headers={"location": "https://other.test/end"})
        seen.update(request.headers)
        return httpx.Response(200, json={})

    factory = AlwaysCachePolicy(
        database_path=str(tmp_path / "c.db")
    ).build_client_factory(next_transport=httpx.MockTransport(handler))
    config = ClientConfig(headers={"X-Api-Key": SECRET})
    async with BaseAPI(
        "https://example.test", config=config, client_factory=factory
    ) as api:
        await api._get_json("start")
    assert seen, "redirect was not followed"
    assert "x-api-key" not in seen


async def test_multiple_clients_share_cache(tmp_path):
    """Test that multiple clients share the same cache."""
    counter = {"n": 0}
    factory = AlwaysCachePolicy(
        database_path=str(tmp_path / "c.db")
    ).build_client_factory(
        next_transport=httpx.MockTransport(_counting_origin(counter))
    )
    first = BaseAPI(
        "https://example.test",
        client_factory=factory,
        rate_limiter=AsyncLimiter(10_000, 1),
    )
    second = BaseAPI(
        "https://example.test",
        client_factory=factory,
        rate_limiter=AsyncLimiter(10_000, 1),
    )
    await asyncio.gather(
        *(first._get_json(f"a/{i}") for i in range(25)),
        *(second._get_json(f"b/{i}") for i in range(25)),
    )
    await asyncio.gather(
        *(first._get_json(f"b/{i}") for i in range(25))
    )  # written by `second`
    assert counter["n"] == 50
    await first.aclose()
    async with second:
        assert await second._get_json("c/1") == {"call": 51}


async def test_timeout_survives_the_cache(tmp_path):
    """Test that the timeout setting is preserved after a miss."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["timeout"] = request.extensions.get("timeout")
        return httpx.Response(200, json={})

    factory = AlwaysCachePolicy(
        database_path=str(tmp_path / "c.db")
    ).build_client_factory(next_transport=httpx.MockTransport(handler))
    config = ClientConfig(timeout=12.0)
    async with BaseAPI(
        "https://example.test", config=config, client_factory=factory
    ) as api:
        await api._get_json("entry/6OAV")
    assert seen["timeout"] is not None and seen["timeout"]["read"] == 12.0


async def test_error_responses_caching(tmp_path, sleep_recorder):
    """Test that error responses are handled correctly when caching is enabled."""
    counter = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        counter["n"] += 1
        if request.url.path == "/flaky" and counter["n"] == 1:
            return httpx.Response(503)
        if request.url.path == "/missing":
            return httpx.Response(404)
        return httpx.Response(200, json={"ok": True})

    factory = AlwaysCachePolicy(
        database_path=str(tmp_path / "c.db")
    ).build_client_factory(next_transport=httpx.MockTransport(handler))
    async with BaseAPI(
        "https://example.test", client_factory=factory, sleep=sleep_recorder
    ) as api:
        assert await api._get_json("flaky") == {"ok": True}
        for _ in range(2):
            with pytest.raises(PermanentAPIError):
                await api._get_json("missing")
    assert counter["n"] == 4


async def test_concurrent_queries_caching(tmp_path):
    """Test that concurrent queries for different parameters are cached independently."""
    counter = {"n": 0}
    factory = AlwaysCachePolicy(
        database_path=str(tmp_path / "c.db")
    ).build_client_factory(
        next_transport=httpx.MockTransport(_counting_origin(counter))
    )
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


async def test_caching_format_behavior(tmp_path):
    """Test that a client that requests JSON and one that requests XML each is cached separately."""
    counter = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        counter["n"] += 1
        if request.url.path.endswith("/XML"):
            return httpx.Response(200, content=b"<CID>2244</CID>")
        return httpx.Response(200, json={"CID": 2244})

    factory = AlwaysCachePolicy(
        database_path=str(tmp_path / "c.db")
    ).build_client_factory(next_transport=httpx.MockTransport(handler))
    async with BaseAPI("https://example.test", client_factory=factory) as api:
        for _ in range(2):  # the second round comes from the cache
            assert await api._get_json("compound/cid/2244/JSON") == {"CID": 2244}
            root = await api._get_xml("compound/cid/2244/XML")
            assert root is not None and root.text == "2244"
    assert counter["n"] == 2


async def test_credentials_need_base_url(tmp_path):
    """Test that a cached client that sends credential headers raises an error if no base_url is provided."""
    factory = AlwaysCachePolicy(
        database_path=str(tmp_path / "c.db")
    ).build_client_factory(
        next_transport=httpx.MockTransport(lambda r: httpx.Response(200))
    )
    with pytest.raises(ValueError, match="base_url"):
        factory(headers={"x-api-key": SECRET})
