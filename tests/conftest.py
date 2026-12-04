# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Shared pytest fixtures and HTTP test utilities."""

import os
import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Self

import httpx
import pytest
from aiolimiter import AsyncLimiter
from loguru import logger

from reqadence import enable_logging
from reqadence.api.base import BaseAPI, ClientConfig
from reqadence.api.retry import RetryPolicy

TEST_DIR = os.path.dirname(__file__)
BASE_URL = "https://example.test"


@pytest.fixture(scope="session", autouse=True)
def turn_on_logging():
    enable_logging(10)


@pytest.fixture
def sleep_recorder():
    """An async ``sleep`` function that records the delays it was called with."""

    class _Recorder:
        def __init__(self) -> None:
            self.calls: list[float] = []

        async def __call__(self, delay: float) -> None:
            self.calls.append(delay)

    return _Recorder()


@pytest.fixture
def log_lines():
    """Every log line reqadence writes during the test, at any level."""
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level=0)
    try:
        yield lines
    finally:
        logger.remove(sink)


type Result = httpx.Response | Awaitable[httpx.Response]
type Responder = Callable[[int, httpx.Request], Result]
type Handler = Callable[[httpx.Request], Result]
type Reply = httpx.Response | type[httpx.RequestError]


class _MockOrigin:
    """Record each network attempt and provide a response for it."""

    def __init__(self, respond: Responder) -> None:
        self.requests: list[httpx.Request] = []
        self._respond = respond

    @property
    def calls(self) -> int:
        return len(self.requests)

    def __call__(self, request: httpx.Request) -> Result:
        self.requests.append(request)
        return self._respond(self.calls, request)

    @staticmethod
    def _resolve(reply: Reply, request: httpx.Request) -> httpx.Response:
        if isinstance(reply, httpx.Response):
            return reply
        raise reply("simulated transport failure", request=request)

    @classmethod
    def reply(cls, status: int = 200, **kwargs: Any) -> Self:
        """Return a fresh response with the same content on every request."""
        return cls(lambda n, r: httpx.Response(status, **kwargs))

    @classmethod
    def counting(cls, headers: dict[str, str] | None = None) -> Self:
        """Return the network call number in a JSON response."""
        return cls(lambda n, r: httpx.Response(200, json={"call": n}, headers=headers))

    @classmethod
    def sequence(cls, *replies: Reply) -> Self:
        """Consume responses or exceptions in order; reject unexpected requests."""

        def respond(n: int, request: httpx.Request) -> httpx.Response:
            assert n <= len(replies), (
                f"Unexpected origin request #{n}: {request.method} {request.url}"
            )
            return cls._resolve(replies[n - 1], request)

        return cls(respond)

    @classmethod
    def routes(
        cls,
        replies: Mapping[str, Reply],
        *,
        key: Callable[[httpx.Request], str] = lambda r: r.url.path,
    ) -> Self:
        """Select a reply by path or another request attribute.

        Response templates must have buffered, uncompressed bodies. Use sequence()
        for one-shot or compressed responses, or a custom responder for dynamic data.
        """

        def respond(n: int, request: httpx.Request) -> httpx.Response:
            route = key(request)
            assert route in replies, (
                f"Unexpected origin route {route!r}: {request.method} {request.url}"
            )
            reply = cls._resolve(replies[route], request)
            return httpx.Response(
                reply.status_code, content=reply.content, headers=reply.headers
            )

        return cls(respond)

    @classmethod
    def fail_then_succeed(
        cls,
        fail_times: int,
        status: int | type[httpx.RequestError] = 429,
        *,
        headers: dict[str, str] | None = None,
    ) -> Self:
        """Fail a fixed number of times, then return successful JSON."""

        def respond(n: int, request: httpx.Request) -> httpx.Response:
            if n <= fail_times:
                if isinstance(status, int):
                    return httpx.Response(status, headers=headers)
                return cls._resolve(status, request)
            return httpx.Response(200, json={"ok": True})

        return cls(respond)


class _CountingLimiter(AsyncLimiter):
    """Count acquisitions without meaningfully throttling the tests."""

    def __init__(self) -> None:
        super().__init__(10_000, 1)
        self.taken = 0

    async def acquire(self, amount: float = 1) -> None:
        self.taken += 1
        await super().acquire(amount)


def _mock_factory(handler: Handler) -> Callable[..., httpx.AsyncClient]:
    """Create an HTTPX client factory backed by a mock transport."""

    def factory(**kwargs: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), **kwargs)

    return factory


def _cache_factory(tmp_path: Path, handler: Handler, policy=None, **options: Any):
    """Use a real cache policy and a test-local database with a mocked origin."""
    from reqadence.api.cache import AlwaysCachePolicy

    policy = AlwaysCachePolicy if policy is None else policy
    return policy(database_path=str(tmp_path / "c.db"), **options).build_client_factory(
        next_transport=httpx.MockTransport(handler)
    )


def _make_api(
    handler: Handler | None = None,
    *,
    base_url: str = BASE_URL,
    config: ClientConfig | None = None,
    client_factory: Callable[..., httpx.AsyncClient] | None = None,
    sleep=None,
    rate_limiter: AsyncLimiter | None = None,
) -> BaseAPI:
    """Build a client; keep real defaults unless a test explicitly overrides them."""
    if handler is not None and client_factory is not None:
        raise ValueError("Pass either a handler or a client factory, not both")
    if client_factory is None:
        client_factory = _mock_factory(
            handler if handler is not None else _MockOrigin.reply()
        )
    extra = {"sleep": sleep} if sleep is not None else {}
    return BaseAPI(
        base_url,
        config=config,
        client_factory=client_factory,
        rate_limiter=rate_limiter,
        **extra,
    )


def _retrying_api(handler: Handler, sleep, **retry_overrides: Any) -> BaseAPI:
    """Build a client with deterministic jitter and a recorded retry sleep."""
    config = ClientConfig(
        retry_policy=RetryPolicy(random_gen=random.Random(0), **retry_overrides)
    )
    return _make_api(handler, config=config, sleep=sleep)


def _assert_secrets_not_cached(tmp_path: Path, secrets: Sequence[str]) -> None:
    """Check all cache files for the supplied synthetic secrets."""
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files
    for path in files:
        contents = path.read_bytes()
        assert all(secret.encode() not in contents for secret in secrets)


def _cached_api(
    tmp_path: Path,
    origin: Handler,
    policy=None,
    *,
    cache_options: Mapping[str, Any] | None = None,
    **client_options: Any,
) -> BaseAPI:
    """Build one cached client; use _cache_factory for multi-client tests."""
    factory = _cache_factory(tmp_path, origin, policy, **(cache_options or {}))
    return _make_api(client_factory=factory, **client_options)


@pytest.fixture
def mock_origin():
    """Factory for fixed, scripted or request-dependent mock responses."""
    return _MockOrigin


@pytest.fixture
def counting_limiter():
    """A fresh limiter that records acquisitions for each test."""
    return _CountingLimiter()


@pytest.fixture
def mock_factory():
    """Build an HTTPX client factory around a mock origin."""
    return _mock_factory


@pytest.fixture
def make_api():
    """Build an API client without overriding production defaults."""
    return _make_api


@pytest.fixture
def retrying_api(sleep_recorder):
    """Build a client with deterministic jitter and recorded retry delays."""
    return partial(_retrying_api, sleep=sleep_recorder)


@pytest.fixture
def cache_factory(tmp_path):
    """Build a cache factory using the test's isolated database."""
    return partial(_cache_factory, tmp_path)


@pytest.fixture
def cached_api(tmp_path):
    """Build a cached client using the test's isolated database."""
    return partial(_cached_api, tmp_path)


@pytest.fixture
def assert_secrets_not_cached(tmp_path):
    """Check the test's cache files for synthetic credentials."""
    return partial(_assert_secrets_not_cached, tmp_path)
