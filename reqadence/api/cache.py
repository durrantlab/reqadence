# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence


"""
Implementation for HTTP response caching policies allowing for flexible caching
strategies in API clients.
"""

import hashlib
import json
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, override

import httpx
from hishel import (
    AsyncSqliteStorage,
    BaseFilter,
    CacheOptions,
    FilterPolicy,
    Request,
    Response,
    SpecificationPolicy,
)
from hishel.httpx import AsyncCacheTransport

from reqadence.api.base import CREDENTIAL_HEADERS


class _RestoreTimeout(httpx.AsyncBaseTransport):
    """Ensure the client timeout attached to requests."""

    def __init__(self, inner: httpx.AsyncBaseTransport, timeout: httpx.Timeout) -> None:
        self._inner: httpx.AsyncBaseTransport = inner
        self._timeout: dict[str, float | None] = timeout.as_dict()

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        _ = request.extensions.setdefault("timeout", dict(self._timeout))
        return await self._inner.handle_async_request(request)

    @override
    async def aclose(self) -> None:
        await self._inner.aclose()


class _AddCredentials(httpx.AsyncBaseTransport):
    """Attach the client's credential headers to outgoing requests only for the specified origin."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        credentials: dict[str, str],
        origin: tuple[str, str, int | None],
    ) -> None:
        """Initialize the transport with the underlying transport, credentials, and origin."""
        self._inner: httpx.AsyncBaseTransport = inner
        self._credentials: dict[str, str] = credentials
        self._origin: tuple[str, str, int | None] = origin

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Attach credential headers to the request if it's going to the correct origin."""
        url = request.url
        if (url.scheme, url.host, url.port) == self._origin:
            request.headers.update(self._credentials)
        return await self._inner.handle_async_request(request)

    @override
    async def aclose(self) -> None:
        """Close the underlying transport."""
        await self._inner.aclose()


@dataclass(slots=True, frozen=True)
class CachePolicy(ABC):
    """Configuration for HTTP response caching."""

    default_ttl: int | None = 3600
    """Default time-to-live (TTL) in seconds for cached responses. 
        Default is 3600 sec (i.e., 1 hr)"""

    database_path: str = ".cache/hishel/hishel_cache.db"
    """Path to the SQLite database file used for caching.
    Default is .cache/hishel/hishel_cache.db. Clients that send credential headers,
    or different Accept headers, use their own file beside it."""

    @abstractmethod
    def _build_hishel_policy(self) -> SpecificationPolicy | FilterPolicy:
        """Return the hishel policy object for this strategy."""
        raise NotImplementedError()

    def build_client_factory(
        self, next_transport: httpx.AsyncBaseTransport | None = None
    ) -> Callable[..., httpx.AsyncClient]:
        """Build the caching transport for the API client.

        Args:
            next_transport: The underlying transport to use for cache misses.
                If None, defaults to `httpx.AsyncHTTPTransport()`.

        Returns:
            A factory accepting the same keyword arguments as `httpx.AsyncClient`
                but with caching enabled according to the specified `CachePolicy`.
        """

        cache_policy = self._build_hishel_policy()

        def factory(**kwargs: Any) -> httpx.AsyncClient:  # pyright: ignore[reportAny, reportExplicitAny]
            upstream = next_transport or httpx.AsyncHTTPTransport()
            headers = httpx.Headers(kwargs.pop("headers", None))  # pyright: ignore[reportAny]
            credentials = {n: headers[n] for n in CREDENTIAL_HEADERS if n in headers}
            for name in credentials:
                del headers[name]
            database_path = self.database_path
            variant = sorted(credentials.items())
            accept = headers.get("accept", "")
            if accept not in ("", "application/json"):
                variant.append(("accept", accept))
            if variant:
                digest = hashlib.sha256(json.dumps(variant).encode()).hexdigest()[:16]
                root, ext = os.path.splitext(self.database_path)
                database_path = f"{root}.{digest}{ext}"
            if credentials:
                base = httpx.URL(kwargs.get("base_url") or "")  # pyright: ignore[reportAny]
                if not base.host:
                    raise ValueError(
                        "A cached client with credential headers needs a base_url thus credentials are only sent to that host."
                    )
                upstream = _AddCredentials(
                    upstream, credentials, (base.scheme, base.host, base.port)
                )

            storage = AsyncSqliteStorage(
                database_path=database_path,
                default_ttl=self.default_ttl,
            )
            transport = AsyncCacheTransport(
                next_transport=_RestoreTimeout(
                    upstream,
                    httpx.Timeout(kwargs.get("timeout", httpx.Timeout(5.0))),  # pyright: ignore[reportAny]
                ),
                storage=storage,
                policy=cache_policy,
            )

            return httpx.AsyncClient(transport=transport, headers=headers, **kwargs)  # pyright: ignore[reportAny]

        return factory


@dataclass(slots=True, frozen=True)
class RFCCachePolicy(CachePolicy):
    """RFC 9111 caching where it follows the response's cache headers.
    Caches nothing when the server sends no cache headers.

    Use for APIs that send proper cache headers.
    """

    @override
    def _build_hishel_policy(self) -> SpecificationPolicy:

        return SpecificationPolicy(
            cache_options=CacheOptions(supported_methods=["GET"])
        )


@dataclass(slots=True, frozen=True)
class AlwaysCachePolicy(CachePolicy):
    """Force-cache by method & status, ignoring cache headers."""

    cacheable_status_codes: frozenset[int] = frozenset({200})

    @override
    def _build_hishel_policy(self) -> FilterPolicy:

        codes = frozenset(self.cacheable_status_codes)

        class _MethodFilter(BaseFilter[Request]):
            @override
            def needs_body(self) -> bool:
                """This filter does not require the request body."""
                return False

            @override
            def apply(self, item: Request, body: bytes | None) -> bool:
                """Cache only GET requests."""
                return item.method.upper() == "GET"

        class _StatusFilter(BaseFilter[Response]):
            @override
            def needs_body(self) -> bool:
                """This filter does not require the response body."""
                return False

            @override
            def apply(self, item: Response, body: bytes | None) -> bool:
                """
                Cache only if the HTTP status code is in the cacheable
                status codes set, and the response is not an HTML page.
                """
                content_type = (
                    item.headers.get("content-type")
                    or item.headers.get("Content-Type")
                    or ""
                )
                if content_type.split(";")[0].strip().lower() == "text/html":
                    return False
                return item.status_code in codes

        return FilterPolicy(
            request_filters=[_MethodFilter()],
            response_filters=[_StatusFilter()],
        )
