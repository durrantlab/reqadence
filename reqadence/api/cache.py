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
import sqlite3
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, cast, override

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

from reqadence.api import parsing
from reqadence.api.base import private_header_names

_UNUSABLE_HEADER = "x-reqadence-unusable"
"""Header set on responses that must not be cached because their body can't be used."""

_DROPPED_ON_CASHING: tuple[str, ...] = (
    "content-encoding",
    "transfer-encoding",
    "content-md5",
    "digest",
    "content-digest",
    "repr-digest",
)
"""Headers that no longer describe a body once it has been read and decoded thus they are dropped before caching."""


class _MarkUnusable(httpx.AsyncBaseTransport):
    """Label responses with invalid bodies as no-store before the cache sees it."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner: httpx.AsyncBaseTransport = inner

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Mark responses with a body that the caller can't use as no-store before caching.
        Args:
            request: The outgoing HTTP request.
        Returns:
            The HTTP response, with the x-reqadence-unusable header set if the body can't be used.
        """
        response = await self._inner.handle_async_request(request)
        expected = parsing.current_expectation()
        if expected is None:
            return response
        if not 200 <= response.status_code < 300 or response.status_code == 204:
            return response
        body = await response.aread()
        headers = httpx.Headers(response.headers)
        for name in _DROPPED_ON_CASHING:
            _ = headers.pop(name, None)
        headers["content-length"] = str(len(body))
        if not expected.accepts(response.headers.get("content-type", ""), body):
            headers["cache-control"] = "no-store"
            headers[_UNUSABLE_HEADER] = "1"
        return httpx.Response(
            response.status_code,
            headers=headers,
            content=body,
            extensions=response.extensions,
        )

    @override
    async def aclose(self) -> None:
        """Close the underlying transport."""
        await self._inner.aclose()


class _RestoreTimeout(httpx.AsyncBaseTransport):
    """Ensure the client timeout attached to requests."""

    def __init__(self, inner: httpx.AsyncBaseTransport, timeout: httpx.Timeout) -> None:
        """Initialize the transport with the underlying transport and timeout.
        Args:
            inner: The underlying transport to use for requests.
            timeout: The timeout configuration to attach to requests.
        """
        self._inner: httpx.AsyncBaseTransport = inner
        self._timeout: dict[str, float | None] = timeout.as_dict()

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Attach the timeout configuration to the request's extensions.
        Args:
            request: The outgoing HTTP request.
        Returns:
            The HTTP response from the underlying transport.
        """
        _ = request.extensions.setdefault("timeout", dict(self._timeout))
        return await self._inner.handle_async_request(request)

    @override
    async def aclose(self) -> None:
        """Close the underlying transport."""
        await self._inner.aclose()


class _AddPrivateHeaders(httpx.AsyncBaseTransport):
    """Attach the client's private headers (credentials, and any configured header
    not in PUBLIC_HEADERS) to outgoing requests, only for the specified origin."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        credentials: dict[str, str],
        origin: tuple[str, str, int | None],
    ) -> None:
        """Initialize the transport with the underlying transport, private headers, and origin."""
        self._inner: httpx.AsyncBaseTransport = inner
        self._credentials: dict[str, str] = credentials
        self._origin: tuple[str, str, int | None] = origin

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Attach private headers to the request if it's going to the correct origin."""
        url = request.url
        if (url.scheme, url.host, url.port) == self._origin:
            request.headers.update(self._credentials)
        return await self._inner.handle_async_request(request)

    @override
    async def aclose(self) -> None:
        """Close the underlying transport."""
        await self._inner.aclose()


class CacheStorageError(httpx.TransportError):
    """The cache's SQLite storage failed, for example "database is locked".

    It is an httpx transport error, so BaseAPI retries it like a dropped connection
    and, if it persists, raises TransientAPIError with this error chained. A raw
    sqlite3 error isn't an APIError, so gather_settled would lose the whole batch.
    """


_SHARED_STORAGES: dict[tuple[str, int | None], "_SharedSqliteStorage"] = {}
"""Open storages by (absolute database path, default_ttl)."""

_SHARED_STORAGES_LOCK = threading.Lock()
"""Guards _SHARED_STORAGES, since the factory may be called from any thread."""


class _SharedSqliteStorage(AsyncSqliteStorage):
    """One storage, so one SQLite connection, per cache file and TTL in the process.

    Two storages on one file are two SQLite connections, and on their first
    concurrent use one refuses the other's lock ("database is locked"). One storage
    handles concurrent requests fine, so clients on the same file share one. hishel
    closes a client's storage when the client closes, so this one only really closes
    when the last client using it does.
    """

    def __init__(
        self, database_path: str, default_ttl: int | None, key: tuple[str, int | None]
    ) -> None:
        """Initialize the storage; use `for_file` instead of calling this directly.
        Args:
            database_path: Path to the SQLite database file.
            default_ttl: Default time-to-live in seconds for stored responses.
            key: The registry key, (absolute database path, default_ttl).
        """
        super().__init__(database_path=database_path, default_ttl=default_ttl)
        self._reqadence_key: tuple[str, int | None] = key
        self._reqadence_users: int = 0

    @classmethod
    def for_file(
        cls, database_path: str, default_ttl: int | None
    ) -> "_SharedSqliteStorage":
        """Return the open storage for this file and TTL, creating it if needed.
        Args:
            database_path: Path to the SQLite database file.
            default_ttl: Default time-to-live in seconds for stored responses.
        Returns:
            The storage shared by every client using this file and TTL.
        """
        key = (os.path.abspath(database_path), default_ttl)
        with _SHARED_STORAGES_LOCK:
            storage = _SHARED_STORAGES.get(key)
            if storage is None:
                storage = cls(database_path, default_ttl, key)
                _SHARED_STORAGES[key] = storage
            storage._reqadence_users += 1
        return storage

    @override
    async def close(self) -> None:
        """Release one client's use, and close the connection when the last one leaves."""
        with _SHARED_STORAGES_LOCK:
            if self._reqadence_users == 0:  # already closed
                return
            self._reqadence_users -= 1
            last = self._reqadence_users == 0
            if last:
                del _SHARED_STORAGES[self._reqadence_key]
        if last:
            await super().close()


class _StorageErrorsAreTransient(httpx.AsyncBaseTransport):
    """Report SQLite errors from the cache as CacheStorageError, including ones raised
    while a body is read from or written to storage."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        """Initialize the transport with the cache transport it guards.
        Args:
            inner: The hishel cache transport.
        """
        self._inner: httpx.AsyncBaseTransport = inner

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Send the request through the cache, translating storage errors.
        Args:
            request: The outgoing HTTP request.
        Returns:
            The HTTP response, with a body stream that also translates storage errors.
        Raises:
            CacheStorageError: If the cache's storage fails.
        """
        try:
            response = await self._inner.handle_async_request(request)
        except sqlite3.Error as exc:
            raise CacheStorageError(
                f"cache storage failed: {exc}", request=request
            ) from exc
        response.stream = _StorageErrorsInBody(
            cast(httpx.AsyncByteStream, response.stream), request
        )
        return response

    @override
    async def aclose(self) -> None:
        """Close the underlying transport."""
        await self._inner.aclose()


class _StorageErrorsInBody(httpx.AsyncByteStream):
    """A response body stream that reports SQLite errors as CacheStorageError."""

    def __init__(self, stream: httpx.AsyncByteStream, request: httpx.Request) -> None:
        """Initialize the stream wrapper.
        Args:
            stream: The response body stream to wrap.
            request: The request the response belongs to, attached to errors.
        """
        self._stream: httpx.AsyncByteStream = stream
        self._request: httpx.Request = request

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        """Yield the body's chunks, translating storage errors.
        Raises:
            CacheStorageError: If the cache's storage fails while the body is read.
        """
        try:
            async for chunk in self._stream:
                yield chunk
        except sqlite3.Error as exc:
            raise CacheStorageError(
                f"cache storage failed: {exc}", request=self._request
            ) from exc

    @override
    async def aclose(self) -> None:
        """Close the underlying stream."""
        await self._stream.aclose()


@dataclass(slots=True, frozen=True)
class CachePolicy(ABC):
    """Configuration for HTTP response caching."""

    default_ttl: int | None = 3600
    """Default time-to-live (TTL) in seconds for cached responses. 
        Default is 3600 sec (i.e., 1 hr)"""

    database_path: str = ".cache/hishel/hishel_cache.db"
    """Path to the SQLite database file used for caching.
    Default is .cache/hishel/hishel_cache.db. Clients that send private headers
    (credentials, or any configured header not in PUBLIC_HEADERS), or a different
    Accept header, use their own file beside it. Clients sharing one file should also
    share `decode_errors`: a body stored for a "replace" client is the raw bytes, and
    a "strict" client reading it raises ResponseParseError until it expires.
    Clients in one process that use the same file and TTL share one connection to it."""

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
            credentials = {n: headers[n] for n in private_header_names(headers.keys())}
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
                        "A cached client with private headers (credentials, or any header not in PUBLIC_HEADERS) needs a base_url, so they're only sent to that host."
                    )
                upstream = _AddPrivateHeaders(
                    upstream, credentials, (base.scheme, base.host, base.port)
                )

            storage = _SharedSqliteStorage.for_file(database_path, self.default_ttl)
            cache_transport = AsyncCacheTransport(
                next_transport=_MarkUnusable(
                    _RestoreTimeout(
                        upstream,
                        httpx.Timeout(kwargs.get("timeout", httpx.Timeout(5.0))),  # pyright: ignore[reportAny]
                    )
                ),
                storage=storage,
                policy=cache_policy,
            )
            transport = _StorageErrorsAreTransient(cache_transport)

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
                status codes set. If the body is usable if labeled with the
                _UNUSABLE_HEADER it skips caching.
                """
                if item.headers.get(_UNUSABLE_HEADER) is not None:
                    return False
                return item.status_code in codes

        return FilterPolicy(
            request_filters=[_MethodFilter()],
            response_filters=[_StatusFilter()],
        )
