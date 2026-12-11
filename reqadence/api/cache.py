# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence


"""HTTP response caching policies and transports."""

import asyncio
import contextvars
import hashlib
import json
import os
import sqlite3
import threading
import warnings
import weakref
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Self, cast, override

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

import reqadence.api._call_context as _call_context
import reqadence.api.parsing as parsing
from reqadence.api.base import private_header_names, with_query_credentials

_UNUSABLE_HEADER = "x-reqadence-unusable"
"""Marker for responses with unusable bodies."""

_DROPPED_ON_CACHING: tuple[str, ...] = (
    "content-encoding",
    "transfer-encoding",
    "content-md5",
    "digest",
    "content-digest",
    "repr-digest",
)
"""Headers invalidated by decoding the response body."""


class _MarkUnusable(httpx.AsyncBaseTransport):
    """Prevent caching of responses with unusable bodies."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        """Wrap a transport for response validation.

        Args:
            inner: Underlying transport.
        """
        self._inner: httpx.AsyncBaseTransport = inner

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Mark unusable responses as non-cacheable.

        Args:
            request: Outgoing request.

        Returns:
            Response marked with `no-store` and `_UNUSABLE_HEADER` if unusable.
        """
        response = await self._inner.handle_async_request(request)
        expected = parsing.current_expectation()
        if expected is None:
            return response
        if not 200 <= response.status_code < 300 or (
            response.status_code == 204 and expected.response_check is None
        ):
            return response
        body = await response.aread()
        headers = httpx.Headers(response.headers)
        for name in _DROPPED_ON_CACHING:
            _ = headers.pop(name, None)
        headers["content-length"] = str(len(body))
        decoded = httpx.Response(
            response.status_code,
            headers=headers,
            content=body,
            request=request,
            extensions=response.extensions,
        )
        if not expected.accepts_response(decoded):
            decoded.headers["cache-control"] = "no-store"
            decoded.headers[_UNUSABLE_HEADER] = "1"
        return decoded

    @override
    async def aclose(self) -> None:
        """Close the underlying transport."""
        await self._inner.aclose()


class _RestoreTimeout(httpx.AsyncBaseTransport):
    """Restore missing request timeouts."""

    def __init__(self, inner: httpx.AsyncBaseTransport, timeout: httpx.Timeout) -> None:
        """Wrap a transport with the timeout.

        Args:
            inner: Underlying transport.
            timeout: The timeout configuration to attach to requests.
        """
        self._inner: httpx.AsyncBaseTransport = inner
        self._timeout: dict[str, float | None] = timeout.as_dict()

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Restore missing request timeouts.

        Args:
            request: Outgoing request.

        Returns:
            Response from the underlying transport.
        """
        if "timeout" not in request.extensions:
            request.extensions["timeout"] = dict(self._timeout)
        return await self._inner.handle_async_request(request)

    @override
    async def aclose(self) -> None:
        """Close the underlying transport."""
        await self._inner.aclose()


@dataclass(slots=True)
class _Hop:
    """Network state for one cache request ensuring it bypass rate limits."""

    network_status: int | None = None
    """Network response status, or None if no response was received."""


_HOP: contextvars.ContextVar[_Hop | None] = contextvars.ContextVar(
    "reqadence_cache_hop", default=None
)
"""Per-request state set by _CacheFront and updated by _Wire."""


class _Wire(httpx.AsyncBaseTransport):
    """Rate-limit network requests, including redirects and revalidations.

    Cache hits bypass this layer.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        """Wrap the network transport.

        Args:
            inner: Network transport.
        """
        self._inner: httpx.AsyncBaseTransport = inner

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Acquire rate capacity, send the request, and record its status.

        Args:
            request: Outgoing request.

        Returns:
            Network response.
        """
        await _call_context.acquire_rate_capacity()
        response = await self._inner.handle_async_request(request)
        hop = _HOP.get()
        if hop is not None:
            hop.network_status = response.status_code
        return response

    @override
    async def aclose(self) -> None:
        """Close the underlying transport."""
        await self._inner.aclose()


class _AddCredentials(httpx.AsyncBaseTransport):
    """Attach private headers and query credentials only to their origin.

    Runs below the cache to keep configured credentials out of storage.
    """

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        credentials: dict[str, str],
        query_credentials: dict[str, str],
        origin: tuple[str, str, int | None],
    ) -> None:
        """Configure origin-scoped credentials.

        Args:
            inner: Underlying transport.
            credentials: Private headers.
            query_credentials: Secret query parameters.
            origin: Allowed scheme, host, and port.
        """
        self._inner: httpx.AsyncBaseTransport = inner
        self._credentials: dict[str, str] = credentials
        self._query_credentials: dict[str, str] = query_credentials
        self._origin: tuple[str, str, int | None] = origin

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Attach credentials to same-origin requests.

        Args:
            request: Outgoing request.

        Returns:
            Response from the underlying transport.
        """
        url = request.url
        if (url.scheme, url.host, url.port) != self._origin:
            return await self._inner.handle_async_request(request)
        headers = httpx.Headers(request.headers)
        headers.update(self._credentials)
        wire_request = httpx.Request(
            request.method,
            with_query_credentials(url, self._query_credentials),
            headers=headers,
            stream=request.stream,
            extensions=dict(request.extensions),
        )
        return await self._inner.handle_async_request(wire_request)

    @override
    async def aclose(self) -> None:
        """Close the underlying transport."""
        await self._inner.aclose()


class CacheStorageError(httpx.TransportError):
    """Retryable SQLite cache failure exposed as an HTTPX transport error.

    BaseAPI raises TransientAPIError if retries are exhausted.
    """


@dataclass(slots=True)
class _ClosingState:
    """Track an in-flight storage close across event loops."""

    task: asyncio.Task[None]
    done: threading.Event


_SHARED_STORAGES: weakref.WeakValueDictionary[str, "_SharedSqliteStorage"] = (
    weakref.WeakValueDictionary()
)
"""Storage registry keyed by absolute database path."""

_CLOSING_TASKS: dict[str, _ClosingState] = {}
"""In-flight close states keyed by absolute database path."""

_SHARED_STORAGES_LOCK = threading.Lock()
"""Lock protecting the shared storage and closing-task registries."""


class _SharedTransport(httpx.AsyncBaseTransport):
    """Reference-counted wrapper around a caller-supplied transport shared by a factory."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner: httpx.AsyncBaseTransport = inner
        self._lock: threading.Lock = threading.Lock()
        self._users: int = 0

    def acquire(self) -> "_SharedTransportLease":
        """Acquire a per-client lease on the shared transport."""
        with self._lock:
            self._users += 1
        return _SharedTransportLease(self)

    async def release(self) -> None:
        """Release a client lease and close the inner transport when none remain."""
        should_close = False
        with self._lock:
            if self._users <= 0:
                return
            self._users -= 1
            should_close = self._users == 0
        if should_close:
            await self._inner.aclose()

    def release_abandoned(self) -> None:
        """Release a lease from a garbage-collected unclosed client."""
        with self._lock:
            if self._users > 0:
                self._users -= 1

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._inner.handle_async_request(request)


class _SharedTransportLease(httpx.AsyncBaseTransport):
    """Per-client lease on a shared upstream transport."""

    def __init__(self, shared: _SharedTransport) -> None:
        self._shared: _SharedTransport = shared
        self._closed: bool = False
        self._finalizer: weakref.finalize[[], Self] = weakref.finalize(
            self, shared.release_abandoned
        )

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._shared.handle_async_request(request)

    @override
    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        _ = self._finalizer.detach()
        await self._shared.release()


class _SharedSqliteStorage(AsyncSqliteStorage):
    """Share one SQLite connection per cache path within a process.

    Avoids concurrent connection locks, rejects conflicting TTLs on the same
    active database file, and awaits any in-flight close before reopening.
    """

    def __init__(
        self,
        database_path: str,
        default_ttl: int | None,
        key: str,
        pending_close: _ClosingState | None = None,
    ) -> None:
        """Initialize shared storage. Prefer `for_file()`.

        Args:
            database_path: SQLite database path.
            default_ttl: Default TTL in seconds.
            key: Registry key (absolute path).
            pending_close: Previous storage's close state to await before I/O.
        """
        super().__init__(database_path=database_path, default_ttl=default_ttl)
        self._reqadence_key: str = key
        self._reqadence_ttl: int | None = default_ttl
        self._reqadence_users: int = 0
        self._pending_close: _ClosingState | None = pending_close

    @classmethod
    def for_file(
        cls, database_path: str, default_ttl: int | None
    ) -> "_SharedSqliteStorage":
        """Get or create shared storage for a database path.

        Args:
            database_path: SQLite database path.
            default_ttl: Default TTL in seconds.

        Returns:
            Shared storage for the path.

        Raises:
            ValueError: If an active storage for the same path uses a different TTL.
        """
        key = os.path.abspath(database_path)
        with _SHARED_STORAGES_LOCK:
            storage = _SHARED_STORAGES.get(key)
            if storage is not None and storage._reqadence_users > 0:
                if storage._reqadence_ttl != default_ttl:
                    raise ValueError(
                        f"Cache database {key!r} is already open with default_ttl={storage._reqadence_ttl!r}, cannot reopen with default_ttl={default_ttl!r}."
                    )
            else:
                pending = _CLOSING_TASKS.get(key)
                storage = cls(database_path, default_ttl, key, pending_close=pending)
                _SHARED_STORAGES[key] = storage
            storage._reqadence_users += 1
        return storage

    def release_abandoned(self) -> None:
        """Release a reference from a garbage-collected unclosed client."""
        should_warn = False
        conn_to_close: object = None
        with _SHARED_STORAGES_LOCK:
            if self._reqadence_users <= 0:
                return
            self._reqadence_users -= 1
            if self._reqadence_users == 0:
                if _SHARED_STORAGES.get(self._reqadence_key) is self:
                    _ = _SHARED_STORAGES.pop(self._reqadence_key, None)
                conn_to_close = getattr(self, "connection", None)
                should_warn = True
        if conn_to_close is not None:
            raw_conn: object = getattr(conn_to_close, "_real_connection", None)
            if isinstance(raw_conn, sqlite3.Connection):
                try:
                    raw_conn.close()
                except sqlite3.Error:
                    pass
        if should_warn:
            warnings.warn(
                f"Unclosed cached client for {self._reqadence_key!r}; use 'async with' or call 'aclose()'.",
                ResourceWarning,
                stacklevel=2,
            )

    async def _await_pending_close(self) -> None:
        """Wait for any previous connection on this path to finish closing."""
        closing = self._pending_close
        if closing is not None:
            self._pending_close = None
            if not closing.done.is_set():
                if closing.task.get_loop() is asyncio.get_running_loop():
                    await asyncio.shield(closing.task)
                else:
                    _ = await asyncio.to_thread(closing.done.wait)

    @override
    async def get_entries(self, *args: Any, **kwargs: Any) -> Any:  # pyright: ignore[reportAny, reportExplicitAny]
        """Retrieve entries and remove those at or before the refresh cutoff.

        Args:
            *args: Positional arguments forwarded to Hishel.
            **kwargs: Keyword arguments forwarded to Hishel.

        Returns:
            Stored entries, excluding stale entries during refresh.
        """
        await self._await_pending_close()
        entries = await super().get_entries(*args, **kwargs)  # pyright: ignore[reportAny]
        cutoff = _call_context.cache_refresh_cutoff()
        if cutoff is None:
            return entries
        kept = []
        for entry in entries:
            if entry.meta.created_at <= cutoff:
                await self.remove_entry(entry.id)
            else:
                kept.append(entry)  # pyright: ignore[reportUnknownMemberType]
        return kept  # pyright: ignore[reportUnknownVariableType]

    @override
    async def close(self) -> None:
        """Release a client reference; close storage when none remain."""
        close_task: asyncio.Task[None] | None = None
        with _SHARED_STORAGES_LOCK:
            if self._reqadence_users == 0:  # already closed
                return
            self._reqadence_users -= 1
            if self._reqadence_users == 0:
                if _SHARED_STORAGES.get(self._reqadence_key) is self:
                    _ = _SHARED_STORAGES.pop(self._reqadence_key, None)
                close_task = asyncio.create_task(super().close())
                done = threading.Event()
                closing = _ClosingState(task=close_task, done=done)
                _CLOSING_TASKS[self._reqadence_key] = closing

                def _clear_closing(t: asyncio.Task[None]) -> None:
                    done.set()
                    with _SHARED_STORAGES_LOCK:
                        current = _CLOSING_TASKS.get(self._reqadence_key)
                        if current is not None and current.task is t:
                            del _CLOSING_TASKS[self._reqadence_key]

                close_task.add_done_callback(_clear_closing)
        if close_task is not None:
            await close_task


class _CacheFront(httpx.AsyncBaseTransport):
    """Mark cached responses, consolidate concurrent GET misses, and translate SQLite failures.

    Record cache timestamps when available. A cache flag, no network response,
    or a 304 revalidation identifies a cached body. Concurrent identical GET
    requests share a per-URL lock so only the first request hits the network
    on a cold cache and subsequent waiters read from SQLite.
    """

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        storage: _SharedSqliteStorage | None = None,
    ) -> None:
        """Wrap the cache transport.

        Args:
            inner: Hishel cache transport.
            storage: Optional shared storage whose reference should be released if
                this transport is garbage-collected without being closed.
        """
        self._inner: httpx.AsyncBaseTransport = inner
        self._closed: bool = False
        self._storage_finalizer: weakref.finalize[[], Self] | None = (
            weakref.finalize(self, storage.release_abandoned)
            if storage is not None
            else None
        )
        self._inflight: weakref.WeakValueDictionary[tuple[str, str], asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )

    async def _send(self, request: httpx.Request) -> httpx.Response:
        """Forward a single request to the cache transport and attach metadata.

        Args:
            request: Outgoing request.

        Returns:
            Response with cache metadata and a wrapped body stream.

        Raises:
            CacheStorageError: If cache storage fails.
        """
        hop = _Hop()
        token = _HOP.set(hop)
        try:
            response = await self._inner.handle_async_request(request)
        except sqlite3.Error as exc:
            raise CacheStorageError(
                f"cache storage failed: {exc}", request=request
            ) from exc
        finally:
            _HOP.reset(token)
        if (
            response.extensions.get("hishel_from_cache")
            or hop.network_status is None
            or hop.network_status == 304
        ):
            response.extensions = {
                **response.extensions,
                _call_context.FROM_CACHE: True,
                _call_context.CACHED_AT: response.extensions.get("hishel_created_at"),
            }
        response.stream = _StorageErrorsInBody(
            cast(httpx.AsyncByteStream, response.stream), request
        )
        return response

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Forward requests, coalescing concurrent GETs, and mark cached responses.

        Args:
            request: Outgoing request.

        Returns:
            Response with cache metadata and a wrapped body stream.

        Raises:
            CacheStorageError: If cache storage fails.
        """
        if (
            request.method.upper() != "GET"
            or _call_context.cache_refresh_cutoff() is not None
        ):
            return await self._send(request)

        key = (str(request.url), cast(str, request.headers.get("accept", "")))
        lock = self._inflight.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._inflight[key] = lock

        async with lock:
            response = await self._send(request)
            # Ensure the response body is read and committed to SQLite before releasing the lock
            _ = await response.aread()
            return response

    @override
    async def aclose(self) -> None:
        """Close the cache and underlying transports; release storage."""
        if self._closed:
            return
        self._closed = True
        if self._storage_finalizer is not None:
            _ = self._storage_finalizer.detach()
        await self._inner.aclose()


class _StorageErrorsInBody(httpx.AsyncByteStream):
    """Translate SQLite errors during response streaming into CacheStorageError."""

    def __init__(self, stream: httpx.AsyncByteStream, request: httpx.Request) -> None:
        """Wrap a response stream.

        Args:
            stream: Underlying body stream.
            request: Associated request for error reporting.
        """
        self._stream: httpx.AsyncByteStream = stream
        self._request: httpx.Request = request

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        """Stream the response body.

        Yields:
            Body chunks.

        Raises:
            CacheStorageError: If SQLite storage fails during streaming.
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
    """Default cache TTL in seconds."""

    database_path: str = ".cache/hishel/hishel_cache.db"
    """Path to the SQLite cache database.

    Cache files are partitioned by private headers, query credentials, and
    Accept headers. Configured credentials are kept out of storage;
    request-level `params` must not contain secrets. Clients sharing a cache
    should use the same `decode_errors` setting. Connections are shared per
    database path and TTL within a process.
    """

    @abstractmethod
    def _build_hishel_policy(self) -> SpecificationPolicy | FilterPolicy:
        """Build the Hishel caching policy.

        Returns:
            Hishel caching policy.

        Raises:
            NotImplementedError: If not implemented by a subclass.
        """
        raise NotImplementedError()

    def build_client_factory(
        self,
        next_transport: (
            httpx.AsyncBaseTransport | Callable[[], httpx.AsyncBaseTransport] | None
        ) = None,
    ) -> Callable[..., httpx.AsyncClient]:
        """Build a cached HTTPX client factory.

        Cache hits do not consume rate-limit capacity.

        Args:
            next_transport: Transport or zero-argument transport factory for
                cache misses. Defaults to creating a fresh
                `httpx.AsyncHTTPTransport()` per client. When a single transport
                instance is passed, it is reference-counted across clients built
                by the factory and closed once the last client closes.

        Returns:
            Factory accepting HTTPX client options, except `transport`.
        """

        cache_policy = self._build_hishel_policy()
        shared_upstream = (
            _SharedTransport(next_transport)
            if isinstance(next_transport, httpx.AsyncBaseTransport)
            else None
        )

        def factory(**kwargs: Any) -> httpx.AsyncClient:  # pyright: ignore[reportAny, reportExplicitAny]
            """Create a cached client with origin-scoped credentials.

            Args:
                **kwargs: HTTPX client options, except `transport`.

            Returns:
                Cached asynchronous HTTPX client.

            Raises:
                ValueError: If private headers or query credentials lack a base URL host.
            """
            upstream: httpx.AsyncBaseTransport
            if shared_upstream is not None:
                upstream = shared_upstream.acquire()
            elif callable(next_transport):
                upstream = next_transport()
            else:
                upstream = httpx.AsyncHTTPTransport()
            supplied_hooks = cast(
                Mapping[str, list[Callable[..., Awaitable[None]]]] | None,
                kwargs.pop("event_hooks", None),
            )
            event_hooks = {
                name: [
                    hook for hook in hooks if hook is not _call_context.rate_limit_hook
                ]
                for name, hooks in (supplied_hooks or {}).items()
            }
            headers = httpx.Headers(kwargs.pop("headers", None))  # pyright: ignore[reportAny]
            query_credentials = dict(
                httpx.QueryParams(kwargs.pop("params", None) or {}).items()
            )
            credentials = {n: headers[n] for n in private_header_names(headers.keys())}
            for name in credentials:
                del headers[name]
            database_path = self.database_path
            variant = sorted(credentials.items())
            accept = cast(str, headers.get("accept", ""))
            if accept not in ("", "application/json"):
                variant.append(("accept", accept))
            variant.extend(sorted((f"?{n}", v) for n, v in query_credentials.items()))
            if variant:
                digest = hashlib.sha256(json.dumps(variant).encode()).hexdigest()[:16]
                root, ext = os.path.splitext(self.database_path)
                database_path = f"{root}.{digest}{ext}"
            if credentials or query_credentials:
                base = httpx.URL(kwargs.get("base_url") or "")
                if not base.host:
                    raise ValueError(
                        "A cached client with private headers (credentials, or any header not in PUBLIC_HEADERS) or query credentials needs a base_url, so they're only sent to that host."
                    )
                upstream = _AddCredentials(
                    upstream,
                    credentials,
                    query_credentials,
                    (base.scheme, base.host, base.port),
                )

            storage = _SharedSqliteStorage.for_file(database_path, self.default_ttl)
            below = _MarkUnusable(
                _RestoreTimeout(
                    _Wire(upstream),
                    httpx.Timeout(kwargs.get("timeout", httpx.Timeout(5.0))),  # pyright: ignore[reportAny]
                )
            )
            cache_transport = AsyncCacheTransport(
                next_transport=below,
                storage=storage,
                policy=cache_policy,
            )
            transport = _CacheFront(cache_transport, storage=storage)

            client = httpx.AsyncClient(
                transport=transport,
                headers=headers,
                event_hooks=event_hooks,
                **kwargs,  # pyright: ignore[reportAny]
            )
            return _call_context.mark_cache_client(client)

        return factory


@dataclass(slots=True, frozen=True)
class RFCCachePolicy(CachePolicy):
    """RFC 9111 caching where it follows the response's cache headers.
    Caches nothing when the server sends no cache headers.

    Responses without cache headers are not cached.
    """

    @override
    def _build_hishel_policy(self) -> SpecificationPolicy:
        """Build the RFC-based cache policy.

        Returns:
            GET-only specification policy.
        """
        return SpecificationPolicy(
            cache_options=CacheOptions(supported_methods=["GET"])
        )


@dataclass(slots=True, frozen=True)
class AlwaysCachePolicy(CachePolicy):
    """Cache by request method and response status, ignoring cache headers."""

    cacheable_status_codes: frozenset[int] = frozenset({200})

    @override
    def _build_hishel_policy(self) -> FilterPolicy:
        """Build the method and status filters.

        Returns:
            GET-only filter policy for allowed response statuses.
        """
        codes = frozenset(self.cacheable_status_codes)

        class _MethodFilter(BaseFilter[Request]):
            @override
            def needs_body(self) -> bool:
                """Indicate whether the request body is required.

                Returns:
                    False.
                """
                return False

            @override
            def apply(self, item: Request, body: bytes | None) -> bool:
                """Allow caching for GET requests.

                Args:
                    item: Request to evaluate.
                    body: Request body (unused).

                Returns:
                    True for GET requests.
                """
                return item.method.upper() == "GET"

        class _StatusFilter(BaseFilter[Response]):
            @override
            def needs_body(self) -> bool:
                """Indicate whether the response body is required.

                Returns:
                    False.
                """
                return False

            @override
            def apply(self, item: Response, body: bytes | None) -> bool:
                """Allow configured statuses unless the body is marked unusable.

                Args:
                    item: Response to evaluate.
                    body: Response body (unused).

                Returns:
                    True if the response is cacheable.
                """
                if item.headers.get(_UNUSABLE_HEADER) is not None:
                    return False
                return item.status_code in codes

        return FilterPolicy(
            request_filters=[_MethodFilter()],
            response_filters=[_StatusFilter()],
        )
