# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence


"""Implementation of per-call state for BaseAPI, its event hooks, and the transports beneath it."""

import asyncio
import contextvars
import time
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass

import httpx
from aiolimiter import AsyncLimiter

FROM_CACHE = "reqadence_from_cache"
"""Response extension set on a response whose body came from the cache, not the network."""

CACHED_AT = "reqadence_cached_at"
"""Response extension set on when the cached body's entry was stored (POSIX time), if the cache reported it."""


@dataclass(slots=True)
class CallState:
    """State for one BaseAPI call."""

    limiter: AsyncLimiter
    """The rate limiter that requests reaching the network use."""

    wait_cooldown: Callable[[], Awaitable[None]] | None = None
    """Optional coroutine that waits out any active shared Retry-After cooldown."""

    cooldown_seen: float = 0.0
    """Highest shared cooldown deadline this call has already waited for."""

    answered: bool = False
    """Whether any request of the current attempt got a response, redirect hops
    included. BaseAPI resets it before each attempt."""


_CALL: contextvars.ContextVar[CallState | None] = contextvars.ContextVar(
    "reqadence_call", default=None
)
"""The state of the current BaseAPI call, or None outside one."""

_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "reqadence_deadline", default=None
)
"""The deadline at which the current logical call should time out."""

_REFRESH_CUTOFF: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "reqadence_refresh_cutoff", default=None
)
"""The time at which the cache should be refreshed, or None if there is no refresh cutoff."""


@contextmanager
def calling(
    limiter: AsyncLimiter,
    *,
    wait_cooldown: Callable[[], Awaitable[None]] | None = None,
) -> Generator[CallState, None, None]:
    """Mark the duration of one BaseAPI request call.

    Args:
        limiter: The rate limiter the call's network requests use.
        wait_cooldown: Optional coroutine that waits out a shared Retry-After
            cooldown before acquiring rate capacity.

    Yields:
        The call's state.
    """
    state = CallState(limiter, wait_cooldown=wait_cooldown)
    token = _CALL.set(state)
    try:
        yield state
    finally:
        _CALL.reset(token)


def current_call() -> CallState | None:
    """The state of the current BaseAPI call, or None outside one."""
    return _CALL.get()


@contextmanager
def deadline(total_timeout: float | None) -> Generator[float | None, None, None]:
    """Start a deadline for a async call, ensuring the total time spent does not exceed `total_timeout`.
    The deadline is shared across all attempts and requests.

    Args:
        total_timeout: Seconds the logical call may take, or None for no limit.

    Yields:
        The deadline in event-loop time (for `asyncio.timeout_at`), or None.
    """
    current = _DEADLINE.get()
    if current is not None or total_timeout is None:
        yield current
        return
    when = asyncio.get_running_loop().time() + total_timeout
    token = _DEADLINE.set(when)
    try:
        yield when
    finally:
        _DEADLINE.reset(token)


async def acquire_rate_capacity() -> None:
    """Wait out any active shared cooldown, then wait for one rate-limit token.

    Ensures requests about to reach the network respect both the shared
    Retry-After cooldown and the rate limit while cache hits consume neither.
    """
    state = _CALL.get()
    if state is not None:
        if state.wait_cooldown is not None:
            await state.wait_cooldown()
        await state.limiter.acquire()


async def rate_limit_hook(_request: httpx.Request) -> None:
    """Request event hook that acquires a rate limit token for each request."""
    await acquire_rate_capacity()


async def update_response_status(_response: httpx.Response) -> None:
    """Response event hook that marks the current call as having received a response"""
    state = _CALL.get()
    if state is not None:
        state.answered = True


_CACHE_CLIENT = "_reqadence_cache_client"
"""Attribute a reqadence cache factory sets on the client it builds. Below its cache,
such a client takes the rate-limit token and adds the query credentials itself."""


def mark_cache_client(client: httpx.AsyncClient) -> httpx.AsyncClient:
    """Record that a reqadence cache factory built the client.

    Args:
        client: The client a cache factory built.

    Returns:
        The same client.
    """
    setattr(client, _CACHE_CLIENT, True)
    return client


def is_cache_client(client: httpx.AsyncClient) -> bool:
    """Whether a reqadence cache factory built the client, indicating that BaseAPI can't add
    rate limit or query credential hooks to it preventing duplicate rate limiting and credentials leakage.

    Args:
        client: The client a client_factory returned.
    """
    return bool(getattr(client, _CACHE_CLIENT, False))


@contextmanager
def refreshing_cache(stale_before: float | None) -> Generator[None, None, None]:
    """For the duration of the block, treat cached entries stored at or before a
    cutoff as gone: the cache drops them, fetches again, and stores the new response
    if it may. Entries stored after the cutoff are kept, and the cache may serve them without a network request.

    Args:
        stale_before: When the bad entry was stored (see `cached_at`), or None to use
            the time the refresh begins.
    """
    cutoff = stale_before if stale_before is not None else time.time()
    token = _REFRESH_CUTOFF.set(cutoff)
    try:
        yield
    finally:
        _REFRESH_CUTOFF.reset(token)


def cache_refresh_cutoff() -> float | None:
    """Entries stored at or before this POSIX time are stale during the current
    refresh, or None if there is no refresh."""
    return _REFRESH_CUTOFF.get()


def came_from_cache(response: httpx.Response) -> bool:
    """Whether the response was served by the cache rather than the network."""
    return bool(response.extensions.get(FROM_CACHE))


def cached_at(response: httpx.Response) -> float | None:
    """When the cached entry was stored (POSIX time), if the cache reported it."""
    value = response.extensions.get(CACHED_AT)
    return float(value) if isinstance(value, int | float) else None
