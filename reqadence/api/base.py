# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence


"""
Implementation for base classes allowing for asynchronous API clients with built-in
retry and rate limiting.
"""

import asyncio
import math
import xml.etree.ElementTree as ET
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from types import TracebackType
from typing import Literal, Self, cast, override

import httpx
from aiolimiter import AsyncLimiter
from loguru import logger

import reqadence.api._call_context as _call_context
import reqadence.api.parsing as parsing
from reqadence.api._security import redact_url
from reqadence.api.errors import (
    APIError,
    PermanentAPIError,
    ResponseParseError,
    TransientAPIError,
    UnknownOutcomeError,
)
from reqadence.api.parsing import JSONValue
from reqadence.api.retry import RetryPolicy, parse_retry_after


class APIResponseType(StrEnum):
    """Expected response format for an API client."""

    JSON = "json"
    XML = "xml"


class _Action(StrEnum):
    """Internal enum for handling http request actions."""

    RETURN = "return"
    RETRY = "retry"
    FAIL = "fail"


DEFAULT_RATE_PER_SECOND: int = 5
"""Default leaky-bucket rate for the asynchronous client limiter, in requests per second."""

CREDENTIAL_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "x-auth-token",
    }
)
"""Lower-case header names that carry credentials."""


PUBLIC_HEADERS: frozenset[str] = frozenset(
    {
        "accept",
        "accept-encoding",
        "accept-language",
        "user-agent",
        "cache-control",
        "pragma",
    }
)
"""Lower-case names of configured headers that may go to any origin and be stored in
the cache. Every other configured header is treated as private: sent only to base_url's origin,
kept out of the cache, and part of the cache file's partition key."""


def private_header_names(names: Iterable[str]) -> frozenset[str]:
    """Separate the private headers from the public ones, for use in _drop_credentials.

    Args:
        names: Header names to filter.

    Returns:
        Lower-case names of headers that are not in PUBLIC_HEADERS.
    """
    return frozenset(name.lower() for name in names) - PUBLIC_HEADERS


def with_query_credentials(url: httpx.URL, credentials: Mapping[str, str]) -> httpx.URL:
    """Add each query credential the URL doesn't already carry.

    Args:
        url: The request URL.
        credentials: Query parameter names and their secret values.

    Returns:
        The URL with the missing credentials appended, or the same URL.
    """
    missing = [
        (name, value) for name, value in credentials.items() if name not in url.params
    ]
    if not missing:
        return url
    return url.copy_with(params=[*url.params.multi_items(), *missing])


def without_query_credentials(
    url: httpx.URL, credentials: Mapping[str, str]
) -> httpx.URL:
    """Remove the credentials' exact name=value pairs from the URL, leaving any other
    value of the same name (a different service's own key, say) alone.

    Args:
        url: The request URL.
        credentials: Query parameter names and their secret values.

    Returns:
        The URL without the credentials, or the same URL.
    """
    secrets = set(credentials.items())
    pairs = url.params.multi_items()
    kept = [pair for pair in pairs if pair not in secrets]
    if len(kept) == len(pairs):
        return url
    return url.copy_with(params=kept)


_IDEMPOTENT_METHODS: frozenset[str] = frozenset(
    {"GET", "HEAD", "OPTIONS", "PUT", "DELETE", "TRACE"}
)
"""HTTP methods that are considered idempotent and safe to retry without risk of side effects."""

_NOT_SENT_ERRORS: tuple[type[httpx.RequestError], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
)
"""RequestError subclasses that indicate the request never reached the server, so it can be retried safely."""


_CANNOT_SUCCEED_ERRORS: tuple[type[httpx.RequestError], ...] = (
    httpx.UnsupportedProtocol,
    httpx.TooManyRedirects,
    httpx.LocalProtocolError,
)
"""RequestError subclasses that are reported as PermanentAPIError at once, not retried."""

type QueryParams = dict[str, str | int | float | bool | None]
"""Alias for query parameters to allow type hinting of query parameters in requests."""


def _valid_query_credentials(value: object) -> bool:
    """Validate credentials supplied by callers."""
    if value is None:
        return True
    if not isinstance(value, Mapping):
        return False
    mapping = cast(Mapping[object, object], value)
    return all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items())


@dataclass(frozen=True, slots=True)
class ClientConfig:
    """Configuration for a BaseAPI client.

    Raises:
        ValueError: If the timeout is set to a non-positive value.
    """

    response_format: APIResponseType = APIResponseType.JSON
    """Expected response format used to set the Accept header. The plain strings
    "json" and "xml" are accepted too."""

    timeout: float = 30.0
    """Per-request timeout in seconds. Must be > 0."""

    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    """Backoff and retry configuration."""

    headers: dict[str, str] | None = field(default=None, repr=False)
    """Extra allowed headers merged over the defaults (e.g. a contact User-Agent
    or Authorization). """

    query_credentials: dict[str, str] | None = field(default=None, repr=False)
    """Query parameters that carry credentials, e.g. `{"api_key": "..."}` for APIs
    that take keys in the URL. Thus, they are not cached and are sent only to the base_url's origin, including redirect hops."""

    decode_errors: Literal["strict", "replace"] = "strict"
    """Configure how the XML and JSON parsers handle invalid UTF-8: "strict" raises
    `ResponseParseError` when invalid UTF-8 is encountered, "replace" substitutes U+FFFD and logs a warning."""

    total_timeout: float | None = None
    """Upper limit in seconds for one whole call, all attempts and waits included. Default None (no limit). When it runs out, the call raises `TransientAPIError`."""

    def __post_init__(self) -> None:
        """Enforce positive per-request timeout after initialization and validate response_format and decode_errors."""
        try:
            response_format = APIResponseType(self.response_format)
        except ValueError:
            raise ValueError(
                f'response_format must be "json" or "xml", got {self.response_format!r}'
            ) from None
        object.__setattr__(self, "response_format", response_format)

        if not (math.isfinite(self.timeout) and self.timeout > 0):
            raise ValueError(f"timeout must be a finite number > 0, got {self.timeout}")

        if self.total_timeout is not None and not (
            math.isfinite(self.total_timeout) and self.total_timeout > 0
        ):
            raise ValueError(
                f"total_timeout must be None or a finite number > 0, got {self.total_timeout}"
            )
        if not _valid_query_credentials(self.query_credentials):
            raise ValueError("query_credentials must map str names to str values")
        if self.decode_errors not in ("strict", "replace"):
            raise ValueError(
                f'decode_errors must be "strict" or "replace", got {self.decode_errors!r}'
            )


class BaseAPI:
    """Base class for asynchronous REST API calls
    providing request retry, rate limiting, and JSON parsing.
    Meant to be subclassed for specific APIs."""

    def __init__(
        self,
        base_url: str,
        *,
        config: ClientConfig | None = None,
        rate_limiter: AsyncLimiter | None = None,
        client_factory: Callable[..., httpx.AsyncClient] = httpx.AsyncClient,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        """Initialize the API client.

        Args:
            base_url: Base URL for the API endpoints.
            config: Client configuration.
                Defaults to [ClientConfig][reqadence.api.base.ClientConfig] if none is provided.
            rate_limiter: AsyncLimiter instance for rate limiting. Defaults to
                [DEFAULT_RATE_PER_SECOND][reqadence.api.base.DEFAULT_RATE_PER_SECOND] if none is provided.
                Every request that reaches the network takes one token, redirect hops
                included; with a cache hit, taking none.
            client_factory: A callable that returns an `httpx.AsyncClient` instance.
            sleep: A callable for sleeping between retries. Defaults to `asyncio.sleep`.
        """
        self.base_url: str = base_url.rstrip("/") + "/"
        self.config: ClientConfig = config if config is not None else ClientConfig()
        self.rate_limiter: AsyncLimiter = (
            rate_limiter
            if rate_limiter is not None
            else AsyncLimiter(max_rate=DEFAULT_RATE_PER_SECOND, time_period=1)
        )
        base = httpx.URL(self.base_url)
        self._origin: tuple[str, str, int | None] = (base.scheme, base.host, base.port)
        self._private_headers: frozenset[str] = (
            CREDENTIAL_HEADERS | private_header_names(self.config.headers or {})
        )
        self._query_credentials: dict[str, str] = dict(
            self.config.query_credentials or {}
        )
        extra: dict[str, dict[str, str]] = (
            {"params": dict(self._query_credentials)} if self._query_credentials else {}
        )
        self._client: httpx.AsyncClient = client_factory(
            base_url=self.base_url,
            headers=self._default_headers(),
            timeout=self.config.timeout,
            follow_redirects=True,
            event_hooks={
                "request": [self._drop_credentials, _call_context.rate_limit_hook],
                "response": [_call_context.update_response_status],
            },
            **extra,
        )
        self._add_hooks()
        self._sleep: Callable[[float], Awaitable[None]] = sleep
        self._cooldown_until: float = 0.0

    def _add_hooks(self) -> None:
        """Install Reqadence hooks while preserving custom client hooks.

        Skip rate limiting and query credential hooks for cached clients.
        Run credential removal last and response tracking first.
        """
        if self._query_credentials and not _call_context.is_cache_client(self._client):
            secrets = set(self._query_credentials.items())
            self._client.params = httpx.QueryParams(
                [p for p in self._client.params.multi_items() if p not in secrets]
            )
        hooks = self._client.event_hooks
        ours = (
            self._drop_credentials,
            self._add_query_credentials,
            _call_context.rate_limit_hook,
        )
        request_hooks = [h for h in hooks.get("request", []) if h not in ours]
        if not _call_context.is_cache_client(self._client):
            request_hooks.append(_call_context.rate_limit_hook)
            if self._query_credentials:
                request_hooks.append(self._add_query_credentials)
        request_hooks.append(self._drop_credentials)
        response_hooks = [_call_context.update_response_status] + [
            h
            for h in hooks.get("response", [])
            if h is not _call_context.update_response_status
        ]
        self._client.event_hooks = {
            "request": request_hooks,
            "response": response_hooks,
        }

    def _default_headers(self) -> dict[str, str]:
        """Return default request headers for the session.
            Sets the Accept header for the configured response format.

        Returns:
            A dict containing at least `accept` set to `application/json` or
                `application/xml, text/xml` depending on the configured response format.
                Any additional headers provided in [ClientConfig][reqadence.api.base.ClientConfig]
                may overwrite the defaults to add or replace headers.
        """
        accept = (
            "application/json"
            if self.config.response_format is APIResponseType.JSON
            else "application/xml, text/xml"
        )
        headers = {"accept": accept}
        if self.config.headers:
            headers.update({k.lower(): v for k, v in self.config.headers.items()})
        return headers

    async def _add_query_credentials(self, request: httpx.Request) -> None:
        """Add the query credentials to requests for base_url's origin, including
        redirect hops, whose URL comes from the Location header without them."""
        url = request.url
        if (url.scheme, url.host, url.port) == self._origin:
            request.url = with_query_credentials(url, self._query_credentials)

    async def _drop_credentials(self, request: httpx.Request) -> None:
        """Strip private headers (credentials, and every configured header not in
        PUBLIC_HEADERS) and the query credentials from requests to a different origin
        than base_url.

        Args:
            request: The request to strip credentials from.

        Returns:
            None
        """
        url = request.url
        if (url.scheme, url.host, url.port) != self._origin:
            private = [
                name
                for name in request.headers.keys()
                if name.lower() in self._private_headers
            ]
            for name in private:
                del request.headers[name]
            if self._query_credentials:
                request.url = without_query_credentials(url, self._query_credentials)

    @staticmethod
    def _possibly_processed(
        idempotent: bool, state: _call_context.CallState | None
    ) -> bool:
        """Whether a failed non-idempotent request may already have been processed,
        because a request of this attempt (e.g. its redirect) got a response.

        Args:
            idempotent: Whether the request is idempotent.
            state: The current call state, or None if not in a call context.

        Returns:
                True if the request may have been processed, False otherwise.
        """
        return not idempotent and state is not None and state.answered

    def _classify(self, resp: httpx.Response) -> _Action:
        """Classify the action to take based on the HTTP status code.

        Args:
            resp: The HTTP response to classify.

        Returns:
            The action to take.
        """
        if resp.status_code in self.config.retry_policy.retryable_status_codes:
            return _Action.RETRY
        if not resp.is_success:
            return _Action.FAIL
        return _Action.RETURN

    async def _wait_for_cooldown(self) -> None:
        """Wait until any unseen shared Retry-After cooldown has elapsed, with jitter.

        Only loops if another concurrent request extends the cooldown while
        this coroutine is sleeping, avoiding spin-loops with injected sleep functions.
        """
        state = _call_context.current_call()
        loop = asyncio.get_running_loop()
        while True:
            target = self._cooldown_until
            if state is not None and target <= state.cooldown_seen:
                return
            remaining = target - loop.time()
            if state is not None:
                state.cooldown_seen = target
            if remaining <= 0.0:
                return
            jitter = self.config.retry_policy.random_gen.uniform(
                0.0, min(1.0, remaining * 0.1)
            )
            await self._sleep(remaining + jitter)

    def _retry_delay(self, resp: httpx.Response | None, attempt: int) -> float | None:
        """Use the Retry-After header if present and usable, otherwise the backoff delay.

        When a valid Retry-After header is received, advances the shared client
        cooldown and adds small jitter to avoid synchronized retry bursts.

        Args:
            resp: The HTTP response that triggered the retry.
            attempt: The current retry attempt number (1-based).

        Returns:
            The delay in seconds before the next retry attempt, or None when the
                server asks for a longer wait than `RetryPolicy.max_backoff`.
        """
        retry_after: str | None = (
            resp.headers.get("retry-after") if resp is not None else None
        )
        if retry_after is not None:
            seconds = parse_retry_after(retry_after)
            if seconds is not None:
                max_backoff = self.config.retry_policy.max_backoff
                if seconds > max_backoff:
                    return None
                until = asyncio.get_running_loop().time() + seconds
                self._cooldown_until = max(self._cooldown_until, until)
                state = _call_context.current_call()
                if state is not None:
                    state.cooldown_seen = self._cooldown_until
                jitter = self.config.retry_policy.random_gen.uniform(
                    0.0, min(1.0, seconds * 0.1)
                )
                return min(max_backoff, seconds + jitter)
            logger.warning(
                "Invalid Retry-After header value. Falling back to backoff delay.",
            )
        return self.config.retry_policy.backoff_delay(attempt)

    async def _request(
        self,
        method: str,
        url: str,
        params: QueryParams | None = None,
        json: JSONValue | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        idempotent: bool | None = None,
    ) -> httpx.Response:
        """Make an HTTP request with automatic retries on transient errors and rate
        limiting.

        Args:
            method: HTTP verb (GET, POST)
            url: Full request URL.
            params: Query-string parameters.
            json: JSON body (for POST/PUT).
            headers: Optional per-request headers merged over client defaults.
            idempotent: Whether the request would be resend after a TransientAPIError. Defaults to True for GET,
                HEAD, OPTIONS, PUT, DELETE and TRACE, and False otherwise. A
                non-idempotent request is never resent once any request of the
                attempt, redirect hops included, got a response.

        Returns:
           Successful `httpx.Response` object.

        Raises:
            PermanentAPIError: When a non-retryable HTTP status code is returned.
            UnknownOutcomeError: When a non-idempotent request fails after it may
                already have been processed (it is not resent), including a permanent
                error after a redirect and running out of `ClientConfig.total_timeout`.
            TransientAPIError: When all retry attempts are exhausted, a transport error
                occurs, or the call takes longer than `ClientConfig.total_timeout`,
                and nothing was processed that a retry could repeat.
        """
        if idempotent is None:
            idempotent = method.upper() in _IDEMPOTENT_METHODS
        with _call_context.deadline(self.config.total_timeout) as when:
            try:
                with _call_context.calling(
                    self.rate_limiter, wait_cooldown=self._wait_for_cooldown
                ):
                    async with asyncio.timeout_at(when):
                        return await self._send_with_retries(
                            method, url, params, json, idempotent, headers=headers
                        )
            except TimeoutError as exc:
                logger.error(
                    "{method} {url} took longer than total_timeout ({limit} s).",
                    method=method.upper(),
                    url=redact_url(url),
                    limit=self.config.total_timeout,
                )
                if not idempotent:  # it may have been in flight
                    raise UnknownOutcomeError(url=url, original_error=exc) from None
                raise TransientAPIError(url=url, original_error=exc) from None

    async def _send_with_retries(
        self,
        method: str,
        url: str,
        params: QueryParams | None,
        json: JSONValue | None,
        idempotent: bool,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """Run the attempts for `_request` (see there for arguments and errors)."""
        last_exception: Exception | None = None
        last_resp: httpx.Response | None = None
        max_attempts = self.config.retry_policy.max_attempts
        state = _call_context.current_call()
        for attempt in range(1, max_attempts + 1):
            if state is not None:
                state.answered = False
            try:
                resp = await self._client.request(
                    method,
                    url,
                    params=params,
                    json=json,
                    headers=headers,
                )
            except httpx.InvalidURL as exc:
                logger.error(
                    "Invalid URL {url!r}: {exc}",
                    url=redact_url(url),
                    exc=type(exc).__name__,
                )
                if self._possibly_processed(idempotent, state):
                    raise UnknownOutcomeError(url=url, original_error=exc) from None
                raise PermanentAPIError(url=url, original_error=exc) from None
            except _CANNOT_SUCCEED_ERRORS as exc:
                logger.error(
                    "Request to {url} can't succeed: {exc}",
                    url=redact_url(url),
                    exc=type(exc).__name__,
                )
                if self._possibly_processed(idempotent, state):
                    raise UnknownOutcomeError(url=url, original_error=exc) from None
                raise PermanentAPIError(url=url, original_error=exc) from None
            except httpx.RequestError as exc:
                last_exception = exc
                last_resp = None
                logger.error(
                    "Request error for {url} (attempt {n}/{max}): {exc}",
                    url=redact_url(url),
                    n=attempt,
                    max=max_attempts,
                    exc=type(exc).__name__,
                )
                if not idempotent:
                    if self._possibly_processed(idempotent, state):
                        logger.error(
                            "Not resending {method} {url}: an earlier request of this "
                            + "attempt got a response, so it may already have been processed.",
                            method=method.upper(),
                            url=redact_url(url),
                        )
                        raise UnknownOutcomeError(url=url, original_error=exc) from None
                    if not isinstance(exc, _NOT_SENT_ERRORS):
                        raise UnknownOutcomeError(url=url, original_error=exc) from None
            else:
                last_resp = resp
                last_exception = None
                match self._classify(resp):
                    case _Action.RETURN:
                        return resp
                    case _Action.FAIL:
                        logger.error(
                            "Request failed for {url} with HTTP {code}.",
                            url=redact_url(url),
                            code=resp.status_code,
                        )
                        if not idempotent and resp.history:
                            raise UnknownOutcomeError(
                                url=url, status_code=resp.status_code, response=resp
                            )
                        raise PermanentAPIError(
                            url=url, status_code=resp.status_code, response=resp
                        )
                    case _Action.RETRY:
                        if not idempotent and (
                            resp.history or resp.status_code not in (408, 429)
                        ):
                            logger.error(
                                "Not resending {method} {url} after HTTP {code}: it may already have been processed.",
                                method=method.upper(),
                                url=redact_url(url),
                                code=resp.status_code,
                            )
                            raise UnknownOutcomeError(
                                url=url,
                                status_code=resp.status_code,
                                response=resp,
                            )
                        logger.warning(
                            "Retrying {url} after HTTP {code} ({n}/{max})",
                            url=redact_url(url),
                            code=resp.status_code,
                            n=attempt,
                            max=max_attempts,
                        )
            if attempt < max_attempts:
                delay = self._retry_delay(last_resp, attempt)
                if delay is None:
                    assert last_resp is not None
                    logger.error(
                        "Giving up on {url}: HTTP {code} asked to wait "
                        + "(Retry-After), longer than max_backoff ({cap} s).",
                        url=redact_url(url),
                        code=last_resp.status_code,
                        cap=self.config.retry_policy.max_backoff,
                    )
                    raise TransientAPIError(
                        url=url, status_code=last_resp.status_code, response=last_resp
                    )
                logger.info("Waiting {delay:.2f} seconds before retrying.", delay=delay)
                await self._sleep(delay)
        tail_msg = (
            f"Last exception: {type(last_exception).__name__}" if last_exception else ""
        )
        logger.error(
            "All {max} attempts failed for {url}. {tail}",
            max=max_attempts,
            url=redact_url(url),
            tail=tail_msg,
        )
        raise TransientAPIError(
            url=url,
            status_code=last_resp.status_code if last_resp is not None else None,
            response=last_resp,
            original_error=last_exception,
        ) from None

    async def _get(
        self,
        url: str,
        params: QueryParams | None = None,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """Shorthand for a GET request."""
        return await self._request("GET", url, params=params, headers=headers)

    async def _post(
        self,
        url: str,
        json: JSONValue | None = None,
        params: QueryParams | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        idempotent: bool = False,
    ) -> httpx.Response:
        """Shorthand for a POST request."""
        return await self._request(
            "POST",
            url,
            json=json,
            params=params,
            headers=headers,
            idempotent=idempotent,
        )

    async def _get_parsed(
        self, kind: Literal["json", "xml"], url: str, params: QueryParams | None
    ) -> parsing.ParsedBody:
        """GET and parse a response body as JSON or XML.

        If the body is unusable and came from the outdated cache, the cached entry is dropped and the request is sent
        once more; a usable fresh response replaces the entry in the cache.

        Args:
            kind: "json" or "xml", the expected response format.
            url: Full request URL.
            params: Query-string parameters.

        Returns:
            The parsed response body. None means the body was JSON `null`, or the
                server answered 204 No Content.

        Raises:
                ResponseParseError: Invalid JSON, XML, HTML response, or
                    invalid UTF-8 in strict mode.
                PermanentAPIError: Non-retryable HTTP failure.
                TransientAPIError: Retries exhausted or request timeout.
        """
        return await self._get_validated(
            url,
            params,
            kind=kind,
            parse=partial(self._parse_response, kind, url),
        )

    async def _get_validated[T](
        self,
        url: str,
        params: QueryParams | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        kind: parsing.BodyKind | None,
        parse: Callable[[httpx.Response], T],
        invalid_errors: tuple[type[Exception], ...] = (ResponseParseError,),
        validate_cache: bool = False,
    ) -> T:
        """Retrieve and validate a response, replacing an unusable cached record once.

        When requested, run the same parser before cache admission. Only the
        declared validation failures cause refresh; programming errors propagate.
        A fresh invalid response is never automatically retried here.
        """

        def accepts(response: httpx.Response) -> bool:
            try:
                _ = parse(response)
            except invalid_errors:
                return False
            return True

        with _call_context.deadline(self.config.total_timeout):
            with parsing.expecting(
                kind,
                self.config.decode_errors,
                response_check=accepts if validate_cache else None,
            ):
                resp = await self._get(url, params=params, headers=headers)
            try:
                return parse(resp)
            except invalid_errors:
                if not _call_context.came_from_cache(resp):
                    raise
            logger.warning(
                "The unusable response from {url} came from the cache; replacing the cached entry.",
                url=redact_url(url),
            )
            with (
                parsing.expecting(
                    kind,
                    self.config.decode_errors,
                    response_check=accepts if validate_cache else None,
                ),
                _call_context.refreshing_cache(_call_context.cached_at(resp)),
            ):
                resp = await self._get(url, params=params, headers=headers)
            return parse(resp)

    def _parse_response(
        self, kind: Literal["json", "xml"], url: str, resp: httpx.Response
    ) -> parsing.ParsedBody:
        """Parse a successful response's body as JSON or XML (see `_get_parsed`)."""
        if resp.status_code == 204:
            return None
        decode_errors = self.config.decode_errors
        try:
            parsed, repaired = parsing.read_body(
                kind,
                cast(str, resp.headers.get("content-type", "")),
                resp.content,
                decode_errors,
            )
        except parsing.UnusableBodyError as exc:
            logger.error(
                "Unusable {kind} from {url}: {reason}",
                kind=kind.upper(),
                url=redact_url(url),
                reason=type(exc).__name__,
            )
            raise ResponseParseError(
                url=url,
                status_code=resp.status_code,
                response=resp,
                original_error=exc.__cause__ or exc,
            ) from None
        if repaired:
            logger.warning(
                "Invalid UTF-8 bytes in {kind} from {url} were replaced with U+FFFD.",
                kind=kind.upper(),
                url=redact_url(url),
            )
        return parsed

    async def _get_json(
        self, url: str, params: QueryParams | None = None
    ) -> JSONValue | None:
        """GET and parse JSON.

        Returns:
            The parsed JSON value. None means the body was JSON `null`, or the
                server answered 204 No Content.

        Raises:
            ResponseParseError: If the body isn't valid JSON, is an HTML page, or
                (with `decode_errors="strict"`) contains invalid UTF-8.
            PermanentAPIError: When a non-retryable HTTP status code is returned.
            TransientAPIError: When the request still fails after all retries.
        """
        return cast(JSONValue | None, await self._get_parsed("json", url, params))

    async def _get_xml(
        self, url: str, params: QueryParams | None = None
    ) -> ET.Element | None:
        """GET and parse XML.

        Args:
            url: Full request URL.
            params: Query-string parameters.

        Returns:
            The root element of the parsed XML tree, or None if the server
                answered 204 No Content.

        Raises:
            ResponseParseError: If the body isn't well-formed XML, is an HTML page,
                declares an encoding Python can't read, or (with
                `decode_errors="strict"`) contains invalid UTF-8.
            PermanentAPIError: When a non-retryable HTTP status code is returned.
            TransientAPIError: When the request still fails after all retries.
        """
        return cast(ET.Element | None, await self._get_parsed("xml", url, params))

    async def aclose(self) -> None:
        """Close the underlying http client."""
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        """Enter the async context manager and return the client instance."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Ensure the underlying http client is closed when exiting the async context manager."""
        await self.aclose()

    @override
    def __repr__(self) -> str:
        """Return the class and base URL for debugging purposes."""
        return f"{self.__class__.__name__}(base_url={redact_url(self.base_url)!r})"


async def gather_settled[T](*calls: Awaitable[T]) -> list[T | APIError]:
    """Await all calls concurrently, keeping each call's result or API error."""
    results = await asyncio.gather(*calls, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException) and not isinstance(result, APIError):
            raise result
    return cast(list[T | APIError], results)
