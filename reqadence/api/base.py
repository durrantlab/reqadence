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
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from types import TracebackType
from typing import Any, Literal, Self, cast, override  # Literal: FIX-25; Any: FIX-29

import httpx
from aiolimiter import AsyncLimiter
from loguru import logger

from reqadence.api import parsing  # FIX-29
from reqadence.api.errors import (
    APIError,
    PermanentAPIError,
    ResponseParseError,
    TransientAPIError,
)
from reqadence.api.retry import RetryPolicy, parse_retry_after  # FIX-31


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
)
"""RequestError subclasses that are reported as PermanentAPIError at once, not retried."""

type JSONValue = (
    str | int | float | bool | None | dict[str, "JSONValue"] | list["JSONValue"]
)

"""Alias for any value representable in JSON to allow type hinting of JSON responses."""

type QueryParams = dict[str, str | int | float | bool | None]
"""Alias for query parameters to allow type hinting of query parameters in requests."""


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

    decode_errors: Literal["strict", "replace"] = "strict"
    """Configure how `_get_json` / `_get_xml` handle invalid UTF-8: "strict" raises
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
                Defaults to [ClientConfig][api.base.ClientConfig] if none is provided.
            rate_limiter: AsyncLimiter instance for rate limiting. Defaults to
                [DEFAULT_RATE_PER_SECOND][api.base.DEFAULT_RATE_PER_SECOND] If none is provided.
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
        self._client: httpx.AsyncClient = client_factory(
            base_url=self.base_url,
            headers=self._default_headers(),
            timeout=self.config.timeout,
            follow_redirects=True,
            event_hooks={"request": [self._drop_credentials]},
        )
        self._sleep: Callable[[float], Awaitable[None]] = sleep

    def _default_headers(self) -> dict[str, str]:
        """Return default request headers for the session.
            Sets the Accept header for the configured response format.

        Returns:
            A dict containing at least `accept` set to `application/json` or
                `application/xml, text/xml` depending on the configured response format.
                Any additional headers provided in the `[ClientConfig][api.base.ClientConfig]
                may overwrite the defaults to add or replace headers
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

    async def _drop_credentials(self, request: httpx.Request) -> None:
        """Strip private headers (credentials, and every configured header not in
        PUBLIC_HEADERS) from requests to a different origin than base_url."""
        url = request.url
        if (url.scheme, url.host, url.port) != self._origin:
            private = [
                name
                for name in request.headers.keys()
                if name.lower() in self._private_headers
            ]
            for name in private:
                del request.headers[name]

    def _classify(self, resp: httpx.Response) -> _Action:
        """Classify the action to take based on the HTTP status code."""
        if resp.status_code in self.config.retry_policy.retryable_status_codes:
            return _Action.RETRY
        if not resp.is_success:
            return _Action.FAIL
        return _Action.RETURN

    def _retry_delay(self, resp: httpx.Response | None, attempt: int) -> float | None:
        """Use the Retry-After header if present and usable, otherwise the backoff delay.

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
                if seconds > self.config.retry_policy.max_backoff:
                    return None
                return seconds
            logger.warning(
                "Invalid Retry-After header value: {value}. Falling back to backoff delay.",
                value=retry_after,
            )
        return self.config.retry_policy.backoff_delay(attempt)

    async def _request(
        self,
        method: str,
        url: str,
        params: QueryParams | None = None,
        json: JSONValue | None = None,
        *,
        idempotent: bool | None = None,
    ) -> httpx.Response:
        """Make an HTTP request with automatic retries on transient errors and rate
        limiting.

        Args:
            method: HTTP verb (GET, POST)
            url: Full request URL.
            params: Query-string parameters.
            json: JSON body (for POST/PUT).
            idempotent: Whether the request would be resend after a TransientAPIError. Defaults to True for GET,
                HEAD, OPTIONS, PUT, DELETE and TRACE, and False otherwise.

        Returns:
           Successful `httpx.Response` object.

        Raises:
            PermanentAPIError: When a non-retryable HTTP status code is returned.
            TransientAPIError: When all retry attempts are exhausted, a transport error
                occurs, a non-idempotent request fails after it may already have
                been processed (it is not resent), or the call takes longer than
                `ClientConfig.total_timeout`.
        """
        try:
            async with asyncio.timeout(self.config.total_timeout):
                return await self._send_with_retries(
                    method, url, params, json, idempotent
                )
        except TimeoutError as exc:
            logger.error(
                "{method} {url} took longer than total_timeout ({limit} s).",
                method=method.upper(),
                url=url,
                limit=self.config.total_timeout,
            )
            raise TransientAPIError(url=url) from exc

    async def _send_with_retries(
        self,
        method: str,
        url: str,
        params: QueryParams | None,
        json: JSONValue | None,
        idempotent: bool | None,
    ) -> httpx.Response:
        """Run the attempts for `_request` (see there for arguments and errors)."""
        last_exception: Exception | None = None
        last_resp: httpx.Response | None = None
        max_attempts = self.config.retry_policy.max_attempts
        if idempotent is None:
            idempotent = method.upper() in _IDEMPOTENT_METHODS
        for attempt in range(1, max_attempts + 1):
            try:
                async with self.rate_limiter:
                    resp = await self._client.request(
                        method,
                        url,
                        params=params,
                        json=json,
                    )
            except httpx.InvalidURL as exc:
                logger.error("Invalid URL {url!r}: {exc}", url=url, exc=exc)
                raise PermanentAPIError(url=url) from exc
            except _CANNOT_SUCCEED_ERRORS as exc:
                logger.error("Request to {url} can't succeed: {exc}", url=url, exc=exc)
                raise PermanentAPIError(url=url) from exc
            except httpx.RequestError as exc:
                last_exception = exc
                last_resp = None
                logger.error(
                    "Request error for {url} (attempt {n}/{max}): {exc}",
                    url=url,
                    n=attempt,
                    max=max_attempts,
                    exc=exc,
                )
                if not idempotent and not isinstance(exc, _NOT_SENT_ERRORS):
                    raise TransientAPIError(url=url) from exc
            else:
                last_resp = resp
                last_exception = None
                match self._classify(resp):
                    case _Action.RETURN:
                        return resp
                    case _Action.FAIL:
                        logger.error(
                            "Request failed for {url} with HTTP {code}.",
                            url=url,
                            code=resp.status_code,
                        )
                        raise PermanentAPIError(
                            url=url, status_code=resp.status_code, response=resp
                        )
                    case _Action.RETRY:
                        if not idempotent and resp.status_code not in (408, 429):
                            logger.error(
                                "Not resending {method} {url} after HTTP {code}: it may already have been processed.",
                                method=method.upper(),
                                url=url,
                                code=resp.status_code,
                            )
                            raise TransientAPIError(
                                url=url,
                                status_code=resp.status_code,
                                response=resp,
                            )
                        logger.warning(
                            "Retrying {url} after HTTP {code} ({n}/{max})",
                            url=url,
                            code=resp.status_code,
                            n=attempt,
                            max=max_attempts,
                        )
            if attempt < max_attempts:
                delay = self._retry_delay(last_resp, attempt)
                if delay is None:
                    assert last_resp is not None
                    logger.error(
                        "Giving up on {url}: HTTP {code} asked to wait {after!r} "
                        "(Retry-After), longer than max_backoff ({cap} s).",
                        url=url,
                        code=last_resp.status_code,
                        after=last_resp.headers.get("retry-after"),
                        cap=self.config.retry_policy.max_backoff,
                    )
                    raise TransientAPIError(
                        url=url, status_code=last_resp.status_code, response=last_resp
                    )
                logger.info("Waiting {delay:.2f} seconds before retrying.", delay=delay)
                await self._sleep(delay)
        tail_msg = f"Last exception: {last_exception}" if last_exception else ""
        logger.error(
            "All {max} attempts failed for {url}. {tail}",
            max=max_attempts,
            url=url,
            tail=tail_msg,
        )
        raise TransientAPIError(
            url=url,
            status_code=last_resp.status_code if last_resp is not None else None,
            response=last_resp,
        ) from last_exception

    async def _get(self, url: str, params: QueryParams | None = None) -> httpx.Response:
        """Shorthand for a GET request."""
        return await self._request("GET", url, params=params)

    async def _post(
        self,
        url: str,
        json: JSONValue | None = None,
        params: QueryParams | None = None,
        *,
        idempotent: bool = False,
    ) -> httpx.Response:
        """Shorthand for a POST request."""
        return await self._request(
            "POST",
            url,
            json=json,
            params=params,
            idempotent=idempotent,
        )

    async def _get_parsed(
        self, kind: Literal["json", "xml"], url: str, params: QueryParams | None
    ) -> Any:
        """GET and parse a response body as JSON or XML.
        Args:
            kind: "json" or "xml", the expected response format.
            url: Full request URL.
            params: Query-string parameters.
        Returns:
            The parsed response body. None means the body was JSON `null`, or the
                server answered 204 No Content.
        Raises:
            ResponseParseError: If the body isn't valid JSON or XML, is an HTML page,
                or (with `decode_errors="strict"`) contains invalid UTF-8.
            PermanentAPIError: When a non-retryable HTTP status code is returned.
            TransientAPIError: When the request still fails after all retries.
        """
        decode_errors = self.config.decode_errors
        with parsing.expecting(kind, decode_errors):
            resp = await self._get(url, params=params)
        if resp.status_code == 204:
            return None
        try:
            parsed, repaired = parsing.read_body(
                kind,
                resp.headers.get("content-type", ""),
                resp.content,
                decode_errors,
            )
        except parsing.UnusableBodyError as exc:
            logger.error(
                "Unusable {kind} from {url}: {reason}",
                kind=kind.upper(),
                url=url,
                reason=exc,
            )
            raise ResponseParseError(
                url=url, status_code=resp.status_code, response=resp
            ) from (exc.__cause__ or exc)
        if repaired:
            logger.warning(
                "Invalid UTF-8 bytes in {kind} from {url} were replaced with U+FFFD.",
                kind=kind.upper(),
                url=url,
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
        return f"{self.__class__.__name__}(base_url={self.base_url!r})"


async def gather_settled[T](*calls: Awaitable[T]) -> list[T | APIError]:
    """Await all calls concurrently, keeping each call's result or API error."""
    results = await asyncio.gather(*calls, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException) and not isinstance(result, APIError):
            raise result
    return cast(list[T | APIError], results)
