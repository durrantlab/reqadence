# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence


"""Implementation for the response-body parsing rules shared by BaseAPI and the CachePolicy."""

import contextvars
import json
import xml.etree.ElementTree as ET
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal, cast

import httpx

type JSONValue = (
    str | int | float | bool | None | dict[str, JSONValue] | list[JSONValue]
)
"""Any value representable in JSON."""

type ParsedBody = JSONValue | ET.Element

type BodyKind = Literal["json", "xml"]
type DecodeErrors = Literal["strict", "replace"]
""" Indicates how to handle invalid UTF-8 bytes in a body: either raise an error under strict mode or replace them with U+FFFD under replace mode. """

HTML_TYPES: frozenset[str] = frozenset({"text/html", "application/xhtml+xml"})
"""Content types of an HTML page, which is never API data. XHTML is XML but not data either."""

_PARSE_ERRORS: tuple[type[Exception], ...] = (
    ValueError,
    RecursionError,
    LookupError,
    ET.ParseError,
)
"""Exceptions raised by the JSON or XML parser when the body isn't valid data."""


class UnusableBodyError(Exception):
    """The body isn't usable data i.e., not valid JSON or XML, or an HTML page."""


def is_html(content_type: str) -> bool:
    """Checks if the content type is an HTML page.

    Args:
        content_type: The value of the Content-Type header.

    Returns:
        True if the content type is an HTML page, which is never API data.
    """
    return content_type.split(";")[0].strip().lower() in HTML_TYPES


def _is_html_element(root: ET.Element) -> bool:
    """Checks if a parsed XML document is an HTML page.

    Args:
        root: The root element of the parsed document.

    Returns:
        True if the root element is <html>, plain or in the XHTML namespace.
    """
    return root.tag.rpartition("}")[2].lower() == "html"


def parse_body(
    kind: BodyKind, body: bytes, decode_errors: DecodeErrors
) -> tuple[ParsedBody, bool]:
    """Parse a body as JSON or XML, optionally repairing invalid UTF-8.

    Args:
        kind: The expected body kind, either "json" or "xml".
        body: The raw bytes of the body to parse.
        decode_errors: How to handle invalid UTF-8 bytes, either "strict" or "replace".

    Returns:
        (parsed, repaired). repaired is True when invalid UTF-8 bytes were
            replaced with U+FFFD, which only happens with decode_errors="replace".

    Raises:
        UnusableBodyError: If the body isn't valid JSON or XML, or contains invalid
            UTF-8 with decode_errors="strict".
    """

    def parse(data: bytes | str) -> ParsedBody:
        if kind == "json":
            return cast(JSONValue, json.loads(data))
        return ET.fromstring(data)

    try:
        return parse(body), False
    except _PARSE_ERRORS as exc:
        error = exc
    bad_utf8 = isinstance(error, UnicodeDecodeError)
    if decode_errors == "strict" or not (bad_utf8 or kind == "xml"):
        raise UnusableBodyError("invalid UTF-8" if bad_utf8 else str(error)) from error
    try:
        repaired = body.decode("utf-8", errors="replace")
        return parse(repaired), True
    except _PARSE_ERRORS as exc:
        raise UnusableBodyError(str(exc)) from exc


def read_body(
    kind: BodyKind, content_type: str, body: bytes, decode_errors: DecodeErrors
) -> tuple[ParsedBody, bool]:
    """Parse a body as JSON or XML, ensuring it is not an HTML page.

    Args:
        kind: The expected body kind, either "json" or "xml".
        content_type: The value of the Content-Type header.
        body: The raw bytes of the body to parse.
        decode_errors: How to handle invalid UTF-8 bytes, either "strict" or "replace".

    Returns:
        (parsed, repaired). repaired is True when invalid UTF-8 bytes were
            replaced with U+FFFD, which only happens with decode_errors="replace".

    Raises:
        UnusableBodyError: If the body isn't valid JSON or XML, is an HTML page, or contains invalid UTF-8 with decode_errors="strict".
    """
    if is_html(content_type):
        raise UnusableBodyError("an HTML page, not data")
    parsed, repaired = parse_body(kind, body, decode_errors)
    if kind == "xml" and _is_html_element(cast(ET.Element, parsed)):
        raise UnusableBodyError("an HTML page, not XML data")
    return parsed, repaired


@dataclass(frozen=True, slots=True)
class Expectation:
    """Configuration for what the current call expects to parse, used by BaseAPI and CachePolicy."""

    kind: BodyKind | None
    decode_errors: DecodeErrors
    response_check: Callable[[httpx.Response], bool] | None = None

    def accepts(self, content_type: str, body: bytes) -> bool:
        """Whether the current call will be able to use a body of the given content type and bytes.

        Args:
            content_type: The value of the Content-Type header.
            body: The raw bytes of the body to parse.

        Returns:
            True if the caller will be able to use this body.
        """
        if self.kind is None:
            return True
        try:
            _ = read_body(self.kind, content_type, body, self.decode_errors)
        except UnusableBodyError:
            return False
        return True

    def accepts_response(self, response: httpx.Response) -> bool:
        """Check a decoded response using the endpoint parser when provided."""
        if self.response_check is not None:
            return self.response_check(response)
        return self.accepts(
            cast(str, response.headers.get("content-type", "")),
            response.content,
        )


_EXPECTED: contextvars.ContextVar[Expectation | None] = contextvars.ContextVar(
    "reqadence_expected_body", default=None
)


@contextmanager
def expecting(
    kind: BodyKind | None,
    decode_errors: DecodeErrors,
    *,
    response_check: Callable[[httpx.Response], bool] | None = None,
) -> Generator[None, None, None]:
    """Indicate for the duration of the block, what the current call will parse. This value is per call so concurrent calls
    (e.g. under asyncio.gather) each see only their own.
    """
    token = _EXPECTED.set(Expectation(kind, decode_errors, response_check))
    try:
        yield

    finally:
        _EXPECTED.reset(token)


def current_expectation() -> Expectation | None:
    """What the current call expects to parse, or None."""
    return _EXPECTED.get()
