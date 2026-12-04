# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence


"""Exceptions hierarchical configuration for API requests."""

import httpx


class APIError(Exception):
    """Base class for API failures, distinguishing retryable errors from permanent ones."""

    def __init__(
        self,
        url: str,
        status_code: int | None = None,
        *,
        response: httpx.Response | None = None,
    ) -> None:
        """Base class for API failures, distinguishing retryable errors from permanent ones."""
        self.url: str = url
        """The URL of the API endpoint."""
        self.status_code: int | None = status_code
        """The HTTP status code of the API response, if available."""
        self.response: httpx.Response | None = response
        """The failed HTTP response to determine the cause of the error, if available."""
        message = f"{url} (HTTP {status_code})" if status_code else url
        super().__init__(message)


class PermanentAPIError(APIError):
    """Non-retryable status: a code not in the [`retry policy's`][api.retry.RetryPolicy.retryable_status_codes] set of status codes."""


class TransientAPIError(APIError):
    """A temporary failure that may succeed if retried later. This includes:
    Retries have been exhausted, the API transport failed, or the call timed out
    before a response was received."""


class UnknownOutcomeError(APIError):
    """A request may have been processed by the server, but the outcome is unknown.
    Need to verify the outcome before retrying.
    """


class ResponseParseError(PermanentAPIError):
    """The server gave a successful response, but the body couldn't be used for example,
    malformed JSON or XML, or an HTML page instead of data, an unsupported encoding, or (with
    `decode_errors="strict"`) invalid UTF-8. `response` holds the raw response, and the original exception is chained."""
