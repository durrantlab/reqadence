# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence


"""Retry configuration for asynchronous API requests."""

import email.utils
import math
import operator
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime


def _validate_finite_number(name: str, value: object) -> None:
    """Validate that a value is a finite number, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {value!r}")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value}")


@dataclass(slots=True, frozen=True)
class RetryPolicy:
    """Configuration for retrying API requests on transient errors."""

    max_attempts: int = 5

    """Maximum number of retry attempts, including the initial request. Must be >= 1"""

    initial_backoff: float = 1.0

    """Initial delay time in seconds before the first retry attempt. Must be >= 0.0"""

    max_backoff: float = 30.0

    """Upper limit in seconds for any single wait and how long a
    server may ask the client to wait (Retry-After). A server asking for longer raises TransientAPIError instead of retrying early."""

    backoff_factor: float = 2.0

    """Multiplier factor applied to the backoff with each consecutive attempt. Must be >= 1.0."""

    retryable_status_codes: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
    """HTTP status codes that should trigger a retry instead of returning immediate
    failure."""

    random_gen: random.Random = field(
        default_factory=random.Random, repr=False, compare=False
    )

    """Source of randomness for jitter. Seed it for deterministic retries."""

    def __post_init__(self) -> None:
        """Validate the retry policy fields after initialization.

        Raises:
            ValueError: If any field has an invalid value or type.
        """
        attempts: object = self.max_attempts
        try:
            if isinstance(attempts, bool):
                raise TypeError
            count = operator.index(attempts)  # type: ignore[arg-type]  # accepts numpy ints
        except TypeError:
            raise ValueError(
                f"max_attempts must be an int >= 1, got {attempts!r}"
            ) from None
        if count < 1:
            raise ValueError(f"max_attempts must be an int >= 1, got {count}")
        object.__setattr__(self, "max_attempts", count)
        _validate_finite_number("initial_backoff", self.initial_backoff)
        _validate_finite_number("max_backoff", self.max_backoff)
        _validate_finite_number("backoff_factor", self.backoff_factor)
        if self.initial_backoff < 0.0:
            raise ValueError(
                f"initial_backoff must be >= 0.0, got {self.initial_backoff}"
            )
        if self.max_backoff < self.initial_backoff:
            raise ValueError(
                f"max_backoff must be >= initial_backoff, got {self.max_backoff}"
            )
        if self.backoff_factor < 1.0:
            raise ValueError(
                f"backoff_factor must be >= 1.0, got {self.backoff_factor}"
            )
        object.__setattr__(
            self, "retryable_status_codes", frozenset(self.retryable_status_codes)
        )

    def _backoff_ceiling(self, attempt: int) -> float:
        """Calculate the deterministic backoff ceiling for a given retry attempt.

        Args:
            attempt: Current retry attempt number (1-based).

        Returns:
            The capped exponential time in seconds for the given attempt.
        """
        if self.initial_backoff == 0.0:
            return 0.0
        try:
            growth = self.backoff_factor ** (attempt - 1)
        except OverflowError:
            log_ceiling = math.log(self.initial_backoff) + (attempt - 1) * math.log(
                self.backoff_factor
            )
            if log_ceiling >= math.log(self.max_backoff):
                return self.max_backoff
            return math.exp(log_ceiling)
        return min(self.max_backoff, self.initial_backoff * growth)

    def backoff_delay(self, attempt: int) -> float:
        """Return the total backoff delay for a given retry attempt using full jitter

        Args:
            attempt: Current retry attempt number (1-based).

        Returns:
            A jittered delay value in seconds between 0 and the capped exponential
                backoff for the given attempt.
        """
        return self.random_gen.uniform(0, self._backoff_ceiling(attempt))


def parse_retry_after(value: str, *, now: datetime | None = None) -> float | None:
    """Return a Retry-After value as seconds to wait (>= 0), or None if unusable.

    Args:
        value: The header value with either delay-seconds ("120") or an HTTP date
            ("Wed, 21 Oct 2026 07:28:00 GMT", plus the obsolete RFC 850 and asctime
            forms). A past date is treated as 0 seconds. Non-numeric, non-date values are rejected.
        now: The current time, for tests. Defaults to now in UTC.
    """
    try:
        seconds = float(value)
    except ValueError:
        pass
    else:
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    current = now if now is not None else datetime.now(UTC)
    return max(0.0, (when - current).total_seconds())
