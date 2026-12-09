# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Tests for retry behavior."""

import random
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from reqadence.api.retry import RetryPolicy, parse_retry_after


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"max_attempts": 0}, id="attempts-zero"),
        pytest.param({"initial_backoff": -1.0}, id="negative-initial"),
        pytest.param(
            {"initial_backoff": 1.0, "max_backoff": 0.5}, id="cap-below-initial"
        ),
        pytest.param({"backoff_factor": 0.5}, id="factor-below-one"),
        pytest.param({"initial_backoff": "1"}, id="initial-backoff-string"),
        pytest.param({"max_backoff": True}, id="max-backoff-bool"),
    ]
    + [
        pytest.param({"max_attempts": value}, id=f"attempts-{value!r}")
        for value in (2.5, float("nan"), float("inf"), True, "3", None)
    ]
    + [
        pytest.param({field: value}, id=f"{field}-{value}")
        for field in ("initial_backoff", "max_backoff", "backoff_factor")
        for value in (float("nan"), float("inf"))
    ],
)
def test_invalid_config_raises(kwargs):
    """Test that invalid RetryPolicy configuration values raise ValueError."""
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)


def test_policy_is_frozen_and_normalized():
    """A validated policy can't be changed, and accepted inputs are normalized."""
    p = RetryPolicy(retryable_status_codes={429, 503})
    assert p.retryable_status_codes == frozenset({429, 503})
    assert isinstance(p.retryable_status_codes, frozenset)
    with pytest.raises(FrozenInstanceError):
        p.max_attempts = 0  # type: ignore[misc]


def test_valid_boundary_values():
    """The exact boundary values are accepted."""
    p = RetryPolicy(
        max_attempts=1, initial_backoff=0.0, max_backoff=0.0, backoff_factor=1.0
    )
    assert p.max_attempts == 1


def test_backoff_ceiling_grows_then_caps():
    """Ceiling is exponential in the attempt number, capped at max_backoff."""
    p = RetryPolicy(initial_backoff=1.0, backoff_factor=2.0, max_backoff=30.0)
    assert p._backoff_ceiling(1) == 1.0
    assert p._backoff_ceiling(2) == 2.0
    assert p._backoff_ceiling(3) == 4.0
    assert p._backoff_ceiling(5) == 16.0
    assert p._backoff_ceiling(6) == 30.0
    assert p._backoff_ceiling(10) == 30.0


@pytest.mark.parametrize("attempt", [1, 2, 3, 4, 5])
def test_backoff_delay_within_full_jitter_range(attempt):
    """Full jitter keeps the delay in [0, ceiling(attempt)]."""
    p = RetryPolicy(random_gen=random.Random(0))
    delay = p.backoff_delay(attempt)
    assert 0.0 <= delay <= p._backoff_ceiling(attempt)


def test_backoff_delay_seed():
    """Two policies sharing a seed produce identical delay sequences."""
    a = RetryPolicy(random_gen=random.Random(1234))
    b = RetryPolicy(random_gen=random.Random(1234))
    assert [a.backoff_delay(i) for i in range(1, 6)] == [
        b.backoff_delay(i) for i in range(1, 6)
    ]


def test_backoff_ceiling_overflow_behavior():
    """Test that _backoff_ceiling handles never overflow."""
    p = RetryPolicy()
    assert p._backoff_ceiling(2_000) == p.max_backoff
    assert 0.0 <= p.backoff_delay(10_000) <= p.max_backoff
    assert RetryPolicy(backoff_factor=1e300)._backoff_ceiling(3) == 30.0
    assert RetryPolicy(initial_backoff=0.0)._backoff_ceiling(2_000) == 0.0
    tiny = RetryPolicy(initial_backoff=1e-300, backoff_factor=10.0, max_backoff=1e20)
    assert tiny._backoff_ceiling(320) == pytest.approx(1e19)


_NOW = datetime(2026, 11, 30, 12, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("120", 120.0),
        ("2.5", 2.5),
        ("0", 0.0),
        ("Mon, 30 Nov 2026 12:01:30 GMT", 90.0),
        ("Monday, 30-Nov-26 12:01:30 GMT", 90.0),
        ("Mon Nov 30 12:01:30 2026", 90.0),
        ("Mon, 30 Nov 2026 11:00:00 GMT", 0.0),
        ("-5", None),
        ("inf", None),
        ("nan", None),
        ("soon", None),
        ("", None),
    ],
)
def test_retry_after_parsing(value, expected):
    """Test that the retry-after header is parsed correctly"""
    assert parse_retry_after(value, now=_NOW) == expected
