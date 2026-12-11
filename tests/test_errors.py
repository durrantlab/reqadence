# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Tests for error classes"""

import httpx
import pytest

from reqadence.api.errors import (
    APIError,
    PermanentAPIError,
    ResponseParseError,
    TransientAPIError,
    UnknownOutcomeError,
)


@pytest.mark.parametrize("status", [None, 404], ids=["no-status", "with-status"])
def test_error_message(status):
    """Test that the error message includes the URL and status code if provided."""
    err = APIError("https://x/y", status_code=status)
    assert err.url == "https://x/y"
    assert err.status_code == status
    if status is None:
        assert str(err) == "https://x/y"
    else:
        assert "404" in str(err)
        assert "https://x/y" in str(err)


@pytest.mark.parametrize(
    "cls, status, permanent, transient",
    [
        (PermanentAPIError, 500, True, False),
        (TransientAPIError, 500, False, True),
        (ResponseParseError, 200, True, False),
        (UnknownOutcomeError, 503, False, False),
    ],
)
def test_error_classification_and_attributes(cls, status, permanent, transient):
    """Test that the error class correctly identifies permanent and transient errors."""
    response = httpx.Response(status)
    err = cls("https://x", status, response=response)
    assert isinstance(err, APIError)
    assert isinstance(err, PermanentAPIError) is permanent
    assert isinstance(err, TransientAPIError) is transient
    assert err.status_code == status
    assert err.response is response
    with pytest.raises(APIError):
        raise err


def test_response_message():
    """Preserve the response and its JSON payload."""
    resp = httpx.Response(404, json={"error": "no entry 9XYZ"})
    err = PermanentAPIError("https://x/y", 404, response=resp)
    assert err.response is resp
    assert err.response.json() == {"error": "no entry 9XYZ"}


def test_response_defaults_to_none():
    """If no response is provided, the response attribute should be None."""
    assert APIError("https://x/y", 500).response is None


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://example.test/x?key=SECRET&limit=5#SECRET", "https://example.test/x"),
        ("https://user:SECRET@example.test:8443/x", "https://example.test:8443/x"),
        ("core/entry/6oav?token=SECRET", "core/entry/6oav"),
        ("https://[SECRET/x", "[invalid URL]"),
    ],
)
def test_error_url_redacts_credentials(url, expected):
    """Test that diagnostic URLs omit query values, userinfo and fragments."""
    error = PermanentAPIError(url, 403)
    assert error.url == expected
    assert str(error) == f"{expected} (HTTP 403)"
    assert "SECRET" not in repr(error)
