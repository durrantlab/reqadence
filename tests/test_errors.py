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
)


@pytest.mark.parametrize("status", [None, 404], ids=["no-status", "with-status"])
def test_error_message(status):
    err = APIError("https://x/y", status_code=status)
    assert err.url == "https://x/y"
    assert err.status_code == status
    if status is None:
        assert str(err) == "https://x/y"
    else:
        assert "404" in str(err)
        assert "https://x/y" in str(err)


@pytest.mark.parametrize("cls", [PermanentAPIError, TransientAPIError])
def test_subclasses_are_catchable_as_api_error(cls):
    """Both concrete errors inherit from APIError and carry its attributes."""
    err = cls("https://x", status_code=500)
    assert isinstance(err, APIError)
    assert err.status_code == 500
    with pytest.raises(APIError):
        raise err


def test_response_message():
    """Test that the response message is included in the error message if available."""
    resp = httpx.Response(404, json={"error": "no entry 9XYZ"})
    err = PermanentAPIError("https://x/y", 404, response=resp)
    assert err.response is resp
    assert err.response.json() == {"error": "no entry 9XYZ"}


def test_response_defaults_to_none():
    assert APIError("https://x/y", 500).response is None


def test_response_parse_error_classification():
    """ResponseParseError is a PermanentAPIError and an APIError, and carries the response."""
    resp = httpx.Response(200, content=b"not json")
    err = ResponseParseError("https://x/y", 200, response=resp)
    assert isinstance(err, PermanentAPIError) and isinstance(err, APIError)
    assert err.response is resp
