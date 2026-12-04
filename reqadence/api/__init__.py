# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Initialize the API package."""

from .base import (
    DEFAULT_RATE_PER_SECOND,
    APIResponseType,
    BaseAPI,
    ClientConfig,
    QueryParams,
    gather_settled,
)
from .cache import AlwaysCachePolicy, CachePolicy, RFCCachePolicy
from .errors import (
    APIError,
    PermanentAPIError,
    ResponseParseError,
    TransientAPIError,
    UnknownOutcomeError,
)
from .parsing import JSONValue
from .retry import RetryPolicy

__all__: list[str] = [
    "DEFAULT_RATE_PER_SECOND",
    "APIError",
    "APIResponseType",
    "AlwaysCachePolicy",
    "BaseAPI",
    "CachePolicy",
    "ClientConfig",
    "JSONValue",
    "PermanentAPIError",
    "QueryParams",
    "RFCCachePolicy",
    "ResponseParseError",
    "RetryPolicy",
    "TransientAPIError",
    "UnknownOutcomeError",
    "gather_settled",
]
