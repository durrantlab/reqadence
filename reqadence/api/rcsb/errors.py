# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence


"""Exceptions specific to RCSB payload validation."""

import httpx

from reqadence.api.errors import PermanentAPIError
from reqadence.api.parsing import JSONValue


class RCSBPayloadError(PermanentAPIError):
    """An RCSB response contains invalid or inconsistent data needing review."""

    def __init__(
        self,
        url: str,
        message: str,
        *,
        payload: JSONValue = None,
        response: httpx.Response | None = None,
    ) -> None:
        """Preserve the request endpoint and invalid payload for diagnosis."""
        super().__init__(
            url,
            response.status_code if response is not None else None,
            response=response,
        )
        self.payload: JSONValue = payload
        self.args: tuple[object, ...] = (f"{self.url}: {message}",)
