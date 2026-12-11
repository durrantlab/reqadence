# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence


"""Safe URL representations for API diagnostics."""

from urllib.parse import urlsplit, urlunsplit


def redact_url(url: str) -> str:
    """Remove query strings, fragments and user information from diagnostic URLs.

    Paths are retained; credentials embedded in paths are not supported.
    Never use the returned value to construct the outgoing request.
    """
    if any(ord(char) < 32 or ord(char) == 127 for char in url):
        return "[invalid URL]"
    try:
        parts = urlsplit(url)
        if parts.scheme and not parts.netloc:
            return "[invalid URL]"
        return urlunsplit(
            (parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", "")
        )
    except ValueError:
        return "[invalid URL]"
