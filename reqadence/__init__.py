# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Async foundation for REST API clients with retries, rate limiting, and response caching."""

import os
import sys
from importlib.metadata import PackageNotFoundError, version

from loguru import logger

try:
    __version__ = version("reqadence")
except PackageNotFoundError:
    __version__ = "0.0.0"


logger.disable("reqadence")


LOG_FORMAT: str = (
    "<green>{time:HH:mm:ss}</green> | "
    + "<level>{level: <8}</level> | "
    + "<level>{message}</level>"
)


_HANDLER_IDS: list[int] = []


def enable_logging(
    level_set: int | str,
    stdout_set: bool = True,
    file_path: str | None = None,
    log_format: str = LOG_FORMAT,
    colorize: bool = True,
) -> None:
    """Enable and configure Reqadence logging.

    Args:
        level_set: Minimum logging level, such as `10` / `"DEBUG"` or `20` / `"INFO"`.
        stdout_set: Whether to write logs to standard output.
        file_path: Optional path to a log file.
        log_format: Format string for log messages.
        colorize: Whether to enable colored output for standard output.
    """
    for handler_id in _HANDLER_IDS:
        try:
            logger.remove(handler_id)
        except ValueError:
            pass
    _HANDLER_IDS.clear()

    if stdout_set:
        _HANDLER_IDS.append(
            logger.add(
                sys.stdout,
                level=level_set,
                format=log_format,
                colorize=colorize,
                filter="reqadence",
            )
        )

    if isinstance(file_path, str) and file_path:
        _HANDLER_IDS.append(
            logger.add(
                file_path,
                level=level_set,
                format=log_format,
                colorize=False,
                filter="reqadence",
            )
        )

    logger.enable("reqadence")


def _parse_log_level(value: str | None) -> int | str:
    """Parse a numeric or named log level from an environment variable."""
    if value is None or not value.strip():
        return 20
    stripped = value.strip()
    try:
        return int(stripped)
    except ValueError:
        return stripped.upper()


def _read_bool_env(name: str, default: bool) -> bool:
    """Read and validate a Boolean environment variable.

    Args:
        name: Environment variable name.
        default: Value used when the variable is not set.

    Returns:
        The parsed Boolean value.

    Raises:
        ValueError: If the environment variable is not a valid Boolean.
    """
    value = os.environ.get(name)

    if value is None:
        return default

    normalized = value.strip().lower()

    if normalized in {"true", "1", "yes", "on"}:
        return True

    if normalized in {"false", "0", "no", "off"}:
        return False

    raise ValueError(f"{name} must be a Boolean value, got {value!r}")


def _configure_logging_from_env() -> None:
    """Configure Reqadence logging from environment variables."""
    if not _read_bool_env("REQADENCE_LOG", default=False):
        return

    level = _parse_log_level(os.environ.get("REQADENCE_LOG_LEVEL"))
    stdout = _read_bool_env("REQADENCE_STDOUT", default=True)
    log_file_path = os.environ.get("REQADENCE_LOG_FILE_PATH") or None

    enable_logging(
        level_set=level,
        stdout_set=stdout,
        file_path=log_file_path,
    )


_configure_logging_from_env()
