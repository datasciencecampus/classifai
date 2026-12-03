"""Shared logger creation and verbosity configuration."""

import logging


def make_logs(name: str, *, quiet_mode: bool | None = None) -> logging.Logger:
    """Return a named logger, optionally configuring VectorStore verbosity.

    When quiet_mode is omitted, leave the application's logging configuration
    unchanged. Otherwise, preserve the VectorStore console format and suppress
    verbose HTTP client logs.
    """
    if quiet_mode is not None:
        logging.basicConfig(
            level=logging.WARNING if quiet_mode else logging.INFO,
            format="%(levelname)s - %(message)s",
            force=True,
        )
        for dependency in ("httpcore", "httpx", "urllib3.connectionpool"):
            logging.getLogger(dependency).setLevel(logging.WARNING)

    return logging.getLogger(name)
