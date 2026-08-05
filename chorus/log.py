"""Structured logging.

A run that fails halfway must be diagnosable, which means every line emitted while
a run is executing carries its ``run_id``. That is bound once via `bind_run` using
a contextvar, so nodes do not have to thread the id through every log call - and
so a line cannot accidentally be emitted without it.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager

import structlog

_configured = False


def configure_logging(level: str = "INFO", fmt: str = "console") -> None:
    """Configure structlog. Idempotent - safe to call from both app and tests."""
    global _configured
    if _configured:
        return

    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=level.upper())

    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if fmt == "json"
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping()[level.upper()]
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _configured = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a logger. Any `run_id` bound by `bind_run` is merged in automatically."""
    return structlog.get_logger(name)


@contextmanager
def bind_run(run_id: str, **extra: object) -> Iterator[None]:
    """Bind `run_id` to every log line emitted inside this context.

    Uses contextvars, so it survives across `await` boundaries within the same
    task - which is what a run executing as a background asyncio task needs.
    """
    tokens = structlog.contextvars.bind_contextvars(run_id=run_id, **extra)
    try:
        yield
    finally:
        structlog.contextvars.reset_contextvars(**tokens)
