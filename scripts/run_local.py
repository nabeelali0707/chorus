"""Run the API locally.

Equivalent to `uvicorn chorus.api.main:app --reload`, but reads host/port/reload
from the environment so it can be pointed at a different port without remembering
the flags.
"""

from __future__ import annotations

import os

import uvicorn

from chorus.config import get_settings
from chorus.log import configure_logging, get_logger

logger = get_logger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)

    host = os.environ.get("CHORUS_HOST", "127.0.0.1")
    port = int(os.environ.get("CHORUS_PORT", "8000"))
    reload = os.environ.get("CHORUS_RELOAD", "0") == "1"

    logger.info(
        "run_local.start",
        host=host,
        port=port,
        classifier=settings.effective_classifier_backend(),
        llm_available=settings.llm_available,
    )
    uvicorn.run("chorus.api.main:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    main()
