"""FastAPI application factory and lifespan."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from chorus.api import routes_courses, routes_review, routes_runs
from chorus.api.deps import require_api_key
from chorus.config import get_settings
from chorus.log import configure_logging, get_logger
from chorus.runtime import build_runtime, set_runtime
from chorus.store.db import init_db

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start the runtime once per process.

    Models are warmed and the checkpointer opened here rather than lazily in a node,
    so a run never pays a 440MB model load per objective.
    """
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    settings.ensure_dirs()
    init_db(settings)

    runtime = await build_runtime(settings)
    set_runtime(runtime)
    logger.info("app.ready", classifier=settings.effective_classifier_backend())
    try:
        yield
    finally:
        await runtime.shutdown()
        set_runtime(None)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Chorus",
        version="0.1.0",
        description=(
            "Curriculum-assessment alignment auditor. Checks, per learning objective, "
            "whether a syllabus, its teaching materials, and its past papers agree."
        ),
        lifespan=lifespan,
    )

    @app.get("/health", tags=["meta"])
    def health() -> dict:
        """Unauthenticated liveness probe."""
        settings = get_settings()
        return {
            "status": "ok",
            "classifier_backend": settings.effective_classifier_backend(),
            "decompose_backend": settings.effective_decompose_backend(),
            "llm_available": settings.llm_available,
        }

    guarded = [Depends(require_api_key)]
    app.include_router(routes_courses.router, dependencies=guarded)
    app.include_router(routes_runs.router, dependencies=guarded)
    app.include_router(routes_review.router, dependencies=guarded)

    return app


app = create_app()
