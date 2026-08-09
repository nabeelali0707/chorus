"""Ingest node: extract, chunk, embed, and index a course's documents.

Idempotent by content hash: re-ingesting a document already in the vector index is a
no-op, so a slide deck is embedded once rather than once per run.

The syllabus is extracted but deliberately *not* indexed. It is the source of the
objectives, not evidence for them - retrieving a syllabus line as proof that its own
objective was taught would be circular, and would make every objective look covered.
"""

from __future__ import annotations

from chorus.config import get_settings
from chorus.graph.state import RunState
from chorus.ingest.service import ingest_course
from chorus.log import get_logger
from chorus.models.registry import get_registry

logger = get_logger(__name__)


def ingest(state: RunState) -> dict:
    """Index any document for this course that is not already indexed."""
    course_id = state.get("course_id")
    logger.info("ingest.start", course_id=course_id)

    settings = get_settings()
    store = get_registry().vector_store()

    result = ingest_course(course_id, settings=settings, store=store)

    errors = [
        f"ingest: document {doc_id} failed: {message}"
        for doc_id, message in result.failed.items()
    ]

    logger.info(
        "ingest.done",
        indexed=len(result.indexed),
        skipped=len(result.skipped),
        failed=len(result.failed),
        syllabus_chars=len(result.syllabus_text),
    )

    return {"syllabus_text": result.syllabus_text, "errors": errors}
