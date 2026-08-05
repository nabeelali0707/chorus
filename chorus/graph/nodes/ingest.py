"""Ingest node: extract, chunk, embed, and index a course's documents.

Phase 1: pass-through. Real extraction and indexing arrive in Phase 2.
"""

from __future__ import annotations

from chorus.graph.state import RunState
from chorus.log import get_logger

logger = get_logger(__name__)


def ingest(state: RunState) -> dict:
    """Index any document for this course that is not already indexed.

    Idempotent by content hash: re-ingesting the same document is a no-op, so a
    slide deck is never re-embedded on a second run.
    """
    logger.info("ingest.start", course_id=state.get("course_id"))
    # Phase 2: extract -> chunk -> embed -> Chroma upsert, keyed by content hash.
    logger.info("ingest.done", indexed=0)
    return {}
