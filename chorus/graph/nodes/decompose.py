"""Decompose node: syllabus -> atomic learning objectives.

The split that matters is of compound outcomes. "Understand and apply normalization
to design schemas" is three testable claims, not one, and leaving it whole makes the
question "is this assessed?" unanswerable - part of it may be and part may not.

Two paths, selected by config, both of which must work:

* `rule` - bullets, then coordinating conjunctions. Always available.
* `llm`  - HF Inference Providers. Degrades to `rule` when no token is present.
"""

from __future__ import annotations

from chorus.config import get_settings
from chorus.graph.state import RunState
from chorus.log import get_logger

logger = get_logger(__name__)


def decompose(state: RunState) -> dict:
    """Produce the objective list for this run.

    If objectives are already present in state they are kept as-is. That is what
    makes the node safe on a resumed run, and it is also how tests inject a fixed
    objective set without needing a syllabus document.
    """
    existing = state.get("objectives") or []
    if existing:
        logger.info("decompose.skip", reason="objectives_already_present", count=len(existing))
        return {}

    settings = get_settings()
    backend = settings.effective_decompose_backend()
    logger.info("decompose.start", backend=backend)

    # Phase 3: rule-based splitter over the ingested syllabus text.
    # Phase 6: LLM splitter, falling back to the rule path without a token.
    objectives: list = []

    logger.info("decompose.done", backend=backend, count=len(objectives))
    return {"objectives": objectives}
