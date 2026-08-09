"""Decompose node: syllabus -> atomic learning objectives.

The split that matters is of compound outcomes. "Understand and apply normalization
to design schemas" is three testable claims, not one, and leaving it whole makes the
question "is this assessed?" unanswerable - part of it may be assessed and part not,
and whichever verdict the system picks is wrong about the other half.

Two paths, selected by config, both of which must work:

* `rule` - bullets, then coordinating conjunctions. Always available.
* `llm`  - HF Inference Providers. Degrades to `rule` when no token is present.
"""

from __future__ import annotations

from chorus.config import get_settings
from chorus.decompose import decompose_syllabus
from chorus.graph.state import RunState
from chorus.log import get_logger

logger = get_logger(__name__)


def decompose(state: RunState) -> dict:
    """Produce the objective list for this run.

    Objectives already in state are kept as-is. That is what makes the node safe on a
    resumed run, and it is also how tests inject a fixed objective set without needing
    a syllabus document.
    """
    existing = state.get("objectives") or []
    if existing:
        logger.info("decompose.skip", reason="objectives_already_present", count=len(existing))
        return {}

    settings = get_settings()
    backend = settings.effective_decompose_backend()
    syllabus_text = state.get("syllabus_text") or ""

    logger.info("decompose.start", backend=backend, syllabus_chars=len(syllabus_text))

    if not syllabus_text.strip():
        # No syllabus means no objectives, and an audit of nothing. Recorded as an
        # error rather than an empty success, so it cannot be mistaken for a course
        # that genuinely has no outcomes.
        logger.warning("decompose.no_syllabus")
        return {
            "objectives": [],
            "errors": ["decompose: no syllabus text available; upload a syllabus document"],
        }

    if backend == "llm":  # pragma: no cover - Phase 6
        from chorus.models.llm import decompose_with_llm

        parsed = decompose_with_llm(syllabus_text, settings)
    else:
        parsed = decompose_syllabus(syllabus_text)

    objectives = [
        {
            "objective_id": f"OBJ{index:03d}",
            "text": objective.text,
            "bloom_level": objective.bloom_level,
            "retry_count": 0,
            "search_strategy": "default",
            "human_override": False,
        }
        for index, objective in enumerate(parsed, start=1)
    ]

    logger.info("decompose.done", backend=backend, count=len(objectives))
    return {"objectives": objectives}
