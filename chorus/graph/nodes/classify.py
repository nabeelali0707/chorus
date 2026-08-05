"""Classify node: does this candidate actually cover/assess the objective?

This is not similarity, and that distinction is the reason the stage exists. An exam
question reading "Given R(A,B,C) with these functional dependencies, decompose R and
justify" assesses normalization without containing the word. Cosine similarity ranks
it low; a cross-encoder gets it right. Retrieval finds candidates; this decides.

Backends live behind `chorus.models.classifiers`, selected by config. Adding one
must not require touching the graph - which is why this node only ever asks the
registry for "the" classifier and never names a backend.

Phase 1: pass-through. Backends arrive in Phases 3, 4 and 6.
"""

from __future__ import annotations

from chorus.graph.state import ObjectiveState
from chorus.log import get_logger

logger = get_logger(__name__)


def classify(state: ObjectiveState) -> dict:
    """Assign a verdict and confidence to one objective from its retrieved evidence."""
    objective_id = state.get("objective_id")
    logger.info("classify.start", objective_id=objective_id)

    # Phase 3/4/6: for each (objective, candidate) pair ask the configured backend
    # whether the candidate covers (materials) or assesses (papers) the objective,
    # then fold the per-candidate labels into one verdict:
    #   taught + tested       -> taught_and_tested
    #   taught, not tested    -> taught_not_assessed
    #   tested, not taught    -> tested_not_taught   (the one that matters)
    verdict = state.get("verdict")
    confidence = state.get("confidence")

    logger.info(
        "classify.done",
        objective_id=objective_id,
        verdict=verdict,
        confidence=confidence,
    )
    return {"verdict": verdict, "confidence": confidence}
