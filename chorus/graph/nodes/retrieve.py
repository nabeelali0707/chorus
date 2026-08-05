"""Retrieve node: gather candidate evidence for one objective.

Two independent retrievals per objective - one over materials, one over papers.
They are separate because the corpora are chunked differently (continuous prose
versus discrete numbered questions), so they need independent top-k and independent
score normalisation. Fusing them into one index would let a long slide deck crowd
out the single exam question that actually matters.

Phase 1: pass-through. Hybrid dense+BM25 retrieval with RRF arrives in Phase 2.
"""

from __future__ import annotations

from chorus.graph.state import ObjectiveState
from chorus.log import get_logger

logger = get_logger(__name__)


def retrieve(state: ObjectiveState) -> dict:
    """Retrieve material and paper candidates at the current search strategy."""
    strategy = state.get("search_strategy", "default")
    logger.info(
        "retrieve.start",
        objective_id=state.get("objective_id"),
        strategy=strategy,
        retry_count=state.get("retry_count", 0),
    )

    # Phase 2: dense + BM25 per corpus, fused with reciprocal rank fusion.
    # Encoding is batched over the whole candidate list - never one item at a time.
    material_hits = state.get("material_hits") or []
    paper_hits = state.get("paper_hits") or []

    logger.info(
        "retrieve.done",
        objective_id=state.get("objective_id"),
        materials=len(material_hits),
        papers=len(paper_hits),
    )
    return {"material_hits": material_hits, "paper_hits": paper_hits}
