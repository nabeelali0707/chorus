"""Retrieve node: gather candidate evidence for one objective.

Two independent retrievals per objective - one over materials, one over papers.
Separate because the corpora are chunked differently (continuous prose versus
discrete numbered questions), so they need independent top-k and independent score
normalisation. Fusing them into one index would let a hundred-slide deck crowd out
the single exam question that decides the verdict.

Retrieval is hybrid: dense embeddings plus BM25, fused by reciprocal rank fusion.
See `chorus.retrieval` for why RRF rather than score normalisation.
"""

from __future__ import annotations

from chorus.config import get_settings
from chorus.graph.state import ObjectiveState
from chorus.log import get_logger
from chorus.models.registry import get_registry
from chorus.retrieval import hybrid_search

logger = get_logger(__name__)

# How each escalation step widens the search. `default` is the configured top-k;
# later steps trade precision for recall before giving up on an objective entirely.
STRATEGY_MULTIPLIER = {"default": 1, "widened": 2, "full_document": 4}


def retrieve(state: ObjectiveState) -> dict:
    """Retrieve material and paper candidates at the current search strategy."""
    objective_id = state.get("objective_id")
    objective_text = state.get("text") or ""
    strategy = state.get("search_strategy", "default")
    multiplier = STRATEGY_MULTIPLIER.get(strategy, 1)

    logger.info(
        "retrieve.start",
        objective_id=objective_id,
        strategy=strategy,
        retry_count=state.get("retry_count", 0),
    )

    settings = get_settings()
    registry = get_registry()
    course_id = state.get("course_id")

    if not objective_text or not course_id:
        logger.warning("retrieve.skipped", objective_id=objective_id, reason="missing_input")
        return {"material_hits": [], "paper_hits": []}

    store = registry.vector_store()
    embedder = registry.embedder()

    # One encode call for the objective, reused across both corpora.
    query_vector = embedder.embed_queries([objective_text])[0]

    def search(corpus: str, top_k: int) -> list[dict]:
        candidates = hybrid_search(
            query=objective_text,
            query_vector=query_vector,
            store=store,
            course_id=course_id,
            corpus=corpus,
            top_k=top_k * multiplier,
            dense_top_k=settings.dense_top_k * multiplier,
            bm25_top_k=settings.bm25_top_k * multiplier,
            rrf_k=settings.rrf_k,
        )
        return [c.to_evidence() for c in candidates]

    material_hits = search("material", settings.material_top_k)
    paper_hits = search("paper", settings.paper_top_k)

    logger.info(
        "retrieve.done",
        objective_id=objective_id,
        materials=len(material_hits),
        papers=len(paper_hits),
    )
    return {"material_hits": material_hits, "paper_hits": paper_hits}
