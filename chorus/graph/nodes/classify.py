"""Classify node: does this candidate actually cover/assess the objective?

Not similarity, and that distinction is why the stage exists. An exam question
reading "Given R(A,B,C) with these functional dependencies, decompose R and justify"
assesses normalization without containing the word; cosine similarity ranks it low.
Retrieval finds candidates, this decides.

The node names no backend - it asks the registry for "the" classifier - so adding a
backend never touches the graph.

Folding per-candidate judgements into a verdict:

    taught  and tested      -> taught_and_tested
    taught, not tested      -> taught_not_assessed
    tested, not taught      -> tested_not_taught     (the one that matters)
    neither                 -> taught_not_assessed   (see below)

The "neither" case is deliberately *not* `tested_not_taught`. An objective absent
from both corpora is a gap in the audit's inputs, not evidence of a curriculum
failure, and reporting it as the serious verdict would cry wolf on every objective
whose material simply was not uploaded.
"""

from __future__ import annotations

from chorus.graph.state import ObjectiveState
from chorus.log import get_logger
from chorus.models.registry import get_registry

logger = get_logger(__name__)


def _judge_corpus(classifier: object, objective: str, hits: list[dict]) -> tuple[bool, float, list]:
    """Judge one corpus's candidates. Returns (any_covers, best_confidence, supporting)."""
    if not hits:
        return False, 0.0, []

    texts = [hit.get("text_snippet") or "" for hit in hits]
    scores = [float(hit.get("retrieval_score") or 0.0) for hit in hits]

    # One batched call for every candidate, never one call per candidate.
    judgements = classifier.classify_batch(  # type: ignore[attr-defined]
        objective, texts, retrieval_scores=scores
    )

    supporting = [
        {**hit, "classifier_confidence": confidence, "classifier_reasoning": reasoning}
        for hit, (label, confidence, reasoning) in zip(hits, judgements, strict=True)
        if label == "covers"
    ]

    covering = [conf for label, conf, _ in judgements if label == "covers"]
    if covering:
        # At least one candidate covers, and confidence is in the best of them.
        return True, max(covering), supporting

    # Nothing covered. Confidence in that conclusion is bounded by the candidate we
    # were *least* sure about rejecting - concluding "absent" requires rejecting every
    # candidate, so one borderline near-miss should make the whole conclusion doubtful.
    # That near-miss is precisely the candidate that might really be coverage.
    #
    # Note these confidences are already confidence-in-the-label (see `Classifier`),
    # so they are used directly. Inverting them here would turn a confident absence
    # into an apparent coin-flip and send every `tested_not_taught` to human review.
    weakest_rejection = min((conf for _, conf, _ in judgements), default=0.0)
    return False, weakest_rejection, []


def classify(state: ObjectiveState) -> dict:
    """Assign a verdict and confidence to one objective from its retrieved evidence."""
    objective_id = state.get("objective_id")
    objective_text = state.get("text") or ""
    logger.info("classify.start", objective_id=objective_id)

    classifier = get_registry().classifier()

    taught, taught_conf, material_support = _judge_corpus(
        classifier, objective_text, state.get("material_hits") or []
    )
    tested, tested_conf, paper_support = _judge_corpus(
        classifier, objective_text, state.get("paper_hits") or []
    )

    if taught and tested:
        verdict = "taught_and_tested"
    elif tested and not taught:
        verdict = "tested_not_taught"
    else:
        # Covers both "taught but not examined" and "absent from both corpora"; see
        # the module docstring for why the latter is not the serious verdict.
        verdict = "taught_not_assessed"

    # The verdict is only as trustworthy as its weaker half, so confidence is the
    # minimum rather than the mean - averaging would let a confident "taught" mask
    # a coin-flip "tested" and push a doubtful objective past the review gate.
    confidence = min(taught_conf, tested_conf)

    reasoning = (
        f"materials: {'covered' if taught else 'no coverage'} "
        f"({len(material_support)} supporting); "
        f"papers: {'assessed' if tested else 'not assessed'} "
        f"({len(paper_support)} supporting)"
    )

    logger.info(
        "classify.done",
        objective_id=objective_id,
        verdict=verdict,
        confidence=round(confidence, 4),
        backend=getattr(classifier, "name", "unknown"),
    )

    return {
        "verdict": verdict,
        "confidence": confidence,
        "reasoning": reasoning,
        # Narrow the evidence to what actually supported the verdict, so a reviewer
        # reads the three chunks that mattered rather than all sixteen retrieved.
        "material_hits": material_support or state.get("material_hits") or [],
        "paper_hits": paper_support or state.get("paper_hits") or [],
    }
