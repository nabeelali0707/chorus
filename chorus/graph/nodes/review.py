"""Review node: pause for a human, possibly for days.

This is the node that justifies LangGraph over a plain script, and it has one
non-obvious constraint that governs how it is written:

    On resume, LangGraph restarts the interrupted node **from the top**. Every
    line above the `interrupt()` call runs a second time.

So everything above the call must be pure - recomputing the flagged set from state
is cheap and deterministic, and that is all that happens there. A database write or
a counter increment above the interrupt would silently double on every resume.

Note also that the graph resumes exactly *once*, with one payload, while reviewers
submit verdicts one at a time over an indeterminate period. Those verdicts therefore
accumulate in the application database (`ReviewDecision`) and are replayed here as a
single `Command(resume=...)`. See `chorus.store.entities`.
"""

from __future__ import annotations

from langgraph.types import interrupt

from chorus.graph.state import RunState
from chorus.log import get_logger

logger = get_logger(__name__)


def _review_payload(state: RunState) -> dict:
    """Build the packet shown to a reviewer. Pure: safe to recompute on resume."""
    flagged = [
        obj
        for obj in state.get("objectives", [])
        if obj.get("verdict") == "unresolved"
    ]
    return {
        "run_id": state.get("run_id"),
        "items": [
            {
                "objective_id": obj.get("objective_id"),
                "text": obj.get("text"),
                "bloom_level": obj.get("bloom_level"),
                "confidence": obj.get("confidence"),
                "reasoning": obj.get("reasoning"),
                # Evidence travels with the item: a reviewer cannot adjudicate
                # "was this assessed?" from the objective text alone.
                "material_hits": obj.get("material_hits", []),
                "paper_hits": obj.get("paper_hits", []),
            }
            for obj in flagged
        ],
    }


def review(state: RunState) -> dict:
    """Pause the run if anything needs a human; otherwise fall straight through."""
    payload = _review_payload(state)
    flagged_ids = [item["objective_id"] for item in payload["items"]]

    if not flagged_ids:
        logger.info("review.skip", reason="nothing_flagged")
        return {"flagged_for_review": []}

    logger.info("review.interrupt", flagged=len(flagged_ids))

    # --- Nothing above this line may have side effects. ---
    resolutions: dict[str, str] = interrupt(payload) or {}

    logger.info("review.resumed", resolved=len(resolutions))

    objectives = []
    for obj in state.get("objectives", []):
        oid = obj.get("objective_id")
        if oid in resolutions:
            objectives.append({**obj, "verdict": resolutions[oid], "human_override": True})

    return {
        "flagged_for_review": flagged_ids,
        "resolved": resolutions,
        "objectives": objectives,
    }
