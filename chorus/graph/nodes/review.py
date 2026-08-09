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


RESOLUTIONS_KEY = "resolutions"


def resume_payload(resolutions: dict[str, str]) -> dict:
    """Wrap resolutions for `Command(resume=...)`.

    The wrapper exists for one reason: **an empty resume value does not resume.**
    LangGraph treats a falsy payload as "no value supplied", so `Command(resume={})`
    restarts the node and interrupts again - leaving a run stuck in `awaiting_review`
    forever with no error to explain it. That is a reachable state: a reviewer is
    entitled to resume having decided nothing, accepting `unresolved` for everything.

    Wrapping makes the payload always truthy, so resuming with zero decisions works.
    """
    return {RESOLUTIONS_KEY: dict(resolutions)}


def _unwrap(answer: object) -> dict[str, str]:
    """Read resolutions back out, tolerating a bare mapping."""
    if not isinstance(answer, dict):
        return {}
    inner = answer.get(RESOLUTIONS_KEY)
    if isinstance(inner, dict):
        return inner
    return {k: v for k, v in answer.items() if isinstance(v, str)}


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
    answer = interrupt(payload)

    logger.info("review.resumed", resolved=len(_unwrap(answer)))
    resolutions = _unwrap(answer)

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
