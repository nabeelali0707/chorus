"""Confidence gate: accept, retry with a wider search, or give up to a human.

The retry cap is a hard requirement, not a safety net. An ambiguous objective that
loops forever burns tokens and hangs the whole run, and because retrieval is cheap
per iteration the failure is quiet - it looks like slow progress rather than a bug.
`tests/test_gate.py` pins the cap.
"""

from __future__ import annotations

from typing import Literal

from chorus.config import get_settings
from chorus.graph.state import ObjectiveState, next_strategy
from chorus.log import get_logger

logger = get_logger(__name__)

GateDecision = Literal["accept", "retry", "give_up"]


def decide(state: ObjectiveState) -> GateDecision:
    """Pure decision function, split out so the cap can be tested without a graph."""
    settings = get_settings()
    confidence = state.get("confidence")
    retry_count = state.get("retry_count", 0)

    if confidence is not None and confidence >= settings.high_confidence:
        return "accept"
    if retry_count < settings.max_retries:
        return "retry"
    return "give_up"


def gate(state: ObjectiveState) -> dict:
    """Apply the gate decision to objective state.

    The decision is computed once here and written to `gate_decision`; `route_gate`
    only reads it back. Re-deriving the decision inside the conditional edge would
    be wrong, because the edge sees state *after* this node's update: on the last
    permitted attempt `gate` would record a retry, and the edge - re-evaluating
    against the freshly incremented counter - would then route to `__end__`,
    leaving the objective with `verdict=None` instead of `unresolved`.
    """
    settings = get_settings()
    decision = decide(state)
    objective_id = state.get("objective_id")
    retry_count = state.get("retry_count", 0)

    if decision == "accept":
        logger.info("gate.accept", objective_id=objective_id, confidence=state.get("confidence"))
        return {"gate_decision": decision}

    if decision == "retry":
        escalated = next_strategy(state.get("search_strategy", "default"))
        logger.info(
            "gate.retry",
            objective_id=objective_id,
            retry_count=retry_count + 1,
            max_retries=settings.max_retries,
            strategy=escalated,
        )
        return {
            "gate_decision": decision,
            "retry_count": retry_count + 1,
            "search_strategy": escalated,
        }

    logger.info(
        "gate.give_up",
        objective_id=objective_id,
        retry_count=retry_count,
        max_retries=settings.max_retries,
    )
    return {
        "gate_decision": decision,
        "verdict": "unresolved",
        "confidence": state.get("confidence") or 0.0,
    }


def route_gate(state: ObjectiveState) -> Literal["retrieve", "__end__"]:
    """Conditional edge: loop back for another attempt, or finish this objective."""
    return "retrieve" if state.get("gate_decision") == "retry" else "__end__"
