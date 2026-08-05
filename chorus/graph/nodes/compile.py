"""Compile node: assemble the coverage matrix.

The output is the deliverable - the thing a department hands to an accreditation
reviewer - so it carries the evidence and the provenance, not just the verdicts.
`human_override` is part of that: a reviewer is entitled to know which cells a
person decided and which the machine did.

Phase 1: assembles whatever state holds. CSV export arrives with Phase 3.
"""

from __future__ import annotations

from chorus.graph.state import RunState
from chorus.log import get_logger

logger = get_logger(__name__)


def compile_matrix(state: RunState) -> dict:
    """Build the objectives x {materials, papers} matrix."""
    objectives = state.get("objectives", [])
    logger.info("compile.start", objectives=len(objectives))

    rows = [
        {
            "objective_id": obj.get("objective_id"),
            "text": obj.get("text"),
            "bloom_level": obj.get("bloom_level"),
            "verdict": obj.get("verdict"),
            "confidence": obj.get("confidence"),
            "reasoning": obj.get("reasoning"),
            "human_override": bool(obj.get("human_override", False)),
            "material_evidence": obj.get("material_hits", []),
            "paper_evidence": obj.get("paper_hits", []),
        }
        for obj in objectives
    ]

    counts: dict[str, int] = {}
    for row in rows:
        verdict = row["verdict"] or "unresolved"
        counts[verdict] = counts.get(verdict, 0) + 1

    matrix = {
        "run_id": state.get("run_id"),
        "course_id": state.get("course_id"),
        "objectives": rows,
        "summary": counts,
    }

    logger.info("compile.done", **counts)
    return {"matrix": matrix}
