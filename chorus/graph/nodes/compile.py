"""Compile node: assemble the coverage matrix.

This is the deliverable - the thing a department hands to an accreditation reviewer -
so it carries evidence and provenance, not just verdicts. `human_override` is part of
that: a reviewer is entitled to know which cells a person decided and which the
machine did.

CSV is generated here, from the same `matrix` dict the JSON endpoint returns, rather
than in the route. Two exporters reading the same structure cannot drift; two
exporters building their own could, and "the CSV disagrees with the JSON" is exactly
the kind of bug that survives to a printed report.
"""

from __future__ import annotations

import csv
import io

from chorus.graph.state import RunState
from chorus.log import get_logger

logger = get_logger(__name__)

MATRIX_CSV_COLUMNS = (
    "objective_id",
    "text",
    "bloom_level",
    "verdict",
    "confidence",
    "human_override",
    "material_evidence_count",
    "paper_evidence_count",
    "assessed_by",
    "reasoning",
)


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


def _assessed_by(row: dict) -> str:
    """Question labels that assessed this objective, e.g. "Q2, Q3(b)".

    The single most useful cell in the CSV: it turns "assessed somewhere" into a
    citation a reviewer can look up.
    """
    labels = []
    for evidence in row.get("paper_evidence") or []:
        question = evidence.get("question_number")
        if question and question not in labels:
            labels.append(question)
    return ", ".join(f"Q{q}" for q in labels)


def matrix_row_to_csv(row: dict) -> list[str]:
    """Flatten one matrix row for CSV.

    Evidence lists collapse to counts plus question labels: a CSV cell cannot hold
    structured evidence, and a reviewer who needs the snippets should read the JSON.
    """
    confidence = row.get("confidence")
    return [
        row.get("objective_id") or "",
        row.get("text") or "",
        row.get("bloom_level") or "",
        row.get("verdict") or "",
        "" if confidence is None else f"{confidence:.4f}",
        "true" if row.get("human_override") else "false",
        str(len(row.get("material_evidence") or [])),
        str(len(row.get("paper_evidence") or [])),
        _assessed_by(row),
        row.get("reasoning") or "",
    ]


def matrix_to_csv(matrix: dict) -> str:
    """Render a matrix as CSV. Derived from the same dict the JSON endpoint returns."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(MATRIX_CSV_COLUMNS)
    for row in matrix.get("objectives", []):
        writer.writerow(matrix_row_to_csv(row))
    return buffer.getvalue()
