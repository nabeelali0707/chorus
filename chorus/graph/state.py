"""Graph state definitions.

Two levels, because objectives are processed independently and fan out:

* `RunState`      - the whole run
* `ObjectiveState` - one learning objective, processed by its own subgraph

The `merge_objectives` reducer is not optional. Parallel `Send` branches all write
back into `RunState["objectives"]`, and without an explicit reducer LangGraph raises
`InvalidUpdateError` on the second concurrent write. It is easy to miss because a
run with a single objective never exercises the path.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

Verdict = Literal[
    "taught_and_tested",
    "taught_not_assessed",
    "tested_not_taught",
    "unresolved",
]

SearchStrategy = Literal["default", "widened", "full_document"]

DocType = Literal["syllabus", "material", "paper"]

# Escalation ladder for the retry gate. With max_retries=3 the final retry repeats
# `full_document`, since there is nothing wider to escalate to. Intentional.
SEARCH_STRATEGIES: tuple[SearchStrategy, ...] = ("default", "widened", "full_document")


def next_strategy(current: SearchStrategy) -> SearchStrategy:
    """Escalate one step, saturating at the widest strategy."""
    idx = SEARCH_STRATEGIES.index(current)
    return SEARCH_STRATEGIES[min(idx + 1, len(SEARCH_STRATEGIES) - 1)]


class Evidence(TypedDict, total=False):
    """A retrieved candidate supporting (or failing to support) an objective."""

    source_document_id: str
    chunk_id: str
    text_snippet: str
    retrieval_score: float
    page_or_slide: int | None
    # Papers only, and only when the parser could recover them.
    question_number: str | None
    marks: float | None


class ObjectiveState(TypedDict, total=False):
    """State for a single objective, processed by the per-objective subgraph."""

    objective_id: str
    text: str
    bloom_level: str | None

    course_id: str
    """Carried into each fanned-out branch so retrieval knows which corpus to search.
    `Send` dispatches an isolated state, so a branch cannot read it from the parent."""

    material_hits: list[Evidence]
    paper_hits: list[Evidence]

    verdict: Verdict | None
    confidence: float | None
    reasoning: str | None

    retry_count: int
    search_strategy: SearchStrategy

    gate_decision: Literal["accept", "retry", "give_up"] | None
    """Written by the gate node and read back by its conditional edge. Stored rather
    than recomputed so routing cannot disagree with the update the node just made."""

    # Set when a human overrode the machine verdict; surfaced in the matrix so a
    # reviewer can tell which cells were decided by a person.
    human_override: bool


def merge_objectives(
    left: list[ObjectiveState] | None,
    right: list[ObjectiveState] | None,
) -> list[ObjectiveState]:
    """Merge concurrent objective updates by `objective_id`.

    Fan-out branches each return the single objective they worked on, so `right`
    is usually a one-element list. Fields present in `right` win; fields absent
    from it are preserved from `left`. Order follows `left` so the matrix keeps
    syllabus order, with genuinely new objectives appended.
    """
    if not left:
        return list(right or [])
    if not right:
        return list(left)

    merged: dict[str, ObjectiveState] = {}
    order: list[str] = []

    for obj in left:
        oid = obj["objective_id"]
        if oid not in merged:
            order.append(oid)
        merged[oid] = dict(merged.get(oid, {}), **obj)  # type: ignore[typeddict-item]

    for obj in right:
        oid = obj["objective_id"]
        if oid not in merged:
            order.append(oid)
        merged[oid] = dict(merged.get(oid, {}), **obj)  # type: ignore[typeddict-item]

    return [merged[oid] for oid in order]


def merge_errors(left: list[str] | None, right: list[str] | None) -> list[str]:
    """Append-only error log; concurrent branches may each contribute."""
    return [*(left or []), *(right or [])]


class RunState(TypedDict, total=False):
    """Top-level run state."""

    run_id: str
    course_id: str

    syllabus_text: str
    """Extracted by `ingest` and consumed by `decompose`. Held in state rather than
    re-read from disk so decompose stays a pure function of what ingest produced."""

    objectives: Annotated[list[ObjectiveState], merge_objectives]

    flagged_for_review: list[str]
    """objective_ids awaiting a human decision."""

    resolved: dict[str, str]
    """objective_id -> verdict supplied by a human."""

    matrix: dict | None
    errors: Annotated[list[str], merge_errors]
