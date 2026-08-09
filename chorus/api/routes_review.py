"""Human review endpoints.

The API shape and the graph's shape do not match, and this module is where that is
reconciled. Reviewers submit verdicts *one at a time*, possibly over days; a graph
resumes exactly *once*, with a single payload. So decisions accumulate as
`ReviewDecision` rows and `POST /runs/{id}/resume` collects them into one
`Command(resume=...)`.

Storing them in the database rather than in graph state also means a half-finished
review survives a process restart.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from langgraph.types import Command
from sqlmodel import select

from chorus.api.deps import SessionDep
from chorus.api.schemas import ResumeOut, ReviewDecisionOut, ReviewOut, ReviewSubmit
from chorus.graph.nodes.review import resume_payload
from chorus.log import get_logger
from chorus.runtime import get_runtime
from chorus.store.entities import ReviewDecision, Run, RunStatus

logger = get_logger(__name__)

router = APIRouter(tags=["review"])


def _load_run(run_id: str, session: SessionDep) -> Run:
    run = session.get(Run, run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found.")
    return run


def _decisions(run_id: str, session: SessionDep) -> dict[str, ReviewDecision]:
    rows = session.exec(
        select(ReviewDecision).where(ReviewDecision.run_id == run_id)
    ).all()
    return {row.objective_id: row for row in rows}


@router.get("/runs/{run_id}/review", response_model=ReviewOut)
async def get_review(run_id: str, session: SessionDep) -> ReviewOut:
    """Items awaiting a human decision, with the evidence needed to decide them."""
    run = _load_run(run_id, session)
    state = await get_runtime().get_state(run_id)
    values = state.values or {}

    decided = _decisions(run_id, session)
    items = []
    for obj in values.get("objectives", []):
        if obj.get("verdict") != "unresolved":
            continue
        items.append(
            {
                "objective_id": obj.get("objective_id"),
                "text": obj.get("text"),
                "bloom_level": obj.get("bloom_level"),
                "confidence": obj.get("confidence"),
                "reasoning": obj.get("reasoning"),
                "material_hits": obj.get("material_hits", []),
                "paper_hits": obj.get("paper_hits", []),
                "decided": obj.get("objective_id") in decided,
            }
        )

    return ReviewOut(
        run_id=run_id,
        status=run.status,
        items=items,  # type: ignore[arg-type]
        outstanding=sum(1 for item in items if not item["decided"]),
    )


@router.post(
    "/runs/{run_id}/review/{objective_id}",
    response_model=ReviewDecisionOut,
    status_code=status.HTTP_201_CREATED,
)
def submit_review(
    run_id: str,
    objective_id: str,
    payload: ReviewSubmit,
    session: SessionDep,
) -> ReviewDecision:
    """Record one human verdict. Re-submitting for the same objective overwrites it."""
    run = _load_run(run_id, session)
    if run.status not in {RunStatus.AWAITING_REVIEW, RunStatus.RUNNING}:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Run status is '{run.status}'; it is not accepting review decisions.",
        )

    existing = session.exec(
        select(ReviewDecision).where(
            ReviewDecision.run_id == run_id,
            ReviewDecision.objective_id == objective_id,
        )
    ).first()

    if existing is not None:
        existing.verdict = payload.verdict
        existing.note = payload.note
        session.add(existing)
        session.flush()
        logger.info("review.updated", run_id=run_id, objective_id=objective_id)
        return existing

    decision = ReviewDecision(
        run_id=run_id,
        objective_id=objective_id,
        verdict=payload.verdict,
        note=payload.note,
    )
    session.add(decision)
    session.flush()
    logger.info(
        "review.submitted",
        run_id=run_id,
        objective_id=objective_id,
        verdict=payload.verdict,
    )
    return decision


@router.post("/runs/{run_id}/resume", response_model=ResumeOut)
async def resume_run(run_id: str, session: SessionDep) -> ResumeOut:
    """Resume a paused run, replaying every recorded verdict as one payload.

    Objectives with no verdict simply stay `unresolved` in the matrix — a reviewer is
    allowed to resume having decided only some of them, and an honest `unresolved`
    is a better output than a guess.
    """
    run = _load_run(run_id, session)
    if run.status != RunStatus.AWAITING_REVIEW:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Run status is '{run.status}'; only a run awaiting review can be resumed.",
        )

    resolutions = {oid: row.verdict for oid, row in _decisions(run_id, session).items()}

    run.status = RunStatus.RUNNING
    session.add(run)
    session.commit()

    # Wrapped so the payload is truthy even with zero decisions - a bare `{}` is
    # treated by LangGraph as "no resume value" and the run would pause again.
    get_runtime().spawn(run_id, Command(resume=resume_payload(resolutions)))
    logger.info("run.resumed", run_id=run_id, resolved=len(resolutions))

    return ResumeOut(run_id=run_id, status=RunStatus.RUNNING, resumed_with=resolutions)
