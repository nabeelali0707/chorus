"""Run lifecycle endpoints."""

from __future__ import annotations

import csv
import io

from fastapi import APIRouter, HTTPException, Response, status

from chorus.api.deps import SessionDep, SettingsDep
from chorus.api.schemas import ObjectiveOut, RunCreate, RunOut
from chorus.log import get_logger
from chorus.runtime import get_runtime
from chorus.store.entities import Course, Run, RunStatus

logger = get_logger(__name__)

router = APIRouter(tags=["runs"])


def _load_run(run_id: str, session: SessionDep) -> Run:
    run = session.get(Run, run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found.")
    return run


@router.post("/runs", response_model=RunOut, status_code=status.HTTP_202_ACCEPTED)
async def start_run(payload: RunCreate, session: SessionDep, settings: SettingsDep) -> Run:
    """Start a run and return immediately.

    202 rather than 201: the run is accepted, not finished. Execution happens in a
    background task, and the client polls `GET /runs/{id}` for status.
    """
    course = session.get(Course, payload.course_id)
    if course is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Course not found.")

    run = Run(
        course_id=payload.course_id,
        status=RunStatus.RUNNING,
        # Recorded now so the matrix stays interpretable if config changes later.
        config_snapshot=settings.snapshot(),
    )
    session.add(run)
    session.flush()
    session.commit()

    get_runtime().spawn(run.id, {"run_id": run.id, "course_id": run.course_id})
    logger.info("run.started", run_id=run.id, course_id=run.course_id)
    return run


@router.get("/runs/{run_id}", response_model=RunOut)
def get_run(run_id: str, session: SessionDep) -> Run:
    return _load_run(run_id, session)


@router.get("/runs/{run_id}/objectives", response_model=list[ObjectiveOut])
async def get_objectives(run_id: str, session: SessionDep) -> list[dict]:
    """Decomposed objectives with their current verdicts.

    Read from the checkpoint rather than the database: while a run is in flight the
    checkpoint is the authority, and copying objectives into SQL would create a
    second source of truth that drifts.
    """
    _load_run(run_id, session)
    state = await get_runtime().get_state(run_id)
    return list((state.values or {}).get("objectives", []))


@router.get("/runs/{run_id}/matrix")
def get_matrix(run_id: str, session: SessionDep) -> dict:
    run = _load_run(run_id, session)
    if run.matrix is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Matrix is not available yet; run status is '{run.status}'.",
        )
    return run.matrix


@router.get("/runs/{run_id}/matrix.csv")
def get_matrix_csv(run_id: str, session: SessionDep) -> Response:
    """The same matrix as CSV.

    Derived from the identical `matrix` payload the JSON endpoint returns, so the two
    cannot disagree — `tests/test_export.py` pins that.
    """
    run = _load_run(run_id, session)
    if run.matrix is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Matrix is not available yet; run status is '{run.status}'.",
        )

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(MATRIX_CSV_COLUMNS)
    for row in run.matrix.get("objectives", []):
        writer.writerow(matrix_row_to_csv(row))

    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="matrix_{run_id}.csv"'},
    )


MATRIX_CSV_COLUMNS = (
    "objective_id",
    "text",
    "bloom_level",
    "verdict",
    "confidence",
    "human_override",
    "material_evidence_count",
    "paper_evidence_count",
    "reasoning",
)


def matrix_row_to_csv(row: dict) -> list[str]:
    """Flatten one matrix row for CSV.

    Evidence lists collapse to counts: a CSV cell cannot hold structured evidence,
    and a reviewer who needs the snippets should be reading the JSON.
    """
    return [
        row.get("objective_id") or "",
        row.get("text") or "",
        row.get("bloom_level") or "",
        row.get("verdict") or "",
        "" if row.get("confidence") is None else f"{row['confidence']:.4f}",
        "true" if row.get("human_override") else "false",
        str(len(row.get("material_evidence") or [])),
        str(len(row.get("paper_evidence") or [])),
        row.get("reasoning") or "",
    ]
