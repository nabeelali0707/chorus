"""ORM models for application data.

Note the split of responsibility: graph *execution* state lives in the LangGraph
checkpointer, not here. This database holds the things that must outlive and exist
independently of a graph run - courses, uploaded documents, run metadata, and
human review decisions.

`ReviewDecision` in particular is deliberately application data rather than graph
state. A graph resumes exactly once with one payload, but reviewers submit verdicts
one at a time, possibly over days and across process restarts. Accumulating them
here and replaying them into a single `Command(resume=...)` is what reconciles those
two shapes.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Column, UniqueConstraint
from sqlmodel import Field, SQLModel


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(UTC)


class RunStatus:
    """Run lifecycle values. Plain constants - these are persisted strings."""

    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    COMPLETE = "complete"
    FAILED = "failed"


class Course(SQLModel, table=True):
    __tablename__ = "courses"

    id: str = Field(default_factory=_uuid, primary_key=True)
    code: str = Field(index=True)
    title: str
    created_at: datetime = Field(default_factory=_now)


class Document(SQLModel, table=True):
    __tablename__ = "documents"
    __table_args__ = (
        # Idempotent ingestion: the same content uploaded twice to the same course
        # is the same document. Enforced in the database rather than only in code,
        # so a concurrent double-upload cannot slip through.
        UniqueConstraint("course_id", "content_hash", name="uq_document_course_content"),
    )

    id: str = Field(default_factory=_uuid, primary_key=True)
    course_id: str = Field(foreign_key="courses.id", index=True)
    doc_type: str = Field(index=True)
    """One of: syllabus | material | paper."""

    filename: str
    content_hash: str = Field(index=True)
    stored_path: str
    year: int | None = Field(default=None)
    """Papers only - lets the matrix distinguish which sitting assessed an objective."""

    page_count: int | None = Field(default=None)
    chunk_count: int | None = Field(default=None)
    ingested_at: datetime | None = Field(default=None)
    created_at: datetime = Field(default_factory=_now)


class Run(SQLModel, table=True):
    __tablename__ = "runs"

    id: str = Field(default_factory=_uuid, primary_key=True)
    course_id: str = Field(foreign_key="courses.id", index=True)
    status: str = Field(default=RunStatus.RUNNING, index=True)

    config_snapshot: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    """Model names and thresholds in force when the run started, so a matrix stays
    reproducible after config drift."""

    matrix: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON))
    error: str | None = Field(default=None)

    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @property
    def thread_id(self) -> str:
        """LangGraph thread id for this run.

        One thread per run: reusing the id resumes the same checkpoint, which is
        exactly the semantics a resumable run needs.
        """
        return f"run:{self.id}"


class ReviewDecision(SQLModel, table=True):
    __tablename__ = "review_decisions"
    __table_args__ = (
        UniqueConstraint("run_id", "objective_id", name="uq_review_run_objective"),
    )

    id: str = Field(default_factory=_uuid, primary_key=True)
    run_id: str = Field(foreign_key="runs.id", index=True)
    objective_id: str = Field(index=True)
    verdict: str
    note: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=_now)
