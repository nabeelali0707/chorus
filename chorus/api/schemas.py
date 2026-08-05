"""Request and response models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

DocType = Literal["syllabus", "material", "paper"]
Verdict = Literal[
    "taught_and_tested",
    "taught_not_assessed",
    "tested_not_taught",
    "unresolved",
]


class CourseCreate(BaseModel):
    code: str = Field(examples=["CS3011"])
    title: str = Field(examples=["Database Systems"])


class CourseOut(BaseModel):
    id: str
    code: str
    title: str
    created_at: datetime


class DocumentOut(BaseModel):
    id: str
    course_id: str
    doc_type: DocType
    filename: str
    content_hash: str
    year: int | None = None
    page_count: int | None = None
    chunk_count: int | None = None
    ingested_at: datetime | None = None
    created_at: datetime


class DocumentUploadOut(DocumentOut):
    duplicate: bool = Field(
        default=False,
        description=(
            "True when this content was already uploaded for the course. Ingestion is "
            "idempotent by content hash, so the existing document is returned unchanged."
        ),
    )


class RunCreate(BaseModel):
    course_id: str


class RunOut(BaseModel):
    id: str
    course_id: str
    status: Literal["running", "awaiting_review", "complete", "failed"]
    config_snapshot: dict[str, Any] = Field(
        default_factory=dict,
        description="Model names and thresholds in force when the run started.",
    )
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class EvidenceOut(BaseModel):
    source_document_id: str | None = None
    chunk_id: str | None = None
    text_snippet: str | None = None
    retrieval_score: float | None = None
    page_or_slide: int | None = None
    question_number: str | None = None
    marks: float | None = None


class ObjectiveOut(BaseModel):
    objective_id: str
    text: str | None = None
    bloom_level: str | None = None
    verdict: Verdict | None = None
    confidence: float | None = None
    reasoning: str | None = None
    human_override: bool = False
    material_hits: list[EvidenceOut] = Field(default_factory=list)
    paper_hits: list[EvidenceOut] = Field(default_factory=list)


class ReviewItemOut(BaseModel):
    """One objective awaiting a human decision, with the evidence needed to decide."""

    objective_id: str
    text: str | None = None
    bloom_level: str | None = None
    confidence: float | None = None
    reasoning: str | None = None
    material_hits: list[EvidenceOut] = Field(default_factory=list)
    paper_hits: list[EvidenceOut] = Field(default_factory=list)
    decided: bool = Field(
        default=False,
        description="Whether a verdict has already been submitted for this objective.",
    )


class ReviewOut(BaseModel):
    run_id: str
    status: str
    items: list[ReviewItemOut] = Field(default_factory=list)
    outstanding: int = Field(
        description="Items with no verdict yet. The run can be resumed before this "
        "reaches zero; undecided objectives stay `unresolved`."
    )


class ReviewSubmit(BaseModel):
    verdict: Verdict
    note: str | None = None


class ReviewDecisionOut(BaseModel):
    run_id: str
    objective_id: str
    verdict: Verdict
    note: str | None = None
    created_at: datetime


class ResumeOut(BaseModel):
    run_id: str
    status: str
    resumed_with: dict[str, str] = Field(
        default_factory=dict,
        description="objective_id -> verdict replayed into the graph as one payload.",
    )
