"""Course and document endpoints."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from sqlmodel import select

from chorus.api.deps import SessionDep, SettingsDep
from chorus.api.schemas import CourseCreate, CourseOut, DocumentOut, DocumentUploadOut
from chorus.log import get_logger
from chorus.store.entities import Course, Document

logger = get_logger(__name__)

router = APIRouter(tags=["courses"])


@router.post("/courses", response_model=CourseOut, status_code=status.HTTP_201_CREATED)
def create_course(payload: CourseCreate, session: SessionDep) -> Course:
    course = Course(code=payload.code, title=payload.title)
    session.add(course)
    session.flush()
    logger.info("course.created", course_id=course.id, code=course.code)
    return course


@router.get("/courses", response_model=list[CourseOut])
def list_courses(session: SessionDep) -> list[Course]:
    return list(session.exec(select(Course)).all())


@router.get("/courses/{course_id}", response_model=CourseOut)
def get_course(course_id: str, session: SessionDep) -> Course:
    course = session.get(Course, course_id)
    if course is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Course not found.")
    return course


@router.post(
    "/courses/{course_id}/documents",
    response_model=DocumentUploadOut,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    course_id: str,
    session: SessionDep,
    settings: SettingsDep,
    file: UploadFile = File(...),
    doc_type: str = Form(..., description="syllabus | material | paper"),
    year: int | None = Form(None, description="Papers only: the sitting year."),
) -> DocumentUploadOut:
    """Upload a document.

    Idempotent by content hash: re-uploading identical content for the same course
    returns the existing row rather than creating a duplicate, so a slide deck is
    never re-embedded on a second upload.
    """
    if doc_type not in {"syllabus", "material", "paper"}:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "doc_type must be one of: syllabus, material, paper.",
        )

    course = session.get(Course, course_id)
    if course is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Course not found.")

    content = await file.read()
    if not content:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Uploaded file is empty.")

    content_hash = hashlib.sha256(content).hexdigest()

    existing = session.exec(
        select(Document).where(
            Document.course_id == course_id,
            Document.content_hash == content_hash,
        )
    ).first()
    if existing is not None:
        logger.info(
            "document.duplicate",
            course_id=course_id,
            document_id=existing.id,
            content_hash=content_hash[:12],
        )
        return DocumentUploadOut(**existing.model_dump(), duplicate=True)

    upload_dir = settings.resolve(settings.upload_dir) / course_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    suffix = "".join(c for c in (file.filename or "upload") if c.isalnum() or c in "._-")
    stored_path = upload_dir / f"{content_hash[:16]}_{suffix}"
    stored_path.write_bytes(content)

    document = Document(
        course_id=course_id,
        doc_type=doc_type,
        filename=file.filename or stored_path.name,
        content_hash=content_hash,
        stored_path=str(stored_path),
        year=year,
        created_at=datetime.now(UTC),
    )
    session.add(document)
    session.flush()

    logger.info(
        "document.uploaded",
        course_id=course_id,
        document_id=document.id,
        doc_type=doc_type,
        bytes=len(content),
    )
    return DocumentUploadOut(**document.model_dump(), duplicate=False)


@router.get("/courses/{course_id}/documents", response_model=list[DocumentOut])
def list_documents(course_id: str, session: SessionDep) -> list[Document]:
    course = session.get(Course, course_id)
    if course is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Course not found.")
    return list(
        session.exec(select(Document).where(Document.course_id == course_id)).all()
    )
