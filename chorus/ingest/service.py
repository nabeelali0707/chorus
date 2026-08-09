"""Ingestion orchestration: document row -> extracted text -> chunks -> vector index.

Idempotence is enforced at two levels, and both are needed. Upload dedupes by content
hash, so the same file cannot be stored twice; indexing separately checks whether a
document is already in the vector collection, which covers the case where a document
row exists from a previous run but indexing failed partway. Re-embedding a slide deck
on every run is pure waste, and duplicate chunks would also double-count evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlmodel import select

from chorus.config import Settings
from chorus.ingest.chunking import Chunk, chunk_document
from chorus.ingest.paper_parser import parse_questions
from chorus.ingest.pdf import UnsupportedDocumentError, extract
from chorus.log import get_logger
from chorus.store.db import session_scope
from chorus.store.entities import Document

logger = get_logger(__name__)

# Which vector corpus each document type feeds. The syllabus is the source of
# objectives rather than evidence, so it is extracted but never indexed - retrieving
# a syllabus line as proof that its own objective was taught would be circular.
CORPUS_FOR_DOC_TYPE = {
    "material": "material",
    "paper": "paper",
    "syllabus": None,
}


@dataclass
class IngestResult:
    indexed: list[str]
    skipped: list[str]
    failed: dict[str, str]
    syllabus_text: str


def chunks_for(
    doc_type: str,
    extracted: object,
    *,
    document_id: str,
    settings: Settings,
) -> list[Chunk]:
    """Chunk according to document type.

    Papers go through the question parser rather than prose windowing, because a
    question is the atomic unit of assessment - see `ingest.paper_parser`.
    """
    if doc_type == "paper":
        return parse_questions(extracted, document_id=document_id)  # type: ignore[arg-type]
    return chunk_document(
        extracted,  # type: ignore[arg-type]
        document_id=document_id,
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )


def ingest_course(course_id: str, *, settings: Settings, store: object) -> IngestResult:
    """Index every not-yet-indexed document for a course, and return syllabus text."""
    indexed: list[str] = []
    skipped: list[str] = []
    failed: dict[str, str] = {}
    syllabus_parts: list[str] = []

    with session_scope() as session:
        documents = list(
            session.exec(select(Document).where(Document.course_id == course_id)).all()
        )

        for document in documents:
            corpus = CORPUS_FOR_DOC_TYPE.get(document.doc_type)

            path = Path(document.stored_path)
            if not path.exists():
                failed[document.id] = f"stored file missing: {path}"
                logger.warning("ingest.missing_file", document_id=document.id, path=str(path))
                continue

            # The syllabus is handled on its own path rather than falling through the
            # indexing branch. It must be re-read on *every* run, because decompose
            # needs its text even when nothing new was indexed - but it is never
            # written to the vector store and so is never "indexed".
            if corpus is None:
                try:
                    syllabus_parts.append(extract(path).text)
                except (UnsupportedDocumentError, NotImplementedError) as exc:
                    failed[document.id] = str(exc)
                    logger.warning(
                        "ingest.extract_failed", document_id=document.id, error=str(exc)
                    )
                continue

            if store.has_document(course_id, corpus, document.id):  # type: ignore[attr-defined]
                skipped.append(document.id)
                logger.info("ingest.skip", document_id=document.id, reason="already_indexed")
                continue

            try:
                extracted = extract(path)
            except (UnsupportedDocumentError, NotImplementedError) as exc:
                # A scanned PDF or unsupported type fails this document only. Failing
                # the whole run would let one bad upload block an entire audit.
                failed[document.id] = str(exc)
                logger.warning("ingest.extract_failed", document_id=document.id, error=str(exc))
                continue

            chunks = chunks_for(
                document.doc_type,
                extracted,
                document_id=document.id,
                settings=settings,
            )

            if chunks:
                store.add_chunks(  # type: ignore[attr-defined]
                    course_id,
                    corpus,
                    document.id,
                    chunks,
                    year=document.year,
                )

            document.page_count = extracted.page_count
            document.chunk_count = len(chunks)
            document.ingested_at = datetime.now(UTC)
            session.add(document)
            indexed.append(document.id)

    logger.info(
        "ingest.summary",
        course_id=course_id,
        indexed=len(indexed),
        skipped=len(skipped),
        failed=len(failed),
    )
    return IngestResult(
        indexed=indexed,
        skipped=skipped,
        failed=failed,
        syllabus_text="\n\n".join(p for p in syllabus_parts if p.strip()),
    )
