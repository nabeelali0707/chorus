"""Seed the demo course and its sample documents.

Idempotent throughout: re-running does not create a second course, and documents
dedupe by content hash exactly as an upload through the API would.
"""

from __future__ import annotations

import hashlib
import shutil

from sqlmodel import select

from chorus.config import REPO_ROOT, get_settings
from chorus.log import configure_logging, get_logger
from chorus.store.db import init_db, session_scope
from chorus.store.entities import Course, Document

logger = get_logger(__name__)

DEMO_CODE = "CS3011"
DEMO_TITLE = "Database Systems"
SAMPLES = REPO_ROOT / "data" / "samples"

# (filename, doc_type, year)
SAMPLE_DOCUMENTS = [
    ("syllabus.txt", "syllabus", None),
    ("materials.txt", "material", None),
    ("paper_2025.txt", "paper", 2025),
]


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    settings.ensure_dirs()
    init_db(settings)

    with session_scope() as session:
        course = session.exec(select(Course).where(Course.code == DEMO_CODE)).first()
        if course is None:
            course = Course(code=DEMO_CODE, title=DEMO_TITLE)
            session.add(course)
            session.flush()
            logger.info("seed.course_created", course_id=course.id, code=course.code)
        else:
            logger.info("seed.course_exists", course_id=course.id, code=course.code)

        course_id = course.id
        upload_dir = settings.resolve(settings.upload_dir) / course_id
        upload_dir.mkdir(parents=True, exist_ok=True)

        created = 0
        for filename, doc_type, year in SAMPLE_DOCUMENTS:
            source = SAMPLES / filename
            if not source.exists():
                logger.warning("seed.sample_missing", filename=filename)
                continue

            content = source.read_bytes()
            content_hash = hashlib.sha256(content).hexdigest()

            existing = session.exec(
                select(Document).where(
                    Document.course_id == course_id,
                    Document.content_hash == content_hash,
                )
            ).first()
            if existing is not None:
                logger.info("seed.document_exists", filename=filename)
                continue

            destination = upload_dir / f"{content_hash[:16]}_{filename}"
            shutil.copy(source, destination)
            session.add(
                Document(
                    course_id=course_id,
                    doc_type=doc_type,
                    filename=filename,
                    content_hash=content_hash,
                    stored_path=str(destination),
                    year=year,
                )
            )
            created += 1
            logger.info("seed.document_added", filename=filename, doc_type=doc_type)

    print(f"Demo course ready: {course_id}  ({DEMO_CODE} - {DEMO_TITLE})")
    print(f"Documents added this run: {created}")
    print()
    print("Next:")
    print("  uv run uvicorn chorus.api.main:app")
    print(f"  curl -H 'X-API-Key: {settings.api_key}' -X POST localhost:8000/runs \\")
    print(f"       -H 'Content-Type: application/json' -d '{{\"course_id\":\"{course_id}\"}}'")


if __name__ == "__main__":
    main()
