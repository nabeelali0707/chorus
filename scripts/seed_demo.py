"""Seed the demo course and sample documents.

Phase 1: creates the database and the demo course. The sample syllabus, slide deck
and past paper - including the planted `tested_not_taught` objective and the exam
question that assesses an objective without sharing its vocabulary - land in Phase 2
along with ingestion.
"""

from __future__ import annotations

from sqlmodel import select

from chorus.config import get_settings
from chorus.log import configure_logging, get_logger
from chorus.store.db import init_db, session_scope
from chorus.store.entities import Course

logger = get_logger(__name__)

DEMO_CODE = "CS3011"
DEMO_TITLE = "Database Systems"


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
            # Idempotent: re-seeding must not create a second demo course.
            logger.info("seed.course_exists", course_id=course.id, code=course.code)

        course_id = course.id

    print(f"Demo course ready: {course_id}  ({DEMO_CODE} - {DEMO_TITLE})")
    print("Next: uv run uvicorn chorus.api.main:app")


if __name__ == "__main__":
    main()
