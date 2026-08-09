"""Score a classifier backend against the known-correct answers for the fixtures.

The point of the phased build is that each backend is measured, not asserted. This
script runs a full pipeline with a chosen backend and compares its verdicts to the
ground truth in `data/samples/README.md`.

    uv run python scripts/benchmark.py threshold
    uv run python scripts/benchmark.py cross_encoder

The metric that matters is the last one printed: whether `tested_not_taught` was
detected for the objective that is genuinely examined but never taught. Overall
accuracy is a distraction here - a backend that marks everything `taught_and_tested`
scores well on a course that is mostly fine, while missing the only finding a
department would act on.
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid

# Must be set before settings are first read.
BACKEND = sys.argv[1] if len(sys.argv) > 1 else "threshold"
os.environ["CHORUS_CLASSIFIER_BACKEND"] = BACKEND

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver  # noqa: E402
from langgraph.types import Command  # noqa: E402
from sqlmodel import select  # noqa: E402

from chorus.config import get_settings  # noqa: E402
from chorus.graph.build import build_graph  # noqa: E402
from chorus.graph.nodes.review import resume_payload  # noqa: E402
from chorus.log import configure_logging  # noqa: E402
from chorus.store.db import session_scope  # noqa: E402
from chorus.store.entities import Course  # noqa: E402

# Ground truth, keyed by a distinctive substring of the objective text. Derived from
# data/samples/README.md; see there for why each case is what it is.
EXPECTED = {
    "relational model": "taught_and_tested",
    "relational algebra": "taught_and_tested",
    "understand normalization": "taught_and_tested",
    "apply normalization": "taught_and_tested",
    "design schemas": "taught_and_tested",
    "entity-relationship diagrams": "taught_and_tested",
    "index structures": "taught_and_tested",
    "cost of query execution": "taught_and_tested",
    # The planted case: examined by Q5, never taught (materials stop at week 9).
    "transaction isolation levels": "tested_not_taught",
    "concurrency anomalies": "tested_not_taught",
}

CRITICAL = "transaction isolation levels"


def expected_for(text: str) -> str | None:
    lowered = text.lower()
    for needle, verdict in EXPECTED.items():
        if needle in lowered:
            return verdict
    return None


async def main() -> None:
    settings = get_settings()
    configure_logging("WARNING", settings.log_format)

    with session_scope() as session:
        course = session.exec(select(Course)).first()
        if course is None:
            print("No course found. Run: uv run python scripts/seed_demo.py")
            return
        course_id = course.id

    checkpoint = settings.resolve(settings.data_dir) / f"bench_{BACKEND}.sqlite"
    async with AsyncSqliteSaver.from_conn_string(str(checkpoint)) as saver:
        graph = build_graph(checkpointer=saver)
        run_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": f"run:{run_id}"}}

        result = await graph.ainvoke({"run_id": run_id, "course_id": course_id}, config)
        if "__interrupt__" in result:
            # Resume deciding nothing: we are scoring the machine, not a human.
            result = await graph.ainvoke(Command(resume=resume_payload({})), config)

    matrix = result.get("matrix")
    if matrix is None:
        print("Run produced no matrix.")
        return

    print(f"=== backend: {BACKEND} ===")
    print(f"summary: {matrix['summary']}")
    print()

    correct = scored = 0
    critical_hit = False

    for row in matrix["objectives"]:
        text = row["text"] or ""
        actual = row["verdict"]
        expected = expected_for(text)

        mark = " "
        if expected is not None:
            scored += 1
            if actual == expected:
                correct += 1
                mark = "+"
            else:
                mark = "X"

        if CRITICAL in text.lower() and actual == "tested_not_taught":
            critical_hit = True

        questions = ", ".join(
            f"Q{e['question_number']}"
            for e in (row["paper_evidence"] or [])
            if e.get("question_number")
        )
        confidence = row["confidence"] or 0.0
        print(
            f" {mark} {actual:20} conf={confidence:.3f}  {text[:48]:48} "
            f"[{questions or '-'}]"
        )
        if mark == "X":
            print(f"     expected: {expected}")

    print()
    print(f"accuracy: {correct}/{scored}")
    print(
        f"CRITICAL - planted tested_not_taught detected: "
        f"{'YES' if critical_hit else 'NO'}"
    )
    if not critical_hit:
        print("  (a backend that misses this is not usable, whatever its accuracy)")


if __name__ == "__main__":
    asyncio.run(main())
