"""Ingestion through retrieval, end to end, against the real sample fixtures.

Uses the real Chroma store and the real chunking/parsing paths with only the
*embedder* faked, so the wiring being tested is the wiring that ships.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from sqlmodel import select

from chorus.graph.nodes.ingest import ingest
from chorus.graph.nodes.retrieve import retrieve
from chorus.ingest.service import ingest_course
from chorus.store.db import session_scope
from chorus.store.entities import Course, Document

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


@pytest.fixture
def seeded_course(settings, tmp_path: Path) -> str:
    """A course with the three sample documents uploaded but not yet indexed."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    with session_scope() as session:
        course = Course(code="CS3011", title="Database Systems")
        session.add(course)
        session.flush()
        course_id = course.id

        for name, doc_type, year in (
            ("syllabus.txt", "syllabus", None),
            ("materials.txt", "material", None),
            ("paper_2025.txt", "paper", 2025),
        ):
            destination = upload_dir / name
            shutil.copy(SAMPLES / name, destination)
            session.add(
                Document(
                    course_id=course_id,
                    doc_type=doc_type,
                    filename=name,
                    content_hash=name,
                    stored_path=str(destination),
                    year=year,
                )
            )

    return course_id


def test_ingest_indexes_materials_and_papers(seeded_course, settings, fake_models) -> None:
    store = fake_models.vector_store()

    result = ingest_course(seeded_course, settings=settings, store=store)

    # Two, not three: the syllabus is extracted for its text but never indexed.
    assert len(result.indexed) == 2
    assert not result.failed
    assert "CLO5" in result.syllabus_text, "syllabus text must reach decompose"

    assert store.all_chunks(seeded_course, "material"), "materials indexed"
    assert store.all_chunks(seeded_course, "paper"), "papers indexed"


def test_syllabus_is_extracted_but_never_indexed(seeded_course, settings, fake_models) -> None:
    """Indexing the syllabus would be circular.

    Its own text would then be retrievable as evidence that its own objective was
    taught, and every objective would come back covered.
    """
    store = fake_models.vector_store()
    ingest_course(seeded_course, settings=settings, store=store)

    indexed_docs = {
        chunk["metadata"]["document_id"]
        for corpus in ("material", "paper")
        for chunk in store.all_chunks(seeded_course, corpus)
    }

    with session_scope() as session:
        syllabus = session.exec(
            select(Document).where(
                Document.course_id == seeded_course,
                Document.doc_type == "syllabus",
            )
        ).first()
        # Read the id inside the session: the instance detaches on exit.
        syllabus_id = syllabus.id

    assert syllabus_id not in indexed_docs


def test_reingesting_is_a_no_op(seeded_course, settings, fake_models) -> None:
    """Re-embedding a slide deck every run is waste, and would double-count evidence."""
    store = fake_models.vector_store()

    ingest_course(seeded_course, settings=settings, store=store)
    chunks_after_first = len(store.all_chunks(seeded_course, "material"))

    second = ingest_course(seeded_course, settings=settings, store=store)

    assert len(store.all_chunks(seeded_course, "material")) == chunks_after_first
    assert second.indexed == [], "nothing should be re-indexed"
    assert len(second.skipped) >= 2


def test_reingest_still_returns_syllabus_text(seeded_course, settings, fake_models) -> None:
    """Every run needs the syllabus, including runs where nothing new was indexed.

    Regression guard: skipping already-indexed documents must not also skip reading
    the syllabus, or decompose would silently receive an empty string on run two and
    produce zero objectives.
    """
    store = fake_models.vector_store()
    ingest_course(seeded_course, settings=settings, store=store)

    second = ingest_course(seeded_course, settings=settings, store=store)

    assert "CLO5" in second.syllabus_text


def test_paper_chunks_carry_question_numbers(seeded_course, settings, fake_models) -> None:
    """So a matrix can say "assessed by Q2" rather than "assessed somewhere"."""
    store = fake_models.vector_store()
    ingest_course(seeded_course, settings=settings, store=store)

    numbers = {
        chunk["metadata"].get("question_number")
        for chunk in store.all_chunks(seeded_course, "paper")
    }

    assert {"1", "2", "5"} <= numbers


def test_paper_chunks_carry_the_sitting_year(seeded_course, settings, fake_models) -> None:
    store = fake_models.vector_store()
    ingest_course(seeded_course, settings=settings, store=store)

    years = {chunk["metadata"].get("year") for chunk in store.all_chunks(seeded_course, "paper")}

    assert years == {2025}


def test_ingest_node_reports_failures_without_failing_the_run(
    seeded_course, settings, fake_models
) -> None:
    """One bad upload must not block an entire audit."""
    with session_scope() as session:
        session.add(
            Document(
                course_id=seeded_course,
                doc_type="material",
                filename="ghost.txt",
                content_hash="ghost",
                stored_path=str(Path(settings.data_dir) / "does-not-exist.txt"),
            )
        )

    result = ingest({"course_id": seeded_course})

    assert result["errors"], "the missing file must be recorded"
    assert any("failed" in e for e in result["errors"])
    assert "CLO5" in result["syllabus_text"], "the run continues regardless"


def test_retrieve_returns_traceable_evidence(seeded_course, settings, fake_models) -> None:
    """Evidence must locate itself: a reviewer needs "Q2" or "page 3", not an offset."""
    ingest({"course_id": seeded_course})

    result = retrieve(
        {
            "objective_id": "CLO2",
            "text": "apply normalization to design schemas free of update anomalies",
            "course_id": seeded_course,
            "search_strategy": "default",
        }
    )

    assert result["material_hits"], "materials should yield candidates"
    assert result["paper_hits"], "papers should yield candidates"

    evidence = result["paper_hits"][0]
    assert evidence["chunk_id"]
    assert evidence["source_document_id"]
    assert evidence["text_snippet"]
    assert evidence["retrieval_score"] > 0


def test_escalation_widens_the_requested_search() -> None:
    """Escalation exists to trade precision for recall, so each step must ask for more.

    Asserted on the multiplier rather than on returned counts. The count-based version
    of this test was intermittently failing, which was first put down to approximate
    (HNSW) search — wrong. The real cause was concurrent Chroma access returning
    nothing, fixed by the lock in `VectorStore`. The multiplier is the deterministic
    claim either way, so it is the one pinned here.
    """
    from chorus.graph.nodes.retrieve import STRATEGY_MULTIPLIER

    assert (
        STRATEGY_MULTIPLIER["default"]
        < STRATEGY_MULTIPLIER["widened"]
        < STRATEGY_MULTIPLIER["full_document"]
    )


def test_every_strategy_still_returns_evidence(seeded_course, settings, fake_models) -> None:
    """A widened search must not come back empty; retries would then be pointless."""
    ingest({"course_id": seeded_course})

    base = {
        "objective_id": "CLO2",
        "text": "apply normalization to schema design",
        "course_id": seeded_course,
    }

    for strategy in ("default", "widened", "full_document"):
        result = retrieve({**base, "search_strategy": strategy})
        assert result["material_hits"], f"{strategy} returned no material evidence"
        assert result["paper_hits"], f"{strategy} returned no paper evidence"


def test_concurrent_retrieval_is_safe(seeded_course, settings, fake_models) -> None:
    """The fan-out queries Chroma from many threads at once, just after ingestion.

    Regression guard for a genuine production bug: Chroma's local persistent client
    intermittently failed with "Error creating hnsw segment reader: Nothing found on
    disk" under concurrent access, which surfaced as an entire run failing at random
    rather than as anything traceable to retrieval.
    """
    import threading

    ingest({"course_id": seeded_course})

    errors: list[Exception] = []
    results: list[int] = []

    def query(index: int) -> None:
        try:
            hits = retrieve(
                {
                    "objective_id": f"o{index}",
                    "text": "apply normalization to schema design",
                    "course_id": seeded_course,
                    "search_strategy": "default",
                }
            )
            results.append(len(hits["material_hits"]))
        except Exception as exc:  # noqa: BLE001 - the failure is the thing under test
            errors.append(exc)

    threads = [threading.Thread(target=query, args=(i,)) for i in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert not errors, f"concurrent retrieval raised: {errors[:2]}"
    assert len(results) == 12
    assert all(count > 0 for count in results), "every branch must get evidence"


def test_retrieve_degrades_quietly_without_a_course(settings, fake_models) -> None:
    """A branch missing its course_id should return nothing, not raise mid-fan-out."""
    result = retrieve({"objective_id": "x", "text": "something", "search_strategy": "default"})

    assert result == {"material_hits": [], "paper_hits": []}
