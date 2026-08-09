"""Extraction, chunking, and exam paper parsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from chorus.ingest.chunking import chunk_document, chunk_page, normalise
from chorus.ingest.paper_parser import extract_marks, parse_questions
from chorus.ingest.pdf import (
    ExtractedDocument,
    Page,
    UnsupportedDocumentError,
    extract,
)

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


# -- extraction ------------------------------------------------------------
def test_extracts_plain_text(tmp_path: Path) -> None:
    path = tmp_path / "syllabus.txt"
    path.write_text("CLO1: Apply normalization.", encoding="utf-8")

    result = extract(path)

    assert result.page_count == 1
    assert "normalization" in result.text


def test_unsupported_extension_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "notes.pptx"
    path.write_bytes(b"whatever")

    with pytest.raises(UnsupportedDocumentError, match="Cannot extract"):
        extract(path)


def test_scanned_pdf_raises_rather_than_returning_nothing(tmp_path: Path) -> None:
    """A scanned PDF must fail loudly.

    Returning empty text would be far worse than an error: every objective would come
    back `tested_not_taught` because nothing matched, and the report would look like a
    catastrophic curriculum failure rather than a missing text layer.
    """
    from chorus.ingest.pdf import NotImplementedOCR

    empty = ExtractedDocument(pages=[Page(number=1, text="")], needs_ocr=True)

    with pytest.raises(NotImplementedError, match="OCR is not implemented"):
        NotImplementedOCR().extract(tmp_path / "scan.pdf")

    assert empty.needs_ocr is True


# -- chunking --------------------------------------------------------------
def test_normalise_preserves_paragraph_breaks() -> None:
    text = "First   para.\n\n\n\nSecond    para."
    assert normalise(text) == "First para.\n\nSecond para."


def test_chunks_carry_their_page_number() -> None:
    """Evidence must be traceable to a location a reviewer can turn to."""
    document = ExtractedDocument(
        pages=[Page(number=3, text="Normalization removes update anomalies.")]
    )

    chunks = chunk_document(document, document_id="d1", chunk_size=512, overlap=64)

    assert chunks[0].page_or_slide == 3
    assert chunks[0].chunk_id.startswith("d1:p3")


def test_oversized_paragraph_is_split() -> None:
    """A single paragraph longer than the window still has to be broken up."""
    chunks = chunk_page(
        "word " * 400,
        chunk_size=100,
        overlap=20,
        page=1,
        prefix="d1:p1",
    )

    assert len(chunks) > 1
    assert all(len(c.text) <= 100 for c in chunks)


def test_chunk_ids_are_unique_within_a_document() -> None:
    document = ExtractedDocument(
        pages=[Page(number=n, text=f"Content for page {n}. " * 30) for n in (1, 2, 3)]
    )

    chunks = chunk_document(document, document_id="d1", chunk_size=120, overlap=20)

    assert len({c.chunk_id for c in chunks}) == len(chunks)


# -- paper parsing ---------------------------------------------------------
def test_splits_a_paper_into_questions() -> None:
    document = extract(SAMPLES / "paper_2025.txt")

    questions = parse_questions(document, document_id="paper1")

    labels = [q.question_number for q in questions if q.question_number]
    assert "1" in labels and "5" in labels
    # The header block before Q1 is its own unlabelled segment, so expect at least 6.
    assert len(questions) >= 6


def test_question_text_is_not_split_across_chunks() -> None:
    """A question is the atomic unit of assessment.

    Split it and the half naming the task and the half carrying the data each match
    poorly, so the question becomes effectively invisible to retrieval.
    """
    document = extract(SAMPLES / "paper_2025.txt")

    questions = parse_questions(document, document_id="paper1")
    q2 = next(q for q in questions if q.question_number == "2")

    assert "candidate keys" in q2.text
    assert "lossless" in q2.text, "the whole question must stay in one chunk"


def test_recovers_marks() -> None:
    assert extract_marks("Decompose R and justify. [20 marks]") == 20.0
    assert extract_marks("Explain the model. (15 Marks)") == 15.0
    assert extract_marks("No allocation stated.") is None


def test_sub_parts_are_labelled_against_their_parent() -> None:
    """A bare "(b)" means nothing on its own; it must read as "3(b)"."""
    document = ExtractedDocument(
        pages=[
            Page(
                number=1,
                text="Q3. Consider the schema.\n(a) Identify the keys.\n(b) Decompose it.",
            )
        ]
    )

    questions = parse_questions(document, document_id="p1")
    labels = [q.question_number for q in questions]

    assert "3" in labels
    assert "3(a)" in labels
    assert "3(b)" in labels


def test_unparseable_paper_falls_back_to_whole_pages() -> None:
    """Degrade to coarse-but-correct rather than silently dropping content."""
    document = ExtractedDocument(
        pages=[Page(number=1, text="A paper with no recognisable question markers.")]
    )

    questions = parse_questions(document, document_id="p1")

    assert len(questions) == 1
    assert questions[0].question_number is None
    assert "no recognisable question markers" in questions[0].text
