"""Split an exam paper into individual questions.

Why this exists rather than reusing prose chunking: a question is the atomic unit of
assessment. If "Q3(b) Given R(A,B,C) with these functional dependencies, decompose R"
is split across two windows, the half naming the task and the half carrying the data
each match poorly, and the question is effectively invisible to retrieval. Conversely,
merging two questions into one chunk attributes evidence to the wrong item.

Recovered question numbers and marks flow into `Evidence`, so a matrix can say
"assessed by Q3(b), 8 marks" rather than merely "assessed somewhere".

The parsing is heuristic and papers are not standardised. When no question markers
are found the whole page is returned as a single unnumbered question - degrading to
coarse-but-correct rather than silently dropping content.
"""

from __future__ import annotations

import re

from chorus.ingest.chunking import Chunk, normalise
from chorus.ingest.pdf import ExtractedDocument
from chorus.log import get_logger

logger = get_logger(__name__)

# Question openers, most-specific first:
#   "Q3.", "Q3)", "Question 3", "3.", "3)", "(a)", "a)"
_QUESTION_PATTERNS = [
    re.compile(r"^\s*(?:Q(?:uestion)?\s*)(\d+)\s*[.):]?\s*", re.IGNORECASE),
    re.compile(r"^\s*(\d{1,2})\s*[.)]\s+"),
    re.compile(r"^\s*\(?([a-z])\)\s+", re.IGNORECASE),
]

# "[8 marks]", "(8 marks)", "8 Marks", "[CLO2, 8 marks]"
_MARKS_PATTERN = re.compile(
    r"[\[(]?\s*(\d+(?:\.\d+)?)\s*marks?\s*[\])]?",
    re.IGNORECASE,
)


def extract_marks(text: str) -> float | None:
    """Recover a mark allocation, if the paper states one."""
    match = _MARKS_PATTERN.search(text)
    if match is None:
        return None
    try:
        return float(match.group(1))
    except ValueError:  # pragma: no cover - regex guarantees a number
        return None


def _match_question_start(line: str) -> str | None:
    """Return the question label if this line opens a question, else None."""
    for pattern in _QUESTION_PATTERNS:
        match = pattern.match(line)
        if match:
            return match.group(1)
    return None


def parse_questions(
    document: ExtractedDocument,
    *,
    document_id: str,
) -> list[Chunk]:
    """Split a paper into one chunk per question."""
    chunks: list[Chunk] = []

    for page in document.pages:
        text = normalise(page.text)
        if not text:
            continue

        # Collect (label, lines) segments first, then build chunks. Done in two passes
        # rather than with a nested flush() closure: closing over the loop's `buffer`
        # and `page` is the classic late-binding trap, and it would break silently the
        # moment the call moved outside the iteration that defined it.
        segments: list[tuple[str | None, list[str]]] = []
        current_label: str | None = None
        current_parent: str | None = None
        buffer: list[str] = []

        for line in text.split("\n"):
            label = _match_question_start(line)
            if label is None:
                buffer.append(line)
                continue

            if buffer:
                segments.append((current_label, buffer))
            buffer = [line]

            if label.isdigit():
                current_parent = label
                current_label = label
            else:
                # A sub-part like "(b)" belongs to the last numbered question, so it
                # is labelled "3(b)" rather than a bare "b" that means nothing alone.
                current_label = f"{current_parent}({label})" if current_parent else f"({label})"

        if buffer:
            segments.append((current_label, buffer))

        for label, lines in segments:
            body = "\n".join(lines).strip()
            if not body:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}:q{len(chunks)}",
                    text=body,
                    page_or_slide=page.number,
                    question_number=label,
                    marks=extract_marks(body),
                )
            )

    if not chunks:
        # No recognisable markers. Return whole pages rather than nothing: a paper
        # whose formatting defeats the heuristics is still evidence.
        logger.warning("paper_parser.no_questions_found", document_id=document_id)
        for page in document.pages:
            text = normalise(page.text)
            if text:
                chunks.append(
                    Chunk(
                        chunk_id=f"{document_id}:q{len(chunks)}",
                        text=text,
                        page_or_slide=page.number,
                        question_number=None,
                        marks=extract_marks(text),
                    )
                )

    logger.info("paper_parser.done", document_id=document_id, questions=len(chunks))
    return chunks
