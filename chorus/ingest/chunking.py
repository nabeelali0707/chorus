"""Chunking.

Materials and papers are chunked by different strategies, and that asymmetry is
deliberate. Teaching materials are continuous prose, so they get overlapping
windows. An exam paper is a list of discrete questions, and a question is the
natural unit of assessment - splitting one across two chunks would let half a
question match while the half carrying the actual task is lost.

Chunks carry their page/slide number so evidence stays traceable to a location a
reviewer can turn to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from chorus.ingest.pdf import ExtractedDocument

_WHITESPACE = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")


@dataclass
class Chunk:
    """A unit of retrievable text."""

    chunk_id: str
    text: str
    page_or_slide: int | None = None
    question_number: str | None = None
    marks: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def normalise(text: str) -> str:
    """Collapse whitespace without destroying paragraph structure.

    Paragraph breaks are preserved because they are the most reliable sentence-group
    boundary available after PDF extraction mangles everything else.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE.sub(" ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def chunk_page(
    text: str,
    *,
    chunk_size: int,
    overlap: int,
    page: int | None,
    prefix: str,
) -> list[Chunk]:
    """Window one page into overlapping chunks, preferring paragraph boundaries."""
    text = normalise(text)
    if not text:
        return []

    paragraphs = _split_paragraphs(text)
    chunks: list[Chunk] = []
    buffer = ""

    def flush() -> None:
        nonlocal buffer
        if buffer.strip():
            chunks.append(
                Chunk(
                    chunk_id=f"{prefix}:{len(chunks)}",
                    text=buffer.strip(),
                    page_or_slide=page,
                )
            )
        buffer = ""

    for paragraph in paragraphs:
        if not buffer:
            buffer = paragraph
        elif len(buffer) + len(paragraph) + 1 <= chunk_size:
            buffer = f"{buffer}\n{paragraph}"
        else:
            flush()
            buffer = paragraph

        # A single paragraph longer than the window still has to be split, so fall
        # back to a hard character window with overlap.
        while len(buffer) > chunk_size:
            head, buffer = buffer[:chunk_size], buffer[max(0, chunk_size - overlap) :]
            chunks.append(
                Chunk(
                    chunk_id=f"{prefix}:{len(chunks)}",
                    text=head.strip(),
                    page_or_slide=page,
                )
            )

    flush()
    return chunks


def chunk_document(
    document: ExtractedDocument,
    *,
    document_id: str,
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    """Chunk a prose document (syllabus or teaching material) page by page.

    Chunking per page rather than across the whole document keeps each chunk
    attributable to one slide or page number.
    """
    chunks: list[Chunk] = []
    for page in document.pages:
        page_chunks = chunk_page(
            page.text,
            chunk_size=chunk_size,
            overlap=overlap,
            page=page.number,
            prefix=f"{document_id}:p{page.number}",
        )
        chunks.extend(page_chunks)
    return chunks
