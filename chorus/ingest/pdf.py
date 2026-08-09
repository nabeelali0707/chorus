"""Text extraction from uploaded documents.

Returns page-structured text rather than one flat string, because a reviewer
checking a `tested_not_taught` claim needs to be told *where* the evidence is -
"slide 14" is actionable, a character offset is not.

Scanned PDFs are out of scope. Rather than silently returning empty text for one,
extraction detects the case and says so, and `OCRBackend` below defines the seam an
OCR implementation would drop into later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from chorus.log import get_logger

logger = get_logger(__name__)

# Below this many characters per page, a PDF is almost certainly scanned images
# rather than a text layer. Chosen low enough that a genuinely sparse title slide
# does not trip it.
MIN_CHARS_PER_PAGE = 20


@dataclass
class Page:
    """One page or slide of extracted text."""

    number: int
    text: str


@dataclass
class ExtractedDocument:
    """The result of extracting a file."""

    pages: list[Page] = field(default_factory=list)
    needs_ocr: bool = False
    """True when the file appears to be scanned images with no usable text layer."""

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text.strip())

    @property
    def page_count(self) -> int:
        return len(self.pages)


@runtime_checkable
class OCRBackend(Protocol):
    """Seam for optical character recognition.

    Deliberately unimplemented: scanned PDFs are out of scope for now. Defining the
    protocol means adding OCR later is a new class plus a config switch, rather than
    a change to the extraction call sites.
    """

    def extract(self, path: Path) -> ExtractedDocument:  # pragma: no cover - protocol
        ...


class NotImplementedOCR:
    """Default OCR backend: refuses, loudly and specifically."""

    def extract(self, path: Path) -> ExtractedDocument:
        raise NotImplementedError(
            f"{path.name} appears to be a scanned document with no text layer. "
            "OCR is not implemented; supply a text-based PDF, DOCX, or TXT file."
        )


class UnsupportedDocumentError(ValueError):
    """Raised for a file type extraction does not handle."""


def extract_pdf(path: Path) -> ExtractedDocument:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [
        Page(number=i, text=(page.extract_text() or "").strip())
        for i, page in enumerate(reader.pages, start=1)
    ]

    total_chars = sum(len(p.text) for p in pages)
    needs_ocr = bool(pages) and total_chars < MIN_CHARS_PER_PAGE * len(pages)
    if needs_ocr:
        logger.warning("extract.needs_ocr", path=path.name, pages=len(pages))

    return ExtractedDocument(pages=pages, needs_ocr=needs_ocr)


def extract_docx(path: Path) -> ExtractedDocument:
    """Extract a DOCX.

    DOCX has no intrinsic page concept - pagination is a rendering artefact - so the
    whole document is one `Page`. Table cells are included: learning outcomes are
    very often laid out in a table, and dropping them would silently lose objectives.
    """
    import docx

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text.strip())

    return ExtractedDocument(pages=[Page(number=1, text="\n".join(parts))])


def extract_text(path: Path) -> ExtractedDocument:
    content = path.read_text(encoding="utf-8", errors="replace")
    return ExtractedDocument(pages=[Page(number=1, text=content)])


_EXTRACTORS = {
    ".pdf": extract_pdf,
    ".docx": extract_docx,
    ".txt": extract_text,
    ".md": extract_text,
}


def extract(path: Path, ocr: OCRBackend | None = None) -> ExtractedDocument:
    """Extract text from a document, dispatching on file extension."""
    suffix = path.suffix.lower()
    extractor = _EXTRACTORS.get(suffix)
    if extractor is None:
        raise UnsupportedDocumentError(
            f"Cannot extract '{suffix}'. Supported: {', '.join(sorted(_EXTRACTORS))}."
        )

    result = extractor(path)

    if result.needs_ocr:
        backend = ocr or NotImplementedOCR()
        return backend.extract(path)

    logger.info("extract.done", path=path.name, pages=result.page_count)
    return result
