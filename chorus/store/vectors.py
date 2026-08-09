"""Chroma vector store wrapper.

One persistent collection per course *corpus* - materials and papers are kept apart
rather than merged. That separation is what lets retrieval use independent top-k per
corpus: a hundred-slide deck and a single exam question compete on very different
terms, and in one shared index the deck would crowd the question out. The question is
precisely the thing we cannot afford to miss.

Embeddings persist across runs, keyed by chunk id derived from the document content
hash, so a slide deck is embedded once rather than once per run.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from chorus.ingest.chunking import Chunk
from chorus.log import get_logger

logger = get_logger(__name__)


def collection_name(course_id: str, corpus: str) -> str:
    """Chroma collection for one course/corpus pair.

    Chroma requires 3-63 chars, alphanumeric plus underscore/hyphen, so the course id
    is truncated rather than passed through raw.
    """
    safe = "".join(c for c in course_id if c.isalnum() or c in "-_")[:40]
    return f"c_{safe}_{corpus}"


class VectorStore:
    """Persistent Chroma client scoped to one data directory."""

    def __init__(self, path: Path, embedder: Any) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.path = path
        self.embedder = embedder
        # Serialises access to the local persistent client. The fan-out runs one
        # branch per objective, and LangGraph executes sync nodes on a threadpool, so
        # a dozen threads hit the same collection concurrently - moments after
        # ingestion finished writing it. Chroma's local client does not tolerate that:
        # it intermittently fails with "Error creating hnsw segment reader: Nothing
        # found on disk", which surfaces as a whole run failing at random.
        #
        # Serialising costs little here. These are local queries over a course-sized
        # corpus, and the expensive part of retrieval - encoding - happens outside
        # this lock.
        self._lock = threading.Lock()
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )

    def _collection(self, course_id: str, corpus: str) -> Any:
        return self._client.get_or_create_collection(
            name=collection_name(course_id, corpus),
            # Cosine, because the embedder returns normalised vectors and Chroma's
            # default is squared L2 - which would silently rank differently.
            metadata={"hnsw:space": "cosine"},
        )

    def has_document(self, course_id: str, corpus: str, document_id: str) -> bool:
        """Whether this document is already indexed. Makes ingestion idempotent."""
        with self._lock:
            collection = self._collection(course_id, corpus)
            existing = collection.get(where={"document_id": document_id}, limit=1)
            return bool(existing.get("ids"))

    def add_chunks(
        self,
        course_id: str,
        corpus: str,
        document_id: str,
        chunks: list[Chunk],
        *,
        year: int | None = None,
    ) -> int:
        """Embed and index chunks. Returns the number indexed."""
        if not chunks:
            return 0

        # Encoding happens outside the lock: it is the expensive part and touches
        # no Chroma state.
        vectors = self.embedder.embed_passages([c.text for c in chunks])

        with self._lock:
            collection = self._collection(course_id, corpus)
            collection.add(
                ids=[c.chunk_id for c in chunks],
                documents=[c.text for c in chunks],
                embeddings=vectors,
                metadatas=[
                    {
                        "document_id": document_id,
                        "course_id": course_id,
                        "corpus": corpus,
                        # Chroma metadata values must be scalars, so None is
                        # normalised to a sentinel rather than omitted (which would
                        # break `where`).
                        "page_or_slide": c.page_or_slide if c.page_or_slide is not None else -1,
                        "question_number": c.question_number or "",
                        "marks": c.marks if c.marks is not None else -1.0,
                        "year": year if year is not None else -1,
                    }
                    for c in chunks
                ],
            )
        logger.info(
            "vectors.indexed",
            course_id=course_id,
            corpus=corpus,
            document_id=document_id,
            chunks=len(chunks),
        )
        return len(chunks)

    def query(
        self,
        course_id: str,
        corpus: str,
        query_vectors: list[list[float]],
        top_k: int,
    ) -> list[list[dict]]:
        """Dense search. Returns one result list per query vector."""
        with self._lock:
            collection = self._collection(course_id, corpus)
            count = collection.count()
            if count == 0 or not query_vectors:
                return [[] for _ in query_vectors]

            result = collection.query(
                query_embeddings=query_vectors,
                n_results=min(top_k, count),
                include=["documents", "metadatas", "distances"],
            )

        batches: list[list[dict]] = []
        for i in range(len(query_vectors)):
            hits = []
            for chunk_id, text, meta, distance in zip(
                result["ids"][i],
                result["documents"][i],
                result["metadatas"][i],
                result["distances"][i],
                strict=False,
            ):
                hits.append(
                    {
                        "chunk_id": chunk_id,
                        "text": text,
                        "metadata": dict(meta),
                        # Chroma returns cosine *distance*; convert so higher is better.
                        "score": 1.0 - float(distance),
                    }
                )
            batches.append(hits)
        return batches

    def all_chunks(self, course_id: str, corpus: str) -> list[dict]:
        """Every indexed chunk for a corpus. Used to build the BM25 index."""
        with self._lock:
            collection = self._collection(course_id, corpus)
            if collection.count() == 0:
                return []
            result = collection.get(include=["documents", "metadatas"])
        return [
            {"chunk_id": cid, "text": text, "metadata": dict(meta)}
            for cid, text, meta in zip(
                result["ids"], result["documents"], result["metadatas"], strict=False
            )
        ]

    def reset_course(self, course_id: str) -> None:
        """Drop both collections for a course. For tests and re-indexing."""
        import contextlib

        with self._lock:
            for corpus in ("material", "paper"):
                # An absent collection is the desired end state, not an error.
                with contextlib.suppress(Exception):
                    self._client.delete_collection(collection_name(course_id, corpus))
