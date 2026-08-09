"""Hybrid retrieval: dense + BM25, fused with reciprocal rank fusion.

Neither retriever alone is sufficient here, and they fail in opposite directions.

BM25 misses the case the whole system exists to catch: an exam question that assesses
normalization without containing the word. Dense retrieval misses the reverse -
precise technical tokens ("3NF", "R(A,B,C)") that carry the meaning but sit in
embedding space near every other database term.

RRF fuses them on *rank* rather than score, which matters because the two produce
incomparable scales - a cosine similarity of 0.8 and a BM25 score of 12.4 have no
common unit. Attempting to normalise them into one scale is where hybrid retrieval
usually goes wrong; ranks sidestep the problem entirely.

    RRF(d) = sum over retrievers of 1 / (k + rank(d))
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from chorus.log import get_logger

logger = get_logger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens.

    Deliberately keeps digits: "3NF" and "R(A,B,C)" are meaningful in this domain and
    a letters-only tokenizer would discard exactly the precise terms BM25 is here for.
    """
    return _TOKEN.findall(text.lower())


@dataclass
class Candidate:
    """A retrieved chunk with its provenance."""

    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any]

    def to_evidence(self, snippet_chars: int = 400) -> dict:
        """Convert to the `Evidence` shape carried in graph state."""
        meta = self.metadata
        page = meta.get("page_or_slide", -1)
        question = meta.get("question_number") or ""
        marks = meta.get("marks", -1.0)
        return {
            "source_document_id": meta.get("document_id"),
            "chunk_id": self.chunk_id,
            "text_snippet": self.text[:snippet_chars],
            "retrieval_score": round(float(self.score), 6),
            # -1 / "" are the sentinels Chroma metadata forces; translate back to None
            # so the API surface is honest about absence.
            "page_or_slide": None if page in (-1, None) else int(page),
            "question_number": question or None,
            "marks": None if marks in (-1.0, None) else float(marks),
        }


class BM25Index:
    """Lexical index over one corpus.

    Rebuilt per retrieval rather than cached: corpora here are a course's worth of
    documents, not a web index, and a stale lexical index after an upload would be a
    far worse bug than the milliseconds saved.
    """

    def __init__(self, chunks: list[dict]) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self._corpus = [tokenize(c["text"]) for c in chunks]
        # BM25Okapi raises on an empty corpus, so guard rather than construct.
        self._bm25 = BM25Okapi(self._corpus) if self._corpus else None

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(
            zip((c["chunk_id"] for c in self.chunks), scores, strict=False),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [(cid, float(score)) for cid, score in ranked[:top_k] if score > 0]


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
) -> dict[str, float]:
    """Fuse ranked id lists into one score map. Higher is better."""
    fused: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return fused


def normalise_rrf(fused: dict[str, float], *, retriever_count: int, k: int) -> dict[str, float]:
    """Scale fused scores into 0..1.

    Raw RRF scores are tiny (~1/61) and their range depends on `k` and the number of
    retrievers, so a configured threshold like `0.5` would otherwise mean something
    different every time either is tuned. Dividing by the maximum achievable score -
    a document ranked first by every retriever - makes the threshold portable.
    """
    if not fused:
        return {}
    max_possible = retriever_count * (1.0 / (k + 1))
    return {cid: min(1.0, score / max_possible) for cid, score in fused.items()}


def hybrid_search(
    *,
    query: str,
    query_vector: list[float],
    store: Any,
    course_id: str,
    corpus: str,
    top_k: int,
    dense_top_k: int,
    bm25_top_k: int,
    rrf_k: int,
) -> list[Candidate]:
    """Run dense and lexical retrieval over one corpus and fuse the results."""
    dense_batches = store.query(course_id, corpus, [query_vector], dense_top_k)
    dense_hits = dense_batches[0] if dense_batches else []

    all_chunks = store.all_chunks(course_id, corpus)
    if not all_chunks:
        return []

    bm25_hits = BM25Index(all_chunks).search(query, bm25_top_k)

    by_id = {c["chunk_id"]: c for c in all_chunks}
    for hit in dense_hits:
        by_id.setdefault(hit["chunk_id"], hit)

    fused = reciprocal_rank_fusion(
        [
            [hit["chunk_id"] for hit in dense_hits],
            [cid for cid, _ in bm25_hits],
        ],
        k=rrf_k,
    )
    scores = normalise_rrf(fused, retriever_count=2, k=rrf_k)

    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]

    candidates = [
        Candidate(
            chunk_id=cid,
            text=by_id[cid]["text"],
            score=score,
            metadata=by_id[cid].get("metadata", {}),
        )
        for cid, score in ranked
        if cid in by_id
    ]

    logger.info(
        "retrieval.hybrid",
        corpus=corpus,
        dense=len(dense_hits),
        bm25=len(bm25_hits),
        fused=len(candidates),
    )
    return candidates
