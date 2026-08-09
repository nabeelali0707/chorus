"""Hybrid retrieval: prefix handling, RRF fusion, and end-to-end search.

The prefix tests deserve their prominence. Getting a prefix wrong raises nothing — it
just degrades retrieval, which in this system surfaces as objectives wrongly reported
`tested_not_taught`. That is the verdict a department acts on, so a silent 10%
retrieval regression is worse here than a crash.
"""

from __future__ import annotations

from chorus.models.embedder import (
    BGE_QUERY_INSTRUCTION,
    FakeEmbedder,
    prefix_scheme_for,
)
from chorus.retrieval import (
    BM25Index,
    Candidate,
    normalise_rrf,
    reciprocal_rank_fusion,
    tokenize,
)


# -- prefix handling -------------------------------------------------------
def test_bge_prefixes_queries_only() -> None:
    """BGE wants an instruction on queries; prefixing passages degrades retrieval."""
    scheme = prefix_scheme_for("BAAI/bge-base-en-v1.5")

    assert scheme.name == "bge"
    assert scheme.apply_query("normalization") == f"{BGE_QUERY_INSTRUCTION}normalization"
    assert scheme.apply_passage("normalization") == "normalization"


def test_e5_prefixes_both_sides() -> None:
    """E5 wants query:/passage: on both sides; omitting them degrades retrieval."""
    scheme = prefix_scheme_for("intfloat/e5-base-v2")

    assert scheme.name == "e5"
    assert scheme.apply_query("normalization") == "query: normalization"
    assert scheme.apply_passage("normalization") == "passage: normalization"


def test_unknown_model_gets_no_prefix() -> None:
    scheme = prefix_scheme_for("sentence-transformers/all-MiniLM-L6-v2")

    assert scheme.name == "none"
    assert scheme.apply_query("x") == "x"
    assert scheme.apply_passage("x") == "x"


def test_switching_model_family_switches_scheme() -> None:
    """The point of centralising this: changing the config cannot silently break it."""
    assert prefix_scheme_for("BAAI/bge-small-en-v1.5").name == "bge"
    assert prefix_scheme_for("intfloat/multilingual-e5-large").name == "e5"


# -- fusion ----------------------------------------------------------------
def test_rrf_rewards_agreement_between_retrievers() -> None:
    """A document both retrievers rank highly must beat one only one of them found."""
    dense = ["a", "b", "c"]
    bm25 = ["b", "a", "d"]

    fused = reciprocal_rank_fusion([dense, bm25], k=60)

    assert fused["a"] > fused["c"]
    assert fused["b"] > fused["d"]


def test_rrf_fuses_on_rank_not_score() -> None:
    """Ranks are the point: cosine 0.8 and BM25 12.4 share no unit.

    Fusion must depend only on ordering, so identical orderings fuse identically no
    matter what raw scores produced them.
    """
    first = reciprocal_rank_fusion([["x", "y"], ["x", "y"]], k=60)
    second = reciprocal_rank_fusion([["x", "y"], ["x", "y"]], k=60)

    assert first == second


def test_normalised_scores_are_comparable_to_a_configured_threshold() -> None:
    """Raw RRF scores are ~1/61 and shift with k, so a 0.5 threshold would be meaningless."""
    fused = reciprocal_rank_fusion([["a", "b"], ["a", "b"]], k=60)
    scores = normalise_rrf(fused, retriever_count=2, k=60)

    # Ranked first by both retrievers is the maximum achievable score.
    assert scores["a"] == 1.0
    assert 0.0 < scores["b"] < 1.0


def test_normalisation_is_stable_across_k() -> None:
    """Retuning rrf_k must not silently move what a threshold means."""
    for k in (10, 60, 120):
        fused = reciprocal_rank_fusion([["a"], ["a"]], k=k)
        assert normalise_rrf(fused, retriever_count=2, k=k)["a"] == 1.0


# -- lexical ---------------------------------------------------------------
def test_tokenizer_keeps_digits() -> None:
    """"3NF" and "R(A,B,C)" carry the meaning BM25 is here for."""
    assert tokenize("Convert to 3NF using R(A,B,C)") == [
        "convert", "to", "3nf", "using", "r", "a", "b", "c",
    ]


def test_bm25_finds_exact_technical_terms() -> None:
    """Precise tokens are what BM25 contributes to the hybrid.

    Dense retrieval puts every database term near every other; "B+ tree" needs a
    lexical match to rank first.
    """
    chunks = [
        {"chunk_id": "c1", "text": "B+ tree indexes support range queries."},
        {"chunk_id": "c2", "text": "Normalization removes update anomalies."},
        {"chunk_id": "c3", "text": "Entity relationship diagrams map to tables."},
        {"chunk_id": "c4", "text": "Transactions and isolation levels."},
        {"chunk_id": "c5", "text": "Relational algebra selection and projection."},
    ]

    hits = BM25Index(chunks).search("B+ tree range queries", top_k=5)

    assert hits[0][0] == "c1"


def test_bm25_is_inert_on_a_tiny_corpus() -> None:
    """Documents a real limitation rather than pretending it away.

    rank_bm25's Okapi IDF is log((N-n+0.5)/(n+0.5)), so a term appearing in exactly
    half of a two-document corpus scores log(1) = 0 - and every score comes out zero.
    Course corpora are small, so this is reachable in practice: on a course with one
    material document and one paper, the hybrid silently degrades to dense-only.

    That degradation is acceptable and graceful, but it must be a known property, not
    a surprise discovered while debugging a bad matrix.
    """
    chunks = [
        {"chunk_id": "c1", "text": "B+ tree indexes support range queries."},
        {"chunk_id": "c2", "text": "Normalization removes update anomalies."},
    ]

    assert BM25Index(chunks).search("B+ tree range queries", top_k=5) == []


def test_rrf_still_ranks_when_one_retriever_returns_nothing() -> None:
    """The consequence of the above: fusion must survive a silent retriever."""
    fused = reciprocal_rank_fusion([["a", "b", "c"], []], k=60)

    assert fused["a"] > fused["b"] > fused["c"]


def test_bm25_handles_an_empty_corpus() -> None:
    """Guarded rather than constructed: BM25Okapi raises on an empty corpus."""
    assert BM25Index([]).search("anything", top_k=5) == []


# -- embedder --------------------------------------------------------------
def test_fake_embedder_is_deterministic() -> None:
    embedder = FakeEmbedder()

    assert embedder.embed_passages(["normalization"]) == embedder.embed_passages(
        ["normalization"]
    )


def test_fake_embedder_cannot_bridge_a_vocabulary_gap() -> None:
    """Documents the fake's limits, so no test mistakes it for semantic matching.

    A lexical stand-in cannot connect "normalization" to a question phrased entirely
    in terms of suppliers relocating. That gap is exactly what the cross-encoder
    exists to close, and why Phase 4 cannot be validated with fakes alone.
    """
    embedder = FakeEmbedder()
    [objective] = embedder.embed_queries(["apply normalization to schema design"])
    [question] = embedder.embed_passages(
        ["Explain what goes wrong when a supplier relocates, and restructure the design."]
    )

    similarity = sum(a * b for a, b in zip(objective, question, strict=True))
    assert similarity < 0.2


# -- evidence shape --------------------------------------------------------
def test_candidate_translates_chroma_sentinels_back_to_none() -> None:
    """Chroma metadata must be scalar, so absence is stored as -1 / "".

    The API surface has to be honest about absence rather than reporting page -1.
    """
    candidate = Candidate(
        chunk_id="c1",
        text="Some evidence.",
        score=0.42,
        metadata={
            "document_id": "d1",
            "page_or_slide": -1,
            "question_number": "",
            "marks": -1.0,
        },
    )

    evidence = candidate.to_evidence()

    assert evidence["page_or_slide"] is None
    assert evidence["question_number"] is None
    assert evidence["marks"] is None
    assert evidence["retrieval_score"] == 0.42


def test_candidate_preserves_real_paper_metadata() -> None:
    candidate = Candidate(
        chunk_id="c1",
        text="Q2. Decompose R.",
        score=0.9,
        metadata={
            "document_id": "d1",
            "page_or_slide": 2,
            "question_number": "2",
            "marks": 20.0,
        },
    )

    evidence = candidate.to_evidence()

    assert evidence["question_number"] == "2"
    assert evidence["marks"] == 20.0
    assert evidence["page_or_slide"] == 2
