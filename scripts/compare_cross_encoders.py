"""Score candidate cross-encoder checkpoints on the pairs that decide this task.

Choosing this model is not a detail. The first default,
`cross-encoder/ms-marco-MiniLM-L-6-v2`, scored the pairs it should accept
(-11.34, -11.44) indistinguishably from the pairs it should reject (-11.38, -11.47):
it is a *web-search* reranker, trained on terse query -> passage, and it floors out
when given a short learning objective against a long exam question.

Nothing about that failure is visible in unit tests, because every fake behaves. It
shows up only when a real checkpoint meets the real fixtures — which is what this
script does.

    uv run python scripts/compare_cross_encoders.py
    uv run python scripts/compare_cross_encoders.py cross-encoder/qnli-electra-base

A usable model must satisfy two things, and *separation* is the one that matters:

1. every SHOULD-COVER pair scores above every SHOULD-REJECT pair (a clean margin)
2. the margin is wide enough that one threshold works for all of them
"""

from __future__ import annotations

import sys

from chorus.log import configure_logging

configure_logging("WARNING", "console")

Q2 = (
    "Q2. Given R(A, B, C, D) with the functional dependencies A -> B, B -> C, and "
    "A -> D, identify the candidate keys. Decompose R so that no non-key attribute "
    "depends on another non-key attribute, and justify that your decomposition is "
    "lossless. [20 marks]"
)
Q3 = (
    "Q3. An online store keeps supplier name, supplier city, part number, and part "
    "price in a single table. Explain what goes wrong when a supplier relocates, and "
    "restructure the design so that the problem cannot occur. [15 marks]"
)
Q5 = (
    "Q5. Two transactions run concurrently under READ COMMITTED. Transaction T1 reads "
    "a row, T2 updates and commits that row, and T1 reads it again within the same "
    "transaction. Name the anomaly T1 observes, explain why READ COMMITTED permits "
    "it, and state which isolation level prevents it. [15 marks]"
)
W4 = (
    "Week 4: Normalization. Update, insertion, and deletion anomalies motivate "
    "decomposition. First, second, and third normal form. Boyce-Codd normal form. "
    "Lossless-join decomposition and dependency preservation."
)
W7 = (
    "Week 7: Indexing. B+ tree structure and height. Clustered versus unclustered "
    "indexes. Hash indexes and their limitations for range queries."
)
W9 = (
    "Week 9: Revision. Consolidation of the relational model, functional "
    "dependencies, normalization, ER modelling, indexing, and query cost estimation. "
    "Note: transaction isolation and concurrency control were scheduled for Week 10 "
    "but were not delivered this session."
)

# (should_cover, objective, candidate, why this pair is here)
CASES = [
    (True, "Apply normalization to schema design", Q2, "explicit decomposition question"),
    (True, "Apply normalization to schema design", Q3, "NO SHARED VOCABULARY - the hard one"),
    (True, "Apply normalization to schema design", W4, "taught directly"),
    (False, "Apply normalization to schema design", Q5, "different topic"),
    (False, "Apply normalization to schema design", W7, "different topic"),
    (True, "Describe transaction isolation levels", Q5, "assesses it"),
    (False, "Describe transaction isolation levels", W9, "MENTIONS but does not teach"),
    (False, "Describe transaction isolation levels", W4, "different topic"),
    (True, "Evaluate index structures", W7, "taught directly"),
    (False, "Evaluate index structures", Q3, "different topic"),
]

DEFAULT_MODELS = [
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "cross-encoder/qnli-electra-base",
]


def evaluate(model_name: str) -> None:
    from chorus.models.cross_encoder import CrossEncoderScorer

    print(f"\n{'=' * 78}\n{model_name}\n{'=' * 78}")
    try:
        scorer = CrossEncoderScorer(model_name, device="cpu")
        scores = scorer.score([(objective, candidate) for _, objective, candidate, _ in CASES])
    except Exception as exc:  # noqa: BLE001 - a failed download is a result, not a crash
        print(f"  unavailable: {type(exc).__name__}: {str(exc)[:120]}")
        return

    positives, negatives = [], []
    for (should_cover, objective, _, why), score in zip(CASES, scores, strict=True):
        (positives if should_cover else negatives).append(score)
        mark = "COVER " if should_cover else "REJECT"
        print(f"  {mark} {score:9.3f}  {objective[:38]:38} ({why})")

    worst_positive, best_negative = min(positives), max(negatives)
    margin = worst_positive - best_negative

    print()
    print(f"  worst should-cover : {worst_positive:9.3f}")
    print(f"  best  should-reject: {best_negative:9.3f}")
    print(f"  margin             : {margin:9.3f}", end="  ")

    if margin > 0:
        print("SEPARABLE")
        print(f"  -> set CHORUS_CROSS_ENCODER_ACCEPT to {(worst_positive + best_negative) / 2:.3f}")
    else:
        print("NOT SEPARABLE - no single threshold works; this model cannot do the task")


def main() -> None:
    models = sys.argv[1:] or DEFAULT_MODELS
    for model_name in models:
        evaluate(model_name)


if __name__ == "__main__":
    main()
