"""The threshold baseline and the verdict-folding logic."""

from __future__ import annotations

from chorus.graph.nodes.classify import classify
from chorus.models.classifiers import ThresholdClassifier


def evidence(text: str, score: float, **extra: object) -> dict:
    return {
        "chunk_id": f"c-{abs(hash(text)) % 9999}",
        "source_document_id": "d1",
        "text_snippet": text,
        "retrieval_score": score,
        **extra,
    }


# -- threshold backend -----------------------------------------------------
def test_threshold_accepts_at_or_above_the_cutoff() -> None:
    classifier = ThresholdClassifier(min_score=0.5)

    label, confidence, reasoning = classifier.classify("obj", "cand", retrieval_score=0.5)

    assert label == "covers"
    assert confidence == 0.5
    assert "0.500" in reasoning


def test_threshold_rejects_below_the_cutoff() -> None:
    classifier = ThresholdClassifier(min_score=0.5)

    label, _, _ = classifier.classify("obj", "cand", retrieval_score=0.49)

    assert label == "does_not_cover"


def test_threshold_ignores_the_text_entirely() -> None:
    """The baseline's defining property: it cannot read.

    Whatever the candidate says, only the retrieval score decides — which is exactly
    why it cannot catch a question that assesses an objective in different words.
    """
    classifier = ThresholdClassifier(min_score=0.5)

    relevant = classifier.classify("normalization", "decompose R into 3NF", retrieval_score=0.2)
    irrelevant = classifier.classify("normalization", "the weather today", retrieval_score=0.9)

    assert relevant[0] == "does_not_cover"
    assert irrelevant[0] == "covers"


def test_threshold_batches_pairwise_with_scores() -> None:
    classifier = ThresholdClassifier(min_score=0.5)

    results = classifier.classify_batch(
        "obj", ["a", "b", "c"], retrieval_scores=[0.9, 0.4, 0.6]
    )

    assert [label for label, _, _ in results] == ["covers", "does_not_cover", "covers"]


# -- verdict folding -------------------------------------------------------
def test_taught_and_tested(fake_models) -> None:
    from chorus.models.classifiers import FakeClassifier

    fake_models.set_classifier(
        FakeClassifier(verdicts={"": ("covers", 0.9, "matched")}, default=("covers", 0.9, "m"))
    )

    result = classify(
        {
            "objective_id": "o1",
            "text": "apply normalization",
            "material_hits": [evidence("Week 4: Normalization", 0.8)],
            "paper_hits": [evidence("Q2. Decompose R.", 0.8)],
        }
    )

    assert result["verdict"] == "taught_and_tested"


def test_tested_not_taught_is_detected(fake_models) -> None:
    """The verdict a department would act on."""
    from chorus.models.classifiers import FakeClassifier

    fake_models.set_classifier(
        FakeClassifier(
            default=("does_not_cover", 0.9, "no"),
            verdicts={"Q5": ("covers", 0.9, "assesses it")},
        )
    )

    result = classify(
        {
            "objective_id": "o5",
            "text": "describe transaction isolation levels",
            "material_hits": [evidence("Week 9: Revision of normalization", 0.99)],
            "paper_hits": [evidence("Q5. Two transactions run concurrently.", 0.8)],
        }
    )

    assert result["verdict"] == "tested_not_taught"


def test_taught_but_not_assessed(fake_models) -> None:
    from chorus.models.classifiers import FakeClassifier

    fake_models.set_classifier(
        FakeClassifier(
            default=("does_not_cover", 0.9, "no"),
            verdicts={"Week": ("covers", 0.9, "teaches it")},
        )
    )

    result = classify(
        {
            "objective_id": "o1",
            "text": "explain the relational model",
            "material_hits": [evidence("Week 1: The Relational Model", 0.8)],
            "paper_hits": [evidence("Q6. Estimate page reads.", 0.8)],
        }
    )

    assert result["verdict"] == "taught_not_assessed"


def test_absent_from_both_corpora_is_not_the_serious_verdict(fake_models) -> None:
    """An objective with no evidence anywhere is a gap in the audit's inputs.

    Reporting it as `tested_not_taught` would cry wolf on every objective whose
    material simply was not uploaded — and that verdict is the one a department acts
    on, so a false positive there is expensive.
    """
    result = classify(
        {"objective_id": "o1", "text": "something", "material_hits": [], "paper_hits": []}
    )

    assert result["verdict"] == "taught_not_assessed"
    assert result["verdict"] != "tested_not_taught"


def test_a_confident_absence_reports_high_confidence(fake_models) -> None:
    """Confidence is in the label, not in coverage.

    Regression guard for a subtle inversion: the node once computed `1 - confidence`
    for the negative case, so a classifier that was 97% sure a candidate did *not*
    cover produced 0.03. The gate then retried it to exhaustion and filed it as
    `unresolved` — burying every `tested_not_taught`, the finding that matters most,
    in the human review queue.
    """
    from chorus.models.classifiers import FakeClassifier

    fake_models.set_classifier(
        FakeClassifier(
            default=("does_not_cover", 0.97, "clearly unrelated"),
            verdicts={"Q5": ("covers", 0.95, "assesses it")},
        )
    )

    result = classify(
        {
            "objective_id": "o5",
            "text": "describe transaction isolation levels",
            "material_hits": [evidence("Week 9: Revision of normalization", 0.99)],
            "paper_hits": [evidence("Q5. Two transactions run concurrently.", 0.8)],
        }
    )

    assert result["verdict"] == "tested_not_taught"
    assert result["confidence"] > 0.9, "a confident absence must not look uncertain"


def test_absence_is_only_as_certain_as_its_weakest_rejection(fake_models) -> None:
    """One borderline candidate should make the whole "absent" conclusion doubtful.

    Concluding an objective is untaught means rejecting *every* candidate, so the
    near-miss — the one that might really be coverage — sets the ceiling.
    """
    from chorus.models.classifiers import FakeClassifier

    fake_models.set_classifier(
        FakeClassifier(
            default=("does_not_cover", 0.99, "obviously unrelated"),
            verdicts={"borderline": ("does_not_cover", 0.45, "not sure")},
        )
    )

    result = classify(
        {
            "objective_id": "o1",
            "text": "x",
            "material_hits": [
                evidence("obviously unrelated chunk", 0.2),
                evidence("borderline chunk", 0.6),
            ],
            # Papers judged confidently absent too, so the material side sets the floor.
            "paper_hits": [evidence("obviously unrelated question", 0.2)],
        }
    )

    assert result["confidence"] == 0.45


def test_an_empty_corpus_yields_no_confidence(fake_models) -> None:
    """Retrieving nothing at all is not evidence of absence.

    It happens when a corpus was never uploaded, and "no papers exist" cannot support
    a verdict about assessment. Zero confidence routes it to a human, which is the
    honest outcome — the alternative is confidently auditing a course against
    documents nobody supplied.
    """
    result = classify(
        {
            "objective_id": "o1",
            "text": "x",
            "material_hits": [evidence("some material", 0.9)],
            "paper_hits": [],
        }
    )

    assert result["confidence"] == 0.0


def test_confidence_is_the_weaker_half(fake_models) -> None:
    """A verdict is only as trustworthy as its least certain component.

    Averaging would let a confident "taught" mask a coin-flip "tested" and push a
    doubtful objective past the review gate without a human ever seeing it.
    """
    from chorus.models.classifiers import FakeClassifier

    fake_models.set_classifier(
        FakeClassifier(
            default=("covers", 0.5, "weak"),
            verdicts={"strong": ("covers", 0.99, "strong")},
        )
    )

    result = classify(
        {
            "objective_id": "o1",
            "text": "x",
            "material_hits": [evidence("strong evidence", 0.9)],
            "paper_hits": [evidence("weak evidence", 0.9)],
        }
    )

    assert result["confidence"] == 0.5


def test_evidence_is_narrowed_to_what_supported_the_verdict(fake_models) -> None:
    """A reviewer should read the chunks that mattered, not all sixteen retrieved."""
    from chorus.models.classifiers import FakeClassifier

    fake_models.set_classifier(
        FakeClassifier(
            default=("does_not_cover", 0.5, "no"),
            verdicts={"relevant": ("covers", 0.9, "yes")},
        )
    )

    result = classify(
        {
            "objective_id": "o1",
            "text": "x",
            "material_hits": [
                evidence("relevant chunk", 0.9),
                evidence("noise one", 0.8),
                evidence("noise two", 0.7),
            ],
            "paper_hits": [],
        }
    )

    assert len(result["material_hits"]) == 1
    assert result["material_hits"][0]["text_snippet"] == "relevant chunk"
    assert result["material_hits"][0]["classifier_confidence"] == 0.9
