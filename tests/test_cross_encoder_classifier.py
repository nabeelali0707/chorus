"""Cross-encoder classifier: score interpretation and interface conformance.

Model-independent. Whether a *particular* checkpoint can tell a normalization
question from an indexing one is an empirical question about that checkpoint, not
about this code — `scripts/benchmark.py` answers that, and it is how the default
model was chosen.
"""

from __future__ import annotations

from chorus.models.cross_encoder import FakeCrossEncoder
from chorus.models.cross_encoder_classifier import MARGIN_SCALE, CrossEncoderClassifier


class StubScorer:
    """Returns scores from a queue, so thresholds can be tested exactly."""

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.pairs: list[tuple[str, str]] = []
        self.calls = 0

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls += 1
        self.pairs.extend(pairs)
        return self.scores[: len(pairs)]


def make(scores: list[float], accept: float = 0.0) -> CrossEncoderClassifier:
    return CrossEncoderClassifier(accept_above=accept, scorer=StubScorer(scores))


# -- thresholding ----------------------------------------------------------
def test_above_the_threshold_covers() -> None:
    label, _, reasoning = make([2.0]).classify("obj", "cand")

    assert label == "covers"
    assert "2.000" in reasoning


def test_below_the_threshold_does_not_cover() -> None:
    label, _, _ = make([-2.0]).classify("obj", "cand")

    assert label == "does_not_cover"


def test_exactly_on_the_threshold_does_not_cover() -> None:
    """Ties reject. Coverage is a claim that needs positive evidence."""
    label, confidence, _ = make([0.0]).classify("obj", "cand")

    assert label == "does_not_cover"
    assert confidence == 0.5, "a score on the boundary must not look confident"


def test_threshold_is_configurable() -> None:
    assert make([1.0], accept=2.0).classify("o", "c")[0] == "does_not_cover"
    assert make([3.0], accept=2.0).classify("o", "c")[0] == "covers"


# -- confidence semantics --------------------------------------------------
def test_confidence_is_in_the_label_not_in_coverage() -> None:
    """A clear rejection is a confident judgement.

    If it reported low confidence instead, the gate would send every obvious
    non-match to a human, and the review queue would fill with the cases the model
    got right.
    """
    _, confident_yes, _ = make([8.0]).classify("o", "c")
    _, confident_no, _ = make([-8.0]).classify("o", "c")

    assert confident_yes > 0.8
    assert confident_no > 0.8


def test_confidence_grows_with_distance_from_the_threshold() -> None:
    near = make([0.5]).classify("o", "c")[1]
    far = make([5.0]).classify("o", "c")[1]

    assert far > near


def test_wide_logits_do_not_all_saturate() -> None:
    """Reranker logits span roughly -11..+11.

    Undamped, a sigmoid would push nearly every judgement to 0.0 or 1.0, the gate
    would stop discriminating, and nothing would ever reach review.
    """
    modest = make([1.5]).classify("o", "c")[1]

    assert 0.5 < modest < 0.85, f"confidence {modest} saturated too early"
    assert MARGIN_SCALE < 1.0


def test_extreme_scores_do_not_overflow() -> None:
    for score in (-500.0, 500.0):
        _, confidence, _ = make([score]).classify("o", "c")
        assert 0.0 <= confidence <= 1.0


# -- interface conformance -------------------------------------------------
def test_scores_every_candidate_in_one_call() -> None:
    """Batched, not looped: the only form a neural backend can run efficiently."""
    scorer = StubScorer([1.0, -1.0, 2.0])
    classifier = CrossEncoderClassifier(accept_above=0.0, scorer=scorer)

    results = classifier.classify_batch(
        "obj", ["a", "b", "c"], retrieval_scores=[0.1, 0.2, 0.3]
    )

    assert [label for label, _, _ in results] == ["covers", "does_not_cover", "covers"]
    assert scorer.calls == 1, "one batched call, not one call per candidate"


def test_pairs_the_objective_with_each_candidate() -> None:
    scorer = StubScorer([1.0, 1.0])
    CrossEncoderClassifier(
        accept_above=0.0, scorer=scorer, query_template=""
    ).classify_batch("apply normalization", ["Q2", "Q3"], retrieval_scores=[0.0, 0.0])

    assert scorer.pairs == [("apply normalization", "Q2"), ("apply normalization", "Q3")]


def test_the_objective_is_phrased_as_a_question_before_scoring() -> None:
    """Cross-encoders are trained on questions, not bare curriculum labels.

    Measured to be worth less than the checkpoint choice — four templates all left
    ms-marco unable to separate the classes — but it is configurable so a checkpoint
    that *is* sensitive to phrasing can be tuned without touching code.
    """
    scorer = StubScorer([1.0])
    CrossEncoderClassifier(accept_above=0.0, scorer=scorer).classify(
        "apply normalization", "Q2"
    )

    query, candidate = scorer.pairs[0]
    assert query != "apply normalization", "the template should have been applied"
    assert "apply normalization" in query
    assert candidate == "Q2"


def test_an_empty_template_passes_the_objective_through() -> None:
    scorer = StubScorer([1.0])
    CrossEncoderClassifier(accept_above=0.0, scorer=scorer, query_template="").classify(
        "apply normalization", "Q2"
    )

    assert scorer.pairs[0][0] == "apply normalization"


def test_retrieval_score_is_ignored() -> None:
    """This backend reads the text.

    The parameter stays in the signature only so the node never has to know which
    backend it is holding.
    """
    high = make([-5.0]).classify("o", "c", retrieval_score=0.99)
    low = make([-5.0]).classify("o", "c", retrieval_score=0.01)

    assert high == low


def test_empty_candidate_list_short_circuits() -> None:
    scorer = StubScorer([])
    classifier = CrossEncoderClassifier(accept_above=0.0, scorer=scorer)

    assert classifier.classify_batch("o", [], retrieval_scores=[]) == []
    assert scorer.calls == 0, "an empty batch must not reach the model"


def test_works_with_the_shared_fake_scorer() -> None:
    """Conformance check against the fake the rest of the suite uses."""
    classifier = CrossEncoderClassifier(accept_above=0.1, scorer=FakeCrossEncoder())

    label, confidence, reasoning = classifier.classify(
        "normalization anomalies", "normalization anomalies in schemas"
    )

    assert label == "covers"
    assert 0.0 <= confidence <= 1.0
    assert reasoning
