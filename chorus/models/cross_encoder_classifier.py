"""Cross-encoder classifier: the default backend.

A bi-encoder embeds objective and candidate independently, so it can only ask whether
they *look* alike. A cross-encoder reads the pair jointly, with attention running
across both, and can judge whether one actually answers the other. That is the
difference between "these are both about databases" and "this question assesses this
objective", and it is why this stage exists at all.

Two details matter for interpreting the output.

**Scores are unbounded logits, not probabilities.** A reranker emits roughly -11..+11.
`cross_encoder_accept` is a threshold on that logit; confidence is a sigmoid of the
*margin* from it, so a score sitting exactly on the threshold reports 0.5 rather than
a spuriously confident number.

**Confidence is confidence in the label, not in "covers".** A candidate scored well
below the threshold is confidently *not* covering, and that must read as high
confidence - otherwise every clear rejection would be sent to a human for review, and
the review queue would fill with exactly the cases the model got right.
"""

from __future__ import annotations

import math
from typing import Any

from chorus.log import get_logger
from chorus.models.classifiers import Judgement

logger = get_logger(__name__)

# Default margin scale, suited to reranker logits (roughly -11..+11). Overridden from
# config, because it is model-dependent in both directions:
#
#   too small -> every judgement lands near 0.5, nothing clears the confidence gate,
#                and every objective is retried to exhaustion and filed `unresolved`
#   too large -> every judgement saturates to 0.0/1.0, the gate stops discriminating,
#                and nothing ever reaches human review
#
# Both failures are silent. See `Settings.cross_encoder_margin_scale`.
MARGIN_SCALE = 0.35


def _sigmoid(x: float) -> float:
    # Guard against overflow on the wide end of the logit range.
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-min(x, 60.0)))
    return math.exp(max(x, -60.0)) / (1.0 + math.exp(max(x, -60.0)))


# How the objective is phrased before scoring. Cross-encoders are trained on
# question -> passage pairs, and a bare curriculum label ("Apply normalization") is
# not a question. Phrasing it as one moves the input closer to the model's training
# distribution, which for these checkpoints matters as much as the checkpoint choice.
# Empty template means "pass the objective through unchanged".
QUERY_TEMPLATE = "Does this material teach or assess the following? {objective}"


class CrossEncoderClassifier:
    """Judge (objective, candidate) pairs by reading them together."""

    name = "cross_encoder"

    def __init__(
        self,
        *,
        accept_above: float,
        scorer: Any,
        query_template: str = QUERY_TEMPLATE,
        margin_scale: float = MARGIN_SCALE,
    ) -> None:
        self.accept_above = accept_above
        self.query_template = query_template
        self.margin_scale = margin_scale
        self._scorer = scorer

    def _as_query(self, objective: str) -> str:
        if not self.query_template:
            return objective
        return self.query_template.format(objective=objective)

    def _judge(self, score: float) -> Judgement:
        margin = score - self.accept_above
        covers = margin > 0
        confidence = _sigmoid(abs(margin) * self.margin_scale)
        return (
            "covers" if covers else "does_not_cover",
            confidence,
            f"cross-encoder score {score:.3f} "
            f"{'>' if covers else '<='} accept {self.accept_above:.3f}",
        )

    def classify(
        self, objective: str, candidate: str, *, retrieval_score: float = 0.0
    ) -> Judgement:
        return self.classify_batch(objective, [candidate], retrieval_scores=[retrieval_score])[0]

    def classify_batch(
        self, objective: str, candidates: list[str], *, retrieval_scores: list[float]
    ) -> list[Judgement]:
        """Score every candidate in one batched call.

        `retrieval_scores` is accepted and ignored: this backend reads the text. It
        stays in the signature so the node never has to know which backend it holds.
        """
        if not candidates:
            return []

        query = self._as_query(objective)
        scores = self._scorer.score([(query, candidate) for candidate in candidates])
        return [self._judge(score) for score in scores]
