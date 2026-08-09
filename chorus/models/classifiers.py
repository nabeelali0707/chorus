"""Classifier backends behind one interface.

    classify(objective, candidate, *, retrieval_score) -> (label, confidence, reasoning | None)

Adding a backend must not require touching the graph, which is why the classify node
only ever asks the registry for "the" classifier and never names one. Three exist:

* `threshold`     - retrieval score only, no model. The baseline everything is measured against.
* `cross_encoder` - reads the pair jointly. Default. (Phase 4)
* `llm`           - HF Inference Providers, with a reasoning string. Optional. (Phase 6)

**Note on the signature.** The brief specifies `classify(objective, candidate)`, but
the `threshold` backend judges the *retrieval score*, which that signature cannot
carry. Rather than special-case it in the node - which would defeat the point of an
interface - `retrieval_score` is an added keyword. Backends ignore what they do not
need: `threshold` reads only the score, the neural backends only the text.

The distinction the whole system rests on: this is **not** similarity. An exam
question can assess normalization without containing the word, and a slide can
mention a word without teaching it.
"""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from chorus.log import get_logger

logger = get_logger(__name__)

# Whether one candidate covers (materials) or assesses (papers) one objective.
Label = Literal["covers", "does_not_cover"]

Judgement = tuple[Label, float, str | None]


@runtime_checkable
class Classifier(Protocol):
    """The one interface a backend must satisfy.

    **Confidence is confidence in the returned label, not P(covers).** A backend
    certain that a candidate does *not* cover an objective returns
    ``("does_not_cover", 0.97, ...)`` - a high number, because it is sure.

    This is the contract, and getting it backwards is subtle rather than loud: a
    confident absence would read as low confidence, the gate would retry it to
    exhaustion, and it would land in the human review queue marked `unresolved`.
    Since absence is exactly what `tested_not_taught` is made of, that would bury the
    one finding a department most needs to see.
    """

    name: str

    def classify(
        self, objective: str, candidate: str, *, retrieval_score: float = 0.0
    ) -> Judgement:
        """Judge a single (objective, candidate) pair."""
        ...

    def classify_batch(
        self, objective: str, candidates: list[str], *, retrieval_scores: list[float]
    ) -> list[Judgement]:
        """Judge many candidates for one objective.

        On the interface rather than left to callers looping `classify`, because the
        batched form is the only one a neural backend can implement efficiently - and
        a caller that loops would silently give that up.
        """
        ...


class ThresholdClassifier:
    """Baseline: believe the retrieval score, use no model at all.

    This is the number every later backend has to beat, and it is expected to do
    badly in a specific and instructive way. Retrieval scores come from reciprocal
    rank fusion, which *ranks* rather than measures: whatever ranks first normalises
    to ~1.0 whether or not it is relevant. So this backend accepts the top hit for
    essentially every objective, and therefore under-reports `tested_not_taught` -
    the one verdict a department would act on.

    That is not a flaw in the implementation. It is the argument for the
    classification stage, made in code.
    """

    name = "threshold"

    def __init__(self, min_score: float) -> None:
        self.min_score = min_score

    def classify(
        self, objective: str, candidate: str, *, retrieval_score: float = 0.0
    ) -> Judgement:
        covers = retrieval_score >= self.min_score
        return (
            "covers" if covers else "does_not_cover",
            # Confidence in the *label*, per the interface contract: the raw score
            # when accepting, its complement when rejecting. A score of 0.05 is a
            # confident rejection, not an uncertain one.
            float(retrieval_score) if covers else float(1.0 - retrieval_score),
            f"retrieval score {retrieval_score:.3f} "
            f"{'>=' if covers else '<'} threshold {self.min_score:.3f}",
        )

    def classify_batch(
        self, objective: str, candidates: list[str], *, retrieval_scores: list[float]
    ) -> list[Judgement]:
        return [
            self.classify(objective, candidate, retrieval_score=score)
            for candidate, score in zip(candidates, retrieval_scores, strict=True)
        ]


class FakeClassifier:
    """Deterministic classifier for tests. No model, no network.

    `verdicts` maps a substring of the candidate text to a forced judgement, which
    lets a test state "this pair is related despite sharing no vocabulary" - the case
    no lexical heuristic can fake and the reason the cross-encoder exists.

    Counts its calls so tests can prove work was not repeated across a resume.
    """

    name = "fake"

    def __init__(
        self,
        *,
        default: Judgement = ("does_not_cover", 0.1, "fake default"),
        verdicts: dict[str, Judgement] | None = None,
    ) -> None:
        self.default = default
        self.verdicts = verdicts or {}
        self.calls: list[tuple[str, str]] = []

    def classify(
        self, objective: str, candidate: str, *, retrieval_score: float = 0.0
    ) -> Judgement:
        self.calls.append((objective, candidate))
        for needle, judgement in self.verdicts.items():
            if needle.lower() in candidate.lower():
                return judgement
        return self.default

    def classify_batch(
        self, objective: str, candidates: list[str], *, retrieval_scores: list[float]
    ) -> list[Judgement]:
        return [
            self.classify(objective, candidate, retrieval_score=score)
            for candidate, score in zip(candidates, retrieval_scores, strict=True)
        ]


def build_classifier(settings: object, registry: object | None = None) -> Classifier:
    """Construct the configured backend.

    Resolution happens once, here, rather than per call - a missing HF token must
    degrade the pipeline deterministically at startup, not mid-run.

    `registry` supplies the loaded models. It is passed in rather than fetched
    globally so that constructing a classifier cannot itself trigger a model load
    from inside the registry's own lock.
    """
    backend = settings.effective_classifier_backend()  # type: ignore[attr-defined]

    if backend == "threshold":
        return ThresholdClassifier(min_score=settings.threshold_min_score)  # type: ignore[attr-defined]

    if backend == "cross_encoder":
        from chorus.models.cross_encoder_classifier import CrossEncoderClassifier

        if registry is None:
            raise ValueError("The cross_encoder backend needs a registry to load its model.")

        return CrossEncoderClassifier(
            accept_above=settings.cross_encoder_accept,  # type: ignore[attr-defined]
            margin_scale=settings.cross_encoder_margin_scale,  # type: ignore[attr-defined]
            scorer=registry.cross_encoder(),  # type: ignore[attr-defined]
        )

    if backend == "llm":  # pragma: no cover - Phase 6
        from chorus.models.llm import HFClassifier

        return HFClassifier(settings)  # type: ignore[arg-type]

    raise ValueError(f"Unknown classifier backend: {backend!r}")
