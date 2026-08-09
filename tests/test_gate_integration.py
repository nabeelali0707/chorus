"""The confidence gate driving the real classify node.

`test_gate.py` pins the cap in isolation. These exercise the loop as it actually
runs — classifier judgements feeding confidence, confidence feeding the gate, the
gate feeding search-strategy escalation — because that wiring is where an off-by-one
or a lost field hides.
"""

from __future__ import annotations

from chorus.graph.build import build_objective_subgraph
from chorus.models.classifiers import FakeClassifier
from tests.conftest import make_objective


def evidence(text: str, score: float = 0.9) -> dict:
    return {
        "chunk_id": f"c{abs(hash(text)) % 9999}",
        "source_document_id": "d1",
        "text_snippet": text,
        "retrieval_score": score,
    }


def objective_with_hits(**kwargs) -> dict:
    return {
        **make_objective("o1", text="apply normalization", verdict=None, confidence=None),
        "material_hits": [evidence("Week 4: Normalization")],
        "paper_hits": [evidence("Q2. Decompose R.")],
        **kwargs,
    }


async def test_confident_verdict_is_accepted_without_retrying(
    settings, fake_models, monkeypatch
) -> None:
    """High confidence must end the loop immediately — retries cost model calls."""
    classifier = FakeClassifier(default=("covers", 0.95, "confident"))
    fake_models.set_classifier(classifier)

    attempts: list[int] = []

    def counting_retrieve(state: dict) -> dict:
        attempts.append(state.get("retry_count", 0))
        return {
            "material_hits": [evidence("Week 4: Normalization")],
            "paper_hits": [evidence("Q2. Decompose R.")],
        }

    monkeypatch.setattr("chorus.graph.build.retrieve", counting_retrieve)

    result = await build_objective_subgraph().compile().ainvoke(objective_with_hits())

    assert len(attempts) == 1, "a confident verdict must not trigger a retry"
    assert result["verdict"] == "taught_and_tested"
    assert result["retry_count"] == 0


async def test_low_confidence_escalates_the_search_strategy(
    settings, fake_models, monkeypatch
) -> None:
    """Each retry must widen the search, or the retry is just the same query again."""
    fake_models.set_classifier(FakeClassifier(default=("covers", 0.2, "unsure")))

    strategies: list[str] = []

    def recording_retrieve(state: dict) -> dict:
        strategies.append(state.get("search_strategy", "default"))
        return {"material_hits": [evidence("x")], "paper_hits": [evidence("y")]}

    monkeypatch.setattr("chorus.graph.build.retrieve", recording_retrieve)

    await build_objective_subgraph().compile().ainvoke(objective_with_hits())

    # max_retries=3 -> four attempts, saturating at the widest strategy.
    assert strategies == ["default", "widened", "full_document", "full_document"]


async def test_exhausted_retries_end_unresolved_for_a_human(
    settings, fake_models, monkeypatch
) -> None:
    """The point of the cap: hand it to a person rather than loop forever."""
    fake_models.set_classifier(FakeClassifier(default=("covers", 0.1, "unsure")))
    monkeypatch.setattr(
        "chorus.graph.build.retrieve",
        lambda state: {"material_hits": [evidence("x")], "paper_hits": [evidence("y")]},
    )

    result = await build_objective_subgraph().compile().ainvoke(objective_with_hits())

    assert result["verdict"] == "unresolved"
    assert result["retry_count"] == settings.max_retries


async def test_a_confident_negative_is_not_sent_to_review(
    settings, fake_models, monkeypatch
) -> None:
    """Confidence is in the *label*, not in coverage.

    A clearly-absent objective is a confident `tested_not_taught` or
    `taught_not_assessed`, and must be accepted. Treating certainty-of-absence as
    low confidence would flood the review queue with the cases the model got right —
    and `tested_not_taught` is the finding a department most needs to see, so burying
    it behind a human queue would defeat the purpose.
    """
    fake_models.set_classifier(
        FakeClassifier(
            default=("does_not_cover", 0.97, "clearly unrelated"),
            verdicts={"Q5": ("covers", 0.96, "assesses it")},
        )
    )
    monkeypatch.setattr(
        "chorus.graph.build.retrieve",
        lambda state: {
            "material_hits": [evidence("Week 9: Revision of normalization")],
            "paper_hits": [evidence("Q5. Two transactions run concurrently.")],
        },
    )

    result = await build_objective_subgraph().compile().ainvoke(
        objective_with_hits(text="describe transaction isolation levels")
    )

    assert result["verdict"] == "tested_not_taught"
    assert result["retry_count"] == 0, "a confident finding must not be retried"


async def test_the_gate_reads_thresholds_from_config(
    settings, fake_models, monkeypatch
) -> None:
    """No magic numbers in nodes: retuning config must change behaviour."""
    settings.high_confidence = 0.3
    fake_models.set_classifier(FakeClassifier(default=("covers", 0.5, "middling")))

    attempts: list[int] = []
    monkeypatch.setattr(
        "chorus.graph.build.retrieve",
        lambda state: (
            attempts.append(1),
            {"material_hits": [evidence("x")], "paper_hits": [evidence("y")]},
        )[1],
    )

    result = await build_objective_subgraph().compile().ainvoke(objective_with_hits())

    # 0.5 clears a 0.3 bar, so this accepts where the 0.75 default would have retried.
    assert len(attempts) == 1
    assert result["verdict"] == "taught_and_tested"
