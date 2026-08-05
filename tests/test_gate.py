"""The retry cap is a hard requirement, so it gets a test that pins the exact count.

An ambiguous objective that loops forever burns tokens and hangs the run, and because
each iteration is individually cheap the failure looks like slow progress rather than
a bug. Asserting merely that the run "terminates" would not catch an off-by-one that
doubles the work, so these assert the precise number of attempts.
"""

from __future__ import annotations

import pytest

from chorus.graph.build import build_objective_subgraph
from chorus.graph.nodes.gate import decide, gate
from chorus.graph.state import SEARCH_STRATEGIES, next_strategy
from tests.conftest import make_objective


def test_accepts_at_high_confidence(settings) -> None:
    state = make_objective("o1", confidence=settings.high_confidence)
    assert decide(state) == "accept"


def test_retries_below_threshold(settings) -> None:
    state = make_objective("o1", confidence=settings.high_confidence - 0.01)
    assert decide(state) == "retry"


def test_gives_up_once_retries_are_exhausted(settings) -> None:
    state = make_objective("o1", confidence=0.0, retry_count=settings.max_retries)
    assert decide(state) == "give_up"


def test_give_up_marks_unresolved(settings) -> None:
    """The terminal branch must actually set the verdict.

    Regression guard: an earlier design recomputed the decision inside the conditional
    edge, which saw the freshly incremented counter and routed to END before this
    branch ever ran - leaving the objective with `verdict=None`.
    """
    state = make_objective("o1", confidence=0.0, retry_count=settings.max_retries)
    assert gate(state)["verdict"] == "unresolved"


def test_strategy_escalates_then_saturates() -> None:
    assert next_strategy("default") == "widened"
    assert next_strategy("widened") == "full_document"
    # Nothing wider exists, so the last retries repeat the widest search.
    assert next_strategy("full_document") == "full_document"
    assert SEARCH_STRATEGIES[-1] == "full_document"


@pytest.mark.parametrize("max_retries", [0, 1, 3, 5])
async def test_retry_cap_holds_exactly(settings, monkeypatch, max_retries: int) -> None:
    """With a classifier pinned below threshold, attempts == max_retries + 1.

    One initial attempt plus `max_retries` retries. Parameterised so the cap is
    verified as a function of config rather than at one hardcoded value.
    """
    settings.max_retries = max_retries

    attempts: list[int] = []

    def counting_retrieve(state: dict) -> dict:
        attempts.append(state.get("retry_count", 0))
        return {"material_hits": [], "paper_hits": []}

    # Patch where the name is bound, not where it is defined: `build.py` imports the
    # node functions at module load, so patching `nodes.retrieve.retrieve` would leave
    # the graph holding the original reference and the test would silently pass.
    monkeypatch.setattr("chorus.graph.build.retrieve", counting_retrieve)

    subgraph = build_objective_subgraph().compile()
    result = await subgraph.ainvoke(make_objective("o1", confidence=0.0))

    assert len(attempts) == max_retries + 1
    assert result["retry_count"] == max_retries
    assert result["verdict"] == "unresolved"
