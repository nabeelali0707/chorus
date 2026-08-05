"""The `merge_objectives` reducer.

Worth testing directly because its absence is a latent bug rather than an obvious
one: a run with a single objective never triggers a concurrent write, so the graph
works fine until the day a real syllabus fans out to twenty.
"""

from __future__ import annotations

from chorus.graph.state import merge_objectives


def test_merges_by_objective_id_rather_than_appending() -> None:
    left = [{"objective_id": "o1", "text": "first", "verdict": None}]
    right = [{"objective_id": "o1", "verdict": "taught_and_tested"}]

    merged = merge_objectives(left, right)

    assert len(merged) == 1, "same objective must not appear twice"
    assert merged[0]["verdict"] == "taught_and_tested", "later write wins"
    assert merged[0]["text"] == "first", "fields absent from the update are preserved"


def test_preserves_left_order_and_appends_new() -> None:
    """Order is syllabus order, not fan-out completion order.

    Branches finish in nondeterministic order; a matrix whose rows shuffle between
    runs is useless to a reviewer comparing two audits.
    """
    left = [{"objective_id": "o1"}, {"objective_id": "o2"}]
    right = [{"objective_id": "o3"}, {"objective_id": "o1", "verdict": "x"}]

    merged = merge_objectives(left, right)

    assert [o["objective_id"] for o in merged] == ["o1", "o2", "o3"]


def test_handles_empty_sides() -> None:
    assert merge_objectives(None, None) == []
    assert merge_objectives([], [{"objective_id": "o1"}]) == [{"objective_id": "o1"}]
    assert merge_objectives([{"objective_id": "o1"}], []) == [{"objective_id": "o1"}]


def test_sequential_single_branch_updates_accumulate() -> None:
    """Simulates what fan-out actually does: each branch returns only its own objective."""
    state: list = [{"objective_id": f"o{i}", "text": f"t{i}"} for i in range(3)]

    for i in (2, 0, 1):  # out of order, as concurrent branches would be
        state = merge_objectives(state, [{"objective_id": f"o{i}", "verdict": "done"}])

    assert [o["objective_id"] for o in state] == ["o0", "o1", "o2"]
    assert all(o["verdict"] == "done" for o in state)
    assert all(o["text"] == f"t{i}" for i, o in enumerate(state))
