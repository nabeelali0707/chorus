"""Phase 1 deliverable: a run persists and resumes.

The load-bearing test here is `test_resume_survives_process_restart`. Pausing and
resuming within one process only proves the interrupt mechanism works; it says
nothing about durability, because the state could be living in memory. Reopening the
checkpoint file through a *fresh* saver is what actually demonstrates that a reviewer
can come back days later, after the service has been restarted.
"""

from __future__ import annotations

from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from chorus.graph.build import build_graph
from tests.conftest import make_objective

RUN_ID = "run-1"
CONFIG = {"configurable": {"thread_id": f"run:{RUN_ID}"}}


def initial_state(count: int = 3) -> dict:
    """Fan out over several objectives.

    Three rather than one on purpose: a single objective never exercises the
    `merge_objectives` reducer, and a missing reducer only fails once two branches
    write the same field concurrently.
    """
    return {
        "run_id": RUN_ID,
        "course_id": "course-1",
        "objectives": [make_objective(f"o{i}") for i in range(count)],
    }


async def test_run_pauses_at_review(graph) -> None:
    result = await graph.ainvoke(initial_state(), CONFIG)

    assert "__interrupt__" in result, "low-confidence objectives should pause for review"
    payload = result["__interrupt__"][0].value
    assert payload["run_id"] == RUN_ID
    assert len(payload["items"]) == 3

    # Evidence travels with the review item: an objective's text alone is not enough
    # for a human to adjudicate "was this assessed?".
    assert {"objective_id", "text", "material_hits", "paper_hits"} <= set(payload["items"][0])


async def test_state_is_checkpointed_at_the_pause(graph) -> None:
    await graph.ainvoke(initial_state(), CONFIG)

    state = await graph.aget_state(CONFIG)
    assert state.next == ("review",), "run should be parked on the review node"
    assert len(state.values["objectives"]) == 3


async def test_resume_produces_matrix_with_human_verdicts(graph) -> None:
    await graph.ainvoke(initial_state(), CONFIG)

    resolutions = {
        "o0": "taught_and_tested",
        "o1": "tested_not_taught",
        "o2": "taught_not_assessed",
    }
    result = await graph.ainvoke(Command(resume=resolutions), CONFIG)

    matrix = result["matrix"]
    assert matrix["summary"] == {
        "taught_and_tested": 1,
        "tested_not_taught": 1,
        "taught_not_assessed": 1,
    }
    # Objectives keep syllabus order through the reducer, not fan-out completion order.
    assert [row["objective_id"] for row in matrix["objectives"]] == ["o0", "o1", "o2"]
    assert all(row["human_override"] for row in matrix["objectives"])


async def test_partial_resolution_leaves_the_rest_unresolved(graph) -> None:
    """A reviewer may resume having decided only some items.

    An honest `unresolved` is a better output for an accreditation reviewer than a
    guess, so undecided objectives must survive the resume unchanged.
    """
    await graph.ainvoke(initial_state(), CONFIG)

    result = await graph.ainvoke(Command(resume={"o1": "tested_not_taught"}), CONFIG)

    by_id = {row["objective_id"]: row for row in result["matrix"]["objectives"]}
    assert by_id["o1"]["verdict"] == "tested_not_taught"
    assert by_id["o1"]["human_override"] is True
    assert by_id["o0"]["verdict"] == "unresolved"
    assert by_id["o0"]["human_override"] is False


async def test_resume_with_no_decisions_still_finishes(graph) -> None:
    """A reviewer may resume having decided nothing, accepting `unresolved` throughout.

    This is a trap in LangGraph rather than a hypothetical: a falsy resume value is
    read as "no value supplied", so a bare `Command(resume={})` restarts the node and
    interrupts *again* — parking the run in `awaiting_review` forever with no error to
    explain it. `resume_payload` wraps the map so it is always truthy.
    """
    from chorus.graph.nodes.review import resume_payload

    await graph.ainvoke(initial_state(), CONFIG)

    result = await graph.ainvoke(Command(resume=resume_payload({})), CONFIG)

    assert "__interrupt__" not in result, "empty resume must not re-interrupt"
    assert result["matrix"]["summary"] == {"unresolved": 3}
    assert not any(row["human_override"] for row in result["matrix"]["objectives"])


async def test_resume_payload_survives_the_round_trip(graph) -> None:
    from chorus.graph.nodes.review import resume_payload

    await graph.ainvoke(initial_state(), CONFIG)

    result = await graph.ainvoke(
        Command(resume=resume_payload({"o1": "tested_not_taught"})), CONFIG
    )

    by_id = {row["objective_id"]: row for row in result["matrix"]["objectives"]}
    assert by_id["o1"]["verdict"] == "tested_not_taught"
    assert by_id["o1"]["human_override"] is True


async def test_resume_survives_process_restart(tmp_path: Path, settings) -> None:
    """Pause under one saver, resume under a completely fresh one.

    This is the claim that justifies LangGraph over a plain script: the run outlives
    the process that started it.
    """
    checkpoint_file = str(tmp_path / "durable.sqlite")

    async with AsyncSqliteSaver.from_conn_string(checkpoint_file) as saver:
        graph = build_graph(checkpointer=saver)
        first = await graph.ainvoke(initial_state(), CONFIG)
        assert "__interrupt__" in first

    # Everything above is now torn down - new saver, new connection, new graph object.
    async with AsyncSqliteSaver.from_conn_string(checkpoint_file) as saver:
        graph = build_graph(checkpointer=saver)

        recovered = await graph.aget_state(CONFIG)
        assert recovered.next == ("review",)
        assert len(recovered.values["objectives"]) == 3

        result = await graph.ainvoke(Command(resume={"o0": "taught_and_tested"}), CONFIG)
        assert result["matrix"]["summary"]["taught_and_tested"] == 1


async def test_resume_does_not_redo_completed_objectives(
    graph, monkeypatch, checkpointer
) -> None:
    """Completed work must not re-run on resume.

    Asserting only that the resume "succeeds" would pass even if every objective were
    silently reprocessed, so this counts actual classify invocations across the
    boundary. The count must not move.
    """
    calls: list[str] = []

    from chorus.graph.nodes.classify import classify as original

    def counting_classify(state: dict) -> dict:
        calls.append(state.get("objective_id", "?"))
        return original(state)

    # Patch where the name is bound, not where it is defined: `build.py` imports the
    # node functions at module load, so patching `nodes.classify.classify` would leave
    # the graph holding the original reference and this test would count zero.
    monkeypatch.setattr("chorus.graph.build.classify", counting_classify)

    # Rebuild so the graph closes over the patched node.
    from chorus.graph.build import build_graph as rebuild

    patched = rebuild(checkpointer=checkpointer)

    await patched.ainvoke(initial_state(), CONFIG)
    before = len(calls)
    assert before > 0, "sanity: the first pass must actually classify"

    await patched.ainvoke(Command(resume={"o0": "taught_and_tested"}), CONFIG)

    assert len(calls) == before, (
        f"resume re-ran classification: {len(calls) - before} extra call(s) for "
        f"{calls[before:]}"
    )
