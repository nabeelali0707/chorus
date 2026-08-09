"""Graph assembly.

Two levels rather than one flat graph:

    parent:     ingest -> decompose -> [Send fan-out] -> review -> compile
    objective:  retrieve -> classify -> gate -+-> retrieve (retry)
                                              `-> END

The retry cycle lives inside the per-objective subgraph rather than looping across
a `Send` boundary in the parent. That keeps the retry cap inside one small compiled
unit that can be tested on its own, and avoids cycling a fanned-out branch back
through the parent's reducer on every attempt.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from chorus.graph.nodes.classify import classify
from chorus.graph.nodes.compile import compile_matrix
from chorus.graph.nodes.decompose import decompose
from chorus.graph.nodes.gate import gate, route_gate
from chorus.graph.nodes.ingest import ingest
from chorus.graph.nodes.retrieve import retrieve
from chorus.graph.nodes.review import review
from chorus.graph.state import ObjectiveState, RunState
from chorus.log import get_logger

logger = get_logger(__name__)

OBJECTIVE_WORKER = "objective_worker"


def build_objective_subgraph() -> StateGraph:
    """The per-objective pipeline, including its retry cycle."""
    builder: StateGraph = StateGraph(ObjectiveState)
    builder.add_node("retrieve", retrieve)
    builder.add_node("classify", classify)
    builder.add_node("gate", gate)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "classify")
    builder.add_edge("classify", "gate")
    builder.add_conditional_edges("gate", route_gate, {"retrieve": "retrieve", "__end__": END})

    return builder


def fan_out(state: RunState) -> list[Send] | list[str]:
    """Dispatch one subgraph invocation per objective.

    Returning `Send` objects from a conditional edge is what lets the width depend
    on the decomposed objective count, which is not known until decompose has run.
    """
    objectives = state.get("objectives") or []
    logger.info("fan_out", count=len(objectives))

    if not objectives:
        # No decomposable objectives is a valid, if useless, run. Returning an empty
        # list would strand the graph with nowhere to go, so route straight to review.
        return ["review"]

    return [
        Send(
            OBJECTIVE_WORKER,
            {
                **obj,
                # `Send` dispatches an isolated state, so anything a branch needs from
                # the parent must be copied in explicitly - `course_id` above all,
                # since without it retrieval has no corpus to search.
                "course_id": state.get("course_id"),
                "retry_count": obj.get("retry_count", 0),
                "search_strategy": obj.get("search_strategy", "default"),
            },
        )
        for obj in objectives
    ]


def _collect(state: ObjectiveState) -> dict:
    """Write one finished objective back into the parent's objective list.

    The parent's `objectives` field carries the `merge_objectives` reducer, which is
    what makes this safe to run concurrently across every fanned-out branch.
    """
    return {"objectives": [dict(state)]}


def build_graph(checkpointer: object | None = None) -> object:
    """Assemble and compile the full pipeline."""
    subgraph = build_objective_subgraph().compile()

    async def objective_worker(state: ObjectiveState) -> dict:
        result = await subgraph.ainvoke(state)
        return _collect(result)

    builder: StateGraph = StateGraph(RunState)
    builder.add_node("ingest", ingest)
    builder.add_node("decompose", decompose)
    builder.add_node(OBJECTIVE_WORKER, objective_worker)
    builder.add_node("review", review)
    builder.add_node("compile", compile_matrix)

    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "decompose")
    # `fan_out` may return an empty list, in which case the graph proceeds straight
    # to review - a course with no decomposable objectives is a valid, if useless, run.
    builder.add_conditional_edges("decompose", fan_out, [OBJECTIVE_WORKER, "review"])
    builder.add_edge(OBJECTIVE_WORKER, "review")
    builder.add_edge("review", "compile")
    builder.add_edge("compile", END)

    return builder.compile(checkpointer=checkpointer)
