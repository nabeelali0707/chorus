"""Application runtime: checkpointer, compiled graph, and background run execution.

Two lifecycle details here are load-bearing.

**The checkpointer cannot be opened with a bare call.** `AsyncSqliteSaver.from_conn_string`
is a context manager, so calling it and keeping the result would close the connection
the moment the scope exits — the graph would then fail to checkpoint at the first
write, which surfaces much later as "resume does nothing". It is held open for the
process lifetime via `AsyncExitStack`.

**The async saver is used, not the sync one.** Runs execute as background asyncio
tasks, and `SqliteSaver` is documented as not safe across threads.
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from chorus.config import Settings, get_settings
from chorus.graph.build import build_graph
from chorus.log import bind_run, get_logger
from chorus.models.registry import ModelRegistry, get_registry
from chorus.store.db import session_scope
from chorus.store.entities import Run, RunStatus

logger = get_logger(__name__)


class Runtime:
    """Holds the objects that must exist once per process, not once per request."""

    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self.settings = settings
        self.registry = registry
        self._stack = AsyncExitStack()
        self.checkpointer: AsyncSqliteSaver | None = None
        self.graph: Any | None = None
        # Strong references to in-flight run tasks. Without these, asyncio only holds
        # a weak reference and a run can be garbage-collected mid-execution.
        self._tasks: set[asyncio.Task] = set()

    async def startup(self) -> None:
        self.settings.ensure_dirs()
        path = self.settings.resolve(self.settings.checkpoint_path)
        self.checkpointer = await self._stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(str(path))
        )
        self.graph = build_graph(checkpointer=self.checkpointer)
        self.registry.warm()
        logger.info("runtime.started", checkpoint_path=str(path))

    async def shutdown(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await self._stack.aclose()
        logger.info("runtime.stopped")

    def thread_config(self, run_id: str) -> dict:
        """LangGraph config for a run. One thread per run; reusing it resumes it."""
        return {"configurable": {"thread_id": f"run:{run_id}"}}

    # -- execution ---------------------------------------------------------
    def spawn(self, run_id: str, payload: dict | Command) -> None:
        """Start or resume a run in the background.

        `POST /runs` returns immediately; the work happens here. A plain asyncio
        task is sufficient — no Celery, which is explicitly out of scope.
        """
        task = asyncio.create_task(self._execute(run_id, payload))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _execute(self, run_id: str, payload: dict | Command) -> None:
        """Drive the graph and reconcile the run row with where it stopped."""
        assert self.graph is not None, "runtime.startup() has not run"
        config = self.thread_config(run_id)

        with bind_run(run_id):
            try:
                result = await self.graph.ainvoke(payload, config)
            except asyncio.CancelledError:
                logger.warning("run.cancelled")
                raise
            except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
                logger.exception("run.failed", error=str(exc))
                self._mark(run_id, status=RunStatus.FAILED, error=str(exc))
                return

            if "__interrupt__" in result:
                logger.info("run.awaiting_review")
                self._mark(run_id, status=RunStatus.AWAITING_REVIEW)
                return

            logger.info("run.complete")
            self._mark(run_id, status=RunStatus.COMPLETE, matrix=result.get("matrix"))

    @staticmethod
    def _mark(
        run_id: str,
        *,
        status: str,
        matrix: dict | None = None,
        error: str | None = None,
    ) -> None:
        from datetime import UTC, datetime

        with session_scope() as session:
            run = session.get(Run, run_id)
            if run is None:
                logger.warning("run.missing_on_update", status=status)
                return
            run.status = status
            run.updated_at = datetime.now(UTC)
            if matrix is not None:
                run.matrix = matrix
            if error is not None:
                run.error = error
            session.add(run)

    async def get_state(self, run_id: str) -> Any:
        """Current checkpointed state for a run."""
        assert self.graph is not None, "runtime.startup() has not run"
        return await self.graph.aget_state(self.thread_config(run_id))


_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    """The process-wide runtime. Raises if the app lifespan has not run."""
    if _runtime is None:
        raise RuntimeError("Runtime is not initialised; the app lifespan has not run.")
    return _runtime


def set_runtime(runtime: Runtime | None) -> None:
    """Install (or clear) the process-wide runtime. Called from the app lifespan."""
    global _runtime
    _runtime = runtime


async def build_runtime(settings: Settings | None = None) -> Runtime:
    """Construct and start a runtime."""
    runtime = Runtime(settings or get_settings(), get_registry())
    await runtime.startup()
    return runtime
