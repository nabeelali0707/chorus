"""Shared test fixtures.

Two properties the whole suite depends on: it makes no network calls and it loads no
models. Those are enforced structurally rather than by convention — torch and
sentence-transformers are an optional extra, so an accidental real model load fails
at import instead of quietly downloading 440MB.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from chorus import log
from chorus.config import Settings, get_settings
from chorus.graph.build import build_graph
from chorus.store import db


@pytest.fixture(autouse=True)
def _logging() -> None:
    log.configure_logging("WARNING", "console")


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    """Settings pointed at a throwaway directory, with the real `.env` ignored.

    `_env_file=None` matters: without it a developer's local `.env` leaks into the
    suite and tests pass or fail depending on whose machine they run on.
    """
    for key in list(os.environ):
        if key.startswith("CHORUS_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path,
        db_path=tmp_path / "chorus.sqlite",
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        chroma_path=tmp_path / "chroma",
        upload_dir=tmp_path / "uploads",
        api_key="test-key",
    )
    cfg.ensure_dirs()

    get_settings.cache_clear()

    # Patch every module that bound `get_settings` at import time. Patching
    # `chorus.config.get_settings` alone is not enough: `from chorus.config import
    # get_settings` copies the reference into the importing module's namespace, so
    # those modules would keep resolving the real settings and quietly read the
    # developer's own `.env`.
    for target in (
        "chorus.config.get_settings",
        "chorus.graph.nodes.gate.get_settings",
        "chorus.graph.nodes.decompose.get_settings",
        "chorus.store.db.get_settings",
        "chorus.api.main.get_settings",
    ):
        monkeypatch.setattr(target, lambda: cfg)

    # Let the real `get_engine` run so tests exercise the same WAL and foreign-key
    # pragmas as production; it now resolves the patched settings above.
    db.reset_engine()
    db.init_db(cfg)
    yield cfg
    db.reset_engine()
    get_settings.cache_clear()


@pytest.fixture
async def checkpointer(tmp_path: Path) -> AsyncIterator[AsyncSqliteSaver]:
    """A file-backed checkpointer.

    Deliberately on disk rather than `:memory:` — the tests that matter here are
    about durability, and an in-memory saver cannot demonstrate it.
    """
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "cp.sqlite")) as saver:
        yield saver


@pytest.fixture
async def graph(checkpointer: AsyncSqliteSaver, settings: Settings):  # noqa: ANN201
    return build_graph(checkpointer=checkpointer)


def make_objective(
    objective_id: str,
    *,
    text: str | None = None,
    verdict: str | None = "unresolved",
    confidence: float | None = 0.1,
    **extra: object,
) -> dict:
    """Build an objective in the shape the fan-out expects.

    Defaults are deliberately low-confidence and unresolved, which is the state that
    exercises the retry gate and the review interrupt.
    """
    return {
        "objective_id": objective_id,
        "text": text or f"objective {objective_id}",
        "verdict": verdict,
        "confidence": confidence,
        "retry_count": 0,
        "search_strategy": "default",
        **extra,
    }
