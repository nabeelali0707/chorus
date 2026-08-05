"""Database engine and session management.

No migration framework: the schema is created with `SQLModel.metadata.create_all`
on startup. For a single-file SQLite application database with no production
deployment story (explicitly out of scope), Alembic would be ceremony without
benefit. If this ever grows a deployment, that is the point to add it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, event
from sqlmodel import Session, SQLModel, create_engine

from chorus.config import Settings, get_settings

# Import so that `SQLModel.metadata` is populated before `create_all` runs.
from chorus.store import entities as _entities  # noqa: F401

_engine: Engine | None = None


def _configure_sqlite(dbapi_connection: object, _record: object) -> None:
    """Apply per-connection SQLite pragmas.

    WAL matters here specifically: a run executing in a background task writes
    status updates while an API request reads them. Under the default rollback
    journal those contend and readers get `database is locked`.
    """
    cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.close()


def get_engine(settings: Settings | None = None) -> Engine:
    """Return the process-wide engine, creating it on first use."""
    global _engine
    if _engine is None:
        settings = settings or get_settings()
        settings.ensure_dirs()
        url = f"sqlite:///{settings.resolve(settings.db_path)}"
        _engine = create_engine(
            url,
            # Runs execute off the request thread, so connections cross threads.
            connect_args={"check_same_thread": False},
        )
        event.listen(_engine, "connect", _configure_sqlite)
    return _engine


def init_db(settings: Settings | None = None) -> None:
    """Create tables. Idempotent."""
    SQLModel.metadata.create_all(get_engine(settings))


def reset_engine() -> None:
    """Drop the cached engine. Used by tests that point at a fresh database."""
    global _engine
    if _engine is not None:
        _engine.dispose()
    _engine = None


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional session scope: commits on success, rolls back on error."""
    with Session(get_engine()) as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise


def get_session() -> Iterator[Session]:
    """FastAPI dependency yielding a session."""
    with session_scope() as session:
        yield session
