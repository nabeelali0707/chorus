"""Model registry: load-once semantics and lock reentrancy.

The reentrancy test exists because a plain `threading.Lock` here deadlocked the real
cold-start path while every other test passed. `embedder()` returns before touching
the lock when a model is already cached, and tests always inject fakes — so the
contention only ever happened on a genuine first construction.
"""

from __future__ import annotations

import threading

import pytest

from chorus.models.registry import ModelRegistry


class SlowFakeEmbedder:
    """Records construction so "loaded once" can be asserted rather than assumed."""

    instances = 0

    def __init__(self) -> None:
        type(self).instances += 1
        self.model_name = "slow-fake"

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


def test_vector_store_can_construct_its_own_embedder(settings, monkeypatch) -> None:
    """Regression: this deadlocked with a non-reentrant lock.

    `vector_store()` holds the lock and calls `embedder()`, which takes it again. The
    failure mode was a hang with no error, on the real path only.
    """
    registry = ModelRegistry(settings)
    monkeypatch.setattr("chorus.models.embedder.Embedder", lambda **kw: SlowFakeEmbedder())

    finished = threading.Event()

    def build() -> None:
        registry.vector_store()
        finished.set()

    thread = threading.Thread(target=build, daemon=True)
    thread.start()
    thread.join(timeout=20)

    assert finished.is_set(), "vector_store() deadlocked acquiring the registry lock"


def test_models_are_constructed_at_most_once(settings, monkeypatch) -> None:
    """The bug this registry exists to prevent: a reload per node invocation."""
    SlowFakeEmbedder.instances = 0
    registry = ModelRegistry(settings)
    monkeypatch.setattr("chorus.models.embedder.Embedder", lambda **kw: SlowFakeEmbedder())

    for _ in range(5):
        registry.embedder()

    assert SlowFakeEmbedder.instances == 1


def test_concurrent_access_still_constructs_once(settings, monkeypatch) -> None:
    """Runs execute off the request thread, so the cache is hit concurrently."""
    SlowFakeEmbedder.instances = 0
    registry = ModelRegistry(settings)
    monkeypatch.setattr("chorus.models.embedder.Embedder", lambda **kw: SlowFakeEmbedder())

    threads = [threading.Thread(target=registry.embedder) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)

    assert SlowFakeEmbedder.instances == 1


def test_replacing_the_embedder_drops_the_vector_store(settings) -> None:
    """A store holding 768-dim vectors cannot serve queries from a 64-dim embedder."""
    registry = ModelRegistry(settings)
    registry.set_embedder(SlowFakeEmbedder())
    first = registry.vector_store()

    registry.set_embedder(SlowFakeEmbedder())

    assert registry.vector_store() is not first


def test_warm_survives_a_missing_ml_extra(settings, monkeypatch) -> None:
    """The API must still start without torch installed."""
    registry = ModelRegistry(settings)

    def explode(**_: object) -> None:
        raise ImportError("No module named 'sentence_transformers'")

    monkeypatch.setattr("chorus.models.embedder.Embedder", explode)

    registry.warm()  # must not raise


def test_unknown_backend_is_rejected(settings) -> None:
    from chorus.models.classifiers import build_classifier

    settings.classifier_backend = "telepathy"  # type: ignore[assignment]

    with pytest.raises(ValueError, match="Unknown classifier backend"):
        build_classifier(settings)
