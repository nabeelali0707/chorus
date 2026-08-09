"""Model registry: load once, per process.

This exists to prevent one specific bug, which is the most common performance
failure in a pipeline shaped like this one. A node function runs *per invocation*.
A naive implementation constructs its embedder inside the node, and so reloads a
~440MB checkpoint once per objective — turning a 20-second run into a 20-minute one
while looking, from the outside, like the model is simply slow.

The fix is structural rather than disciplinary: nodes can only *get* models from
this registry, never construct them. Warming happens once in the FastAPI lifespan.

Imports of `sentence-transformers` are deliberately deferred into the accessors so
that importing this module — which the API and the whole test suite do — does not
drag in torch. The ML stack is an optional extra (`.[ml]`); a test that accidentally
reaches for a real model gets a clear ImportError instead of a silent 440MB download.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from chorus.config import Settings, get_settings
from chorus.log import get_logger

if TYPE_CHECKING:  # pragma: no cover
    pass

logger = get_logger(__name__)


class ModelRegistry:
    """Process-wide model cache.

    Thread-safe: runs execute off the request thread, and a double-checked lock is
    cheaper than serialising every access once the model is warm.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        # Reentrant, and it must be: `vector_store()` holds the lock while calling
        # `embedder()`, which takes it again. With a plain Lock that self-deadlocks.
        # The whole test suite missed it, because `embedder()` returns before touching
        # the lock when a model is already cached - and tests always inject fakes. Only
        # the real cold-start path, where the embedder is genuinely constructed, hangs.
        self._lock = threading.RLock()
        self._embedder: Any | None = None
        self._cross_encoder: Any | None = None
        self._llm: Any | None = None
        self._vector_store: Any | None = None
        self._classifier: Any | None = None

    # -- device ------------------------------------------------------------
    def resolve_device(self) -> str:
        """Pick a device, honouring an explicit override.

        CPU-only must work — just slower — so this never fails when no accelerator
        is present.
        """
        configured = self._settings.device
        if configured != "auto":
            return configured

        try:
            import torch
        except ImportError:
            return "cpu"

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    # -- accessors ---------------------------------------------------------
    def embedder(self) -> Any:
        """The sentence embedding model. Constructed at most once."""
        if self._embedder is None:
            with self._lock:
                if self._embedder is None:
                    from chorus.models.embedder import Embedder

                    device = self.resolve_device()
                    logger.info(
                        "registry.load_embedder",
                        model=self._settings.embedding_model,
                        device=device,
                    )
                    self._embedder = Embedder(
                        model_name=self._settings.embedding_model,
                        device=device,
                        batch_size=self._settings.embed_batch_size,
                    )
        return self._embedder

    def cross_encoder(self) -> Any:
        """The reranking / entailment cross-encoder. Constructed at most once."""
        if self._cross_encoder is None:
            with self._lock:
                if self._cross_encoder is None:
                    from chorus.models.cross_encoder import CrossEncoderScorer

                    device = self.resolve_device()
                    logger.info(
                        "registry.load_cross_encoder",
                        model=self._settings.cross_encoder_model,
                        device=device,
                    )
                    self._cross_encoder = CrossEncoderScorer(
                        model_name=self._settings.cross_encoder_model,
                        device=device,
                        batch_size=self._settings.cross_encoder_batch_size,
                    )
        return self._cross_encoder

    def classifier(self) -> Any:
        """The configured classifier backend. Constructed at most once.

        Resolved here rather than per call so a missing HF token degrades the
        pipeline deterministically at startup instead of mid-run.
        """
        if self._classifier is None:
            with self._lock:
                if self._classifier is None:
                    from chorus.models.classifiers import build_classifier

                    backend = self._settings.effective_classifier_backend()
                    logger.info("registry.build_classifier", backend=backend)
                    self._classifier = build_classifier(self._settings, registry=self)
        return self._classifier

    def set_classifier(self, classifier: Any) -> None:
        """Inject a classifier. For tests."""
        with self._lock:
            self._classifier = classifier

    def vector_store(self) -> Any:
        """The persistent Chroma store. Constructed at most once.

        Depends on the embedder, so requesting it warms that too - which keeps the
        "models load once" guarantee true for the indexing path as well as retrieval.
        """
        if self._vector_store is None:
            with self._lock:
                if self._vector_store is None:
                    from chorus.store.vectors import VectorStore

                    path = self._settings.resolve(self._settings.chroma_path)
                    logger.info("registry.load_vector_store", path=str(path))
                    self._vector_store = VectorStore(path, self.embedder())
        return self._vector_store

    def set_embedder(self, embedder: Any) -> None:
        """Inject an embedder. For tests, which must not load a real model.

        Also clears any vector store built on the previous embedder, since a store
        holding vectors of one dimensionality cannot serve queries from another.
        """
        with self._lock:
            self._embedder = embedder
            self._vector_store = None

    def set_cross_encoder(self, scorer: Any) -> None:
        """Inject a cross-encoder. For tests."""
        with self._lock:
            self._cross_encoder = scorer

    def warm(self) -> None:
        """Pre-load models at startup so the first run does not pay for it.

        Failures are logged, not raised: the API should still start when the ML
        extra is not installed, so that Phase 1/3 paths and the whole test suite
        remain usable without torch.
        """
        try:
            self.embedder()
            self.cross_encoder()
        except ImportError as exc:
            logger.warning("registry.warm_skipped", reason=str(exc))

    def reset(self) -> None:
        """Drop cached models. For tests only."""
        with self._lock:
            self._embedder = None
            self._cross_encoder = None
            self._llm = None
            self._vector_store = None
            self._classifier = None


_registry: ModelRegistry | None = None


def get_registry() -> ModelRegistry:
    """The process-wide registry."""
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry


def reset_registry() -> None:
    """Drop the registry. For tests only."""
    global _registry
    _registry = None
