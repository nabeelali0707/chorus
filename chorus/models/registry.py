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
        self._lock = threading.Lock()
        self._embedder: Any | None = None
        self._cross_encoder: Any | None = None
        self._llm: Any | None = None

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
