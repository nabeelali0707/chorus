"""Cross-encoder scoring.

A bi-encoder embeds objective and candidate independently, so it can only measure
whether they *look* alike. A cross-encoder reads the pair jointly and can judge
whether one actually answers the other - which is why it, and not cosine similarity,
decides coverage. See `chorus.graph.nodes.classify`.

Used in Phase 4. Defined here in Phase 2 so the registry has something to load and
the device/batching path is exercised early.
"""

from __future__ import annotations

from typing import Any

from chorus.log import get_logger

logger = get_logger(__name__)


class CrossEncoderScorer:
    """Wraps a sentence-transformers CrossEncoder with batching."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        batch_size: int = 16,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size

        if model is not None:
            self._model = model
        else:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(model_name, device=device)

        logger.info("cross_encoder.ready", model=model_name, device=device)

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score (objective, candidate) pairs in one batched call."""
        if not pairs:
            return []
        scores = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]


class FakeCrossEncoder:
    """Deterministic cross-encoder for tests.

    Scores on token overlap, with an explicit override table so a test can encode
    "this pair is semantically related despite sharing no vocabulary" - the case real
    cross-encoders exist to catch and that no lexical heuristic can fake.
    """

    def __init__(self, overrides: dict[tuple[str, str], float] | None = None) -> None:
        self.model_name = "fake-cross-encoder"
        self.device = "cpu"
        self.batch_size = 8
        self.overrides = overrides or {}
        self.calls: list[tuple[str, str]] = []

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls.extend(pairs)
        scores = []
        for objective, candidate in pairs:
            if (objective, candidate) in self.overrides:
                scores.append(self.overrides[(objective, candidate)])
                continue
            left = set(objective.lower().split())
            right = set(candidate.lower().split())
            union = left | right
            scores.append(len(left & right) / len(union) if union else 0.0)
        return scores
