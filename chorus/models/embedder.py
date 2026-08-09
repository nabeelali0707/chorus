"""Sentence embedding with model-aware prefix handling.

This is the single most likely *quiet* failure in the system, which is why the
prefix logic lives in the wrapper rather than at call sites.

Instruction-tuned embedding models expect specific prefixes, and they disagree:

* **BGE** wants an instruction on **queries only**. Prefixing passages too measurably
  degrades retrieval.
* **E5** wants ``query:`` and ``passage:`` on **both** sides. Omitting them degrades
  retrieval just as badly.

Neither mistake raises anything. Results simply get worse, which in this system looks
like objectives being wrongly reported as `tested_not_taught` - the exact verdict a
department would act on. Centralising the rule here means changing
`CHORUS_EMBEDDING_MODEL` cannot silently break retrieval.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from chorus.log import get_logger

if TYPE_CHECKING:  # pragma: no cover
    pass

logger = get_logger(__name__)

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class PrefixScheme:
    """How a model family wants its inputs marked."""

    def __init__(self, query: str = "", passage: str = "", name: str = "none") -> None:
        self.query = query
        self.passage = passage
        self.name = name

    def apply_query(self, text: str) -> str:
        return f"{self.query}{text}"

    def apply_passage(self, text: str) -> str:
        return f"{self.passage}{text}"


NO_PREFIX = PrefixScheme(name="none")
BGE_PREFIX = PrefixScheme(query=BGE_QUERY_INSTRUCTION, passage="", name="bge")
E5_PREFIX = PrefixScheme(query="query: ", passage="passage: ", name="e5")


def prefix_scheme_for(model_name: str) -> PrefixScheme:
    """Pick the prefix convention for a model.

    Matching is on the model name because that is the only signal available before
    the weights are downloaded.
    """
    lowered = model_name.lower()
    if "bge" in lowered:
        return BGE_PREFIX
    if "e5" in lowered:
        return E5_PREFIX
    return NO_PREFIX


class Embedder:
    """Wraps a SentenceTransformer with batching and prefix handling.

    Constructed once per process by `chorus.models.registry` - never inside a node,
    where it would reload a ~440MB checkpoint per objective.
    """

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        batch_size: int = 32,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.scheme = prefix_scheme_for(model_name)

        if model is not None:
            self._model = model
        else:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name, device=device)

        logger.info(
            "embedder.ready",
            model=model_name,
            device=device,
            prefix_scheme=self.scheme.name,
        )

    @property
    def dimension(self) -> int:
        # sentence-transformers 5.x renamed this; support both so the pin can move.
        getter = getattr(self._model, "get_embedding_dimension", None) or (
            self._model.get_sentence_embedding_dimension
        )
        return int(getter())

    def _encode(self, texts: list[str]) -> list[list[float]]:
        """Encode in one batched call.

        Batched deliberately: handing the encoder one item at a time is the second
        most common performance bug here, after reloading the model per node.
        """
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [list(map(float, vector)) for vector in vectors]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        """Embed search queries (learning objectives)."""
        return self._encode([self.scheme.apply_query(t) for t in texts])

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed indexed content (material chunks, exam questions)."""
        return self._encode([self.scheme.apply_passage(t) for t in texts])


class FakeEmbedder:
    """Deterministic embedder for tests. No model, no network, no torch.

    Produces a hashed bag-of-words vector: identical text always gives an identical
    vector, and texts sharing vocabulary land near each other. That is enough to test
    plumbing, ordering and fusion - and pointedly *not* enough to match the
    vocabulary-mismatch case, which is the cross-encoder's job to catch.
    """

    def __init__(self, model_name: str = "fake", dimension: int = 64) -> None:
        self.model_name = model_name
        self.device = "cpu"
        self.batch_size = 8
        self.scheme = prefix_scheme_for(model_name)
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def _vector(self, text: str) -> list[float]:
        import hashlib
        import math

        vector = [0.0] * self._dimension
        for token in text.lower().split():
            digest = hashlib.md5(token.encode()).digest()
            index = int.from_bytes(digest[:4], "big") % self._dimension
            vector[index] += 1.0

        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(self.scheme.apply_query(t)) for t in texts]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(self.scheme.apply_passage(t)) for t in texts]
