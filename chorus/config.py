"""Central configuration.

Every threshold, model name, top-k and retry cap lives here. Nodes read from
`get_settings()` and never hardcode a number - this is what makes a run
reproducible after config drift, since `Run.config_snapshot` records the values
that were actually in force.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent

ClassifierBackend = Literal["threshold", "cross_encoder", "llm"]
DecomposeBackend = Literal["rule", "llm"]
Device = Literal["auto", "cpu", "cuda", "mps"]
LogFormat = Literal["json", "console"]


class Settings(BaseSettings):
    """Runtime configuration, populated from environment and `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="CHORUS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # -- API ---------------------------------------------------------------
    api_key: str = "dev-local-key"
    """Static key checked against the X-API-Key header. Stub auth, no user system."""

    # -- Storage -----------------------------------------------------------
    data_dir: Path = Path("var")
    db_path: Path = Path("var/chorus.sqlite")
    checkpoint_path: Path = Path("var/checkpoints.sqlite")
    chroma_path: Path = Path("var/chroma")
    upload_dir: Path = Path("var/uploads")

    # -- Models ------------------------------------------------------------
    embedding_model: str = "BAAI/bge-base-en-v1.5"

    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    """KNOWN INADEQUATE - see "Choosing a cross-encoder" in the README.

    This is a web-search reranker (terse query -> answer passage). On
    objective-vs-exam-question pairs it saturates at its floor, scoring pairs it
    should accept (-11.22, -11.43) indistinguishably from pairs it should reject
    (-11.42, -11.41), so no threshold separates them. Measured 0/10 on the fixtures
    against a 6/10 no-model baseline.

    It remains the default only because it is small and reliably downloadable.
    `BAAI/bge-reranker-base` is the recommended replacement; verify any candidate
    with `scripts/compare_cross_encoders.py` before trusting it.
    """
    device: Device = "auto"
    embed_batch_size: int = 32
    cross_encoder_batch_size: int = 16

    # -- Retrieval ---------------------------------------------------------
    # Materials and papers are chunked differently (prose vs. numbered questions),
    # so they get independent top-k rather than one shared value.
    material_top_k: int = 8
    paper_top_k: int = 8
    bm25_top_k: int = 20
    dense_top_k: int = 20
    rrf_k: int = 60
    """Reciprocal rank fusion constant; 60 is the value from the original RRF paper."""

    chunk_size: int = 512
    chunk_overlap: int = 64

    # -- Classification ----------------------------------------------------
    classifier_backend: ClassifierBackend = "cross_encoder"
    high_confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    """At or above this, a verdict is accepted without human review."""
    threshold_min_score: float = Field(default=0.5, ge=0.0, le=1.0)
    """Minimum fused retrieval score for the `threshold` baseline to call something covered."""
    cross_encoder_accept: float = 0.0
    """Cross-encoder score above which a candidate is considered covering/assessing."""

    cross_encoder_margin_scale: float = 0.35
    """Scales the score margin before the sigmoid that produces confidence.

    Must be retuned whenever the cross-encoder model changes, because checkpoints
    disagree wildly about output range: rerankers emit logits spanning roughly
    -11..+11, while STS models emit 0..1. A scale suited to one is off by more than
    an order of magnitude for the other, and the failure is silent - every judgement
    lands near 0.5, nothing clears the confidence gate, and every objective is
    retried to exhaustion and filed as `unresolved`.

    Rule of thumb: pick `scale` so that a *meaningful* margin for your model maps to
    ~0.8 confidence, i.e. `scale ~= 1.4 / typical_margin`. For logit models that is
    ~0.35; for 0..1 models, ~14.
    """

    # -- Retry gate --------------------------------------------------------
    max_retries: int = Field(default=3, ge=0)
    """Hard cap on retrieve->classify cycles per objective. Enforced and tested:
    an ambiguous objective that loops forever burns tokens and hangs the run."""

    # -- Decomposition -----------------------------------------------------
    decompose_backend: DecomposeBackend = "rule"

    # -- HuggingFace Inference Providers -----------------------------------
    hf_model: str = "Qwen/Qwen2.5-7B-Instruct"
    hf_provider: str = "auto"
    hf_temperature: float = 0.0
    hf_timeout_s: float = 30.0
    hf_max_retries: int = Field(default=5, ge=0)
    hf_backoff_base_s: float = 1.0
    hf_backoff_max_s: float = 30.0

    # -- Logging -----------------------------------------------------------
    log_level: str = "INFO"
    log_format: LogFormat = "console"

    @property
    def hf_token(self) -> str | None:
        """Read from the bare ``HF_TOKEN`` name, matching huggingface_hub's own convention.

        Deliberately not a settings field: a ``CHORUS_HF_TOKEN`` would be a second
        place for the same secret to live, and the two would drift.
        """
        import os

        token = os.environ.get("HF_TOKEN")
        return token or None

    @property
    def llm_available(self) -> bool:
        """Whether the HF Inference Providers path can be used at all.

        Resolved once at startup rather than per call, so a missing token degrades
        the pipeline deterministically instead of failing mid-run.
        """
        return self.hf_token is not None

    def resolve(self, path: Path) -> Path:
        """Resolve a configured path against the repo root when it is relative."""
        return path if path.is_absolute() else REPO_ROOT / path

    def effective_classifier_backend(self) -> ClassifierBackend:
        """The classifier actually used, after degrading `llm` without a token."""
        if self.classifier_backend == "llm" and not self.llm_available:
            return "cross_encoder"
        return self.classifier_backend

    def effective_decompose_backend(self) -> DecomposeBackend:
        """The decomposer actually used, after degrading `llm` without a token."""
        if self.decompose_backend == "llm" and not self.llm_available:
            return "rule"
        return self.decompose_backend

    def snapshot(self) -> dict[str, object]:
        """The config values that determine a run's output, recorded on the Run row.

        Only inputs that change results belong here - paths and log levels do not.
        """
        return {
            "embedding_model": self.embedding_model,
            "cross_encoder_model": self.cross_encoder_model,
            "classifier_backend": self.effective_classifier_backend(),
            "decompose_backend": self.effective_decompose_backend(),
            "high_confidence": self.high_confidence,
            "threshold_min_score": self.threshold_min_score,
            "cross_encoder_accept": self.cross_encoder_accept,
            "material_top_k": self.material_top_k,
            "paper_top_k": self.paper_top_k,
            "bm25_top_k": self.bm25_top_k,
            "dense_top_k": self.dense_top_k,
            "rrf_k": self.rrf_k,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "max_retries": self.max_retries,
            "hf_model": self.hf_model if self.llm_available else None,
            "hf_provider": self.hf_provider if self.llm_available else None,
        }

    def ensure_dirs(self) -> None:
        """Create the runtime directories. Idempotent."""
        for path in (self.data_dir, self.chroma_path, self.upload_dir):
            self.resolve(path).mkdir(parents=True, exist_ok=True)
        for path in (self.db_path, self.checkpoint_path):
            self.resolve(path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()
