"""Runtime configuration, loaded from environment variables (prefix ``AEGIS_``)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(f"AEGIS_{name}", default)


class Settings(BaseModel):
    """All tunables in one validated object."""

    data_dir: Path = Field(default=PROJECT_ROOT / "data")

    # Retrieval
    embedding_backend: str = "auto"  # auto | sentence-transformers | hashing
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vector_backend: str = "auto"  # auto | qdrant | memory
    qdrant_url: str | None = None  # e.g. http://qdrant:6333 ; None => embedded/in-memory
    collection: str = "aegisiq_docs"
    chunk_size: int = 700
    chunk_overlap: int = 100
    top_k: int = 5
    reranker: str = "auto"  # auto | cross-encoder | lexical | none
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_pool: int = 30  # candidates re-scored in stage 2
    rerank_weight: float = 0.6  # final = (1-w)·first-stage + w·reranker
    embedding_cache: bool = True  # cache embeddings on disk → incremental re-indexing

    # Grounding / validation
    min_claim_support: float = 0.5  # min lexical support for a claim to count as grounded
    min_answer_grounding: float = 0.6  # answers below this are flagged as low-confidence
    min_answer_coverage: float = 0.6  # abstain unless one evidence item covers this share of the question
    entailment: str = "auto"  # auto | nli | llm | none — extra meaning check on top of the heuristics
    nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    min_semantic_relevance: float = 0.5  # cross-encoder score that also counts as "answerable"

    # Optional LLM (LangChain ``init_chat_model`` id, e.g. "anthropic:claude-sonnet-4-5").
    # When unset, AegisIQ uses its deterministic extractive synthesizer.
    llm_model: str | None = None
    # API security. api_keys: JSON {"<key>": {"user": "alice", "role": "analyst", "groups": ["finance"]}}
    # or a path to such a JSON file. Unset → development mode (no auth, warning logged).
    api_keys: str | None = None
    rate_limit_per_minute: int = 60
    cors_origins: str = "*"  # comma-separated
    log_queries: bool = True

    # "Now" for relative dates (last quarter, YTD…). Default: the latest month in the data.
    reference_month: str | None = None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "aegisiq.db"

    @property
    def docs_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def eval_path(self) -> Path:
        return self.data_dir / "eval_queries.json"

    @classmethod
    def from_env(cls) -> "Settings":
        kwargs: dict = {}
        mapping = {
            "DATA_DIR": "data_dir",
            "EMBEDDING_BACKEND": "embedding_backend",
            "EMBEDDING_MODEL": "embedding_model",
            "VECTOR_BACKEND": "vector_backend",
            "QDRANT_URL": "qdrant_url",
            "COLLECTION": "collection",
            "CHUNK_SIZE": "chunk_size",
            "CHUNK_OVERLAP": "chunk_overlap",
            "TOP_K": "top_k",
            "RERANKER": "reranker",
            "RERANKER_MODEL": "reranker_model",
            "RERANK_POOL": "rerank_pool",
            "RERANK_WEIGHT": "rerank_weight",
            "EMBEDDING_CACHE": "embedding_cache",
            "MIN_CLAIM_SUPPORT": "min_claim_support",
            "MIN_ANSWER_GROUNDING": "min_answer_grounding",
            "MIN_ANSWER_COVERAGE": "min_answer_coverage",
            "MIN_SEMANTIC_RELEVANCE": "min_semantic_relevance",
            "ENTAILMENT": "entailment",
            "NLI_MODEL": "nli_model",
            "LLM_MODEL": "llm_model",
            "REFERENCE_MONTH": "reference_month",
            "API_KEYS": "api_keys",
            "RATE_LIMIT_PER_MINUTE": "rate_limit_per_minute",
            "CORS_ORIGINS": "cors_origins",
            "LOG_QUERIES": "log_queries",
        }
        for env_name, field in mapping.items():
            value = _env(env_name)
            if value not in (None, ""):
                kwargs[field] = value
        return cls(**kwargs)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
