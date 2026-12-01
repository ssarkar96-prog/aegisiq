"""Embedding backends.

* ``SentenceTransformerEmbedder`` – Hugging Face sentence-transformers (PyTorch) model, the default
  in production (``all-MiniLM-L6-v2``).
* ``HashingEmbedder`` – dependency-free fallback (signed feature hashing of stemmed unigrams +
  bigrams, sublinear TF, L2-normalised). Deterministic, fast, and good enough for tests/CI.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Protocol

import numpy as np

from aegisiq.config import Settings
from aegisiq.text import content_tokens, stem

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 2048):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _index(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = [stem(t) for t in content_tokens(text)]
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            counts: dict[str, int] = {}
            for f in feats:
                counts[f] = counts.get(f, 0) + 1
            for f, c in counts.items():
                idx, sign = self._index(f)
                out[row, idx] += sign * (1.0 + np.log(c))
            norm = np.linalg.norm(out[row])
            if norm > 0:
                out[row] /= norm
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy: pulls in torch

        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.name = model_name

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


def build_embedder(settings: Settings) -> Embedder:
    backend = settings.embedding_backend
    if backend in ("auto", "sentence-transformers"):
        try:
            return SentenceTransformerEmbedder(settings.embedding_model)
        except Exception as exc:  # ImportError, or model download unavailable
            if backend == "sentence-transformers":
                raise
            log.warning("sentence-transformers unavailable (%s); using HashingEmbedder", exc)
    return HashingEmbedder()
