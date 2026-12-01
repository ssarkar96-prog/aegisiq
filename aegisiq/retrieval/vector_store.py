"""Vector store backends: Qdrant (server or embedded) with an in-memory NumPy fallback."""

from __future__ import annotations

import logging
import uuid
from typing import Protocol

import numpy as np

from aegisiq.config import Settings
from aegisiq.schemas import Chunk

log = logging.getLogger(__name__)


class VectorStore(Protocol):
    name: str

    def reset(self, dim: int) -> None: ...
    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]: ...
    def count(self) -> int: ...


class InMemoryVectorStore:
    name = "memory"

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._matrix = np.zeros((0, 1), dtype=np.float32)

    def reset(self, dim: int) -> None:
        self._chunks, self._matrix = [], np.zeros((0, dim), dtype=np.float32)

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self._chunks.extend(chunks)
        self._matrix = np.vstack([self._matrix, vectors.astype(np.float32)])

    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []
        scores = self._matrix @ vector.astype(np.float32)
        top = np.argsort(-scores)[:k]
        return [(self._chunks[i], float(scores[i])) for i in top]

    def count(self) -> int:
        return len(self._chunks)


class QdrantVectorStore:
    name = "qdrant"

    def __init__(self, settings: Settings):
        from qdrant_client import QdrantClient  # lazy import

        self.client = QdrantClient(url=settings.qdrant_url) if settings.qdrant_url else QdrantClient(":memory:")
        self.collection = settings.collection

    def reset(self, dim: int) -> None:
        from qdrant_client.models import Distance, VectorParams

        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(self.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id)), vector=v.tolist(), payload=c.model_dump())
            for c, v in zip(chunks, vectors)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i:i + 256])

    def search(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        res = self.client.query_points(self.collection, query=vector.tolist(), limit=k, with_payload=True)
        return [(Chunk(**p.payload), float(p.score)) for p in res.points]

    def count(self) -> int:
        return int(self.client.count(self.collection).count)


def build_vector_store(settings: Settings) -> VectorStore:
    backend = settings.vector_backend
    if backend in ("auto", "qdrant"):
        try:
            return QdrantVectorStore(settings)
        except Exception as exc:
            if backend == "qdrant":
                raise
            log.warning("qdrant-client unavailable (%s); using InMemoryVectorStore", exc)
    return InMemoryVectorStore()
