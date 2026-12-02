"""Hybrid retriever.

Stage 1  dense vectors (Qdrant / in-memory) + BM25 (inverted index), glossary-expanded query,
         fused with Reciprocal Rank Fusion and soft metadata priors (region/product/department/time).
Stage 2  reranking of the top candidates (cross-encoder, or lexical sentence-coverage fallback).
Access   optional document-level ACL filtering by the caller's groups.
Indexing incremental: embeddings are cached per (embedder, chunk content hash) on disk, so
         re-ingesting after a change only embeds new or modified chunks.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from aegisiq.config import Settings
from aegisiq.ingestion.loader import chunk_document, load_documents
from aegisiq.retrieval.embeddings import Embedder, build_embedder
from aegisiq.retrieval.glossary import expand_query
from aegisiq.retrieval.rerank import IdfTable, Reranker, build_reranker
from aegisiq.retrieval.vector_store import VectorStore, build_vector_store
from aegisiq.schemas import Chunk, Document
from aegisiq.text import content_tokens, stem

log = logging.getLogger(__name__)
PUBLIC = "all"


class BM25:
    """Okapi BM25 over an inverted index: scoring touches only postings of the query terms."""

    def __init__(self, k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_len: list[int] = []
        self.avgdl = 0.0

    def fit(self, texts: list[str]) -> None:
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len = []
        for i, text in enumerate(texts):
            counts = Counter(stem(t) for t in content_tokens(text))
            self.doc_len.append(sum(counts.values()))
            for term, tf in counts.items():
                postings[term].append((i, tf))
        self.postings = dict(postings)
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)

    @property
    def df(self) -> dict[str, int]:
        return {t: len(p) for t, p in self.postings.items()}

    def score_map(self, query: str) -> dict[int, float]:
        n = len(self.doc_len)
        out: dict[int, float] = defaultdict(float)
        for term in {stem(t) for t in content_tokens(query)}:
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for i, tf in plist:
                dl = self.doc_len[i]
                out[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return dict(out)

    def scores(self, query: str) -> list[float]:
        m = self.score_map(query)
        return [m.get(i, 0.0) for i in range(len(self.doc_len))]


@dataclass
class SearchFilters:
    teams: list[str] = field(default_factory=list)
    players: list[str] = field(default_factory=list)  # display names
    venues: list[str] = field(default_factory=list)
    season_from: int | None = None
    season_to: int | None = None
    doc_types: list[str] = field(default_factory=list)  # soft preference, e.g. ["match_report"]


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rerank_score: float | None = None


class EmbeddingCache:
    """On-disk cache: sha1(embedder name + chunk text) → vector."""

    def __init__(self, path: Path | None):
        self.path = path
        self.data: dict[str, np.ndarray] = {}
        if path and path.exists():
            try:
                with np.load(path) as f:
                    self.data = {k: f[k] for k in f.files}
            except Exception as exc:  # corrupt cache → rebuild
                log.warning("ignoring embedding cache (%s)", exc)

    @staticmethod
    def key(embedder: str, text: str) -> str:
        return hashlib.sha1(f"{embedder}\x00{text}".encode()).hexdigest()

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.stem + ".tmp.npz")
            np.savez(tmp, **self.data)
            tmp.replace(self.path)


class HybridRetriever:
    RRF_K = 60

    def __init__(self, settings: Settings, embedder: Embedder | None = None, store: VectorStore | None = None,
                 reranker: Reranker | None = None):
        self.settings = settings
        self.embedder = embedder or build_embedder(settings)
        self.store = store or build_vector_store(settings)
        self._reranker_override = reranker
        self.reranker: Reranker | None = reranker
        self.chunks: list[Chunk] = []
        self.documents: dict[str, Document] = {}
        self.bm25 = BM25()
        self.idf = IdfTable({}, 1)
        self.cache = EmbeddingCache(settings.data_dir / "cache" / f"embeddings-{self.embedder.name.replace('/', '_')}.npz"
                                    if settings.embedding_cache else None)
        self.last_index_stats: dict = {}

    # ------------------------------------------------------------------ indexing
    def index_documents(self, docs: list[Document]) -> int:
        self.documents = {d.doc_id: d for d in docs}
        self.chunks = [c for d in docs for c in chunk_document(d, self.settings.chunk_size, self.settings.chunk_overlap)]
        texts = [self._index_text(c) for c in self.chunks]
        keys = [EmbeddingCache.key(self.embedder.name, t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self.cache.data]
        if missing:
            vecs = self.embedder.embed([texts[i] for i in missing])
            for i, v in zip(missing, vecs):
                self.cache.data[keys[i]] = v
            self.cache.data = {k: self.cache.data[k] for k in set(keys)}  # drop stale entries
            self.cache.save()
        vectors = np.vstack([self.cache.data[k] for k in keys]) if keys else np.zeros((0, self.embedder.dim))
        self.store.reset(vectors.shape[1] if len(vectors) else self.embedder.dim)
        if len(vectors):
            self.store.upsert(self.chunks, vectors)
        self.bm25.fit(texts)
        self.idf = IdfTable(self.bm25.df, len(texts))
        self.reranker = self._reranker_override or build_reranker(self.settings, self.idf)
        self.last_index_stats = {"chunks": len(self.chunks), "embedded": len(missing),
                                 "from_cache": len(self.chunks) - len(missing)}
        return len(self.chunks)

    def index_folder(self) -> int:
        return self.index_documents(load_documents(self.settings.docs_dir))

    @staticmethod
    def _index_text(c: Chunk) -> str:
        m = c.metadata
        tags = " ".join(str(m[k]) for k in ("region", "product", "department") if m.get(k))
        return f"{c.title}. {tags}. {c.text}"

    # ------------------------------------------------------------------ access control
    @staticmethod
    def allowed(chunk: Chunk, groups: set[str] | None) -> bool:
        if groups is None:  # system / evaluation context: no restriction
            return True
        access = set(chunk.metadata.get("access") or [PUBLIC])
        return PUBLIC in access or bool(access & groups) or "admin" in groups

    # ------------------------------------------------------------------ search
    def search(self, query: str, k: int | None = None, filters: SearchFilters | None = None,
               max_per_doc: int = 1, groups: set[str] | None = None) -> list[ScoredChunk]:
        k = k or self.settings.top_k
        if not self.chunks:
            return []
        expanded = expand_query(query)
        pool = max(50, k * 10)
        qvec = self.embedder.embed([expanded])[0]
        dense = [(c, s) for c, s in self.store.search(qvec, pool * 2) if self.allowed(c, groups)][:pool]
        dense_rank = {c.chunk_id: r for r, (c, _) in enumerate(dense)}

        smap = self.bm25.score_map(expanded)
        order = sorted((i for i in smap if self.allowed(self.chunks[i], groups)), key=lambda i: -smap[i])[:pool]
        sparse_rank = {self.chunks[i].chunk_id: r for r, i in enumerate(order)}

        by_id = {c.chunk_id: c for c in self.chunks}
        fused: dict[str, float] = {}
        for ranks in (dense_rank, sparse_rank):
            for cid, r in ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.RRF_K + r + 1)

        best = 2.0 / (self.RRF_K + 1)
        results, priors = [], {}
        for cid, s in fused.items():
            chunk = by_id[cid]
            priors[cid] = self._prior(chunk, filters) if filters else 1.0
            results.append(ScoredChunk(chunk, min(s / best, 1.0) * priors[cid], dense_rank.get(cid), sparse_rank.get(cid)))
        results.sort(key=lambda x: -x.score)

        # stage 2: rerank the head of the list; metadata priors still apply to the final score
        if self.reranker and results:
            head = results[: self.settings.rerank_pool]
            rs = self.reranker.score(query, [r.chunk for r in head])
            top_first = max(r.score / priors[r.chunk.chunk_id] for r in head) or 1.0
            w = self.settings.rerank_weight
            for r, x in zip(head, rs):
                p = priors[r.chunk.chunk_id]
                r.rerank_score = round(x, 4)
                r.score = ((1 - w) * (r.score / p / top_first) + w * x) * p
            head.sort(key=lambda x: -x.score)
            results = head + results[self.settings.rerank_pool:]

        per_doc: Counter = Counter()
        out: list[ScoredChunk] = []
        for r in results:
            if per_doc[r.chunk.doc_id] >= max_per_doc:
                continue
            per_doc[r.chunk.doc_id] += 1
            r.score = round(min(r.score, 1.0), 4)
            out.append(r)
            if len(out) == k:
                break
        return out

    @staticmethod
    def _prior(chunk: Chunk, f: SearchFilters) -> float:
        """Soft metadata priors: boost chunks about the asked teams/players/venue/season, damp others."""
        m = chunk.metadata
        w = 1.0
        for wanted, key in ((f.teams, "teams"), (f.players, "players")):
            if not wanted:
                continue
            have = set(m.get(key) or [])
            if have & set(wanted):
                w *= 1.3 if len(set(wanted) & have) == 1 else 1.5
            elif have:
                w *= 0.75
        if f.venues:
            w *= 1.2 if m.get("venue") in f.venues else 0.9
        season = m.get("season")
        if f.season_from and season:
            inside = f.season_from <= int(season) <= (f.season_to or f.season_from)
            w *= 1.3 if inside else 0.6
        if f.doc_types:
            w *= 1.8 if m.get("doc_type") in f.doc_types else 0.8
        return w

    def vocabulary(self) -> set[str]:
        """Every token in the corpus (lower-case), used to tell document-only names from unknown ones."""
        from aegisiq.text import tokenize

        return {t for d in self.documents.values() for t in tokenize(f"{d.title} {d.text}")}

    def get_document(self, doc_id: str, groups: set[str] | None = None) -> Document | None:
        doc = self.documents.get(doc_id)
        if doc is None or groups is None or "admin" in groups:
            return doc
        access = set(doc.access or [PUBLIC])
        return doc if PUBLIC in access or access & groups else None
