"""Second-stage reranking of hybrid-retrieval candidates.

* ``CrossEncoderReranker`` — Hugging Face cross-encoder (``cross-encoder/ms-marco-MiniLM-L-6-v2``),
  scores (query, passage) jointly; the standard precision boost for RAG.
* ``LexicalReranker`` — dependency-free fallback: IDF-weighted coverage of the (glossary-expanded)
  query by the *best single sentence* of each passage, with fuzzy matching of word variants.
  Rewards passages where the query terms co-occur, which first-stage retrieval ignores.
"""

from __future__ import annotations

import logging
import math
from typing import Protocol

from aegisiq.config import Settings
from aegisiq.retrieval.glossary import expand_query
from aegisiq.schemas import Chunk
from aegisiq.text import split_sentences, stems

log = logging.getLogger(__name__)


class Reranker(Protocol):
    name: str

    def score(self, query: str, chunks: list[Chunk]) -> list[float]: ...


def fuzzy_in(term: str, vocab: set[str]) -> bool:
    """Exact stem match, or a shared prefix of ≥5 chars covering most of both words
    (parent/parental, recommend/recommended, scan/scanner)."""
    if term in vocab:
        return True
    if len(term) < 4:
        return False
    for v in vocab:
        n = min(len(term), len(v))
        if n >= 4 and term[:4] == v[:4]:
            common = 0
            while common < n and term[common] == v[common]:
                common += 1
            if common >= 5 and common >= 0.7 * min(len(term), len(v)):
                return True
            if common == n and n >= 4:  # one is a prefix of the other ("scan" / "scanner")
                return True
    return False


class IdfTable:
    def __init__(self, df: dict[str, int], n_docs: int):
        self.df, self.n = df, max(n_docs, 1)
        self.max_idf = math.log(1 + self.n / 0.5)

    def idf(self, term: str) -> float:
        d = self.df.get(term)
        # Out-of-vocabulary words get a mid weight: they may be paraphrases ("hit", "two") rather than
        # evidence the question is off-topic; named off-topic terms are caught by the salient-term check.
        return math.log(1 + (self.n - d + 0.5) / (d + 0.5)) if d else 0.5 * self.max_idf


def weighted_coverage(query_terms: set[str], text_terms: set[str], idf: IdfTable) -> float:
    if not query_terms:
        return 0.0
    total = sum(idf.idf(t) for t in query_terms)
    got = sum(idf.idf(t) for t in query_terms if fuzzy_in(t, text_terms))
    return got / total if total else 0.0


class LexicalReranker:
    name = "lexical"

    def __init__(self, idf: IdfTable):
        self.idf = idf

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        q = stems(expand_query(query))
        out = []
        for c in chunks:
            title = stems(c.title)
            best = 0.0
            for sent in split_sentences(c.text) or [c.text]:
                best = max(best, weighted_coverage(q, stems(sent) | title, self.idf))
            whole = weighted_coverage(q, stems(c.text) | title, self.idf)
            out.append(0.6 * best + 0.4 * whole)
        return out


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder  # lazy

        self.model = CrossEncoder(model_name)
        self.name = model_name

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        logits = self.model.predict([(query, f"{c.title}. {c.text}") for c in chunks])
        return [1 / (1 + math.exp(-float(x))) for x in logits]


def build_reranker(settings: Settings, idf: IdfTable) -> Reranker | None:
    if settings.reranker in ("auto", "cross-encoder") and settings.embedding_backend != "hashing":
        try:
            return CrossEncoderReranker(settings.reranker_model)
        except Exception as exc:
            if settings.reranker == "cross-encoder":
                raise
            log.warning("cross-encoder unavailable (%s); using lexical reranker", exc)
    if settings.reranker == "none":
        return None
    return LexicalReranker(idf)
