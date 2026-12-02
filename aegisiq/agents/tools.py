"""Agent tools. One implementation, three surfaces:
plain Python (used by the LangGraph nodes), LangChain ``StructuredTool``s, and MCP tools."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from aegisiq.analytics.anomaly import AnomalyDetector
from aegisiq.analytics.queries import AnalyticsEngine
from aegisiq.data.database import Database
from aegisiq.retrieval.retriever import HybridRetriever, SearchFilters
from aegisiq.schemas import Evidence, EvidenceSource, QueryEntities


# ------------------------------------------------------------------ evidence ledger
class EvidenceLedger:
    """Assigns stable citation ids (E1, E2, …) and de-duplicates evidence by reference."""

    def __init__(self, existing: list[Evidence] | None = None):
        self.items: list[Evidence] = list(existing or [])
        self._by_ref = {e.ref: e for e in self.items}

    def add(self, source: EvidenceSource, ref: str, title: str, text: str, score: float = 0.0,
            metadata: dict | None = None) -> Evidence:
        if ref in self._by_ref:
            ev = self._by_ref[ref]
            ev.score = max(ev.score, score)
            return ev
        ev = Evidence(evidence_id=f"E{len(self.items) + 1}", source=source, ref=ref, title=title, text=text,
                      score=round(score, 4), metadata=metadata or {})
        self.items.append(ev)
        self._by_ref[ref] = ev
        return ev


# ------------------------------------------------------------------ tool argument schemas
class SearchDocumentsArgs(BaseModel):
    query: str = Field(description="Natural-language search query")
    k: int = Field(5, ge=1, le=20)
    teams: list[str] = Field(default_factory=list)
    players: list[str] = Field(default_factory=list)
    season: int | None = Field(None, description="IPL season, e.g. 2016")


class StatsArgs(BaseModel):
    question: str = Field(description="A stats question in plain English, e.g. 'Kohli runs in 2016'")


class RunSqlArgs(BaseModel):
    sql: str = Field(description="A single read-only SELECT over tables matches, deliveries, batting, bowling, "
                                 "team_innings, standings, champions, appearances")


class ToolBox:
    def __init__(self, db: Database, retriever: HybridRetriever, detector: AnomalyDetector):
        self.db, self.retriever, self.detector = db, retriever, detector
        self.analytics = AnalyticsEngine(db)
        self.parser = None  # set by the service (needs the player index)

    # ---------------------------------------------------------------- tools
    def search_documents(self, query: str, k: int = 5, teams: list[str] | None = None,
                         players: list[str] | None = None, venues: list[str] | None = None,
                         season_from: int | None = None, season_to: int | None = None,
                         doc_types: list[str] | None = None, groups: set[str] | None = None) -> list[dict[str, Any]]:
        """Hybrid (dense + BM25 + rerank) search over IPL documents the caller may read."""
        filters = SearchFilters(teams or [], players or [], venues or [], season_from, season_to, doc_types or [])
        return [
            {"chunk_id": r.chunk.chunk_id, "doc_id": r.chunk.doc_id, "title": r.chunk.title, "text": r.chunk.text,
             "score": r.score, "metadata": {**r.chunk.metadata, "rerank_score": r.rerank_score}}
            for r in self.retriever.search(query, k=k, filters=filters, groups=groups)
        ]

    def stats(self, question: str) -> dict[str, Any]:
        """Answer a stats question with the analytics engine (parsed from plain English)."""
        e = self.parser.parse(question)
        a = self.analytics.run(e, question)
        return {"answer": a.statement, "evidence": a.evidence_text, "value": a.value, "rows": a.rows,
                "parsed": e.model_dump(exclude_defaults=True)}

    def analyze(self, entities: QueryEntities, question: str = ""):
        return self.analytics.run(entities, question)

    def list_anomalies(self) -> list[dict[str, Any]]:
        """Seasons that stand out for teams and players."""
        return [a.model_dump() for a in self.detector.detect()]

    def get_document(self, doc_id: str, groups: set[str] | None = None) -> dict[str, Any] | None:
        doc = self.retriever.get_document(doc_id, groups)
        return doc.model_dump() if doc else None

    def run_sql(self, sql: str) -> list[dict[str, Any]]:
        """Read-only SQL (enforced by a SQLite authorizer)."""
        return self.db.safe_select(sql)

    # ---------------------------------------------------------------- evidence adapters
    def search_as_evidence(self, ledger: EvidenceLedger, query: str, **kw) -> list[Evidence]:
        out = []
        for hit in self.search_documents(query, **kw):
            out.append(ledger.add(EvidenceSource.DOCUMENT, hit["chunk_id"], hit["title"], hit["text"], hit["score"],
                                  hit["metadata"]))
        return out

    # ---------------------------------------------------------------- framework adapters
    def as_langchain_tools(self) -> list:
        """Expose the tools as LangChain ``StructuredTool``s (for tool-calling LLM agents)."""
        from langchain_core.tools import StructuredTool

        return [
            StructuredTool.from_function(self.search_documents, name="search_documents",
                                         description="Search IPL match reports, season reviews and player profiles.",
                                         args_schema=SearchDocumentsArgs),
            StructuredTool.from_function(self.stats, name="ipl_stats",
                                         description="Answer an IPL stats question from the database.",
                                         args_schema=StatsArgs),
            StructuredTool.from_function(self.list_anomalies, name="list_anomalies",
                                         description="Seasons that stand out for teams and players."),
            StructuredTool.from_function(self.run_sql, name="run_sql", description="Read-only SQL query.",
                                         args_schema=RunSqlArgs),
        ]
