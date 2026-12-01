"""Agent tools. One implementation, three surfaces:
plain Python (used by the LangGraph nodes), LangChain ``StructuredTool``s, and MCP tools."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from aegisiq.analytics.anomaly import AnomalyDetector
from aegisiq.data.database import Database
from aegisiq.retrieval.retriever import HybridRetriever, SearchFilters
from aegisiq.schemas import Evidence, EvidenceSource


def fmt_value(metric: str, value: float) -> str:
    if metric == "units":
        return f"{value:,.0f} units"
    return f"USD {value:,.0f}"


def describe_scope(regions: list[str] | None, subjects: list[str] | None, start: str | None, end: str | None) -> str:
    who = " ".join(filter(None, [", ".join(regions or []) or "all regions", ", ".join(subjects or [])]))
    if start and end:
        when = start if start == end else f"{start} to {end}"
    else:
        when = "all periods"
    return f"{who}, {when}"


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
    regions: list[str] = Field(default_factory=list)
    products: list[str] = Field(default_factory=list)
    departments: list[str] = Field(default_factory=list)
    date_from: str | None = Field(None, description="ISO date lower bound (soft prior)")
    date_to: str | None = Field(None, description="ISO date upper bound (soft prior)")


class QueryMetricArgs(BaseModel):
    metric: str = Field(description="revenue | expenses | units | gross_margin")
    regions: list[str] = Field(default_factory=list)
    subjects: list[str] = Field(default_factory=list, description="products (revenue) or departments (expenses)")
    start: str | None = Field(None, description="YYYY-MM inclusive")
    end: str | None = Field(None, description="YYYY-MM inclusive")
    group_by: list[str] = Field(default_factory=list, description="any of month, region, product, department")


class RunSqlArgs(BaseModel):
    sql: str = Field(description="A single read-only SELECT over tables revenue(month, region, product, revenue, "
                                 "units, cogs) and expenses(month, region, department, amount)")


class ToolBox:
    def __init__(self, db: Database, retriever: HybridRetriever, detector: AnomalyDetector):
        self.db, self.retriever, self.detector = db, retriever, detector

    # ---------------------------------------------------------------- tools
    def search_documents(self, query: str, k: int = 5, regions: list[str] | None = None,
                         products: list[str] | None = None, departments: list[str] | None = None,
                         date_from: str | None = None, date_to: str | None = None,
                         groups: set[str] | None = None) -> list[dict[str, Any]]:
        """Hybrid (dense + BM25 + rerank) search over enterprise documents the caller may read."""
        filters = SearchFilters(regions or [], products or [], departments or [], date_from, date_to)
        return [
            {"chunk_id": r.chunk.chunk_id, "doc_id": r.chunk.doc_id, "title": r.chunk.title, "text": r.chunk.text,
             "score": r.score, "metadata": {**r.chunk.metadata, "rerank_score": r.rerank_score}}
            for r in self.retriever.search(query, k=k, filters=filters, groups=groups)
        ]

    def query_metric(self, metric: str, regions: list[str] | None = None, subjects: list[str] | None = None,
                     start: str | None = None, end: str | None = None,
                     group_by: list[str] | None = None) -> dict[str, Any]:
        """Aggregate a business metric from SQLite with optional filters and grouping."""
        rows = self.db.aggregate(metric, regions=regions or None, subjects=subjects or None, start=start, end=end,
                                 group_by=group_by or None)
        total = sum(float(r["value"] or 0) for r in rows)
        return {"metric": metric, "scope": describe_scope(regions, subjects, start, end), "rows": rows,
                "total": round(total, 2)}

    def list_anomalies(self) -> list[dict[str, Any]]:
        """Detected revenue declines and expense spikes."""
        return [a.model_dump() | {"description": a.describe()} for a in self.detector.detect()]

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

    def metric_as_evidence(self, ledger: EvidenceLedger, metric: str, **kw) -> tuple[dict, Evidence]:
        result = self.query_metric(metric, **kw)
        label = metric.replace("_", " ")
        if kw.get("group_by"):
            lines = [f"{', '.join(str(r[g]) for g in kw['group_by'])}: {fmt_value(metric, r['value'])}"
                     for r in result["rows"]]
            text = f"SQL result — {label} for {result['scope']} by {', '.join(kw['group_by'])}: " + "; ".join(lines) + "."
        else:
            text = f"SQL result — total {label} for {result['scope']} was {fmt_value(metric, result['total'])}."
        ref = f"sql:{metric}:{sorted((k, str(v)) for k, v in kw.items())}"
        ev = ledger.add(EvidenceSource.DATA, ref, f"{label.title()} query", text, 1.0,
                        {"metric": metric, **{k: v for k, v in kw.items() if v}})
        return result, ev

    # ---------------------------------------------------------------- framework adapters
    def as_langchain_tools(self) -> list:
        """Expose the tools as LangChain ``StructuredTool``s (for tool-calling LLM agents)."""
        from langchain_core.tools import StructuredTool

        return [
            StructuredTool.from_function(self.search_documents, name="search_documents",
                                         description="Search enterprise documents (hybrid RAG).",
                                         args_schema=SearchDocumentsArgs),
            StructuredTool.from_function(self.query_metric, name="query_metric",
                                         description="Aggregate revenue/expenses/units/gross_margin from SQL.",
                                         args_schema=QueryMetricArgs),
            StructuredTool.from_function(self.list_anomalies, name="list_anomalies",
                                         description="List detected revenue declines and expense spikes."),
            StructuredTool.from_function(self.run_sql, name="run_sql", description="Read-only SQL query.",
                                         args_schema=RunSqlArgs),
        ]
