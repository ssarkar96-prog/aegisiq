"""Pydantic domain models shared by every layer (ingestion → agents → API)."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- documents
class Document(BaseModel):
    doc_id: str
    title: str
    doc_type: str
    date: str  # ISO yyyy-mm-dd
    region: str | None = None
    product: str | None = None
    department: str | None = None
    access: list[str] = Field(default_factory=lambda: ["all"])  # groups allowed to read it
    source_path: str | None = None
    text: str


class Chunk(BaseModel):
    chunk_id: str  # "<doc_id>#c<n>"
    doc_id: str
    title: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- evidence
class EvidenceSource(str, Enum):
    DOCUMENT = "document"
    DATA = "data"


class Evidence(BaseModel):
    """A single, citable unit of support for an answer."""

    evidence_id: str  # short citation label, e.g. "E1"
    source: EvidenceSource
    ref: str  # chunk id for documents, tool+args signature for data
    title: str
    text: str
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class Claim(BaseModel):
    text: str
    citations: list[str] = Field(default_factory=list)
    support: float = 0.0
    grounded: bool = False
    reason: str | None = None


class ValidationReport(BaseModel):
    claims: list[Claim]
    grounding_score: float
    passed: bool
    unsupported_claims: int


# --------------------------------------------------------------------------- query
class Intent(str, Enum):
    DOCUMENT = "document"
    DATA = "data"
    HYBRID = "hybrid"  # "why" questions: data + documents → investigation


class QueryEntities(BaseModel):
    regions: list[str] = Field(default_factory=list)
    products: list[str] = Field(default_factory=list)
    departments: list[str] = Field(default_factory=list)
    start_month: str | None = None
    end_month: str | None = None
    metric: Literal["revenue", "expenses", "units", "gross_margin"] | None = None
    # analytical operation requested (default: a plain total)
    operation: Literal["total", "change", "yoy", "rank", "share", "growth_rank", "margin_pct"] = "total"
    rank_by: Literal["region", "product", "department"] | None = None
    order: Literal["desc", "asc"] = "desc"
    periods: list[list[str]] = Field(default_factory=list)  # every period mentioned, in order
    unknown_terms: list[str] = Field(default_factory=list)  # named things we have no data/documents for
    doc_terms: list[str] = Field(default_factory=list)  # named things that only exist in documents
    corrections: dict[str, str] = Field(default_factory=dict)  # typo fixes applied


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class QueryResponse(BaseModel):
    question: str
    intent: Intent
    entities: QueryEntities
    answer: str
    evidence: list[Evidence]
    validation: ValidationReport
    confidence: Literal["high", "medium", "low"]
    abstained: bool = False
    trace: list[str] = Field(default_factory=list)
    investigation: "InvestigationReport | None" = None


# --------------------------------------------------------------------------- analytics
class AnomalyKind(str, Enum):
    REVENUE_DECLINE = "revenue_decline"
    EXPENSE_SPIKE = "expense_spike"
    REVENUE_SURGE = "revenue_surge"
    EXPENSE_DROP = "expense_drop"

    @property
    def metric(self) -> str:
        return "revenue" if self.value.startswith("revenue") else "expenses"


class Anomaly(BaseModel):
    anomaly_id: str
    kind: AnomalyKind
    region: str
    product: str | None = None
    department: str | None = None
    start_month: str
    end_month: str
    baseline: float
    observed: float
    pct_change: float
    z_score: float
    severity: Literal["low", "medium", "high"]
    level: Literal["series", "region", "company"] = "series"
    seasonally_adjusted: bool = False

    @property
    def subject(self) -> str:
        return self.product or self.department or ("all products" if self.kind.metric == "revenue" else "all departments")

    @property
    def subjects(self) -> list[str]:
        """Filter value for SQL: empty for aggregate (region/company-level) anomalies."""
        return [s for s in (self.product, self.department) if s]

    @property
    def regions(self) -> list[str]:
        return [] if self.level == "company" else [self.region]

    def describe(self) -> str:
        direction = "declined" if self.pct_change < 0 else "rose"
        period = self.start_month if self.start_month == self.end_month else f"{self.start_month} to {self.end_month}"
        adj = " (seasonally adjusted)" if self.seasonally_adjusted else ""
        return (
            f"{self.region} {self.subject} {self.kind.metric} {direction} {abs(self.pct_change):.1f}% "
            f"versus baseline in {period}{adj}"
        )


class Hypothesis(BaseModel):
    hypothesis_id: str
    label: str
    query: str
    evidence_ids: list[str] = Field(default_factory=list)
    support_score: float = 0.0
    status: Literal["supported", "weak", "unsupported"] = "unsupported"


class ImpactCheck(BaseModel):
    """Documented amounts vs the gap observed in the data."""
    observed_gap: float  # USD, total over the anomaly window (positive = size of the move)
    documented: list[dict[str, Any]] = Field(default_factory=list)  # {hypothesis, evidence_id, amount}
    coverage_pct: float | None = None  # documented / observed × 100
    note: str = ""


class InvestigationReport(BaseModel):
    anomaly: Anomaly
    impact_summary: str
    breakdown: list[dict[str, Any]] = Field(default_factory=list)
    hypotheses: list[Hypothesis]
    impact_check: ImpactCheck | None = None
    unexplained_evidence: list[str] = Field(default_factory=list)  # in-window docs no hypothesis claimed
    findings: list[Claim]
    narrative: str
    evidence: list[Evidence]
    validation: ValidationReport
    confidence: Literal["high", "medium", "low"]
    trace: list[str] = Field(default_factory=list)


QueryResponse.model_rebuild()


# --------------------------------------------------------------------------- evaluation
class EvalCase(BaseModel):
    case_id: str
    kind: Literal["retrieval", "data", "investigation"]
    question: str
    gold_doc_ids: list[str] = Field(default_factory=list)
    gold_value: float | None = None
    gold_keywords: list[str] = Field(default_factory=list)
    anomaly_key: dict[str, str] | None = None
