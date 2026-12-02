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
    season: int | None = None
    teams: list[str] = Field(default_factory=list)
    players: list[str] = Field(default_factory=list)  # display names of featured players
    venue: str | None = None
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


Metric = Literal["runs", "balls", "strike_rate", "average", "fours", "sixes", "fifties", "hundreds",
                 "highest_score", "wickets", "economy", "bowling_average", "dots", "best_bowling", "matches",
                 "wins", "losses", "win_pct", "points", "position", "team_total", "player_of_match", "played_for"]


class QueryEntities(BaseModel):
    players: list[str] = Field(default_factory=list)  # Cricsheet names
    teams: list[str] = Field(default_factory=list)
    venues: list[str] = Field(default_factory=list)
    start_season: int | None = None
    end_season: int | None = None
    periods: list[list[int]] = Field(default_factory=list)  # every season range mentioned, in order
    metric: Metric | None = None
    operation: Literal["stat", "rank", "change", "head_to_head", "champion", "team_record", "compare_players",
                       "nickname"] = "stat"
    rank_by: Literal["player", "team"] | None = None
    order: Literal["desc", "asc"] = "desc"
    limit: int = 5
    phase: Literal["powerplay", "middle", "death"] | None = None
    stage: Literal["final", "playoff"] | None = None
    unknown_terms: list[str] = Field(default_factory=list)  # named things not in the data
    doc_terms: list[str] = Field(default_factory=list)  # named things only documents mention
    with_team: bool = False  # the question also asks which team the player played for
    corrections: dict[str, str] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)  # e.g. "Sharma → Rohit Sharma"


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
    TEAM_SLUMP = "team_slump"
    TEAM_SURGE = "team_surge"
    BATTING_SLUMP = "batting_slump"
    BATTING_SURGE = "batting_surge"
    BOWLING_SLUMP = "bowling_slump"
    BOWLING_SURGE = "bowling_surge"

    @property
    def subject_type(self) -> str:
        return "team" if self.value.startswith("team") else "player"

    @property
    def is_decline(self) -> bool:
        return self.value.endswith("slump")


class Anomaly(BaseModel):
    """A season that stands out against the same team's / player's previous seasons."""

    anomaly_id: str
    kind: AnomalyKind
    subject: str  # team name, or player display name
    subject_key: str  # team name, or Cricsheet player name (for SQL)
    team: str | None = None  # player's main team that season
    season: int
    metric: str  # win_pct | strike_rate | average | economy
    baseline: float
    observed: float
    change: float  # observed - baseline (percentage points for win_pct, otherwise absolute)
    baseline_seasons: list[int] = Field(default_factory=list)
    severity: Literal["low", "medium", "high"]
    headline: str = ""

    def describe(self) -> str:
        return self.headline


class Hypothesis(BaseModel):
    hypothesis_id: str
    label: str
    query: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    support_score: float = 0.0
    status: Literal["supported", "weak", "unsupported"] = "unsupported"
    baseline: float | None = None
    observed: float | None = None
    finding: str = ""


class InvestigationReport(BaseModel):
    anomaly: Anomaly
    impact_summary: str
    breakdown: list[dict[str, Any]] = Field(default_factory=list)
    hypotheses: list[Hypothesis]
    key_matches: list[dict[str, Any]] = Field(default_factory=list)  # illustrative matches from the season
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
    gold_label: str | None = None
    gold_keywords: list[str] = Field(default_factory=list)
    anomaly_key: dict[str, Any] | None = None
