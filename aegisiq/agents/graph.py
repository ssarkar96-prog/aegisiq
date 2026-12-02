"""Question-answering workflow (LangGraph).

                  ┌─ document → retrieve ─────────────────────┐
    understand ───┼─ data ───→ query_data ──────────────────────────────────────────→ validate
                  └─ hybrid ─→ investigate ─┬─ anomaly matched → END   │
                                            └─ none → retrieve_hybrid ─┴→ assess ─┬→ synthesize → validate ─┬→ END
                                                                                  └→ abstain → END           └→ repair → validate
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

from aegisiq.agents.graph_compat import END, START, StateGraph
from aegisiq.agents.investigation import InvestigationWorkflow
from aegisiq.agents.nlu import QueryParser
from aegisiq.agents.synthesis import ExtractiveSynthesizer, cite
from aegisiq.agents.tools import EvidenceLedger, ToolBox
from aegisiq.analytics.anomaly import AnomalyDetector
from aegisiq.analytics.queries import AnalyticsEngine
from aegisiq.config import Settings
from aegisiq.evidence.answerability import AnswerabilityChecker
from aegisiq.evidence.validator import enforce_grounding
from aegisiq.data.names import display
from aegisiq.schemas import (Evidence, EvidenceSource, Intent, InvestigationReport, QueryEntities, QueryResponse,
                             ValidationReport)



# what a stats source is called on the page
STATS_TITLES = {"stat": "Player and team stats", "rank": "Leaderboard", "change": "Season-by-season comparison",
                "head_to_head": "Head-to-head record", "champion": "Champions and finals", "team_record": "Team record",
                "compare_players": "Player comparison", "nickname": "Nickname list"}

class QueryState(TypedDict, total=False):
    question: str
    top_k: int
    intent: Intent
    entities: QueryEntities
    evidence: list[Evidence]
    answer: str
    validation: ValidationReport
    investigation: InvestigationReport | None
    synthesizer: str
    answerable: bool
    attempts: int
    data_result: dict[str, Any]
    groups: list[str] | None  # caller's access groups (None = unrestricted system context)
    trace: list[str]


class QueryWorkflow:
    def __init__(self, tools: ToolBox, detector: AnomalyDetector, investigator: InvestigationWorkflow,
                 synthesizer, settings: Settings, parser: QueryParser | None = None, text_to_sql=None,
                 answerability: AnswerabilityChecker | None = None, validator=None):
        self.tools, self.detector, self.investigator = tools, detector, investigator
        self.parser = parser or QueryParser()
        self.analytics = AnalyticsEngine(tools.db)
        self.text_to_sql = text_to_sql
        from aegisiq.evidence.semantic import SemanticValidator

        self.validator = validator or SemanticValidator(settings)
        self.answerability = answerability or AnswerabilityChecker(min_coverage=settings.min_answer_coverage)
        self.synthesizer = synthesizer
        self.extractive = ExtractiveSynthesizer()
        self.settings = settings
        self.graph = self._build()

    def _build(self):
        g = StateGraph(QueryState)
        for name in ("understand", "retrieve", "query_data", "investigate", "retrieve_hybrid", "assess",
                     "abstain", "synthesize", "validate", "repair"):
            g.add_node(name, getattr(self, f"_{name}"))
        g.add_edge(START, "understand")
        g.add_conditional_edges("understand",
                                lambda s: "abstain" if s["entities"].unknown_terms else s["intent"].value,
                                {"document": "retrieve", "data": "query_data", "hybrid": "investigate",
                                 "abstain": "abstain"})
        g.add_edge("retrieve", "assess")
        g.add_conditional_edges("assess", lambda s: "yes" if s["answerable"] else "no",
                                {"yes": "synthesize", "no": "abstain"})
        g.add_edge("abstain", END)
        g.add_conditional_edges("query_data", lambda s: "abstain" if s.get("synthesizer") == "abstain" else "ok",
                                {"ok": "validate", "abstain": END})  # data answers are templated & cited
        g.add_conditional_edges("investigate", lambda s: "done" if s.get("investigation") else "fallback",
                                {"done": END, "fallback": "retrieve_hybrid"})
        g.add_edge("retrieve_hybrid", "assess")
        g.add_edge("synthesize", "validate")
        g.add_conditional_edges("validate", self._after_validate, {"ok": END, "repair": "repair"})
        g.add_edge("repair", "validate")
        return g.compile()

    # ------------------------------------------------------------------ public
    def run(self, question: str, top_k: int | None = None, groups: set[str] | None = None) -> QueryResponse:
        s = self.graph.invoke({"question": question, "top_k": top_k or self.settings.top_k, "evidence": [],
                               "trace": [], "attempts": 0, "investigation": None,
                               "groups": sorted(groups) if groups is not None else None})
        inv: InvestigationReport | None = s.get("investigation")
        if inv:
            return QueryResponse(question=question, intent=s["intent"], entities=s["entities"], answer=inv.narrative,
                                 evidence=inv.evidence, validation=inv.validation, confidence=inv.confidence,
                                 trace=s["trace"] + inv.trace, investigation=inv)
        v: ValidationReport = s["validation"]
        top = max((e.score for e in s["evidence"]), default=0.0)
        if s.get("synthesizer") == "abstain":
            confidence = "low"
        else:
            confidence = ("high" if v.passed and v.grounding_score >= 0.9 and top >= 0.5 else
                          "medium" if v.passed else "low")
        return QueryResponse(question=question, intent=s["intent"], entities=s["entities"], answer=s["answer"],
                             evidence=s["evidence"], validation=v, confidence=confidence,
                             abstained=s.get("synthesizer") == "abstain", trace=s["trace"])

    # ------------------------------------------------------------------ nodes
    def _understand(self, s: QueryState) -> dict:
        ent = self.parser.parse(s["question"])
        intent = self.parser.classify(s["question"], ent)
        return {"entities": ent, "intent": intent,
                "trace": s["trace"] + [f"understand: intent={intent.value} entities={ent.model_dump(exclude_defaults=True)}"]}

    def _filters(self, e: QueryEntities) -> dict:
        doc_types = []
        if e.stage == "final":
            doc_types = ["match_report"]
        return dict(teams=e.teams, players=[display(p) for p in e.players], venues=e.venues,
                    season_from=e.start_season, season_to=e.end_season, doc_types=doc_types)

    @staticmethod
    def _doc_types(question: str, e: QueryEntities) -> list[str]:
        """Which kind of document answers this question? (a soft preference for the retriever)"""
        q = question.lower()
        if re.search(r"\b20\d{2}-\d{2}-\d{2}\b|\bfinal\b|\bdecider\b|\bqualifier\b|\beliminator\b|\bmatch (on|against|between)\b"
                     r"|\b(game|match) between\b", q) or len(e.teams) >= 2:
            return ["match_report"]
        if e.teams and re.search(r"\bseason\b|\bin (ipl )?20\d{2}\b", q):
            return ["team_season"]
        if e.players and not e.start_season:
            return ["player_profile"]
        if re.search(r"\bseason\b|\borange cap\b|\bpurple cap\b", q) and not e.players:
            return ["season_review"]
        return []

    def _retrieve(self, s: QueryState) -> dict:
        e = s["entities"]
        ledger = EvidenceLedger(s["evidence"])
        groups = set(s["groups"]) if s.get("groups") is not None else None
        f = self._filters(e)
        f["doc_types"] = self._doc_types(s["question"], e)
        if e.stage == "final" and e.start_season:  # the final of a season is a direct lookup, not a search
            row = self.tools.db.query("SELECT final_match_id FROM champions WHERE season=?", (e.start_season,))
            doc = self.tools.retriever.get_document(f"M{row[0]['final_match_id']}", groups) if row else None
            if doc:
                ledger.add(EvidenceSource.DOCUMENT, f"{doc.doc_id}#c0", doc.title, doc.text, 1.0,
                           {"doc_id": doc.doc_id, "date": doc.date, "season": doc.season, "doc_type": doc.doc_type,
                            "teams": doc.teams, "players": doc.players})
        evs = self.tools.search_as_evidence(ledger, s["question"], k=s["top_k"], groups=groups, **f)
        return {"evidence": ledger.items,
                "trace": s["trace"] + [f"retrieve: {len(evs)} chunks ({', '.join(x.ref for x in evs)})"]}

    def _query_data(self, s: QueryState) -> dict:
        e = s["entities"]
        if e.unknown_terms:
            return self._abstain(s, reason=f"There is no IPL data about: {', '.join(e.unknown_terms)}. This knowledge "
                                           "base covers IPL teams, players, venues and matches from 2008 onwards.")
        ledger = EvidenceLedger(s["evidence"])
        if not e.metric and not (e.players or e.teams) and self.text_to_sql:
            sql, rows = self.text_to_sql.answer(s["question"])
            text = f"SQL result — query `{sql}` returned: {rows[:20]}."
            ev = ledger.add(EvidenceSource.DATA, f"sql:{sql}", "Generated SQL query", text, 1.0, {"sql": sql})
            return {"evidence": ledger.items, "answer": cite(f"The query returned: {rows[:20]}", ev.evidence_id),
                    "synthesizer": "text-to-sql", "trace": s["trace"] + [f"query_data: text-to-sql `{sql}`"]}
        analysis = self.analytics.run(e, s["question"])
        if not analysis.evidence_text:
            return self._abstain(s, reason=analysis.statement + ".")
        ref = f"stats:{e.operation}:{e.model_dump_json(include={'metric', 'players', 'teams', 'venues', 'periods', 'phase', 'stage', 'rank_by', 'order', 'limit'})}"
        ev = ledger.add(EvidenceSource.DATA, ref, analysis.source or STATS_TITLES.get(e.operation, "IPL stats"), analysis.evidence_text,
                        1.0, {"operation": e.operation, "metric": e.metric, "kind": "nicknames" if analysis.source else "stats"})
        answer = " ".join(cite(part, ev.evidence_id) for part in analysis.statement.split(". ") if part.strip())
        return {"evidence": ledger.items, "answer": answer, "synthesizer": "template",
                "data_result": {"value": analysis.value, "rows": analysis.rows},
                "trace": s["trace"] + [f"query_data: {e.operation} {e.metric} -> {analysis.value} [{ev.evidence_id}]"]}

    def _investigate(self, s: QueryState) -> dict:
        e = s["entities"]
        season = e.end_season or e.start_season
        anomaly = self.detector.match(e.players, e.teams, season)
        if anomaly is None:
            if season is None:  # no season given: most recent flagged season for this subject, else latest season
                flagged = [a for a in self.detector.detect() if (e.players and a.subject_key in e.players)
                           or (e.teams and not e.players and a.subject in e.teams)]
                season = flagged[0].season if flagged else self.detector.db.latest_season()
                anomaly = flagged[0] if flagged else None
            if anomaly is None:
                prefer = "bowling" if re.search(r"\bbowl", s["question"], re.I) else None
                anomaly = self.detector.profile(e.players, e.teams, season, prefer)
        if anomaly is None:
            return {"trace": s["trace"] + ["investigate: not enough seasons to compare; falling back to retrieval"]}
        groups = set(s["groups"]) if s.get("groups") is not None else None
        report = self.investigator.run(anomaly, groups)
        return {"investigation": report,
                "trace": s["trace"] + [f"investigate: {anomaly.anomaly_id} ({'flagged' if anomaly in self.detector.detect() else 'on demand'})"]}

    def _retrieve_hybrid(self, s: QueryState) -> dict:
        return self._retrieve(s)

    def _assess(self, s: QueryState) -> dict:
        docs = [e for e in s["evidence"] if e.source == EvidenceSource.DOCUMENT]
        ok, reason = self.answerability.assess(s["question"], docs or s["evidence"])
        return {"answerable": ok, "trace": s["trace"] + [f"assess: answerable={ok} ({reason})"]}

    def _abstain(self, s: QueryState, reason: str | None = None) -> dict:
        e = s.get("entities")
        if reason is None and e is not None and e.unknown_terms:
            reason = (f"The data doesn't cover: {', '.join(e.unknown_terms)}. AegisIQ knows IPL scorecards from "
                      "2008 onwards: results, runs, wickets, teams, venues and seasons.")
        answer = ("I don't have enough evidence in the knowledge base to answer this question reliably. "
                  + (reason or "The closest documents retrieved are listed as evidence for reference."))
        return {"answer": answer, "synthesizer": "abstain",
                "validation": ValidationReport(claims=[], grounding_score=0.0, passed=False, unsupported_claims=0),
                "trace": s["trace"] + ["abstain: insufficient evidence"]}

    def _synthesize(self, s: QueryState) -> dict:
        answer = self.synthesizer.answer(s["question"], s["evidence"])
        return {"answer": answer, "synthesizer": self.synthesizer.name,
                "trace": s["trace"] + [f"synthesize: {self.synthesizer.name}"]}

    def _validate(self, s: QueryState) -> dict:
        report = self.validator.validate(s["answer"], s["evidence"])
        return {"validation": report,
                "trace": s["trace"] + [f"validate: grounding={report.grounding_score:.2f} "
                                       f"unsupported={report.unsupported_claims} passed={report.passed}"]}

    def _after_validate(self, s: QueryState) -> str:
        v = s["validation"]
        if v.unsupported_claims == 0 or s.get("attempts", 0) >= 1 or s.get("synthesizer") == "template":
            return "ok"
        return "repair"

    def _repair(self, s: QueryState) -> dict:
        """Strip ungrounded claims; if nothing survives, fall back to extractive synthesis."""
        repaired = enforce_grounding(s["validation"])
        mode = "strip-ungrounded"
        if not repaired:
            repaired, mode = self.extractive.answer(s["question"], s["evidence"]), "extractive-fallback"
        return {"answer": repaired, "attempts": s.get("attempts", 0) + 1,
                "trace": s["trace"] + [f"repair: {mode}"]}
