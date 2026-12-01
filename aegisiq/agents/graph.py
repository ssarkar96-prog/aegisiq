"""Question-answering workflow (LangGraph).

                  ┌─ document → retrieve ─────────────────────┐
    understand ───┼─ data ───→ query_data ──────────────────────────────────────────→ validate
                  └─ hybrid ─→ investigate ─┬─ anomaly matched → END   │
                                            └─ none → retrieve_hybrid ─┴→ assess ─┬→ synthesize → validate ─┬→ END
                                                                                  └→ abstain → END           └→ repair → validate
"""

from __future__ import annotations

from typing import Any, TypedDict

from aegisiq.agents.graph_compat import END, START, StateGraph
from aegisiq.agents.investigation import InvestigationWorkflow
from aegisiq.agents.nlu import QueryParser
from aegisiq.agents.synthesis import ExtractiveSynthesizer, cite
from aegisiq.agents.tools import EvidenceLedger, ToolBox, fmt_value
from aegisiq.analytics.anomaly import AnomalyDetector
from aegisiq.analytics.queries import AnalyticsEngine
from aegisiq.config import Settings
from aegisiq.evidence.answerability import AnswerabilityChecker
from aegisiq.evidence.validator import enforce_grounding
from aegisiq.schemas import (AnomalyKind, Evidence, EvidenceSource, Intent, InvestigationReport, QueryEntities, QueryResponse,
                             ValidationReport)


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
        g.add_conditional_edges("understand", lambda s: s["intent"].value,
                                {"document": "retrieve", "data": "query_data", "hybrid": "investigate"})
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

    def _retrieve(self, s: QueryState) -> dict:
        e = s["entities"]
        ledger = EvidenceLedger(s["evidence"])
        groups = set(s["groups"]) if s.get("groups") is not None else None
        evs = self.tools.search_as_evidence(ledger, s["question"], k=s["top_k"], regions=e.regions,
                                            products=e.products, departments=e.departments, groups=groups)
        return {"evidence": ledger.items,
                "trace": s["trace"] + [f"retrieve: {len(evs)} chunks ({', '.join(x.ref for x in evs)})"]}

    def _query_data(self, s: QueryState) -> dict:
        e = s["entities"]
        if e.unknown_terms:
            return self._abstain(s, reason=f"No data or documents mention: {', '.join(e.unknown_terms)}. "
                                           "I can answer about regions North America, EMEA, APAC, LATAM; products "
                                           "Cloud Suite, DataVault, FieldOps Mobile, Insight Analytics; and departments "
                                           "Marketing, Operations, IT, Sales, R&D.")
        ledger = EvidenceLedger(s["evidence"])
        if not e.metric and self.text_to_sql:  # rules couldn't map it: let the LLM write guarded SQL
            sql, rows = self.text_to_sql.answer(s["question"])
            text = f"SQL result — query `{sql}` returned: {rows[:20]}."
            ev = ledger.add(EvidenceSource.DATA, f"sql:{sql}", "Generated SQL query", text, 1.0, {"sql": sql})
            answer = cite(f"The query returned: {rows[:20]}", ev.evidence_id)
            return {"evidence": ledger.items, "answer": answer, "synthesizer": "text-to-sql",
                    "trace": s["trace"] + [f"query_data: text-to-sql `{sql}` [{ev.evidence_id}]"]}
        analysis = self.analytics.run(e)
        ref = f"analytics:{e.operation}:{e.model_dump_json(include={'metric', 'regions', 'products', 'departments', 'periods', 'rank_by', 'order'})}"
        ev = ledger.add(EvidenceSource.DATA, ref, f"{(e.metric or 'revenue').replace('_', ' ').title()} {e.operation} query",
                        analysis.evidence_text, 1.0, {"operation": e.operation, "metric": e.metric})
        answer = " ".join(cite(part, ev.evidence_id) for part in analysis.statement.split(". "))
        return {"evidence": ledger.items, "answer": answer, "synthesizer": "template",
                "data_result": {"value": analysis.value, "rows": analysis.rows},
                "trace": s["trace"] + [f"query_data: {e.operation} {e.metric} -> {analysis.value} [{ev.evidence_id}]"]}

    def _investigate(self, s: QueryState) -> dict:
        e = s["entities"]
        metric = e.metric if e.metric in ("revenue", "expenses") else None
        anomaly = None
        # most specific subject first (department for expenses, product for revenue), then region-level
        subject_sets = [e.departments, e.products] if metric == "expenses" else [e.products, e.departments]
        for subjects in subject_sets + [[]]:
            anomaly = self.detector.match(e.regions, subjects, e.start_month, e.end_month, metric=metric)
            if anomaly:
                break
        if not anomaly:
            return {"trace": s["trace"] + ["investigate: no matching anomaly; falling back to hybrid retrieval"]}
        groups = set(s["groups"]) if s.get("groups") is not None else None
        report = self.investigator.run(anomaly, groups)
        return {"investigation": report,
                "trace": s["trace"] + [f"investigate: matched anomaly {anomaly.anomaly_id}"]}

    def _retrieve_hybrid(self, s: QueryState) -> dict:
        update = self._retrieve(s)
        e = s["entities"]
        if e.metric and e.start_month:
            ledger = EvidenceLedger(update["evidence"])
            subjects = e.products if e.metric != "expenses" else e.departments
            _, ev = self.tools.metric_as_evidence(ledger, e.metric, regions=e.regions, subjects=subjects,
                                                  start=e.start_month, end=e.end_month)
            update["evidence"] = ledger.items
            update["trace"] = update["trace"] + [f"retrieve_hybrid: added data evidence {ev.evidence_id}"]
        return update

    def _assess(self, s: QueryState) -> dict:
        docs = [e for e in s["evidence"] if e.source == EvidenceSource.DOCUMENT]
        ok, reason = self.answerability.assess(s["question"], docs or s["evidence"])
        return {"answerable": ok, "trace": s["trace"] + [f"assess: answerable={ok} ({reason})"]}

    def _abstain(self, s: QueryState, reason: str | None = None) -> dict:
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
