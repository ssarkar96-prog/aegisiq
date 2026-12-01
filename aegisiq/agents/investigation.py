"""Anomaly investigation workflow (LangGraph).

    quantify → scope → hypothesize → gather_evidence → score_hypotheses → discover
             → impact_check → synthesize → validate → END

* hypothesize      fixed library per anomaly kind, plus (optional) LLM-proposed hypotheses
* discover         generic in-window search; relevant documents that are not support for an *accepted*
                   cause (they match no hypothesis, or only a rejected/weak one) are surfaced as
                   "unexplained evidence" for a human to review (the library can't know every cause)
* score            exclusive attribution + relative gate; cue words are negation-aware
                   ("the issue is not demand" does not support the demand hypothesis)
* impact_check     monetary amounts stated in supporting documents vs the gap observed in the data

Evidence is accumulated in one ledger so citations (E1, E2, …) are stable and the final narrative
is validated end-to-end.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date, timedelta
from typing import Any, TypedDict

from aegisiq.agents.graph_compat import END, START, StateGraph
from aegisiq.agents.synthesis import ExtractiveSynthesizer, cite
from aegisiq.agents.tools import EvidenceLedger, ToolBox, fmt_value
from aegisiq.config import Settings
from aegisiq.data.catalog import PRODUCTS
from aegisiq.evidence.semantic import NEGATIONS, mentioned
from aegisiq.schemas import (Anomaly, AnomalyKind, Claim, Evidence, EvidenceSource, Hypothesis, ImpactCheck,
                             InvestigationReport, ValidationReport)
from aegisiq.text import split_sentences, stems, tokenize

log = logging.getLogger(__name__)

# label, query template, cue-word prefixes
HYPOTHESES: dict[AnomalyKind, list[tuple[str, str, list[str]]]] = {
    AnomalyKind.REVENUE_DECLINE: [
        ("Competitive pricing pressure", "{subject} {region} competitor price cuts win rate",
         ["compet", "pricing", "price", "discount", "win"]),
        ("Channel / partner loss", "{region} {subject} reseller partner agreement termination",
         ["reseller", "partner", "channel", "agreement", "terminat"]),
        ("Currency / FX impact", "{region} {subject} currency depreciation exchange rate reported revenue",
         ["currenc", "depreciat", "exchange", "dollar"]),
        ("Billing or invoicing disruption", "{region} {subject} billing invoicing migration delay",
         ["billing", "invoic", "migration"]),
        ("Demand decline / churn", "{region} {subject} customer churn demand cancellations",
         ["churn", "demand", "cancel", "retention"]),
    ],
    AnomalyKind.EXPENSE_SPIKE: [
        ("Planned campaign or initiative", "{region} {subject} campaign launch media spend approved budget",
         ["campaign", "media", "launch", "approv", "brand"]),
        ("Operational incident", "{region} {subject} incident disruption emergency costs damage",
         ["incident", "flood", "outage", "disruption", "damage", "emergency", "expedited"]),
        ("Cloud cost overrun / misconfiguration", "{region} {subject} cloud compute costs misconfigured autoscaling",
         ["misconfig", "compute", "autoscal", "cloud"]),
        ("Vendor price increase", "{region} {subject} vendor contract price increase",
         ["vendor", "contract", "uplift"]),
        ("Headcount expansion", "{region} {subject} hiring headcount new roles",
         ["hiring", "headcount", "roles", "hire"]),
    ],
    AnomalyKind.REVENUE_SURGE: [
        ("Large deal or new customer", "{region} {subject} large deal new customer contract signed",
         ["deal", "signed", "customer", "contract", "win"]),
        ("Price increase", "{region} {subject} price increase list price", ["price", "pricing", "increase"]),
        ("Product launch", "{region} {subject} release launch generally available", ["release", "launch", "available"]),
        ("Currency tailwind", "{region} currency appreciation exchange rate", ["currenc", "apprecia", "exchange"]),
        ("Billing catch-up / timing", "{region} {subject} invoicing backlog catch-up timing",
         ["backlog", "catch", "timing", "invoic"]),
    ],
    AnomalyKind.EXPENSE_DROP: [
        ("Hiring freeze or attrition", "{region} {subject} hiring freeze attrition headcount",
         ["freeze", "attrition", "headcount", "hiring"]),
        ("Spend deferral / budget cut", "{region} {subject} budget cut deferral postponed",
         ["defer", "postpon", "cut", "reduc"]),
        ("Accrual reversal / timing", "{region} {subject} accrual reversal timing", ["accrual", "revers", "timing"]),
        ("Vendor savings", "{region} {subject} vendor renegotiation savings", ["vendor", "saving", "renegotiat"]),
        ("Insurance or rebate credit", "{region} {subject} insurance reimbursement rebate credit",
         ["insurance", "reimburse", "rebate", "credit"]),
    ],
}


class InvestigationState(TypedDict, total=False):
    anomaly: Anomaly
    evidence: list[Evidence]
    impact_evidence: str
    scope_evidence: str
    breakdown: list[dict[str, Any]]
    hypotheses: list[Hypothesis]
    cues: dict[str, list[str]]
    unexplained: list[str]
    impact_check: ImpactCheck | None
    impact_check_evidence: str | None
    findings: list[Claim]
    narrative: str
    validation: ValidationReport
    groups: list[str] | None
    trace: list[str]


def _month_add(month: str, delta: int) -> str:
    y, m = int(month[:4]), int(month[5:]) - 1 + delta
    return f"{y + m // 12}-{m % 12 + 1:02d}"


def _n_months(a: Anomaly) -> int:
    return (int(a.end_month[:4]) * 12 + int(a.end_month[5:])) - (int(a.start_month[:4]) * 12 + int(a.start_month[5:])) + 1


def _window_dates(a: Anomaly) -> tuple[str, str]:
    start = date.fromisoformat(f"{a.start_month}-01") - timedelta(days=100)
    end = date.fromisoformat(f"{_month_add(a.end_month, 1)}-01") + timedelta(days=75)
    return start.isoformat(), end.isoformat()


_USD = re.compile(r"USD\s?(\d[\d,]*(?:\.\d+)?)\s*(million|thousand|billion|bn|m|k)?\b", re.I)
_SCALE = {"million": 1e6, "m": 1e6, "thousand": 1e3, "k": 1e3, "billion": 1e9, "bn": 1e9}


class InvestigationWorkflow:
    SUPPORTED = 0.45
    WEAK = 0.25
    RELATIVE = 0.7
    EVIDENCE_PER_HYPOTHESIS = 5
    DISCOVERY_K = 8
    UNEXPLAINED_MIN_RELEVANCE = 0.45

    def __init__(self, tools: ToolBox, settings: Settings, validator=None, llm_hypothesizer=None):
        from aegisiq.evidence.semantic import SemanticValidator

        self.tools = tools
        self.settings = settings
        self.validator = validator or SemanticValidator(settings)
        self.llm_hypothesizer = llm_hypothesizer
        self.extractor = ExtractiveSynthesizer()
        self.graph = self._build()

    # ------------------------------------------------------------------ graph
    NODES = ("quantify", "scope", "hypothesize", "gather_evidence", "score_hypotheses", "discover", "impact_check",
             "synthesize", "validate")

    def _build(self):
        g = StateGraph(InvestigationState)
        for name in self.NODES:
            g.add_node(name, getattr(self, f"_{name}"))
        g.add_edge(START, self.NODES[0])
        for a, b in zip(self.NODES, self.NODES[1:]):
            g.add_edge(a, b)
        g.add_edge(self.NODES[-1], END)
        return g.compile()

    def run(self, anomaly: Anomaly, groups: set[str] | None = None) -> InvestigationReport:
        s = self.graph.invoke({"anomaly": anomaly, "evidence": [], "trace": [], "unexplained": [],
                               "impact_check": None, "impact_check_evidence": None,
                               "groups": sorted(groups) if groups is not None else None})
        grounding = s["validation"].grounding_score
        supported = [h for h in s["hypotheses"] if h.status == "supported"]
        confidence = ("high" if supported and grounding >= 0.9 else
                      "medium" if (supported or any(h.status == "weak" for h in s["hypotheses"])) and grounding >= 0.6
                      else "low")
        return InvestigationReport(
            anomaly=anomaly, impact_summary=anomaly.describe(), breakdown=s["breakdown"], hypotheses=s["hypotheses"],
            impact_check=s.get("impact_check"), unexplained_evidence=s.get("unexplained", []),
            findings=s["findings"], narrative=s["narrative"], evidence=s["evidence"], validation=s["validation"],
            confidence=confidence, trace=s["trace"],
        )

    # ------------------------------------------------------------------ nodes
    def _quantify(self, s: InvestigationState) -> dict:
        a = s["anomaly"]
        ledger = EvidenceLedger(s["evidence"])
        metric = a.kind.metric
        text = (f"Anomaly detector: {a.describe()}. Observed monthly average was {fmt_value(metric, a.observed)} "
                f"against a baseline of {fmt_value(metric, a.baseline)} ({a.pct_change:+.1f}%, robust z-score "
                f"{a.z_score:+.1f}).")
        ev = ledger.add(EvidenceSource.DATA, f"anomaly:{a.anomaly_id}", "Anomaly detection result", text, 1.0,
                        {"anomaly_id": a.anomaly_id})
        _, series_ev = self.tools.metric_as_evidence(
            ledger, metric, regions=a.regions, subjects=a.subjects, start=_month_add(a.start_month, -3),
            end=a.end_month, group_by=["month"])
        return {"evidence": ledger.items, "impact_evidence": ev.evidence_id,
                "trace": s["trace"] + [f"quantify: {a.describe()} [{ev.evidence_id}, {series_ev.evidence_id}]"]}

    def _scope(self, s: InvestigationState) -> dict:
        """Is the move isolated? Compare with the prior window across sibling series
        (subjects within the region, or regions for a company-level anomaly)."""
        a = s["anomaly"]
        metric = a.kind.metric
        n = _n_months(a)
        prev_start, prev_end = _month_add(a.start_month, -n), _month_add(a.start_month, -1)
        col = "region" if a.level == "company" else ("product" if metric == "revenue" else "department")
        cur = self.tools.query_metric(metric, regions=a.regions, start=a.start_month, end=a.end_month,
                                      group_by=[col])["rows"]
        prev = {r[col]: r["value"] for r in self.tools.query_metric(
            metric, regions=a.regions, start=prev_start, end=prev_end, group_by=[col])["rows"]}
        breakdown = []
        for r in cur:
            before = prev.get(r[col]) or 0
            pct = 100 * (r["value"] - before) / before if before else 0.0
            breakdown.append({col: r[col], "current": round(r["value"], 2), "previous": round(before, 2),
                              "pct_change": round(pct, 1)})
        breakdown.sort(key=lambda x: x["pct_change"])
        parts = "; ".join(f"{b[col]} {b['pct_change']:+.1f}%" for b in breakdown)
        where = "all regions" if a.level == "company" else a.region
        text = (f"SQL result — {metric} change in {where} by {col}, {a.start_month} to {a.end_month} "
                f"versus the prior {n} month(s): {parts}.")
        ledger = EvidenceLedger(s["evidence"])
        ev = ledger.add(EvidenceSource.DATA, f"scope:{a.anomaly_id}", "Peer comparison query", text, 1.0)
        return {"evidence": ledger.items, "breakdown": breakdown, "scope_evidence": ev.evidence_id,
                "trace": s["trace"] + [f"scope: compared {len(breakdown)} sibling series [{ev.evidence_id}]"]}

    def _hypothesize(self, s: InvestigationState) -> dict:
        a = s["anomaly"]
        library = list(HYPOTHESES[a.kind])
        extra = []
        if self.llm_hypothesizer:
            try:
                extra = self.llm_hypothesizer(a)
            except Exception as exc:
                log.warning("LLM hypothesizer failed (%s)", exc)
        hyps, cues = [], {}
        for i, (label, q, c) in enumerate(library + extra):
            hyps.append(Hypothesis(hypothesis_id=f"H{i + 1}", label=label,
                                   query=q.format(region=a.region, subject=a.subject)))
            cues[label] = c
        trace = f"hypothesize: {len(library)} library + {len(extra)} LLM-proposed candidate causes"
        return {"hypotheses": hyps, "cues": cues, "trace": s["trace"] + [trace]}

    def _search(self, s: InvestigationState, ledger: EvidenceLedger, query: str, k: int) -> list[Evidence]:
        a = s["anomaly"]
        date_from, date_to = _window_dates(a)
        groups = set(s["groups"]) if s.get("groups") is not None else None
        return self.tools.search_as_evidence(
            ledger, query, k=k, regions=a.regions, products=[a.product] if a.product else [],
            departments=[a.department] if a.department else [], date_from=date_from, date_to=date_to,
            groups=groups)

    def _gather_evidence(self, s: InvestigationState) -> dict:
        a = s["anomaly"]
        ledger = EvidenceLedger(s["evidence"])
        hyps = []
        for h in s["hypotheses"]:
            evs = self._search(s, ledger, h.query, self.EVIDENCE_PER_HYPOTHESIS)
            hyps.append(h.model_copy(update={"evidence_ids": [e.evidence_id for e in evs]}))
        return {"evidence": ledger.items, "hypotheses": hyps,
                "trace": s["trace"] + [f"gather_evidence: {len(ledger.items)} evidence items in ledger"]}

    def _discover(self, s: InvestigationState) -> dict:
        """Open-ended search for relevant in-window documents the accepted causes don't account for."""
        a = s["anomaly"]
        ledger = EvidenceLedger(s["evidence"])
        months = " ".join(sorted({date(int(m[:4]), int(m[5:]), 1).strftime("%B %Y")
                                  for m in (a.start_month, a.end_month)}))
        direction = "decline drop" if a.pct_change < 0 else "increase spike"
        found = self._search(s, ledger, f"{a.region} {a.subject} {a.kind.metric} {direction} {months}", self.DISCOVERY_K)
        explained = {i for h in s["hypotheses"] if h.status == "supported" for i in h.evidence_ids}
        accepted_cues = [s["cues"][h.label] for h in s["hypotheses"] if h.status == "supported"]
        unexplained = []
        for e in found:
            if e.evidence_id in explained:
                continue
            tokens = self._cue_tokens(f"{e.title} {e.text}")
            if any(self._cue_hits(tokens, c) for c in accepted_cues):
                continue  # talks about an accepted cause (e.g. a QBR recapping it)
            if self._relevance(a, e) >= self.UNEXPLAINED_MIN_RELEVANCE and self._mentions_window(a, e):
                unexplained.append(e.evidence_id)
        return {"evidence": ledger.items, "unexplained": unexplained,
                "trace": s["trace"] + [f"discover: {len(unexplained)} relevant in-window document(s) not explained "
                                       "by accepted causes"]}

    @staticmethod
    def _mentions_window(a: Anomaly, e: Evidence) -> bool:
        """The document text itself refers to the anomaly period (not just dated near it)."""
        low = e.text.lower()
        months = {date(int(m[:4]), int(m[5:]), 1).strftime("%B %Y").lower()
                  for m in (a.start_month, a.end_month, _month_add(a.start_month, 1))}
        return any(m in low for m in months)

    # ------------------------------------------------------------------ scoring helpers
    @staticmethod
    def _cue_tokens(text: str) -> set[str]:
        """Tokens usable as cue evidence: product names removed ("Cloud Suite" ≠ cloud costs) and words
        in a negated phrase removed ("not demand", "no customer data")."""
        lowered = text.lower()
        for name in PRODUCTS:
            lowered = lowered.replace(name.lower(), " ")
        out: set[str] = set()
        for sentence in re.split(r"[.;:!?]", lowered):
            toks = tokenize(sentence)
            negated_until = -1
            for i, t in enumerate(toks):
                if t in NEGATIONS:
                    negated_until = i + 3
                    continue
                if i > negated_until:
                    out.add(t)
        return out

    @staticmethod
    def _cue_hits(tokens: set[str], cues: list[str]) -> int:
        return sum(any(t.startswith(c) for t in tokens) for c in cues)

    def _relevance(self, a: Anomaly, ev: Evidence) -> float:
        """Entity + time relevance of a document to the anomaly (0 when outside the time window)."""
        m = ev.metadata
        date_from, date_to = _window_dates(a)
        if not (date_from <= m.get("date", "") <= date_to):
            return 0.0
        text = f"{ev.title} {ev.text}".lower()
        if a.level == "company":
            region_f = 1.0
        else:
            region_f = 1.0 if m.get("region") == a.region else (0.9 if a.region.lower() in text else 0.2)
        if a.subjects:
            subj_f = 1.0 if a.subject in (m.get("product"), m.get("department")) or a.subject.lower() in text else 0.6
        else:
            subj_f = 1.0
        return ev.score * region_f * subj_f

    def _score_hypotheses(self, s: InvestigationState) -> dict:
        """Exclusive attribution: each document supports the hypothesis whose cues it matches best
        (ties shared), so a review that mentions several causes doesn't inflate every hypothesis."""
        a = s["anomaly"]
        ev = {e.evidence_id: e for e in s["evidence"]}
        cues = s["cues"]
        candidates = {i for h in s["hypotheses"] for i in h.evidence_ids}
        hits = {i: {lbl: self._cue_hits(self._cue_tokens(f"{ev[i].title} {ev[i].text}"), c) for lbl, c in cues.items()}
                for i in candidates}
        owner = {i: {lbl for lbl, n in h.items() if n and n == max(h.values())} for i, h in hits.items()}

        scored = []
        for h in s["hypotheses"]:
            supports = []
            for i in h.evidence_ids:
                if h.label not in owner[i]:
                    continue
                cue_f = min(1.0, 0.2 + 0.2 * hits[i][h.label])
                sc = round(self._relevance(a, ev[i]) * cue_f, 4)
                if sc > 0:
                    supports.append((sc, i))
            supports.sort(reverse=True)
            best = supports[0][0] if supports else 0.0
            status = "supported" if best >= self.SUPPORTED else "weak" if best >= self.WEAK else "unsupported"
            scored.append(h.model_copy(update={"support_score": best, "status": status,
                                               "evidence_ids": [i for _, i in supports]}))
        scored.sort(key=lambda h: -h.support_score)
        top = scored[0].support_score if scored else 0.0
        for h in scored:  # relative gate: far weaker than the leading explanation → only "weak"
            if h.status == "supported" and h.support_score < self.RELATIVE * top:
                h.status = "weak"
        summary = ", ".join(f"{h.label}={h.status}({h.support_score:.2f})" for h in scored)
        return {"hypotheses": scored, "trace": s["trace"] + [f"score_hypotheses: {summary}"]}

    def _impact_check(self, s: InvestigationState) -> dict:
        """Compare monetary amounts stated in supporting documents with the observed gap."""
        a = s["anomaly"]
        ev = {e.evidence_id: e for e in s["evidence"]}
        gap = abs(a.observed - a.baseline) * _n_months(a)
        months = {date(int(m[:4]), int(m[5:]), 1).strftime("%B").lower()
                  for m in (a.start_month, a.end_month, _month_add(a.start_month, 1))}
        documented, seen = [], set()
        for h in s["hypotheses"]:
            if h.status != "supported":
                continue
            for i in h.evidence_ids:
                for sent in split_sentences(ev[i].text):
                    low = sent.lower()
                    relevant = (mentioned(a.region, low) if a.level != "company" else True) or \
                        (a.subjects and a.subject.lower() in low) or any(m in low for m in months)
                    if not relevant:
                        continue
                    for m in _USD.finditer(sent):
                        amount = float(m.group(1).replace(",", "")) * _SCALE.get((m.group(2) or "").lower(), 1.0)
                        if amount >= 10_000 and (i, amount) not in seen:
                            seen.add((i, amount))
                            documented.append({"hypothesis": h.label, "evidence_id": i, "amount": amount})
        if not documented:
            check = ImpactCheck(observed_gap=round(gap, 2), note="No monetary impact is stated in the supporting "
                                                                  "documents; the drivers are not quantified.")
            return {"impact_check": check, "impact_check_evidence": None,
                    "trace": s["trace"] + ["impact_check: no documented amounts"]}
        total = sum(d["amount"] for d in documented)
        cov = 100 * total / gap if gap else None
        if cov is None:
            note = ""
        elif cov > 150:
            note = "Documented amounts exceed the observed change; they may span other periods or accounts."
        elif cov >= 60:
            note = "Documented amounts account for most of the observed change."
        else:
            note = "A large part of the observed change is not explained by documented amounts."
        check = ImpactCheck(observed_gap=round(gap, 2), documented=documented,
                            coverage_pct=round(cov, 1) if cov is not None else None, note=note)
        parts = " + ".join(f"USD {d['amount']:,.0f}" for d in documented)
        text = (f"Impact check: amounts documented for the supported causes ({parts}) total USD {total:,.0f}, "
                f"versus an observed gap of USD {gap:,.0f} over {_n_months(a)} month(s), i.e. {cov:.0f}% of the gap. {note}")
        ledger = EvidenceLedger(s["evidence"])
        e = ledger.add(EvidenceSource.DATA, f"impact:{a.anomaly_id}", "Impact check", text, 1.0)
        return {"evidence": ledger.items, "impact_check": check, "impact_check_evidence": e.evidence_id,
                "trace": s["trace"] + [f"impact_check: documented {cov:.0f}% of gap [{e.evidence_id}]"]}

    def _best_sentences(self, a: Anomaly, h: Hypothesis, evidence: list[Evidence], cues: list[str],
                        n: int) -> list[tuple[str, Evidence]]:
        anchors = stems(f"{a.region} {a.subject} {a.start_month[:4]}")
        ranked = []
        for rank, e in enumerate(evidence):
            for pos, sent in enumerate(split_sentences(e.text)):
                cue = self._cue_hits(self._cue_tokens(sent), cues)
                if not cue:
                    continue
                score = 2 * cue + len(anchors & stems(sent)) + 0.5 / (1 + rank) + 0.2 / (1 + pos)
                ranked.append((score, sent, e))
        ranked.sort(key=lambda x: -x[0])
        return [(sent, e) for _, sent, e in ranked[:n]]

    def _synthesize(self, s: InvestigationState) -> dict:
        a = s["anomaly"]
        ev = {e.evidence_id: e for e in s["evidence"]}
        metric = a.kind.metric
        direction = "declined" if a.pct_change < 0 else "rose"
        period = a.start_month if a.start_month == a.end_month else f"{a.start_month} to {a.end_month}"
        sentences = [cite(
            f"{a.region} {a.subject} {metric} {direction} {abs(a.pct_change):.1f}% versus baseline in {period}, "
            f"averaging {fmt_value(metric, a.observed)} per month against a baseline of {fmt_value(metric, a.baseline)}",
            s["impact_evidence"])]

        col = "region" if a.level == "company" else ("product" if metric == "revenue" else "department")
        others = [b for b in s["breakdown"] if b[col] != a.subject]
        if others and a.level == "series":
            worst_other = max(others, key=lambda b: abs(b["pct_change"]))
            isolated = abs(worst_other["pct_change"]) < abs(a.pct_change) / 2
            sentences.append(cite(
                f"The change is {'isolated to' if isolated else 'not isolated to'} {a.subject}: the largest move among "
                f"other {col}s in {a.region} was {worst_other[col]} at {worst_other['pct_change']:+.1f}%",
                s["scope_evidence"]))
        elif s["breakdown"]:
            parts = "; ".join(f"{b[col]} {b['pct_change']:+.1f}%" for b in s["breakdown"])
            sentences.append(cite(f"The move is spread across {col}s: {parts}", s["scope_evidence"]))

        supported = [h for h in s["hypotheses"] if h.status == "supported"]
        chosen = supported[:3] or [h for h in s["hypotheses"] if h.status == "weak"][:1]
        seen: set[str] = set()
        for rank, h in enumerate(chosen):
            for sent, e in self._best_sentences(a, h, [ev[i] for i in h.evidence_ids], s["cues"][h.label],
                                                n=2 if rank == 0 else 1):
                if sent not in seen:
                    seen.add(sent)
                    sentences.append(cite(sent, e.evidence_id))
        if s.get("impact_check_evidence"):
            ic = s["impact_check"]
            sentences.append(cite(f"Amounts documented for these causes cover {ic.coverage_pct:.0f}% of the observed gap",
                                  s["impact_check_evidence"]))
        if not chosen:
            sentences.append(cite("No retrieved document within the anomaly window explains this change; "
                                  "the anomaly detection result is the only evidence", s["impact_evidence"]))

        narrative = " ".join(sentences)
        return {"findings": [Claim(text=x) for x in sentences], "narrative": narrative,
                "trace": s["trace"] + [f"synthesize: {len(sentences)} cited findings from {len(chosen)} hypotheses"]}

    def _validate(self, s: InvestigationState) -> dict:
        report = self.validator.validate(s["narrative"], s["evidence"])
        return {"validation": report, "findings": report.claims,
                "trace": s["trace"] + [f"validate: grounding={report.grounding_score:.2f} passed={report.passed}"]}


def llm_hypothesizer(model_id: str):
    """Optional: let an LLM propose extra hypotheses (label, query, cue prefixes) for an anomaly."""
    from langchain.chat_models import init_chat_model

    llm = init_chat_model(model_id, temperature=0)

    def propose(a: Anomaly) -> list[tuple[str, str, list[str]]]:
        raw = str(getattr(llm.invoke(
            f"Business anomaly: {a.describe()}. Propose up to 3 plausible causes NOT in this list: "
            f"{[h[0] for h in HYPOTHESES[a.kind]]}. Reply as JSON list of objects with keys label, query, cues "
            "(cues = 3-5 lowercase word prefixes that would appear in a document describing that cause)."),
            "content", "[]"))
        items = json.loads(raw[raw.find("["): raw.rfind("]") + 1] or "[]")
        return [(str(i["label"]), str(i["query"]) + " {region} {subject}", [str(c).lower() for c in i["cues"]][:5])
                for i in items[:3] if {"label", "query", "cues"} <= set(i)]

    return propose
