"""'Why' investigations for IPL seasons (LangGraph).

    quantify → run_checks → score → examples → synthesize → validate → END

A season (flagged anomaly or on-demand) is compared with the same team's / player's previous
seasons through a set of measurable checks (hypotheses). Each check is a SQL comparison and becomes
citable evidence; a check is *supported* when it moved in the direction that explains the result by
more than its threshold. Real match reports from the season are cited as examples. Every sentence
of the narrative is validated against the evidence it cites.

Scorecard data cannot see injuries, auctions or captaincy changes, so the report says what changed
on the field, not off it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, TypedDict

from aegisiq.agents.graph_compat import END, START, StateGraph
from aegisiq.agents.synthesis import cite
from aegisiq.agents.tools import EvidenceLedger, ToolBox
from aegisiq.config import Settings
from aegisiq.data.names import display as dn
from aegisiq.data.names import to_key
from aegisiq.schemas import (Anomaly, AnomalyKind, Claim, Evidence, EvidenceSource, Hypothesis, InvestigationReport,
                             ValidationReport)
from aegisiq.text import split_sentences

log = logging.getLogger(__name__)


@dataclass
class Check:
    label: str
    unit: str  # how values are formatted: "rpo" | "pct" | "num" | "sr" | "pos"
    threshold: float
    harmful: int  # +1: an increase hurts; -1: a decrease hurts; 0: a change either way is notable
    compute: Callable[[list[int]], float | None]
    phrase: str  # "{subject}'s {phrase}"
    min_note: str = ""
    subject: str | None = None  # overrides the anomaly subject (key-player checks)


def _overs(balls: int) -> str:
    return f"{balls // 6}.{balls % 6}" if balls % 6 else f"{balls // 6}"


def possessive(name: str) -> str:
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def _fmt(unit: str, v: float) -> str:
    return (f"{v:.2f}" if unit == "rpo" else f"{v:.1f}%" if unit == "pct" else f"{v:.1f}" if unit in ("sr", "pos", "num")
            else f"{v:.2f}")


class InvestigationState(TypedDict, total=False):
    anomaly: Anomaly
    evidence: list[Evidence]
    groups: list[str] | None
    headline_evidence: str
    context_sentence: tuple[str, str] | None
    checks: list[dict[str, Any]]
    hypotheses: list[Hypothesis]
    key_matches: list[dict[str, Any]]
    example_sentences: list[tuple[str, str]]
    summary_evidence: str
    findings: list[Claim]
    narrative: str
    validation: ValidationReport
    trace: list[str]


class InvestigationWorkflow:
    NODES = ("quantify", "run_checks", "score", "examples", "synthesize", "validate")

    def __init__(self, tools: ToolBox, settings: Settings, validator=None, llm_hypothesizer=None):
        from aegisiq.evidence.semantic import SemanticValidator

        self.tools, self.db, self.settings = tools, tools.db, settings
        self.validator = validator or SemanticValidator(settings)
        self.llm_hypothesizer = llm_hypothesizer  # reserved: scorecards make data checks the main hypotheses
        self.graph = self._build()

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
        s = self.graph.invoke({"anomaly": anomaly, "evidence": [], "trace": [], "context_sentence": None,
                               "groups": sorted(groups) if groups is not None else None})
        supported = [h for h in s["hypotheses"] if h.status == "supported"]
        g = s["validation"].grounding_score
        confidence = "high" if len(supported) >= 2 and g >= 0.9 else "medium" if supported and g >= 0.6 else "low"
        return InvestigationReport(
            anomaly=anomaly, impact_summary=anomaly.headline, breakdown=s["checks"], hypotheses=s["hypotheses"],
            key_matches=s["key_matches"], findings=s["findings"], narrative=s["narrative"], evidence=s["evidence"],
            validation=s["validation"], confidence=confidence, trace=s["trace"])

    # ------------------------------------------------------------------ check libraries
    def _team_checks(self, team: str) -> list[Check]:
        db = self.db

        def q(sql: str, seasons: list[int], params: tuple = ()) -> dict:
            ph = ",".join("?" * len(seasons))
            return db.query(sql.format(seasons=ph), list(params) + list(seasons))[0]

        def bat_rpo(ss):
            r = q("SELECT SUM(runs) r, SUM(balls) b FROM team_innings WHERE team=? AND season IN ({seasons})", ss, (team,))
            return 6 * r["r"] / r["b"] if r["b"] else None

        def bowl_rpo(ss):
            r = q("SELECT SUM(runs) r, SUM(balls) b FROM team_innings WHERE opponent=? AND season IN ({seasons})", ss, (team,))
            return 6 * r["r"] / r["b"] if r["b"] else None

        def pp_wkts(ss):
            r = q("SELECT SUM(pp_wickets) w, COUNT(*) n FROM team_innings WHERE team=? AND season IN ({seasons})", ss, (team,))
            return r["w"] / r["n"] if r["n"] else None

        def death_econ(ss):
            r = q("SELECT SUM(death_runs) r, SUM(death_balls) b FROM team_innings WHERE opponent=? AND season IN ({seasons})",
                  ss, (team,))
            return 6 * r["r"] / r["b"] if r["b"] else None

        def close_pct(ss):
            ph = ",".join("?" * len(ss))
            rows = db.query(f"""SELECT m.winner, m.win_by_runs, m.win_by_wickets, m.super_over,
                       (SELECT balls FROM team_innings t WHERE t.match_id=m.match_id AND t.innings=2) b2
                    FROM matches m WHERE (team1=? OR team2=?) AND season IN ({ph}) AND winner IS NOT NULL""",
                            [team, team] + ss)
            close = [r for r in rows if r["super_over"] or (0 < r["win_by_runs"] <= 10) or
                     (r["win_by_wickets"] and (r["b2"] or 0) >= 114)]
            if len(close) < 3:
                return None
            return 100 * sum(r["winner"] == team for r in close) / len(close)

        def top_order(ss):
            r = q("SELECT SUM(runs) r, COUNT(DISTINCT match_id) n FROM batting WHERE team=? AND position<=3 "
                  "AND season IN ({seasons})", ss, (team,))
            return r["r"] / r["n"] if r["n"] else None

        return [
            Check("Batting run rate", "rpo", 0.35, -1, bat_rpo, "runs per over when batting"),
            Check("Bowling: runs conceded", "rpo", 0.35, +1, bowl_rpo, "runs conceded per over"),
            Check("Powerplay wickets lost", "num", 0.3, +1, pp_wkts, "wickets lost per powerplay"),
            Check("Death-over bowling", "rpo", 0.6, +1, death_econ, "death-over economy (overs 16-20)"),
            Check("Close finishes", "pct", 25.0, -1, close_pct, "win rate in close finishes",
                  "close = won by 10 runs or fewer, in the last over, or a Super Over; needs 3+ such games"),
            Check("Top-order output", "num", 6.0, -1, top_order, "runs per match from the top three batters"),
        ]

    def _key_player_checks(self, team: str, base: list[int], season: int) -> list[Check]:
        ph = ",".join("?" * len(base))
        bat = self.db.query(f"SELECT batter p, SUM(runs) r FROM batting WHERE team=? AND season IN ({ph}) GROUP BY batter "
                            "ORDER BY r DESC LIMIT 1", [team] + base)
        bowl = self.db.query(f"SELECT bowler p, SUM(wickets) w FROM bowling WHERE team=? AND season IN ({ph}) GROUP BY "
                             "bowler ORDER BY w DESC LIMIT 1", [team] + base)
        checks = []
        if bat:
            p = bat[0]["p"]

            def runs_pm(ss, p=p):
                ph2 = ",".join("?" * len(ss))
                r = self.db.query(f"SELECT SUM(b.runs) r, (SELECT COUNT(*) FROM appearances a WHERE a.player=? AND "
                                  f"a.team=? AND a.season IN ({ph2})) n FROM batting b WHERE b.batter=? AND b.team=? AND "
                                  f"b.season IN ({ph2})", [p, team] + ss + [p, team] + ss)[0]
                return (r["r"] or 0) / r["n"] if r["n"] else 0.0
            checks.append(Check(f"Key batter: {dn(p)}", "num", 8.0, -1, runs_pm, f"runs per match for {team}",
                                f"{dn(p)} was {team}'s top run-scorer in the baseline seasons; 0 means he did not "
                                f"play for {team}", subject=dn(p)))
        if bowl:
            p = bowl[0]["p"]

            def wkts_pm(ss, p=p):
                ph2 = ",".join("?" * len(ss))
                r = self.db.query(f"SELECT SUM(b.wickets) w, (SELECT COUNT(*) FROM appearances a WHERE a.player=? AND "
                                  f"a.team=? AND a.season IN ({ph2})) n FROM bowling b WHERE b.bowler=? AND b.team=? AND "
                                  f"b.season IN ({ph2})", [p, team] + ss + [p, team] + ss)[0]
                return (r["w"] or 0) / r["n"] if r["n"] else 0.0
            checks.append(Check(f"Key bowler: {dn(p)}", "num", 0.4, -1, wkts_pm, f"wickets per match for {team}",
                                f"{dn(p)} was {team}'s top wicket-taker in the baseline seasons; 0 means he did not "
                                f"play for {team}", subject=dn(p)))
        return checks

    def _batter_checks(self, key: str) -> list[Check]:
        db = self.db

        def agg(ss, extra=""):
            ph = ",".join("?" * len(ss))
            return db.query(f"""SELECT SUM(runs_bat) r, SUM(CASE WHEN wides=0 THEN 1 ELSE 0 END) b,
                    SUM(CASE WHEN wides=0 AND runs_bat=0 THEN 1 ELSE 0 END) dots,
                    SUM(CASE WHEN runs_bat IN (4,6) THEN 1 ELSE 0 END) bnd,
                    SUM(CASE WHEN player_out=? AND wicket_kind<>'retired hurt' THEN 1 ELSE 0 END) outs
                    FROM deliveries WHERE batter=? AND season IN ({ph}) {extra}""", [key, key] + ss)[0]

        def balls_per_out(ss):
            r = agg(ss)
            return r["b"] / r["outs"] if r["outs"] else None

        def dot_pct(ss):
            r = agg(ss)
            return 100 * r["dots"] / r["b"] if r["b"] else None

        def boundary_pct(ss):
            r = agg(ss)
            return 100 * r["bnd"] / r["b"] if r["b"] else None

        def phase_sr(phase):
            def f(ss):
                r = agg(ss, f"AND phase='{phase}'")
                return 100 * r["r"] / r["b"] if r["b"] and r["b"] >= 30 else None
            return f

        def low_scores(ss):
            ph = ",".join("?" * len(ss))
            r = db.query(f"SELECT COUNT(*) n, SUM(CASE WHEN runs<=10 THEN 1 ELSE 0 END) low FROM batting WHERE batter=? "
                         f"AND season IN ({ph})", [key] + ss)[0]
            return 100 * r["low"] / r["n"] if r["n"] else None

        def position(ss):
            ph = ",".join("?" * len(ss))
            return db.scalar(f"SELECT AVG(position) FROM batting WHERE batter=? AND season IN ({ph})", [key] + ss)

        return [
            Check("Dismissal rate", "num", 4.0, -1, balls_per_out, "balls faced per dismissal"),
            Check("Dot balls", "pct", 5.0, +1, dot_pct, "share of dot balls faced"),
            Check("Boundary hitting", "pct", 3.0, -1, boundary_pct, "share of balls hit for four or six"),
            Check("Powerplay scoring", "sr", 15.0, -1, phase_sr("powerplay"), "powerplay strike rate"),
            Check("Death-overs scoring", "sr", 25.0, -1, phase_sr("death"), "death-overs strike rate"),
            Check("Low scores", "pct", 15.0, +1, low_scores, "share of innings of 10 or fewer"),
            Check("Batting position", "pos", 1.5, 0, position, "average batting position"),
        ]

    def _bowler_checks(self, key: str) -> list[Check]:
        db = self.db

        def agg(ss, extra=""):
            ph = ",".join("?" * len(ss))
            return db.query(f"""SELECT SUM(runs_bat+wides+noballs) r,
                    SUM(CASE WHEN wides=0 AND noballs=0 THEN 1 ELSE 0 END) b,
                    SUM(CASE WHEN wides=0 AND noballs=0 AND runs_total=0 THEN 1 ELSE 0 END) dots,
                    SUM(CASE WHEN runs_bat IN (4,6) THEN 1 ELSE 0 END) bnd,
                    SUM(CASE WHEN player_out<>'' AND wicket_kind NOT IN ('run out','retired hurt','retired out',
                        'obstructing the field','') THEN 1 ELSE 0 END) w
                    FROM deliveries WHERE bowler=? AND season IN ({ph}) {extra}""", [key] + ss)[0]

        def phase_econ(phase):
            def f(ss):
                r = agg(ss, f"AND phase='{phase}'")
                return 6 * r["r"] / r["b"] if r["b"] and r["b"] >= 24 else None
            return f

        def strike(ss):
            r = agg(ss)
            return r["b"] / r["w"] if r["w"] else None

        def bnd_per_over(ss):
            r = agg(ss)
            return 6 * r["bnd"] / r["b"] if r["b"] else None

        def dot_pct(ss):
            r = agg(ss)
            return 100 * r["dots"] / r["b"] if r["b"] else None

        return [
            Check("Powerplay economy", "rpo", 1.0, +1, phase_econ("powerplay"), "powerplay economy"),
            Check("Middle-overs economy", "rpo", 1.0, +1, phase_econ("middle"), "middle-overs economy"),
            Check("Death-overs economy", "rpo", 1.25, +1, phase_econ("death"), "death-overs economy"),
            Check("Wicket-taking", "num", 6.0, +1, strike, "balls per wicket"),
            Check("Boundaries conceded", "rpo", 0.3, +1, bnd_per_over, "boundaries conceded per over"),
            Check("Dot balls", "pct", 5.0, -1, dot_pct, "share of dot balls bowled"),
        ]

    # ------------------------------------------------------------------ nodes
    def _quantify(self, s: InvestigationState) -> dict:
        a = s["anomaly"]
        ledger = EvidenceLedger(s["evidence"])
        ev = ledger.add(EvidenceSource.DATA, f"anomaly:{a.anomaly_id}", "Season comparison", f"SQL result — {a.headline}.",
                        1.0, {"anomaly_id": a.anomaly_id})
        context = None
        if a.kind.subject_type == "team":
            from aegisiq.data.catalog import TEAM_SHORT

            doc = self.tools.retriever.documents.get(f"T{a.season}-{TEAM_SHORT.get(a.subject, a.subject[:3]).upper()}")
            if doc:
                first = split_sentences(doc.text)[0]
                dev = ledger.add(EvidenceSource.DOCUMENT, f"{doc.doc_id}#c0", doc.title, doc.text, 1.0,
                                 {"doc_id": doc.doc_id, "date": doc.date, "season": doc.season, "doc_type": doc.doc_type})
                context = (first, dev.evidence_id)
        return {"evidence": ledger.items, "headline_evidence": ev.evidence_id, "context_sentence": context,
                "trace": s["trace"] + [f"quantify: {a.headline} [{ev.evidence_id}]"]}

    def _run_checks(self, s: InvestigationState) -> dict:
        a = s["anomaly"]
        base, season = a.baseline_seasons, [a.season]
        if a.kind.subject_type == "team":
            checks = self._team_checks(a.subject_key) + self._key_player_checks(a.subject_key, base, a.season)
        elif a.kind in (AnomalyKind.BOWLING_SLUMP, AnomalyKind.BOWLING_SURGE):
            checks = self._bowler_checks(a.subject_key)
        else:
            checks = self._batter_checks(a.subject_key)
        rows = []
        for c in checks:
            try:
                b, o = c.compute(base), c.compute(season)
            except Exception as exc:  # a broken check must not sink the investigation
                log.warning("check %s failed: %s", c.label, exc)
                continue
            if b is None or o is None:
                continue
            rows.append({"label": c.label, "unit": c.unit, "baseline": round(b, 3), "observed": round(o, 3),
                         "delta": round(o - b, 3), "threshold": c.threshold, "harmful": c.harmful, "phrase": c.phrase,
                         "note": c.min_note, "subject": c.subject})
        return {"checks": rows, "trace": s["trace"] + [f"run_checks: {len(rows)} of {len(checks)} checks had enough data"]}

    def _score(self, s: InvestigationState) -> dict:
        a = s["anomaly"]
        ledger = EvidenceLedger(s["evidence"])
        explains_decline = a.kind.is_decline
        span = (f"{a.baseline_seasons[0]}-{a.baseline_seasons[-1]}" if a.baseline_seasons == list(
            range(a.baseline_seasons[0], a.baseline_seasons[-1] + 1)) else ", ".join(map(str, a.baseline_seasons)))
        hyps = []
        for i, c in enumerate(s["checks"]):
            d = c["delta"]
            if c["harmful"] == 0:
                aligned = abs(d)
            else:
                harmful_move = d * c["harmful"]  # > 0 when the change hurt
                aligned = harmful_move if explains_decline else -harmful_move
            score = max(0.0, aligned / c["threshold"])
            status = "supported" if score >= 1 else "weak" if score >= 0.5 else "unsupported"
            verb = "rose" if d > 0 else "fell" if d < 0 else "was unchanged"
            subject = c.get("subject") or a.subject
            finding = (f"{possessive(subject)} {c['phrase']} {verb} from {_fmt(c['unit'], c['baseline'])} in {span} to "
                       f"{_fmt(c['unit'], c['observed'])} in IPL {a.season}")
            ev = ledger.add(EvidenceSource.DATA, f"check:{a.anomaly_id}:{c['label']}", c["label"],
                            f"SQL result — {finding}." + (f" ({c['note']})" if c["note"] else ""), 1.0)
            hyps.append(Hypothesis(hypothesis_id=f"H{i + 1}", label=c["label"], evidence_ids=[ev.evidence_id],
                                   support_score=round(min(score, 3.0) / 3.0, 3), status=status, baseline=c["baseline"],
                                   observed=c["observed"], finding=finding))
        hyps.sort(key=lambda h: (-["unsupported", "weak", "supported"].index(h.status), -h.support_score))
        summary = "; ".join(f"{h.label}: {h.status}" for h in hyps)
        none_text = (f"Checks for {a.subject} in IPL {a.season}: {summary}. None of the checked factors changed beyond "
                     f"its usual range.")
        sev = ledger.add(EvidenceSource.DATA, f"checks:{a.anomaly_id}", "Check summary", none_text, 1.0)
        return {"evidence": ledger.items, "hypotheses": hyps, "summary_evidence": sev.evidence_id,
                "trace": s["trace"] + [f"score: {summary}"]}

    def _examples(self, s: InvestigationState) -> dict:
        """Illustrate the season with real matches: heaviest defeats / biggest wins for a team, the
        lowest or highest innings / most expensive or best spells for a player."""
        a = s["anomaly"]
        ledger = EvidenceLedger(s["evidence"])
        docs = self.tools.retriever.documents
        groups = set(s["groups"]) if s.get("groups") is not None else None
        examples, key_matches = [], []

        def cite_report(match_id: int):
            doc = docs.get(f"M{match_id}")
            if not doc or (groups is not None and "admin" not in groups and not ({"all"} | groups) & set(doc.access)):
                return None
            ev = ledger.add(EvidenceSource.DOCUMENT, f"{doc.doc_id}#c0", doc.title, doc.text, 1.0,
                            {"doc_id": doc.doc_id, "date": doc.date, "season": doc.season, "doc_type": doc.doc_type})
            key_matches.append({"match_id": match_id, "title": doc.title, "evidence_id": ev.evidence_id})
            return doc, ev

        if a.kind.subject_type == "team":
            tm = a.subject_key
            cond = "winner<>?" if a.kind.is_decline else "winner=?"
            rows = self.db.query(f"""SELECT match_id FROM matches WHERE season=? AND (team1=? OR team2=?)
                                     AND winner IS NOT NULL AND {cond}
                                     ORDER BY win_by_runs DESC, win_by_wickets DESC LIMIT 2""", (a.season, tm, tm, tm))
            for r in rows:
                hit = cite_report(r["match_id"])
                if hit:
                    examples.append((split_sentences(hit[0].text)[0], hit[1].evidence_id))
        else:
            bowling = a.kind in (AnomalyKind.BOWLING_SLUMP, AnomalyKind.BOWLING_SURGE)
            if bowling:
                order = "runs DESC" if a.kind.is_decline else "wickets DESC, runs ASC"
                rows = self.db.query(f"""SELECT b.match_id, b.wickets, b.runs, b.balls, b.opponent, m.date FROM bowling b
                                         JOIN matches m USING(match_id) WHERE bowler=? AND b.season=? ORDER BY {order}
                                         LIMIT 3""", (a.subject_key, a.season))
                parts = [f"{r['wickets']}/{r['runs']} from {_overs(r['balls'])} overs v {r['opponent']} ({r['date']})"
                         for r in rows]
                what = "most expensive spells" if a.kind.is_decline else "best spells"
            else:
                order = "runs ASC, balls DESC" if a.kind.is_decline else "runs DESC"
                rows = self.db.query(f"""SELECT b.match_id, b.runs, b.balls, b.opponent, m.date FROM batting b
                                         JOIN matches m USING(match_id) WHERE batter=? AND b.season=? ORDER BY {order}
                                         LIMIT 3""", (a.subject_key, a.season))
                parts = [f"{r['runs']} off {r['balls']} ball{'s' if r['balls'] != 1 else ''} v {r['opponent']} ({r['date']})"
                         for r in rows]
                what = "lowest scores" if a.kind.is_decline else "highest scores"
            if rows:
                sentence = f"{possessive(a.subject)} {what} in IPL {a.season}: " + "; ".join(parts)
                ev = ledger.add(EvidenceSource.DATA, f"examples:{a.anomaly_id}", what.capitalize(),
                                f"SQL result — {sentence}.", 1.0)
                examples.append((sentence, ev.evidence_id))
                for r in rows[:2]:
                    cite_report(r["match_id"])
        return {"evidence": ledger.items, "example_sentences": examples, "key_matches": key_matches,
                "trace": s["trace"] + [f"examples: {len(examples)} example(s), {len(key_matches)} match report(s)"]}

    def _synthesize(self, s: InvestigationState) -> dict:
        a = s["anomaly"]
        sentences = [cite(a.headline, s["headline_evidence"])]
        if s.get("context_sentence"):
            sentences.append(cite(*s["context_sentence"]))
        supported = [h for h in s["hypotheses"] if h.status == "supported"]
        chosen = supported[:4] or [h for h in s["hypotheses"] if h.status == "weak"][:2]
        for h in chosen:
            sentences.append(cite(h.finding, h.evidence_ids[0]))
        if not supported:
            sentences.append(cite("None of the checked factors changed beyond its usual range", s["summary_evidence"]))
        for sent, eid in s.get("example_sentences", [])[:2]:
            sentences.append(cite(sent, eid))
        narrative = " ".join(sentences)
        return {"findings": [Claim(text=x) for x in sentences], "narrative": narrative,
                "trace": s["trace"] + [f"synthesize: {len(sentences)} cited sentences, {len(supported)} supported factors"]}

    def _validate(self, s: InvestigationState) -> dict:
        report = self.validator.validate(s["narrative"], s["evidence"])
        return {"validation": report, "findings": report.claims,
                "trace": s["trace"] + [f"validate: grounding={report.grounding_score:.2f} passed={report.passed}"]}


def llm_hypothesizer(model_id: str):  # kept for API compatibility; data checks are the hypotheses for IPL
    return None


__all__ = ["InvestigationWorkflow", "to_key"]
