"""Analytical query engine: totals, period change, year-over-year, rankings, growth rankings,
shares and margin percentages — each returned with an evidence text that contains every number
the answer states, so the validator can check it."""

from __future__ import annotations

from dataclasses import dataclass, field

from aegisiq.data.database import Database
from aegisiq.schemas import QueryEntities


@dataclass
class Analysis:
    statement: str  # the answer sentence (without citation)
    evidence_text: str  # what the SQL returned, stated in full
    value: float | None = None
    rows: list[dict] = field(default_factory=list)


def _money(metric: str, v: float) -> str:
    return f"{v:,.0f} units" if metric == "units" else f"USD {v:,.0f}"


def _span(a: str, b: str) -> str:
    return a if a == b else f"{a} to {b}"


def _shift_year(p: list[str] | tuple[str, str], years: int) -> tuple[str, str]:
    return tuple(f"{int(m[:4]) + years}{m[4:]}" for m in p)  # type: ignore[return-value]


def _pct(new: float, old: float) -> float:
    return 100.0 * (new - old) / old if old else float("nan")


class AnalyticsEngine:
    def __init__(self, db: Database):
        self.db = db

    def _subjects(self, e: QueryEntities, metric: str) -> list[str]:
        return e.departments if metric == "expenses" else e.products

    def _scope(self, e: QueryEntities, metric: str, drop: str | None = None) -> str:
        parts = []
        if e.regions and drop != "region":
            parts.append(", ".join(e.regions))
        subj = self._subjects(e, metric)
        if subj and drop != "subject":
            parts.append(", ".join(subj))
        return " ".join(parts) or "all regions"

    def run(self, e: QueryEntities) -> Analysis:
        metric = e.metric or "revenue"
        op = e.operation
        fn = getattr(self, f"_{op}", self._total)
        return fn(e, metric)

    # ---------------------------------------------------------------- operations
    def _total(self, e: QueryEntities, metric: str) -> Analysis:
        subj = self._subjects(e, metric)
        label = metric.replace("_", " ")
        if len(e.regions) > 1:
            rows = self.db.aggregate(metric, regions=e.regions, subjects=subj or None, start=e.start_month,
                                     end=e.end_month, group_by=["region"])
            parts = "; ".join(f"{r['region']} {_money(metric, r['value'])}" for r in rows)
            when = _span(e.start_month, e.end_month) if e.start_month else "all periods"
            text = f"SQL result — {label} by region for {when}: {parts}."
            return Analysis(f"{label.capitalize()} by region for {when}: {parts}", text, None, rows)
        v = self.db.total(metric, regions=e.regions or None, subjects=subj or None, start=e.start_month,
                          end=e.end_month)
        when = _span(e.start_month, e.end_month) if e.start_month else "all periods"
        scope = self._scope(e, metric)
        text = f"SQL result — total {label} for {scope}, {when} was {_money(metric, v)}."
        return Analysis(f"Total {label} for {scope}, {when} was {_money(metric, v)}", text, v)

    def _compare(self, e: QueryEntities, metric: str, p_old, p_new, kind: str) -> Analysis:
        subj = self._subjects(e, metric) or None
        old = self.db.total(metric, regions=e.regions or None, subjects=subj, start=p_old[0], end=p_old[1])
        new = self.db.total(metric, regions=e.regions or None, subjects=subj, start=p_new[0], end=p_new[1])
        pct = _pct(new, old)
        label, scope = metric.replace("_", " "), self._scope(e, metric)
        text = (f"SQL result — {label} for {scope}: {_span(*p_old)} was {_money(metric, old)}; "
                f"{_span(*p_new)} was {_money(metric, new)}; {kind} change {pct:+.1f}%.")
        stmt = (f"{scope} {label} changed {pct:+.1f}% ({kind}), from {_money(metric, old)} in {_span(*p_old)} "
                f"to {_money(metric, new)} in {_span(*p_new)}")
        return Analysis(stmt, text, pct)

    def _change(self, e: QueryEntities, metric: str) -> Analysis:
        p_old, p_new = e.periods[0], e.periods[-1]
        return self._compare(e, metric, p_old, p_new, "period-over-period")

    def _yoy(self, e: QueryEntities, metric: str) -> Analysis:
        p_new = (e.start_month, e.end_month)
        return self._compare(e, metric, _shift_year(p_new, -1), p_new, "year-over-year")

    def _rank(self, e: QueryEntities, metric: str) -> Analysis:
        by = e.rank_by or "region"
        if by == "product" and metric == "expenses":
            by = "department"
        if by == "department" and metric != "expenses":
            metric = "expenses"
        subj = self._subjects(e, metric) or None
        rows = self.db.aggregate(metric, regions=e.regions or None, subjects=subj if by != "region" else subj,
                                 start=e.start_month, end=e.end_month, group_by=[by])
        rows.sort(key=lambda r: r["value"], reverse=(e.order == "desc"))
        label = metric.replace("_", " ")
        when = _span(e.start_month, e.end_month) if e.start_month else "all periods"
        where = f" in {', '.join(e.regions)}" if e.regions and by != "region" else ""
        ranking = "; ".join(f"{r[by]} {_money(metric, r['value'])}" for r in rows)
        top = rows[0]
        word = "highest" if e.order == "desc" else "lowest"
        text = f"SQL result — {label} by {by}{where}, {when}, ranked {word} first: {ranking}."
        stmt = (f"{top[by]} had the {word} {label} ({_money(metric, top['value'])}) of any {by}{where} in {when}. "
                f"Full ranking: {ranking}")
        return Analysis(stmt, text, float(top["value"]), rows)

    def _growth_rank(self, e: QueryEntities, metric: str) -> Analysis:
        by = e.rank_by or "region"
        p_old, p_new = e.periods[0], e.periods[-1]
        subj = self._subjects(e, metric) or None
        old = {r[by]: r["value"] for r in self.db.aggregate(metric, regions=e.regions or None, subjects=subj,
                                                              start=p_old[0], end=p_old[1], group_by=[by])}
        new = {r[by]: r["value"] for r in self.db.aggregate(metric, regions=e.regions or None, subjects=subj,
                                                              start=p_new[0], end=p_new[1], group_by=[by])}
        growth = sorted(((k, _pct(new[k], old[k])) for k in new if k in old), key=lambda x: x[1],
                        reverse=(e.order == "desc"))
        label = metric.replace("_", " ")
        parts = "; ".join(f"{k} {g:+.1f}%" for k, g in growth)
        text = f"SQL result — {label} growth by {by} from {_span(*p_old)} to {_span(*p_new)}: {parts}."
        word = "most" if e.order == "desc" else "least"
        stmt = (f"{growth[0][0]} grew {label} the {word} ({growth[0][1]:+.1f}%) from {_span(*p_old)} to "
                f"{_span(*p_new)}. Growth by {by}: {parts}")
        return Analysis(stmt, text, growth[0][1], [{by: k, "growth_pct": g} for k, g in growth])

    def _share(self, e: QueryEntities, metric: str) -> Analysis:
        subj = self._subjects(e, metric)
        drop = "subject" if subj else "region"
        part = self.db.total(metric, regions=e.regions or None, subjects=subj or None, start=e.start_month,
                             end=e.end_month)
        whole = self.db.total(metric, regions=(e.regions or None) if drop == "subject" else None,
                              subjects=None, start=e.start_month, end=e.end_month)
        pct = 100.0 * part / whole if whole else float("nan")
        label = metric.replace("_", " ")
        when = _span(e.start_month, e.end_month) if e.start_month else "all periods"
        who = ", ".join(subj or e.regions) or "selection"
        base = self._scope(e, metric, drop=drop)
        text = (f"SQL result — {label} for {who}, {when} was {_money(metric, part)} out of {_money(metric, whole)} "
                f"total for {base}; share {pct:.1f}%.")
        stmt = f"{who} accounted for {pct:.1f}% of {base} {label} in {when} ({_money(metric, part)} of {_money(metric, whole)})"
        return Analysis(stmt, text, pct)

    def _margin_pct(self, e: QueryEntities, metric: str) -> Analysis:
        kw = dict(regions=e.regions or None, subjects=e.products or None, start=e.start_month, end=e.end_month)
        gm, rev = self.db.total("gross_margin", **kw), self.db.total("revenue", **kw)
        pct = 100.0 * gm / rev if rev else float("nan")
        scope = self._scope(e, "revenue")
        when = _span(e.start_month, e.end_month) if e.start_month else "all periods"
        text = (f"SQL result — for {scope}, {when}: gross margin {_money('revenue', gm)} on revenue "
                f"{_money('revenue', rev)}; gross margin percentage {pct:.1f}%.")
        stmt = f"Gross margin percentage for {scope} in {when} was {pct:.1f}% ({_money('revenue', gm)} on {_money('revenue', rev)} revenue)"
        return Analysis(stmt, text, pct)
