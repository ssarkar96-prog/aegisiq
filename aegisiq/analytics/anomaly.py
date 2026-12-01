"""Business anomaly detection over monthly series.

Levels
  * series  — region × product revenue, region × department expenses
  * region  — region total revenue / expenses (catches declines spread thinly across products)
  * company — company-wide totals
Directions
  revenue declines and surges, expense spikes and drops.

Method (per series)
  1. baseline  = median of the previous ``window`` *non-anomalous* months (a sustained shift is
                 measured against the pre-shift level instead of drifting into the baseline),
  2. deviation = (value − baseline) / baseline,  z = deviation / robust σ (1.4826 × MAD, floored),
  3. flag when both the relative and the z thresholds are exceeded; merge consecutive months.
  4. Seasonality (two-pass): with ≥ 2 years of data, month-of-year factors are estimated from the
     months *not* flagged in pass 1, the series is deseasonalised and detection re-runs. This stops
     a December bump from masking a decline (or a normal seasonal dip from being flagged).
Aggregate anomalies are only reported when no series-level anomaly already explains them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median

from aegisiq.data.database import Database
from aegisiq.schemas import Anomaly, AnomalyKind

DIRECTIONS = {
    "revenue": (AnomalyKind.REVENUE_DECLINE, AnomalyKind.REVENUE_SURGE),
    "expenses": (AnomalyKind.EXPENSE_DROP, AnomalyKind.EXPENSE_SPIKE),
}


@dataclass
class DetectorConfig:
    window: int = 6
    min_history: int = 6
    revenue_drop: float = -0.15
    revenue_surge: float = 0.25
    expense_jump: float = 0.35
    expense_drop: float = -0.30
    aggregate_scale: float = 0.55  # aggregate thresholds = series thresholds × this (totals are less noisy)
    z_threshold: float = 3.0
    sigma_floor: float = 0.02
    seasonal: bool = True
    include_aggregates: bool = True


def _slug(*parts: str) -> str:
    return "-".join(re.sub(r"[^a-z0-9]+", "-", p.lower()).strip("-") for p in parts if p)


def _next_month(m: str) -> str:
    y, mm = int(m[:4]), int(m[5:])
    return f"{y + (mm == 12)}-{(mm % 12) + 1:02d}"


def detect_in_series(series: list[tuple[str, float]], kind: AnomalyKind, cfg: DetectorConfig,
                     scale: float = 1.0) -> list[list[dict]]:
    """Return groups of consecutive anomalous months for one direction (``kind``)."""
    thresholds = {
        AnomalyKind.REVENUE_DECLINE: cfg.revenue_drop, AnomalyKind.REVENUE_SURGE: cfg.revenue_surge,
        AnomalyKind.EXPENSE_SPIKE: cfg.expense_jump, AnomalyKind.EXPENSE_DROP: cfg.expense_drop,
    }
    thr = thresholds[kind] * scale
    down = thr < 0
    clean: list[float] = []
    clean_devs: list[float] = []
    flagged: list[dict] = []
    for month, value in series:
        if len(clean) < cfg.min_history:
            if clean:
                b = median(clean[-cfg.window:])
                clean_devs.append((value - b) / b)
            clean.append(value)
            continue
        base = median(clean[-cfg.window:])
        dev = (value - base) / base
        mad = median(abs(d - median(clean_devs)) for d in clean_devs) if clean_devs else 0.0
        sigma = max(1.4826 * mad, cfg.sigma_floor)
        z = dev / sigma
        hit = (dev <= thr and z <= -cfg.z_threshold) if down else (dev >= thr and z >= cfg.z_threshold)
        if hit:
            flagged.append({"month": month, "value": value, "baseline": base, "z": z})
        else:
            clean.append(value)
            clean_devs.append(dev)
    groups: list[list[dict]] = []
    for f in flagged:
        if groups and _next_month(groups[-1][-1]["month"]) == f["month"]:
            groups[-1].append(f)
        else:
            groups.append([f])
    return groups


def seasonal_ratios(series: list[tuple[str, float]], exclude: set[str], window: int = 6) -> dict[int, list[float]]:
    """Per month-of-year: value / median of the surrounding non-anomalous months."""
    clean = [(m, v) for m, v in series if m not in exclude]
    ratios: dict[int, list[float]] = {}
    for i, (m, v) in enumerate(clean):
        neighbours = [x for _, x in clean[max(0, i - window):i + window + 1]]
        ratios.setdefault(int(m[5:]), []).append(v / median(neighbours))
    return ratios


def pooled_factors(all_ratios: list[dict[int, list[float]]], min_obs: int = 8) -> dict[int, float] | None:
    """Seasonality shared by a whole business: pool ratios across series so one anomalous series can't
    distort it. Returns None when there isn't enough data (fewer than ``min_obs`` per month)."""
    pooled: dict[int, list[float]] = {k: [] for k in range(1, 13)}
    for r in all_ratios:
        for k, vals in r.items():
            pooled[k].extend(vals)
    if any(len(v) < min_obs for v in pooled.values()):
        return None
    f = {k: median(v) for k, v in pooled.items()}
    mean = sum(f.values()) / 12
    return {k: v / mean for k, v in f.items()}


class AnomalyDetector:
    def __init__(self, db: Database, cfg: DetectorConfig | None = None):
        self.db = db
        self.cfg = cfg or DetectorConfig()
        self._cache: list[Anomaly] | None = None

    def _detect(self, series, metric, region, subject, level, scale,
                factors: dict[int, float] | None = None) -> list[Anomaly]:
        out: list[Anomaly] = []
        if factors:
            series = [(m, v / factors[int(m[5:])]) for m, v in series]
        for kind in DIRECTIONS[metric]:
            for g in detect_in_series(series, kind, self.cfg, scale):
                observed = sum(x["value"] for x in g) / len(g)
                baseline = sum(x["baseline"] for x in g) / len(g)
                pct = 100 * (observed - baseline) / baseline
                severity = "high" if abs(pct) >= 40 else "medium" if abs(pct) >= 25 else "low"
                prefix = {"revenue": "rev", "expenses": "exp"}[metric]
                if kind in (AnomalyKind.REVENUE_SURGE, AnomalyKind.EXPENSE_DROP):
                    prefix += "-up" if kind == AnomalyKind.REVENUE_SURGE else "-down"
                out.append(Anomaly(
                    anomaly_id=_slug(prefix, region, subject or "total", g[0]["month"]),
                    kind=kind, region=region,
                    product=subject if (subject and metric == "revenue") else None,
                    department=subject if (subject and metric == "expenses") else None,
                    start_month=g[0]["month"], end_month=g[-1]["month"], baseline=round(baseline, 2),
                    observed=round(observed, 2), pct_change=round(pct, 2),
                    z_score=round(sum(x["z"] for x in g) / len(g), 2), severity=severity, level=level,
                    seasonally_adjusted=bool(factors),
                ))
        return out

    def _flagged(self, series, metric, scale: float = 1.0) -> set[str]:
        return {x["month"] for kind in DIRECTIONS[metric] for g in detect_in_series(series, kind, self.cfg, scale)
                for x in g}

    def _seasonality(self, jobs: list[tuple[list, str, str | None]], metric: str) -> dict[int, float] | None:
        """Pass 1 (unadjusted) → exclude every month flagged at series *or region* level (a region-wide
        shift would otherwise be learned as seasonality) → pooled month-of-year factors."""
        region_flags: dict[str, set[str]] = {}
        for region in {r for _, r, _ in jobs}:
            agg = self.db.monthly_series(metric, regions=[region])
            region_flags[region] = self._flagged(agg, metric, self.cfg.aggregate_scale)
        ratios = []
        for series, region, subject in jobs:
            excluded = self._flagged(series, metric) | region_flags[region]
            ratios.append(seasonal_ratios(series, excluded, self.cfg.window))
        return pooled_factors(ratios)

    def detect(self, refresh: bool = False) -> list[Anomaly]:
        if self._cache is not None and not refresh:
            return self._cache
        anomalies: list[Anomaly] = []
        self.factors: dict[str, dict[int, float] | None] = {}
        for metric, table, col in (("revenue", "revenue", "product"), ("expenses", "expenses", "department")):
            regions = self.db.distinct(table, "region")
            jobs = [(self.db.monthly_series(metric, regions=[r], subjects=[s]), r, s)
                    for r in regions for s in self.db.distinct(table, col)]
            factors = self._seasonality(jobs, metric) if self.cfg.seasonal else None
            self.factors[metric] = factors
            for series, region, subject in jobs:
                anomalies += self._detect(series, metric, region, subject, "series", 1.0, factors)
            if not self.cfg.include_aggregates:
                continue
            scale = self.cfg.aggregate_scale
            for region in regions:
                series = self.db.monthly_series(metric, regions=[region])
                anomalies += [a for a in self._detect(series, metric, region, None, "region", scale, factors)
                              if not self._explained(a, anomalies)]
            series = self.db.monthly_series(metric)
            anomalies += [a for a in self._detect(series, metric, "All regions", None, "company", scale, factors)
                          if not self._explained(a, anomalies)]
        anomalies.sort(key=lambda a: -abs(a.pct_change))
        self._cache = anomalies
        return anomalies

    @staticmethod
    def _explained(agg: Anomaly, found: list[Anomaly]) -> bool:
        """An aggregate move is already explained if a finer anomaly of the same direction overlaps it."""
        for a in found:
            if a.kind != agg.kind or a.level == "company":
                continue
            if agg.level == "region" and a.region != agg.region:
                continue
            if a.start_month <= agg.end_month and agg.start_month <= a.end_month:
                return True
        return False

    def get(self, anomaly_id: str) -> Anomaly | None:
        return next((a for a in self.detect() if a.anomaly_id == anomaly_id), None)

    def match(self, regions: list[str], subjects: list[str], start: str | None, end: str | None,
              kind: AnomalyKind | None = None, metric: str | None = None) -> Anomaly | None:
        """Find the anomaly best matching the entities in a 'why' question."""
        best, best_score = None, 0
        for a in self.detect():
            if kind and a.kind != kind:
                continue
            if metric and a.kind.metric != metric:
                continue
            score = 0
            if regions:
                if a.region not in regions:
                    continue
                score += 2
            if subjects:
                if a.subject not in subjects:
                    continue
                score += 2
            if start and end:
                if a.end_month < start or a.start_month > end:
                    continue
                score += 1
            score += 0.5 if a.level == "series" else 0  # prefer the most specific explanation
            if score > best_score:
                best, best_score = a, score
        return best if best_score >= 2 else None
