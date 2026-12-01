"""Deterministic evaluation harness.

Runs every case in ``eval_queries.json`` through the full workflow and reports:
  retrieval      hit@k, recall@k (all gold docs), MRR, answer keyword accuracy
  data           numeric accuracy (±0.5%), intent accuracy
  investigation  anomaly detection recall, root-cause keyword recall, grounding
  overall        mean grounding score, abstention rate, latency p50/p95

Usage:  python -m aegisiq.evaluation.run_eval [--gate] [--out report.json]
``--gate`` exits non-zero if any metric falls below ``THRESHOLDS`` (use in CI).
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from pathlib import Path

from aegisiq.schemas import EvalCase, EvidenceSource, Intent
from aegisiq.service import AegisIQ
from aegisiq.text import numbers

THRESHOLDS = {
    "retrieval.hit_at_k": 0.90,
    "retrieval.mrr": 0.80,
    "retrieval.answer_keyword_accuracy": 0.80,
    "data.numeric_accuracy": 0.95,
    "data.intent_accuracy": 0.95,
    "investigation.detection_recall": 1.0,
    "investigation.cause_recall": 0.90,
    "overall.mean_grounding": 0.90,
}


def load_cases(path: Path) -> list[EvalCase]:
    return [EvalCase(**c) for c in json.loads(path.read_text(encoding="utf-8"))]


def _close(a: float, b: float, tol: float = 0.005) -> bool:
    return abs(a - b) <= tol * max(abs(b), 1.0)


def evaluate(svc: AegisIQ, cases: list[EvalCase]) -> dict:
    latencies: list[float] = []
    groundings: list[float] = []
    abstained = 0
    ret, dat, inv = [], [], []
    failures: list[dict] = []

    for case in cases:
        if case.kind == "investigation":
            k = case.anomaly_key or {}
            t0 = time.perf_counter()
            match = next((a for a in svc.detector.detect()
                          if a.kind.value == k.get("kind") and a.region == k.get("region")
                          and a.subject == k.get("subject") and a.start_month == k.get("first_month")), None)
            report = svc.investigate(match.anomaly_id) if match else None
            latencies.append(time.perf_counter() - t0)
            narrative = report.narrative.lower() if report else ""
            cause_hits = sum(kw.lower() in narrative for kw in case.gold_keywords)
            row = {"detected": match is not None, "cause_recall": cause_hits / max(len(case.gold_keywords), 1),
                   "grounding": report.validation.grounding_score if report else 0.0}
            inv.append(row)
            groundings.append(row["grounding"])
            if row["cause_recall"] < 1 or not row["detected"]:
                failures.append({"case": case.case_id, "question": case.question, **row})
            continue

        t0 = time.perf_counter()
        resp = svc.ask(case.question)
        latencies.append(time.perf_counter() - t0)
        if resp.confidence == "low" and resp.validation.grounding_score == 0 and not resp.validation.claims:
            abstained += 1
        else:
            groundings.append(resp.validation.grounding_score)

        if case.kind == "retrieval":
            ranked_docs: list[str] = []
            for e in resp.evidence:
                if e.source == EvidenceSource.DOCUMENT and e.metadata.get("doc_id") not in ranked_docs:
                    ranked_docs.append(e.metadata.get("doc_id"))
            gold = set(case.gold_doc_ids)
            ranks = [ranked_docs.index(g) for g in gold if g in ranked_docs]
            kw_ok = all(kw.lower() in resp.answer.lower() for kw in case.gold_keywords) if case.gold_keywords else None
            row = {"hit": bool(ranks), "recall": len(ranks) / len(gold), "rr": 1 / (1 + min(ranks)) if ranks else 0.0,
                   "kw": kw_ok}
            ret.append(row)
            if not row["hit"] or kw_ok is False:
                failures.append({"case": case.case_id, "question": case.question, "answer": resp.answer[:300],
                                 "retrieved": ranked_docs[:5], "gold": case.gold_doc_ids})
        else:  # data
            values = numbers(resp.answer)
            ok = any(_close(v, case.gold_value) for v in values) if case.gold_value is not None else False
            dat.append({"numeric": ok, "intent": resp.intent == Intent.DATA})
            if not ok or resp.intent != Intent.DATA:
                failures.append({"case": case.case_id, "question": case.question, "answer": resp.answer,
                                 "gold": case.gold_value, "intent": resp.intent.value})

    def mean(xs):
        return round(statistics.fmean(xs), 4) if xs else None

    kw_rows = [r["kw"] for r in ret if r["kw"] is not None]
    lat_ms = sorted(x * 1000 for x in latencies)
    metrics = {
        "retrieval.cases": len(ret),
        "retrieval.hit_at_k": mean([r["hit"] for r in ret]),
        "retrieval.recall_at_k": mean([r["recall"] for r in ret]),
        "retrieval.mrr": mean([r["rr"] for r in ret]),
        "retrieval.answer_keyword_accuracy": mean(kw_rows),
        "data.cases": len(dat),
        "data.numeric_accuracy": mean([r["numeric"] for r in dat]),
        "data.intent_accuracy": mean([r["intent"] for r in dat]),
        "investigation.cases": len(inv),
        "investigation.detection_recall": mean([r["detected"] for r in inv]),
        "investigation.cause_recall": mean([r["cause_recall"] for r in inv]),
        "investigation.mean_grounding": mean([r["grounding"] for r in inv]),
        "overall.cases": len(cases),
        "overall.mean_grounding": mean(groundings),
        "overall.abstention_rate": round(abstained / max(len(cases) - len(inv), 1), 4),
        "overall.latency_p50_ms": round(lat_ms[len(lat_ms) // 2], 1) if lat_ms else None,
        "overall.latency_p95_ms": round(lat_ms[int(len(lat_ms) * 0.95) - 1], 1) if lat_ms else None,
    }
    gate = {k: {"value": metrics[k], "threshold": t, "passed": (metrics[k] or 0) >= t} for k, t in THRESHOLDS.items()}
    return {"metrics": metrics, "gate": gate, "passed": all(g["passed"] for g in gate.values()),
            "failures": failures, "system": svc.status()}


def main() -> int:
    parser = argparse.ArgumentParser(description="AegisIQ evaluation")
    parser.add_argument("--gate", action="store_true", help="exit 1 if any threshold fails")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    svc = AegisIQ()
    report = evaluate(svc, load_cases(svc.settings.eval_path))
    print(json.dumps(report["metrics"], indent=2))
    print("\nQuality gate:")
    for k, g in report["gate"].items():
        print(f"  {'PASS' if g['passed'] else 'FAIL'}  {k:<40} {g['value']}  (>= {g['threshold']})")
    if report["failures"]:
        print(f"\n{len(report['failures'])} case(s) with issues; first 5:")
        for f in report["failures"][:5]:
            print("  ", json.dumps(f)[:300])
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if (report["passed"] or not args.gate) else 1


if __name__ == "__main__":
    raise SystemExit(main())
