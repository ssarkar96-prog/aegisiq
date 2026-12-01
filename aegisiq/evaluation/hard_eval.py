"""Runner for the hard suite (see ``hard_cases.py``).

    python -m aegisiq.evaluation.hard_eval [--split dev|test|all] [--show-failures]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics

from aegisiq.data.catalog import DEPARTMENTS, PRODUCTS, REGIONS
from aegisiq.evaluation.hard_cases import BLIND_CASES, HARD_CASES, HardCase
from aegisiq.schemas import Evidence, EvidenceSource
from aegisiq.service import AegisIQ
from aegisiq.text import numbers

LABELS = REGIONS + PRODUCTS + DEPARTMENTS


def _first_label(answer: str) -> str | None:
    text = re.sub(r"\[E\d+\]", "", answer)
    pos = {lbl: text.find(lbl) for lbl in LABELS if lbl in text}
    return min(pos, key=pos.get) if pos else None


def _doc_ids(svc: AegisIQ, titles: list[str]) -> list[str]:
    by_title = {d.title: d.doc_id for d in svc.retriever.documents.values()}
    missing = [t for t in titles if t not in by_title]
    if missing:
        raise KeyError(f"gold titles not found in corpus: {missing}")
    return [by_title[t] for t in titles]


def run_case(svc: AegisIQ, case: HardCase) -> dict:
    row: dict = {"case": case.case_id, "kind": case.kind, "split": case.split, "question": case.question}

    if case.kind == "validation":
        doc = svc.retriever.documents[_doc_ids(svc, case.gold_titles)[0]]
        ev = [Evidence(evidence_id="E1", source=EvidenceSource.DOCUMENT, ref=f"{doc.doc_id}#c0", title=doc.title,
                       text=doc.text, metadata={"doc_id": doc.doc_id})]
        report = svc.validate(case.claim, ev)
        grounded = bool(report.claims) and all(c.grounded for c in report.claims)
        row.update(question=case.claim, ok=grounded == case.expect_grounded, expected=case.expect_grounded,
                   got=grounded, reason=report.claims[0].reason if report.claims else None, note=case.note)
        return row

    r = svc.ask(case.question)
    answer = r.answer
    row.update(answer=answer[:400], abstained=r.abstained, confidence=r.confidence)
    retrieved = [e.metadata.get("doc_id") for e in r.evidence if e.source == EvidenceSource.DOCUMENT]
    kw_ok = all(k.lower() in answer.lower() for k in case.keywords)

    if case.kind in ("retrieval", "multihop"):
        gold = _doc_ids(svc, case.gold_titles)
        recall = sum(g in retrieved for g in gold) / len(gold)
        row.update(recall=recall, keywords_ok=kw_ok, ok=recall == 1.0 and kw_ok and not r.abstained)
    elif case.kind == "data":
        s = case.data_spec
        gold = svc.db.total(s["metric"], regions=s.get("regions"), subjects=s.get("subjects"), start=s.get("start"),
                            end=s.get("end"))
        ok = any(abs(n - gold) <= case.tolerance * abs(gold) for n in numbers(answer))
        row.update(gold=round(gold, 2), ok=ok and not r.abstained)
    elif case.kind == "analytic":
        gold = case.analytic(svc.db)
        if isinstance(gold, str):
            got = _first_label(answer)
            row.update(gold=gold, got=got, ok=got == gold)
        else:
            ok = any(abs(abs(n) - abs(gold)) <= case.tolerance for n in numbers(answer))
            row.update(gold=round(gold, 2), ok=ok)
    elif case.kind == "investigation":
        inv = r.investigation
        matched = bool(inv and inv.anomaly.anomaly_id.startswith(case.anomaly_prefix))
        row.update(matched=matched, keywords_ok=kw_ok, ok=matched and kw_ok)
    elif case.kind == "ood":
        row.update(ok=r.abstained)
    return row


def evaluate_hard(svc: AegisIQ, split: str = "all") -> dict:
    pool = BLIND_CASES if split == "blind" else HARD_CASES
    cases = [c for c in pool if split in ("all", "blind") or c.split == split]
    rows = [run_case(svc, c) for c in cases]
    by_kind: dict[str, list[dict]] = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append(r)
    metrics = {k: round(statistics.fmean(x["ok"] for x in v), 3) for k, v in sorted(by_kind.items())}
    metrics["overall"] = round(statistics.fmean(r["ok"] for r in rows), 3)
    answered = [r for r in rows if r["kind"] not in ("ood", "validation")]
    metrics["false_abstention_rate"] = round(statistics.fmean(r.get("abstained", False) for r in answered), 3)
    return {"split": split, "cases": len(rows), "metrics": metrics, "rows": rows}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="all", choices=["dev", "test", "all", "blind"])
    p.add_argument("--show-failures", action="store_true")
    p.add_argument("--out")
    args = p.parse_args()
    logging.basicConfig(level=logging.ERROR)
    svc = AegisIQ()
    rep = evaluate_hard(svc, args.split)
    print(f"Hard suite — split={rep['split']} cases={rep['cases']}")
    for k, v in rep["metrics"].items():
        n = sum(1 for r in rep["rows"] if r["kind"] == k)
        print(f"  {k:<24} {v:.3f}" + (f"   (n={n})" if n else ""))
    if args.show_failures:
        for r in rep["rows"]:
            if not r["ok"]:
                print("\nFAIL", json.dumps({k: v for k, v in r.items() if k != "ok"}, default=str)[:600])
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
