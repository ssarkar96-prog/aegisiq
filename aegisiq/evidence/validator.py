"""Evidence validation: every claim must cite evidence that actually supports it.

A claim (sentence) is *grounded* when:
  1. it cites at least one evidence id that exists,
  2. its content words are sufficiently covered by the cited evidence (lexical support), and
  3. every number it states appears in the cited evidence (numeric fidelity, small tolerance,
     unit-scaling aware so "1.4 million" matches "1,400,000").
"""

from __future__ import annotations

import re

from aegisiq.schemas import Claim, Evidence, ValidationReport
from aegisiq.text import numbers, split_sentences, stems

CITATION = re.compile(r"\[(E\d+)\]")
# Words that carry no factual content in synthesized prose and shouldn't count against support.
_GLUE = {"evidence", "indicate", "according", "report", "show", "suggest", "note", "also", "result", "sql", "total",
         "versu", "versus", "baseline", "period", "driver", "explain", "likely", "primary", "contributing",
         "factor", "relative", "combined", "analysi", "investigation", "found"}


def _number_supported(n: float, pool: list[float]) -> bool:
    """Numbers are unit-normalised by ``text.numbers``; allow rounding (0.6% or ±0.05)."""
    return any(abs(n - e) <= max(0.006 * abs(e), 0.05) for e in pool)


def validate_claim(text: str, evidence: dict[str, Evidence], min_support: float) -> Claim:
    cites = CITATION.findall(text)
    body = re.sub(r"\s+([.!?,;:])", r"\1", CITATION.sub("", text)).strip()
    claim = Claim(text=body, citations=cites)
    if not cites:
        claim.reason = "no citation"
        return claim
    missing = [c for c in cites if c not in evidence]
    if missing:
        claim.reason = f"unknown citation(s) {missing}"
        return claim
    cited_text = " ".join(f"{evidence[c].title} {evidence[c].text}" for c in cites)
    claim_terms = stems(body) - _GLUE
    if not claim_terms:
        claim.support, claim.grounded = 1.0, True
        return claim
    overlap = len(claim_terms & stems(cited_text)) / len(claim_terms)
    claim.support = round(overlap, 3)
    pool = numbers(cited_text)
    bad_numbers = [n for n in numbers(body) if not _number_supported(n, pool)]
    if bad_numbers:
        claim.reason = f"numbers not found in cited evidence: {bad_numbers}"
        return claim
    if overlap < min_support:
        claim.reason = f"low lexical support ({overlap:.2f})"
        return claim
    claim.grounded = True
    return claim


def validate_answer(answer: str, evidence: list[Evidence], min_support: float = 0.5,
                    min_grounding: float = 0.6) -> ValidationReport:
    ev = {e.evidence_id: e for e in evidence}
    sentences = [s for s in split_sentences(answer) if len(s) > 3]
    claims = [validate_claim(s, ev, min_support) for s in sentences]
    grounded = sum(c.grounded for c in claims)
    score = grounded / len(claims) if claims else 0.0
    return ValidationReport(claims=claims, grounding_score=round(score, 3), passed=score >= min_grounding and bool(claims),
                            unsupported_claims=len(claims) - grounded)


def enforce_grounding(report: ValidationReport) -> str:
    """Rebuild an answer from only the grounded claims (used to gate LLM output)."""
    kept = []
    for c in report.claims:
        if c.grounded:
            end = c.text[-1] if c.text[-1:] in ".!?" else "."
            kept.append(f"{c.text.rstrip('.!?')} {' '.join(f'[{x}]' for x in c.citations)}{end}")
    return " ".join(kept)
