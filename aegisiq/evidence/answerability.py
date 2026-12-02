"""Answerability gate: abstain instead of answering from irrelevant evidence.

A question is answerable when at least one evidence item *on its own*
  1. mentions every salient named term in the question (alias-aware: "CSK" ↔ Chennai Super Kings,
     glossary-aware: "SSO" ↔ "single sign-on"), and
  2. covers enough of the question's content, measured as **IDF-weighted** coverage (rare,
     specific words count more than generic ones) with fuzzy matching of word variants and
     glossary expansions.
When a cross-encoder reranker is active, its relevance score can also vouch for an item
(semantic paraphrases that share few words).
"""

from __future__ import annotations

import re

from aegisiq.data.catalog import CASE_SENSITIVE_ALIASES, entity_aliases
from aegisiq.retrieval.glossary import load_glossary
from aegisiq.retrieval.rerank import IdfTable, fuzzy_in
from aegisiq.schemas import Evidence
from aegisiq.text import STOPWORDS, stem, stems

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9&\-]*")
_GENERIC = {"what", "which", "who", "when", "where", "why", "how", "is", "are", "was", "were", "did", "does", "do",
            "the", "our", "ipl", "i", "indian", "premier", "league", "tell", "orange", "purple", "cap"}
# words that carry the *shape* of a question, not its topic
FILLER = {stem(w) for w in """get gets got many much long big allowed allow happen happened tell know give
    need want use using can could would should may might go goes going main new us we our someone something
    add added kind type way thing things make made take taken lot day days week weeks tell about me explain describe
    summary summarise summarize happen happened happening know career season ipl overview story""".split()}
ALIAS_MAP = entity_aliases()


def salient_terms(question: str) -> list[str]:
    words = _WORD.findall(question)
    out = []
    for i, w in enumerate(words):
        if i == 0 or w.lower() in STOPWORDS or w.lower() in _GENERIC:
            continue
        if w[0].isupper() or any(c.isupper() for c in w[1:]):
            out.append(w)
    return out


def _mentions(term: str, text_lower: str) -> bool:
    lt = term.lower()
    if re.search(rf"(?<![\w]){re.escape(lt)}", text_lower):
        return True
    canon = CASE_SENSITIVE_ALIASES.get(term) or ALIAS_MAP.get(lt)
    if canon and canon.lower() in text_lower:
        return True
    return any(e.lower() in text_lower for e in load_glossary().get(lt, []))


class AnswerabilityChecker:
    def __init__(self, idf: IdfTable | None = None, min_coverage: float = 0.6,
                 semantic_threshold: float | None = None):
        self.idf = idf or IdfTable({}, 1)  # empty table → uniform weights
        self.min_coverage = min_coverage
        self.semantic_threshold = semantic_threshold

    def question_terms(self, question: str) -> tuple[set[str], dict[str, set[str]]]:
        """Content stems of the question, and for each a set of alternative stems from the glossary."""
        terms = {t for t in stems(question) if t not in FILLER}
        alts: dict[str, set[str]] = {t: set() for t in terms}
        lowered = question.lower()
        for alias, canon in ALIAS_MAP.items():  # "KKR" is covered by "Kolkata Knight Riders"
            if re.search(rf"(?<![\w]){re.escape(alias)}(?![\w])", lowered):
                for t in stems(alias):
                    if t in alts:
                        alts[t] |= stems(canon)
        for alias, canon in CASE_SENSITIVE_ALIASES.items():
            if re.search(rf"(?<![\w]){alias}(?![\w])", question):
                for t in stems(alias):
                    if t in alts:
                        alts[t] |= stems(canon)
        for phrase, expansions in load_glossary().items():
            if re.search(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", lowered):
                exp = set().union(*(stems(e) for e in expansions))
                for t in stems(phrase):
                    if t in alts:
                        alts[t] |= exp
        return terms, alts

    def coverage(self, question: str, ev: Evidence) -> float:
        terms, alts = self.question_terms(question)
        if not terms:
            return 1.0
        text_terms = stems(f"{ev.title} {ev.text} {' '.join(str(v) for v in ev.metadata.values() if isinstance(v, str))}")
        total = sum(self.idf.idf(t) for t in terms)
        got = sum(self.idf.idf(t) for t in terms
                  if fuzzy_in(t, text_terms) or any(a in text_terms for a in alts[t]))
        return got / total if total else 0.0

    def check_item(self, question: str, ev: Evidence) -> tuple[bool, str]:
        text = f"{ev.title} {ev.text} {' '.join(str(v) for v in ev.metadata.values() if isinstance(v, str))}".lower()
        missing = [t for t in salient_terms(question) if not _mentions(t, text)]
        if missing:
            return False, f"missing {', '.join(missing)}"
        cov = self.coverage(question, ev)
        sem = ev.metadata.get("rerank_score") if self.semantic_threshold is not None else None
        if cov >= self.min_coverage:
            return True, f"coverage {cov:.2f}"
        if sem is not None and sem >= self.semantic_threshold:
            return True, f"semantic relevance {sem:.2f}"
        return False, f"coverage {cov:.2f}"

    def assess(self, question: str, evidence: list[Evidence]) -> tuple[bool, str]:
        if not evidence:
            return False, "no evidence retrieved"
        reasons = []
        for ev in evidence:
            ok, why = self.check_item(question, ev)
            if ok:
                return True, f"{ev.evidence_id} {why}"
            reasons.append(why)
        return False, f"no single evidence item answers the question ({reasons[0]})"


def assess(question: str, evidence: list[Evidence], min_coverage: float = 0.55) -> tuple[bool, str]:
    """Back-compatible helper (uniform term weights)."""
    return AnswerabilityChecker(min_coverage=min_coverage).assess(question, evidence)
