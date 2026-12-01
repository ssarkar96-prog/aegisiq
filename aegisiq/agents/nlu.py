"""Query understanding: typo correction, entity resolution, period parsing (absolute, ranges and
relative), analytical-operation detection and intent classification.

Relative dates ("last quarter", "YTD", "past 6 months", "last year") are anchored to a
*reference month* — by default the latest month present in the data, treated as "now".

The rule-based ``QueryParser`` is the default and needs no model. ``LLMQueryParser`` (optional)
asks a LangChain chat model for the same ``QueryEntities`` structure and falls back to the rules.
"""

from __future__ import annotations

import difflib
import logging
import re

from aegisiq.data.catalog import (CASE_SENSITIVE_ALIASES, DEPARTMENT_ALIASES, DEPARTMENTS, METRIC_SYNONYMS,
                                  PRODUCT_ALIASES, PRODUCTS, REGION_ALIASES, REGIONS)
from aegisiq.schemas import Intent, QueryEntities
from aegisiq.text import STOPWORDS

log = logging.getLogger(__name__)

MONTH_NAMES = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
               "november", "december"]
MONTHS = {m: i + 1 for i, m in enumerate(MONTH_NAMES)}
MONTHS.update({m[:3]: i + 1 for i, m in enumerate(MONTH_NAMES)})
MONTHS["sept"] = 9
_MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
SEASONS = {"spring": (3, 5), "summer": (6, 8), "autumn": (9, 11), "fall": (9, 11)}

WHY = re.compile(r"\b(why|explain|what caused|what drove|root cause|investigate|reason for|reasons for|"
                 r"what explains|what'?s behind|what is behind|cause of)\b", re.I)
CHANGE = re.compile(r"\b(drop(ped)?|fall|fell|falling|declin\w*|spike[sd]?|jump(ed)?|surge[sd]?|plunge[sd]?|dip(ped)?|"
                    r"unusual|odd|strange|anomal\w*|problem|issue|slump\w*|tank(ed)?)\b", re.I)
EVENT_OPENERS = re.compile(r"^\s*(did|was|were|is|has|have|something|anything)\b|\bwhat happened\b", re.I)
DATA_VERB = re.compile(r"\b(how much|how many|what (was|were|is|are) (the |our )?(total|gross|net|overall)?|"
                       r"total|sum|show me|compare|list|what did \S+(?: \S+)? (spend|sell|earn|make|generate|bring in))\b",
                       re.I)
WH_START = re.compile(r"^\s*(what|which|who|when|where|why|how|did|does|do|is|are|was|were|can|could|should)\b", re.I)
GROUP_WORDS = {"region": "region", "regions": "region", "product": "product", "products": "product",
               "product line": "product", "product lines": "product", "department": "department",
               "departments": "department", "team": "department", "teams": "department"}

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9&\-']*")


def _ym(y: int, m: int) -> str:
    while m <= 0:
        y, m = y - 1, m + 12
    while m > 12:
        y, m = y + 1, m - 12
    return f"{y}-{m:02d}"


def _alias_table() -> list[tuple[str, str, str]]:
    """(alias, canonical, kind) sorted longest-first so multi-word aliases win."""
    rows = []
    for kind, canon, aliases in (("region", REGIONS, REGION_ALIASES), ("product", PRODUCTS, PRODUCT_ALIASES),
                                 ("department", DEPARTMENTS, DEPARTMENT_ALIASES)):
        for c in canon:
            if c != "IT":
                rows.append((c.lower(), c, kind))
        for a, c in aliases.items():
            if a != "it":
                rows.append((a, c, kind))
    return sorted(set(rows), key=lambda r: -len(r[0]))


ALIASES = _alias_table()
CORRECTION_TARGETS = sorted({w for a, _, _ in ALIASES for w in a.split() if len(w) >= 4}
                            | {w for syns in METRIC_SYNONYMS.values() for s in syns for w in s.split() if len(w) >= 4}
                            | {"quarter", "year-over-year", "percentage", "highest", "lowest", "region", "product",
                               "department", "months"})


class QueryParser:
    def __init__(self, vocabulary: set[str] | None = None, reference_month: str = "2025-12"):
        self.vocab = {w.lower() for w in (vocabulary or set())}
        self.ref = reference_month

    # ------------------------------------------------------------------ typo correction
    def correct(self, question: str) -> tuple[str, dict[str, str]]:
        fixes: dict[str, str] = {}

        def fix(m: re.Match) -> str:
            w = m.group(0)
            lw = w.lower()
            if (len(lw) < 5 or "'" in lw or lw in STOPWORDS or lw in self.vocab or lw in CORRECTION_TARGETS
                    or lw.rstrip("s") in CORRECTION_TARGETS or lw in MONTHS):
                return w
            match = difflib.get_close_matches(lw, CORRECTION_TARGETS, n=1, cutoff=0.84)
            if not match:
                return w
            fixes[w] = match[0]
            return match[0] if w.islower() else match[0].title()

        return _WORD.sub(fix, question), fixes

    # ------------------------------------------------------------------ entities
    def entities(self, q: str) -> tuple[dict[str, list[str]], set[str]]:
        found: dict[str, list[str]] = {"region": [], "product": [], "department": []}
        covered: set[str] = set()
        lowered = q.lower()
        taken = [False] * len(lowered)
        for alias, canon, kind in ALIASES:
            for m in re.finditer(rf"(?<![\w&]){re.escape(alias)}(?![\w&])", lowered):
                if any(taken[m.start():m.end()]):
                    continue
                if kind == "department" and canon == "Sales" and alias == "sales":
                    continue  # bare "sales" is revenue language; see metric()
                for i in range(m.start(), m.end()):
                    taken[i] = True
                if canon not in found[kind]:
                    found[kind].append(canon)
                covered.update(alias.split())
        for alias, canon in CASE_SENSITIVE_ALIASES.items():
            if re.search(rf"(?<![\w&]){alias}(?![\w&])", q):
                kind = "department" if canon in DEPARTMENTS else "region"
                if canon not in found[kind]:
                    found[kind].append(canon)
                covered.add(alias.lower())
        # "Sales" as a department only in spend context
        if re.search(r"\b(sales (team|department|dept|org\w*|expenses?|costs?|spend\w*)|spen[dt]\w* on sales)\b",
                     lowered):
            if "Sales" not in found["department"]:
                found["department"].append("Sales")
            covered.add("sales")
        return found, covered

    @staticmethod
    def metric(q: str) -> str | None:
        lowered = q.lower()
        if re.search(r"\bgross margin\b|\bmargins?\b", lowered):
            return "gross_margin"
        if re.search(r"\bunits?\b|\bshipped\b|\bship\b", lowered):
            return "units"
        spend_ctx = re.search(r"\b(sales (team|department|dept|expenses?|costs?)|spen[dt]\w* on sales)\b", lowered)
        weak = {"make", "made", "earn", "earned"}
        hits: dict[str, int] = {}
        strong: set[str] = set()
        for metric, words in METRIC_SYNONYMS.items():
            for w in words:
                if metric == "revenue" and w == "sales" and spend_ctx:
                    continue
                m = re.search(rf"\b{re.escape(w)}\b", lowered)
                if m:
                    hits[metric] = min(hits.get(metric, 10 ** 9), m.start())
                    if w not in weak:
                        strong.add(metric)
        if not hits:
            return None
        if strong:  # "make"/"made" are weak revenue cues; explicit words win
            hits = {k: v for k, v in hits.items() if k in strong}
        return min(hits, key=hits.get)

    # ------------------------------------------------------------------ periods
    def periods(self, q: str) -> list[tuple[str, str]]:
        t = q.lower()
        ref_y, ref_m = int(self.ref[:4]), int(self.ref[5:])
        last_complete_year = ref_y if ref_m == 12 else ref_y - 1
        spans: list[tuple[int, int, tuple[str, str]]] = []

        def add(m: re.Match, period: tuple[str, str]):
            if not any(m.start() < e and s < m.end() for s, e, _ in spans):
                spans.append((m.start(), m.end(), period))

        rx = re.compile
        # explicit ranges first
        for m in rx(rf"\b(?:between|from)?\s*({_MONTH_RE})\.?\s+(?:and|to|through|until|-)\s+({_MONTH_RE})\.?\s+(20\d{{2}})\b").finditer(t):
            add(m, (_ym(int(m.group(3)), MONTHS[m.group(1)]), _ym(int(m.group(3)), MONTHS[m.group(2)])))
        for m in rx(r"\bq([1-4])\s*(?:of\s*)?(?:fy)?\s*(20\d{2})\b").finditer(t):
            q_, y = int(m.group(1)), int(m.group(2))
            add(m, (_ym(y, 3 * q_ - 2), _ym(y, 3 * q_)))
        for m in rx(r"\b(?:h([12])|(first|second) half(?: of)?)\s*(20\d{2})\b").finditer(t):
            y = int(m.group(3))
            half = 1 if (m.group(1) == "1" or m.group(2) == "first") else 2
            add(m, (_ym(y, 1), _ym(y, 6)) if half == 1 else (_ym(y, 7), _ym(y, 12)))
        for m in rx(r"\b(20\d{2})-(0[1-9]|1[0-2])\b").finditer(t):
            add(m, (f"{m.group(1)}-{m.group(2)}",) * 2)
        for m in rx(rf"\b({_MONTH_RE})\.?\s+(20\d{{2}})\b").finditer(t):
            add(m, (_ym(int(m.group(2)), MONTHS[m.group(1)]),) * 2)
        for m in rx(r"\b(spring|summer|autumn|fall)\s+(?:of\s+)?(20\d{2})\b").finditer(t):
            a, b = SEASONS[m.group(1)]
            add(m, (_ym(int(m.group(2)), a), _ym(int(m.group(2)), b)))
        for m in rx(r"\b(?:the )?(end|close|late|early|start|beginning|mid)(?: of|-)?\s*(20\d{2}|last year|this year)\b").finditer(t):
            y = int(m.group(2)) if m.group(2)[0].isdigit() else (last_complete_year if "last" in m.group(2) else ref_y)
            a, b = {"end": (10, 12), "close": (10, 12), "late": (10, 12), "early": (1, 3), "start": (1, 3),
                    "beginning": (1, 3), "mid": (5, 8)}[m.group(1)]
            add(m, (_ym(y, a), _ym(y, b)))
        # relative expressions anchored on the reference month
        for m in rx(r"\b(?:last|previous|prior) quarter\b").finditer(t):
            q_end = ref_m - ref_m % 3 if ref_m % 3 else ref_m  # last *complete* quarter
            add(m, (_ym(ref_y, q_end - 2), _ym(ref_y, q_end)))
        for m in rx(r"\b(?:this|current) quarter\b").finditer(t):
            q_start = ((ref_m - 1) // 3) * 3 + 1
            add(m, (_ym(ref_y, q_start), self.ref))
        for m in rx(r"\b(?:ytd|year[- ]to[- ]date|so far this year)\b").finditer(t):
            add(m, (_ym(ref_y, 1), self.ref))
        for m in rx(r"\b(?:past|last|previous|trailing)\s+(\d{1,2}|three|six|twelve)\s+months\b").finditer(t):
            n = {"three": 3, "six": 6, "twelve": 12}.get(m.group(1)) or int(m.group(1))
            add(m, (_ym(ref_y, ref_m - n + 1), self.ref))
        for m in rx(r"\blast month\b").finditer(t):
            add(m, (self.ref, self.ref))
        for m in rx(r"\blast year\b").finditer(t):
            add(m, (_ym(last_complete_year, 1), _ym(last_complete_year, 12)))
        for m in rx(r"\bthis year\b").finditer(t):
            add(m, (_ym(ref_y, 1), self.ref))
        for m in rx(r"\b(20\d{2})\b").finditer(t):
            add(m, (_ym(int(m.group(1)), 1), _ym(int(m.group(1)), 12)))
        return [p for _, _, p in sorted(spans)]

    # ------------------------------------------------------------------ operations
    @staticmethod
    def operation(q: str, n_periods: int) -> tuple[str, str | None, str]:
        t = q.lower()
        group = None
        gm = re.search(r"\b(which|what|rank|top|bottom|by)\s+(?:\d+\s+)?(regions?|products?|product lines?|departments?|teams?)\b", t) \
            or re.search(r"\b(rank)\s+(?:the\s+)?(regions?|products?|departments?|teams?)\b", t)
        if gm:
            group = GROUP_WORDS.get(gm.group(2))
        order = "asc" if re.search(r"\b(lowest|least|smallest|bottom|worst|weakest|fewest)\b", t) else "desc"
        if re.search(r"\bgross margin (percentage|percent|%|rate|ratio)\b|\bmargin %|\bmargin percentage\b", t):
            return "margin_pct", None, order
        if re.search(r"\b(share|percentage|percent|proportion|portion|fraction) of\b", t):
            return "share", None, order
        if re.search(r"\byear[- ]over[- ]year\b|\byoy\b|\bsame (period|quarter|month) last year\b", t):
            return "yoy", None, order
        if group and n_periods >= 2 and re.search(r"\b(grew|growth|grow|increase\w*|declin\w*|change\w*)\b", t):
            return "growth_rank", group, order
        if group and re.search(r"\b(highest|most|largest|biggest|top|lowest|least|smallest|bottom|best|worst|rank\w*)\b", t):
            return "rank", group, order
        if n_periods >= 2 and re.search(r"\b(change\w*|grow\w*|growth|increase\w*|decrease\w*|differ\w*|compare\w*|"
                                        r"vs\.?|versus|from)\b", t):
            return "change", None, order
        return "total", None, order

    # ------------------------------------------------------------------ main
    def parse(self, question: str) -> QueryEntities:
        corrected, fixes = self.correct(question)
        found, covered = self.entities(corrected)
        periods = self.periods(corrected)
        op, rank_by, order = self.operation(corrected, len(periods))
        metric = self.metric(corrected)
        if op in ("margin_pct",):
            metric = "gross_margin"

        unknown, doc_terms = self._named_terms(corrected, covered)
        # unresolved spend/revenue subject, e.g. "spend on office plants"
        m = re.search(r"\bspen[dt]\w* on ([a-z][a-z &\-]+?)(?=\s+(?:in|during|for|over|last|this|since)\b|[?.!]|$)",
                      corrected.lower())
        phrase = m.group(1).strip() if m else ""
        if m and phrase.upper() not in CASE_SENSITIVE_ALIASES and not any(
                phrase == a or phrase.startswith(a + " ") for a, _, _ in ALIASES):
            unknown.append(phrase)

        start, end = periods[0] if periods else (None, None)
        if op in ("change", "growth_rank") and len(periods) >= 2:
            start, end = periods[-1]  # the later/target period is the headline period
        return QueryEntities(
            regions=found["region"], products=found["product"], departments=found["department"],
            start_month=start, end_month=end if start else None, metric=metric, operation=op, rank_by=rank_by,
            order=order, periods=[list(p) for p in periods], unknown_terms=unknown, doc_terms=doc_terms,
            corrections=fixes,
        )

    def _named_terms(self, q: str, covered: set[str]) -> tuple[list[str], list[str]]:
        """Capitalised, non-sentence-initial words that aren't catalog entities, split into terms the
        corpus knows (document-only names such as "Memphis") and terms nobody knows ("Antarctica")."""
        unknown, doc_terms = [], []
        words = _WORD.findall(q)
        generic = {"q1", "q2", "q3", "q4", "h1", "h2", "usd", "fy", "ytd", "helix", "dynamics", "i"}
        for i, w in enumerate(words):
            w = w.rstrip("'").removesuffix("'s")
            lw = w.lower()
            if i == 0 or lw in STOPWORDS or lw in generic or lw in MONTHS or lw in covered or w in CASE_SENSITIVE_ALIASES:
                continue
            if not (w[0].isupper() or any(c.isupper() for c in w[1:])):
                continue
            (doc_terms if lw in self.vocab else unknown).append(w)
        return unknown, doc_terms

    def classify(self, question: str, e: QueryEntities) -> Intent:
        has_scope = bool(e.metric or e.regions or e.products or e.departments)
        if has_scope and (WHY.search(question) or (CHANGE.search(question) and EVENT_OPENERS.search(question))):
            return Intent.HYBRID
        if e.operation != "total" and e.metric:
            return Intent.DATA
        if e.metric and not e.doc_terms and (DATA_VERB.search(question) or not WH_START.search(question)):
            return Intent.DATA
        return Intent.DOCUMENT


class LLMQueryParser(QueryParser):
    """Optional: ask an LLM for structured ``QueryEntities``; rule-based parse is the fallback and the
    rule-based entity/period resolution is kept when the LLM leaves fields empty."""

    def __init__(self, model_id: str, **kw):
        super().__init__(**kw)
        from langchain.chat_models import init_chat_model

        self.llm = init_chat_model(model_id, temperature=0).with_structured_output(QueryEntities)

    def parse(self, question: str) -> QueryEntities:
        base = super().parse(question)
        try:
            out: QueryEntities = self.llm.invoke(
                f"Extract query fields. Regions: {REGIONS}. Products: {PRODUCTS}. Departments: {DEPARTMENTS}. "
                f"Months are YYYY-MM; treat {self.ref} as the current month. Question: {question}")
            merged = base.model_copy(update={k: v for k, v in out.model_dump().items() if v not in (None, [], {})})
            return merged
        except Exception as exc:  # network, schema, provider errors
            log.warning("LLM parser failed (%s); using rules", exc)
            return base


# ---------------------------------------------------------------------- backwards-compatible helpers
_default = QueryParser()


def parse_period(text: str, reference_month: str = "2025-12") -> tuple[str | None, str | None]:
    ps = QueryParser(reference_month=reference_month).periods(text)
    return ps[0] if ps else (None, None)


def extract_entities(question: str) -> QueryEntities:
    return _default.parse(question)


def classify_intent(question: str, entities: QueryEntities) -> Intent:
    return _default.classify(question, entities)
