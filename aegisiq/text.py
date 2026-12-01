"""Small text utilities shared by retrieval, synthesis and validation."""

from __future__ import annotations

import re

STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have how i in into is it its
of on or our over per so such than that the their them then there these they this those through to
under up was we were what when where which while who why will with within would you your about after
all also any before both during each few more most other same some very just not no nor only own
again further once here out off down above below between until against s t don should now
""".split())

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9&\-\.]*[A-Za-z0-9]|[A-Za-z0-9]")
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(%?)(?:\s*(thousand|million|billion|bn|[kKmM])\b)?")
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9}
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"(])")


def tokenize(text: str) -> list[str]:
    return [t.lower().strip(".") for t in _TOKEN.findall(text)]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def stem(token: str) -> str:
    """Very light suffix stripping so 'declined'/'decline'/'declines' match."""
    for suf in ("ations", "ation", "ings", "ing", "edly", "ed", "es", "s", "ly"):
        if token.endswith(suf) and len(token) - len(suf) >= 4:
            return token[: -len(suf)]
    return token


def stems(text: str) -> set[str]:
    return {stem(t) for t in content_tokens(text)}


def numbers(text: str) -> list[float]:
    """Extract numeric values, applying unit words ("1.4 million" -> 1_400_000).

    Ignores 4-digit years, YYYY-MM month tokens and citation labels like [E3]."""
    out: list[float] = []
    cleaned = re.sub(r"\b(19|20)\d{2}-\d{2}(-\d{2})?\b", " ", text)
    cleaned = re.sub(r"\[E\d+\]", " ", cleaned)
    for m in _NUMBER.finditer(cleaned):
        whole, frac, _, unit = m.groups()
        raw = whole.replace(",", "")
        if len(raw) == 4 and not frac and 1990 <= int(raw) <= 2100:
            continue  # a year
        value = float(raw + ("." + frac if frac else ""))
        out.append(value * _SCALE[unit.lower()] if unit else value)
    return out


def split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if para:
            parts.extend(s.strip() for s in _SENT.split(para) if s.strip())
    return parts
