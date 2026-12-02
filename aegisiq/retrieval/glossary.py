"""Cricket glossary for query expansion.

Bridges everyday cricket phrasing and the wording of the generated documents
("man of the match" → "player of the match", "ton" → "hundred"). Extend per deployment with a
JSON file at ``AEGIS_GLOSSARY_PATH`` ({"phrase": ["expansion", ...]}).
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache

GLOSSARY: dict[str, list[str]] = {
    "man of the match": ["player of the match"], "motm": ["player of the match"], "potm": ["player of the match"],
    "mom": ["player of the match"], "orange cap": ["most runs"], "purple cap": ["most wickets"],
    "ton": ["hundred"], "tons": ["hundreds"], "century": ["hundred"], "centuries": ["hundreds"],
    "half century": ["fifty"], "half-century": ["fifty"], "maximums": ["sixes"], "scalps": ["wickets"],
    "title": ["won IPL", "final"], "trophy": ["won IPL", "final"], "champions": ["won IPL", "final"],
    "won the cup": ["won IPL"], "runner up": ["final"], "runners-up": ["final"], "decider": ["final"],
    "chased": ["replied with"], "chasing": ["replied with"], "set a target": ["batted first"],
    "ground": ["stadium"], "venue": ["stadium"], "skipper": ["captain"], "table": ["finished", "league stage"],
    "standings": ["finished", "league stage"], "points table": ["finished", "league stage"],
    "qualified": ["playoffs"], "knocked out": ["playoffs"], "last place": ["finished last"],
    "bottom": ["finished last"], "top of the table": ["league stage winner"], "best figures": ["best bowling"],
    "economical": ["economy"], "death": ["death overs"], "powerplay": ["powerplay"], "debut": ["played"],
    "career": ["player profile", "matches between"], "biggest total": ["highest team total"],
    "highest total": ["highest team total"], "toss": ["won the toss"], "super over": ["Super Over"],
}


@lru_cache(maxsize=1)
def load_glossary() -> dict[str, list[str]]:
    g = dict(GLOSSARY)
    path = os.environ.get("AEGIS_GLOSSARY_PATH")
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            g.update({k.lower(): v for k, v in json.load(f).items()})
    return g


def expansions(text: str) -> list[str]:
    """Glossary expansions for phrases found in ``text`` (longest phrases first)."""
    lowered = text.lower()
    out: list[str] = []
    for phrase in sorted(load_glossary(), key=len, reverse=True):
        if re.search(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", lowered):
            out.extend(load_glossary()[phrase])
    return out


def expand_query(text: str) -> str:
    extra = expansions(text)
    return f"{text} {' '.join(extra)}" if extra else text
