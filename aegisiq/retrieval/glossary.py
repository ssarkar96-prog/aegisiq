"""Domain glossary for query expansion.

Enterprises keep glossaries of acronyms and house terms ("WFH" → "remote work", "SSO" → "single
sign-on"). AegisIQ expands queries with it so lexical retrieval and the answerability check can
bridge vocabulary gaps. With a semantic embedder + cross-encoder reranker the glossary matters
less, but it remains useful for acronyms and internal jargon.

Extend it per deployment: add entries to ``GLOSSARY`` or point ``AEGIS_GLOSSARY_PATH`` at a JSON
file of the same shape ({"phrase": ["expansion", ...]}).
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache

GLOSSARY: dict[str, list[str]] = {
    # people & HR
    "staff": ["employees"], "workers": ["employees"], "people": ["employees"], "new hire": ["hire"],
    "parents": ["parental leave"], "maternity": ["parental leave"], "paternity": ["parental leave"],
    "work from home": ["remote work"], "wfh": ["remote work"], "home working": ["remote work"],
    "courses": ["learning stipend"], "training": ["learning stipend"], "education": ["learning stipend"],
    "yearly": ["annual"], "per year": ["annual"], "annually": ["annual"],
    "recommending": ["referral"], "recommend": ["referral"], "refer": ["referral"],
    "candidate": ["hire"], "break": ["sabbatical"], "time off": ["leave"], "leave of absence": ["sabbatical"],
    "long-tenured": ["tenure"], "seniority": ["tenure"],
    # travel & expenses
    "food": ["meal"], "meals": ["meal"], "per day": ["per diem", "daily"], "daily allowance": ["per diem"],
    "lodging": ["hotel"], "accommodation": ["hotel"], "nightly": ["per night"],
    "limit": ["capped", "cap"], "maximum": ["capped", "cap"], "ceiling": ["capped", "cap"],
    # commercial
    "rival": ["competitor", "competitive"], "competitor": ["competitive"], "undercut": ["price cuts", "pricing"],
    "price war": ["price cuts", "pricing"], "cheaper": ["price cuts"],
    "channel partner": ["reseller", "partner"], "distributor": ["reseller"], "lose": ["termination", "ended"],
    "lost": ["termination", "ended"], "deal": ["agreement", "contract value"], "big": ["value"],
    "supplier": ["vendor", "agreement"], "vendor": ["agreement"], "programme": ["program"],
    "sign off": ["approves", "approval"], "discounts": ["discount band"], "plans": ["planning"],
    "next year": ["planning guidance"],
    # finance & marketing
    "set aside": ["approved", "investment"], "budgeted": ["approved", "investment"],
    "allocated": ["approved", "investment"], "brand push": ["brand awareness campaign"],
    "marketing push": ["campaign"], "advertising": ["campaign", "media"], "extra": ["incremental"],
    "currency": ["exchange", "real", "dollar"], "fx": ["currency", "exchange"],
    # operations & incidents
    "natural disaster": ["flood", "flooding", "damaged"], "disaster": ["flood", "damaged"], "storm": ["flood"],
    "storage": ["warehousing"], "shipping": ["freight"], "fulfilment site": ["fulfilment center"],
    "fulfillment": ["fulfilment"], "down": ["outage", "unavailable"], "went down": ["outage"],
    "build server": ["build servers"],
    # IT & cloud
    "etl job": ["etl pipeline"], "data pipeline": ["etl pipeline"], "idle servers": ["idle compute nodes"],
    "servers": ["compute nodes"], "burned money": ["excess charges"], "cloud bills": ["cloud spend"],
    "runaway": ["runaway"], "controls": ["guardrails", "ceilings", "alerts"], "safeguards": ["guardrails"],
    "single sign-on": ["sso"], "sso": ["single sign-on"], "barcode scanning": ["barcode scanner"],
    "ai tools": ["ai assistants"], "draft": ["drafting"],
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
