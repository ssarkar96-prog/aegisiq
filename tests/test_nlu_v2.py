import pytest

from aegisiq.agents.nlu import QueryParser
from aegisiq.schemas import Intent

P = QueryParser(vocabulary={"memphis", "stratus", "quantum", "etl"}, reference_month="2025-12")


@pytest.mark.parametrize("text,expected", [
    ("last quarter", [["2025-10", "2025-12"]]),
    ("year-to-date", [["2025-01", "2025-12"]]),
    ("over the past 6 months", [["2025-07", "2025-12"]]),
    ("late last year", [["2025-10", "2025-12"]]),
    ("between July and September 2025", [["2025-07", "2025-09"]]),
    ("autumn 2025", [["2025-09", "2025-11"]]),
    ("from Q2 2025 to Q3 2025", [["2025-04", "2025-06"], ["2025-07", "2025-09"]]),
    ("Nov 2024", [["2024-11", "2024-11"]]),
])
def test_relative_and_range_periods(text, expected):
    assert [list(p) for p in P.periods(text)] == expected


def test_reference_month_moves_relative_dates():
    assert QueryParser(reference_month="2025-05").periods("last quarter") == [("2025-01", "2025-03")]


def test_typo_correction():
    e = P.parse("Total EMEA revnue for Q2 2025?")
    assert e.metric == "revenue" and e.corrections == {"revnue": "revenue"}
    assert P.parse("How much revenue did Insight Analytcs make in 2024?").products == ["Insight Analytics"]


def test_synonyms_countries_and_case_sensitive_aliases():
    e = P.parse("How much did we sell in Brazil and Japan in 2025?")
    assert e.metric == "revenue" and set(e.regions) == {"LATAM", "APAC"}
    assert P.parse("What did the US spend on engineering in 2025?").departments == ["R&D"]
    assert P.parse("Which tools did we use?").regions == []  # lower-case "us"/"use" is not a region


@pytest.mark.parametrize("q,op,rank_by,order", [
    ("Which region had the highest revenue in 2025?", "rank", "region", "desc"),
    ("Which product had the lowest revenue in LATAM in Q4 2025?", "rank", "product", "asc"),
    ("What was year-over-year revenue growth for APAC in Q3 2025?", "yoy", None, "desc"),
    ("By what percentage did EMEA revenue change from Q2 2025 to Q3 2025?", "change", None, "desc"),
    ("What share of 2025 revenue came from Cloud Suite?", "share", None, "desc"),
    ("Which region grew revenue the most from 2024 to 2025?", "growth_rank", "region", "desc"),
    ("What was the gross margin percentage for DataVault in 2025?", "margin_pct", None, "desc"),
])
def test_operations(q, op, rank_by, order):
    e = P.parse(q)
    assert (e.operation, e.rank_by, e.order) == (op, rank_by, order)
    assert P.classify(q, e) == Intent.DATA


def test_unknown_and_document_terms():
    assert P.parse("What was revenue in Antarctica in 2025?").unknown_terms == ["Antarctica"]
    assert P.parse("What did we spend on office plants in 2025?").unknown_terms == ["office plants"]
    assert P.parse("How much did North America spend on IT in 2025?").unknown_terms == []
    e = P.parse("How much extra did the Memphis disruption cost in September 2025?")
    assert e.doc_terms == ["Memphis"] and P.classify("How much extra did the Memphis disruption cost?", e) == Intent.DOCUMENT


@pytest.mark.parametrize("q", [
    "Did Cloud Suite sales drop in Europe in the second half of 2025?",
    "What's behind the spike in APAC marketing costs in March 2025?",
    "Something unusual happened with IT spending in North America in Nov 2024",
])
def test_event_questions_without_why_are_hybrid(q):
    assert P.classify(q, P.parse(q)) == Intent.HYBRID
