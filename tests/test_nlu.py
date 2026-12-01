import pytest

from aegisiq.agents.nlu import classify_intent, extract_entities, parse_period
from aegisiq.schemas import Intent


@pytest.mark.parametrize("text,expected", [
    ("revenue in Q3 2025", ("2025-07", "2025-09")),
    ("spend in March 2025", ("2025-03", "2025-03")),
    ("H2 2024 results", ("2024-07", "2024-12")),
    ("first half of 2025", ("2025-01", "2025-06")),
    ("at the end of 2025", ("2025-10", "2025-12")),
    ("during 2024", ("2024-01", "2024-12")),
    ("in 2025-11", ("2025-11", "2025-11")),
    ("no period here", (None, None)),
])
def test_parse_period(text, expected):
    assert parse_period(text) == expected


def test_entities_and_aliases():
    e = extract_entities("How much did Asia Pacific spend on logistics in Q1 2025?")
    assert e.regions == ["APAC"] and e.departments == ["Operations"] and e.metric == "expenses"


def test_pronoun_it_is_not_the_it_department():
    assert extract_entities("Is it true that revenue fell?").departments == []
    assert extract_entities("Why did IT costs spike?").departments == ["IT"]


def test_cloud_spend_is_not_cloud_suite():
    e = extract_entities("Why did North America cloud spend spike in November 2024?")
    assert e.products == [] and e.departments == ["IT"]


@pytest.mark.parametrize("q,intent", [
    ("What was total revenue for EMEA in Q3 2025?", Intent.DATA),
    ("How much did APAC spend on Marketing in March 2025?", Intent.DATA),
    ("Why did Cloud Suite revenue fall in EMEA in Q3 2025?", Intent.HYBRID),
    ("What caused the jump in North America operations costs?", Intent.HYBRID),
    ("What is Project Lantern?", Intent.DOCUMENT),
    ("How long was the VPN gateway outage?", Intent.DOCUMENT),
])
def test_intent(q, intent):
    assert classify_intent(q, extract_entities(q)) == intent
