import pytest

from aegisiq.agents.nlu import QueryParser
from aegisiq.analytics.queries import AnalyticsEngine
from aegisiq.data.database import Database
from aegisiq.evidence.validator import validate_answer
from aegisiq.schemas import Evidence, EvidenceSource
from aegisiq.text import numbers


@pytest.fixture(scope="module")
def engine(settings):
    return AnalyticsEngine(Database(settings.db_path))


P = QueryParser(reference_month="2025-12")


def _run(engine, q):
    return engine.run(P.parse(q))


def test_change(engine):
    db = engine.db
    a = _run(engine, "By what percentage did EMEA revenue change from Q2 2025 to Q3 2025?")
    old = db.total("revenue", regions=["EMEA"], start="2025-04", end="2025-06")
    new = db.total("revenue", regions=["EMEA"], start="2025-07", end="2025-09")
    assert a.value == pytest.approx(100 * (new - old) / old)


def test_rank_leads_with_winner(engine):
    a = _run(engine, "Rank departments by spend in APAC for 2025")
    assert a.statement.startswith(a.rows[0]["department"])
    assert [r["value"] for r in a.rows] == sorted((r["value"] for r in a.rows), reverse=True)


def test_share_and_margin_are_percentages(engine):
    share = _run(engine, "What share of 2025 revenue came from Cloud Suite?").value
    margin = _run(engine, "What was the gross margin percentage for DataVault in 2025?").value
    assert 0 < share < 100 and 0 < margin < 100


@pytest.mark.parametrize("q", [
    "What was year-over-year revenue growth for APAC in Q3 2025?",
    "Which region grew revenue the most from 2024 to 2025?",
    "Which product had the lowest revenue in LATAM in Q4 2025?",
    "What share of 2025 revenue came from Cloud Suite?",
])
def test_statements_are_grounded_in_their_evidence(engine, q):
    a = _run(engine, q)
    ev = [Evidence(evidence_id="E1", source=EvidenceSource.DATA, ref="x", title="SQL", text=a.evidence_text)]
    answer = " ".join(f"{p} [E1]." for p in a.statement.split(". "))
    assert validate_answer(answer, ev).grounding_score == 1.0
    assert numbers(a.statement)


def test_service_abstains_on_unknown_entities(svc):
    r = svc.ask("What was revenue in Antarctica in 2025?")
    assert r.abstained and "Antarctica" in r.answer
