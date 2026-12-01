import pytest

from aegisiq.agents.graph import QueryWorkflow
from aegisiq.agents.graph_compat import END, START, StateGraph
from aegisiq.data.database import Database
from aegisiq.schemas import Intent
from aegisiq.text import numbers


def test_data_question_matches_sql(svc, settings):
    r = svc.ask("What was total revenue for EMEA in Q3 2025?")
    expected = Database(settings.db_path).total("revenue", regions=["EMEA"], start="2025-07", end="2025-09")
    assert r.intent == Intent.DATA
    assert any(abs(n - expected) <= 1 for n in numbers(r.answer))
    assert r.validation.passed and r.evidence[0].source.value == "data"


def test_multi_region_comparison_groups_by_region(svc):
    r = svc.ask("Compare revenue for EMEA and APAC in 2025")
    assert "EMEA" in r.answer and "APAC" in r.answer and r.validation.passed


def test_document_question_cites_correct_doc(svc):
    r = svc.ask("What is Project Lantern?")
    assert r.intent == Intent.DOCUMENT and "Lantern" in r.answer
    assert r.validation.grounding_score == 1.0 and r.confidence == "high"


@pytest.mark.parametrize("question,causes", [
    ("Why did Cloud Suite revenue fall in EMEA in Q3 2025?", ["Stratus", "Brightline"]),
    ("Why were APAC marketing expenses so high in March 2025?", ["Lantern"]),
    ("What caused the jump in North America operations costs in September 2025?", ["Memphis"]),
    ("Why did FieldOps Mobile revenue drop in LATAM at the end of 2025?", ["real", "billing"]),
    ("Why did North America IT cloud spend spike in November 2024?", ["autoscaling"]),
])
def test_why_questions_trigger_grounded_investigation(svc, question, causes):
    r = svc.ask(question)
    assert r.intent == Intent.HYBRID and r.investigation is not None
    assert all(c.lower() in r.answer.lower() for c in causes)
    assert r.validation.grounding_score == 1.0
    assert r.investigation.hypotheses[0].status == "supported"


def test_investigation_demotes_red_herrings(svc):
    report = svc.investigate("exp-north-america-it-2024-11")
    statuses = {h.label: h.status for h in report.hypotheses}
    assert statuses["Cloud cost overrun / misconfiguration"] == "supported"
    assert statuses["Headcount expansion"] != "supported"
    assert report.breakdown and report.confidence == "high"


def test_why_question_without_anomaly_falls_back_to_hybrid_rag(svc):
    r = svc.ask("Why did DataVault revenue in APAC change in 2024?")
    assert r.investigation is None
    assert any(e.source.value == "data" for e in r.evidence)
    assert any("retrieve_hybrid" in t for t in r.trace)


@pytest.mark.parametrize("q", ["What is the capital of France?", "Who won the 2022 World Cup?"])
def test_out_of_scope_questions_abstain(svc, q):
    r = svc.ask(q)
    assert r.confidence == "low" and "don't have enough evidence" in r.answer


class HallucinatingLLM:
    """Stands in for an LLM: one grounded sentence plus one fabricated claim."""
    name = "llm"

    def answer(self, question, evidence):
        e = evidence[0]
        first = e.text.split(". ")[0].rstrip(".")
        return f"{first} [{e.evidence_id}]. The board also approved a USD 99 million acquisition [{e.evidence_id}]."


def test_repair_strips_hallucinated_claims(svc, settings):
    wf = QueryWorkflow(svc.tools, svc.detector, svc.investigator, HallucinatingLLM(), settings)
    r = wf.run("What happened at the Memphis fulfilment center?")
    assert "99 million" not in r.answer
    assert any(t.startswith("repair") for t in r.trace)
    assert r.validation.grounding_score == 1.0


def test_graph_compat_conditional_loop():
    g = StateGraph(dict)
    g.add_node("inc", lambda s: {"n": s["n"] + 1})
    g.add_edge(START, "inc")
    g.add_conditional_edges("inc", lambda s: "again" if s["n"] < 3 else "stop", {"again": "inc", "stop": END})
    assert g.compile().invoke({"n": 0})["n"] == 3
