from aegisiq.evidence.answerability import assess, salient_terms
from aegisiq.evidence.validator import enforce_grounding, validate_answer
from aegisiq.schemas import Evidence, EvidenceSource

EV = [
    Evidence(evidence_id="E1", source=EvidenceSource.DOCUMENT, ref="D1#c0", title="Memphis flood",
             text="Flooding damaged the Memphis fulfilment center. Incremental costs are estimated at USD 1.4 million "
                  "in September 2025."),
    Evidence(evidence_id="E2", source=EvidenceSource.DATA, ref="sql:1", title="Expenses query",
             text="SQL result — total expenses for North America Operations, 2025-09 was USD 2,912,345."),
]


def test_grounded_claims_pass():
    r = validate_answer("Flooding damaged the Memphis fulfilment center [E1]. Total expenses for North America "
                        "Operations were USD 2,912,345 [E2].", EV)
    assert r.passed and r.grounding_score == 1.0


def test_uncited_claim_fails():
    r = validate_answer("Flooding damaged the Memphis fulfilment center.", EV)
    assert not r.passed and r.claims[0].reason == "no citation"


def test_unknown_citation_fails():
    assert "unknown citation" in validate_answer("Memphis flooding [E9].", EV).claims[0].reason


def test_hallucinated_number_fails():
    r = validate_answer("Incremental costs at the Memphis center were USD 3.9 million [E1].", EV)
    assert not r.claims[0].grounded and "numbers" in r.claims[0].reason


def test_numbers_are_unit_normalised():
    from aegisiq.text import numbers
    assert numbers("USD 1.4 million, 2,500 units, 35% in 2025-09 during 2024 [E3]") == [1_400_000, 2500, 35]


def test_unit_scaled_number_passes():
    r = validate_answer("Memphis incremental costs were USD 1,400,000 in September 2025 [E1].", EV)
    assert r.claims[0].grounded


def test_off_topic_claim_fails_lexical_support():
    r = validate_answer("The parental leave policy grants sixteen weeks to employees worldwide [E1].", EV)
    assert not r.claims[0].grounded and "lexical" in r.claims[0].reason


def test_enforce_grounding_strips_bad_claims():
    r = validate_answer("Flooding damaged the Memphis fulfilment center [E1]. Costs were USD 9 million [E1].", EV)
    assert enforce_grounding(r) == "Flooding damaged the Memphis fulfilment center [E1]."


def test_answerability():
    assert salient_terms("What happened at the Memphis fulfilment center?") == ["Memphis"]
    assert assess("What happened at the Memphis fulfilment center?", EV)[0]
    assert not assess("What is the capital of France?", EV)[0]
