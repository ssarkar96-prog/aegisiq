import pytest

from aegisiq.config import Settings
from aegisiq.evidence.semantic import SemanticValidator, claim_entities, consistency
from aegisiq.schemas import Evidence, EvidenceSource

EV = [Evidence(evidence_id="E1", source=EvidenceSource.DOCUMENT, ref="d#c0", title="Treasury note",
               text="The Brazilian real depreciated 22% against the US dollar during September 2025. "
                    "Customer retention remained stable. The contract will not be renewed.")]


@pytest.mark.parametrize("claim,ok", [
    ("The Brazilian real depreciated 22% against the US dollar during September 2025.", True),
    ("The Brazilian real appreciated 22% against the US dollar during September 2025.", False),  # direction
    ("Customer retention fell sharply.", False),  # steady vs down
    ("The contract will be renewed.", False),  # polarity
    ("The Mexican peso depreciated 22% against the US dollar during September 2025.", False),  # entity
])
def test_consistency(claim, ok):
    assert (consistency(claim, EV) is None) is ok


def test_us_dollar_is_not_north_america():
    assert "US" in claim_entities("The real fell against the US dollar.")
    assert consistency("The Brazilian real depreciated 22% against the US dollar during September 2025.", EV) is None


def test_semantic_validator_marks_claims():
    v = SemanticValidator(Settings())
    r = v.validate("The Brazilian real depreciated 22% against the US dollar during September 2025 [E1]. "
                   "The Brazilian real appreciated 22% against the US dollar during September 2025 [E1].", EV)
    assert [c.grounded for c in r.claims] == [True, False]
    assert "direction" in r.claims[1].reason


class AlwaysNo:
    name = "fake-nli"

    def check(self, premise, hypothesis):
        return False, "NLI contradiction (0.99)"


def test_entailment_judge_is_consulted():
    r = SemanticValidator(Settings(), judge=AlwaysNo()).validate(
        "The Brazilian real depreciated 22% against the US dollar during September 2025 [E1].", EV)
    assert not r.claims[0].grounded and "NLI" in r.claims[0].reason
