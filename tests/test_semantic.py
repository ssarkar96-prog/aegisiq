import pytest

from aegisiq.config import Settings
from aegisiq.evidence.semantic import SemanticValidator, consistency
from aegisiq.schemas import Evidence, EvidenceSource

EV = [Evidence(evidence_id="E1", source=EvidenceSource.DOCUMENT, ref="d", title="Season",
               text="Mumbai Indians beat Chennai Super Kings by 1 run. Orange Cap: Virat Kohli with 973 runs. "
                    "Mumbai Indians did not qualify for the playoffs in IPL 2022. Economy fell from 8.1 to 7.2.")]


@pytest.mark.parametrize("claim,ok", [
    ("Mumbai Indians beat Chennai Super Kings by 1 run.", True),
    ("Chennai Super Kings beat Mumbai Indians by 1 run.", False),  # result reversed
    ("David Warner won the Orange Cap with 973 runs.", False),  # number belongs to Kohli
    ("Mumbai Indians qualified for the playoffs in IPL 2022.", False),  # negation
    ("Economy rose from 8.1 to 7.2.", False),  # direction
    ("Virat Kohli won the Orange Cap with 973 runs at Wankhede Stadium.", False),  # entity not in evidence
])
def test_consistency(claim, ok):
    assert (consistency(claim, EV) is None) is ok


class AlwaysNo:
    name = "fake-nli"

    def check(self, premise, hypothesis):
        return False, "NLI contradiction (0.99)"


def test_entailment_judge_is_consulted():
    r = SemanticValidator(Settings(), judge=AlwaysNo()).validate("Mumbai Indians beat Chennai Super Kings by 1 run [E1].", EV)
    assert not r.claims[0].grounded and "NLI" in r.claims[0].reason


def test_no_result_is_not_a_negation(svc):
    for q in ["CSK vs MI head to head", "RCB vs CSK head to head in 2011"]:
        assert svc.ask(q).validation.grounding_score == 1.0
