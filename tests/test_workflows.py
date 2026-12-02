import pytest

from aegisiq.agents.graph import QueryWorkflow
from aegisiq.agents.graph_compat import END, START, StateGraph
from aegisiq.schemas import Intent


def test_data_question(svc):
    r = svc.ask("How many runs did Virat Kohli score in 2016?")
    assert r.intent == Intent.DATA and "973" in r.answer and r.validation.grounding_score == 1.0


def test_final_lookup(svc):
    r = svc.ask("What happened in the 2019 final?")
    assert r.answer.startswith("Mumbai Indians beat Chennai Super Kings by 1 run")
    assert svc.ask("Who was the man of the match in the 2019 decider?").answer.count("Jasprit Bumrah") >= 1


def test_profile_question(svc):
    r = svc.ask("Tell me about Jasprit Bumrah")
    assert not r.abstained and "Mumbai Indians" in r.answer


@pytest.mark.parametrize("q", ["What is the capital of France?", "Who is the captain of CSK?",
                               "Which team will win IPL 2027?", "How many runs did Don Bradman score?"])
def test_out_of_scope_questions_are_refused(svc, q):
    assert svc.ask(q).abstained


class HallucinatingLLM:
    name = "llm"

    def answer(self, question, evidence):
        e = evidence[0]
        first = e.text.split(". ")[0].rstrip(".")
        return f"{first} [{e.evidence_id}]. Chennai Super Kings won by 99 runs [{e.evidence_id}]."


def test_repair_strips_hallucinations(svc, settings):
    wf = QueryWorkflow(svc.tools, svc.detector, svc.investigator, HallucinatingLLM(), settings, parser=svc.parser,
                       answerability=svc.workflow.answerability, validator=svc.validator)
    r = wf.run("Tell me about Lasith Malinga")
    assert "99 runs" not in r.answer and any(t.startswith("repair") for t in r.trace)


def test_graph_compat_loop():
    g = StateGraph(dict)
    g.add_node("inc", lambda s: {"n": s["n"] + 1})
    g.add_edge(START, "inc")
    g.add_conditional_edges("inc", lambda s: "again" if s["n"] < 3 else "stop", {"again": "inc", "stop": END})
    assert g.compile().invoke({"n": 0})["n"] == 3
