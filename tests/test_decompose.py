"""Multi-part questions: split, resolve 'he'/'they'/'that season', answer every part, merge."""
import pytest

from aegisiq.agents.decompose import Decomposer


@pytest.fixture(scope="module")
def d(svc):
    return Decomposer(svc.parser)


@pytest.mark.parametrize("q,parts", [
    ("How many runs did Hitman score in 2009 and what team did he play for in that season",
     ["How many runs did Hitman score in 2009", "what team did Rohit Sharma play for in IPL 2009"]),
    ("Jadeja's runs and wickets in 2021", ["Jadeja's runs in 2021", "Jadeja's wickets in 2021"]),
    ("Who took the most wickets and who scored the most runs in 2020?",
     ["Who took the most wickets in IPL 2020", "who scored the most runs in 2020?"]),
    ("Who won the 2016 final? Who was the orange cap that season?",
     ["Who won the 2016 final?", "Who was the orange cap in IPL 2016?"]),
])
def test_split(d, q, parts):
    assert d.split(q) == parts


@pytest.mark.parametrize("q", [
    "Compare Kohli runs in 2015 and 2016", "How many runs did Kohli score between 2016 and 2018?",
    "How did CSK and MI do in 2010?", "CSK vs MI head to head", "Kohli struggled in 2022. What changed?",
    "How many matches did Mumbai Indians win in 2022?", "Who scored the most runs in 2016",
])
def test_single_questions_stay_whole(d, q):
    assert d.split(q) == [q]


def test_every_part_is_answered(svc):
    r = svc.ask("What were Kohli's runs, average and strike rate in 2016?")
    assert all(x in r.answer for x in ("973", "81.08", "152.0"))
    assert [e.evidence_id for e in r.evidence] == ["E1", "E2", "E3"] and r.validation.grounding_score == 1.0


def test_they_refers_to_previous_answer(svc):
    r = svc.ask("Who finished last in IPL 2013 and how many games did they win?")
    assert "Delhi Capitals" in r.answer and "winning 3" in r.answer


def test_unanswerable_part_does_not_hide_the_rest(svc):
    r = svc.ask("Who is the captain of CSK and how many titles have they won?")
    assert not r.abstained and "captain" in r.answer and "5 times" in r.answer and r.confidence != "high"


def test_repeated_sentences_are_dropped(svc):
    r = svc.ask("Who won the 2019 final and by how much did they win the match?")
    assert r.answer.count("by 1 run") == 1


def test_who_question_does_not_inherit_the_previous_player(svc):
    r = svc.ask("What were Kohli's runs, average and strike rate in 2016, and who won the Orange Cap in 2017")
    assert all(x in r.answer for x in ("973", "81.08", "152.0"))
    assert "David Warner" in r.answer and "308 runs in IPL 2017" not in r.answer
