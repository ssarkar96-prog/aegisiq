import pytest

from aegisiq.evidence.validator import validate_answer
from aegisiq.schemas import Evidence, EvidenceSource


def run(svc, q):
    e = svc.parser.parse(q)
    return svc.tools.analytics.run(e, q)


def test_player_stat(svc):
    a = run(svc, "How many runs did Virat Kohli score in 2016?")
    assert a.value == 973 and "973" in a.evidence_text


def test_leaderboard_and_qualification(svc):
    a = run(svc, "Who scored the most runs in IPL 2016?")
    assert a.value == "Virat Kohli" and a.statement.startswith("Virat Kohli")
    eco = run(svc, "best economy in 2022")
    assert "minimum 120 balls" in eco.statement


def test_champion_and_titles(svc):
    assert run(svc, "Who won IPL 2016?").value == "Sunrisers Hyderabad"
    assert "5 times" in run(svc, "How many titles has CSK won?").statement
    assert "share the record" in run(svc, "Who has won the most IPL titles?").statement


def test_team_record_and_head_to_head(svc, db):
    assert "10th of 10" in run(svc, "Where did MI finish in 2022?").statement
    h2h = run(svc, "How many times has KKR beaten MI?")
    assert h2h.value == db.scalar("SELECT COUNT(*) FROM matches WHERE winner='Kolkata Knight Riders' AND "
                                  "'Mumbai Indians' IN (team1, team2)")


def test_change(svc):
    a = run(svc, "Compare Kohli's runs in 2015 and 2016")
    assert a.value == 973 - 505 and "up" in a.statement


def test_no_data_is_explicit(svc):
    assert "did not play" in run(svc, "How did Thala do last season?").statement


@pytest.mark.parametrize("q", ["Who scored the most runs in IPL 2016?", "Highest team total ever",
                               "Bumrah economy in death overs in 2020", "How many titles has CSK won?",
                               "Compare Kohli's runs in 2015 and 2016", "Who has won the most IPL titles?"])
def test_every_statement_is_grounded_in_its_evidence(svc, q):
    a = run(svc, q)
    ev = [Evidence(evidence_id="E1", source=EvidenceSource.DATA, ref="x", title="SQL", text=a.evidence_text)]
    answer = " ".join(f"{p} [E1]." for p in a.statement.split(". ") if p)
    assert validate_answer(answer, ev).grounding_score == 1.0


def test_played_for_single_season(svc):
    r = svc.ask("Which team did Rohit Sharma play for in 2009?")
    assert "Deccan Chargers" in r.answer and r.validation.grounding_score == 1.0


def test_played_for_career_shows_gaps(svc):
    r = svc.ask("Which teams has Yuvraj Singh played for in his career?")
    assert "Punjab Kings (2008-2010, 2018" in r.answer and "Mumbai Indians" in r.answer


def test_two_part_question_answers_both_parts(svc):
    r = svc.ask("How many runs did Hitman score in 2009 and what team did he play for in that season")
    assert "362" in r.answer and "Deccan Chargers" in r.answer and r.validation.grounding_score == 1.0
