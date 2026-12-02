"""Player-vs-player comparisons (no verdict) and nickname answers (cited to their own source)."""
import pytest

from aegisiq.schemas import Intent


@pytest.mark.parametrize("q,players", [
    ("Is Kohli a better batter than Rohit Sharma?", ["V Kohli", "RG Sharma"]),
    ("Compare Rohit and Kohli", ["RG Sharma", "V Kohli"]),
    ("Who scored more runs in 2016, Kohli or de Villiers?", ["V Kohli", "AB de Villiers"]),
    ("Kohli vs Bumrah", ["V Kohli", "JJ Bumrah"]),
])
def test_comparison_parsing_keeps_order(svc, q, players):
    e = svc.parser.parse(q)
    assert e.operation == "compare_players" and e.players == players and svc.parser.classify(q, e) == Intent.DATA


def test_better_question_gives_stats_not_a_verdict(svc):
    r = svc.ask("Is Kohli a better batter than Rohit Sharma?")
    assert "Runs: Virat Kohli" in r.answer and "not a verdict" in r.answer
    assert r.validation.grounding_score == 1.0 and r.evidence[0].title == "Player comparison"


def test_batter_vs_bowler_uses_roles_and_matchup(svc):
    r = svc.ask("Kohli vs Bumrah")
    assert "Virat Kohli batting" in r.answer and "Jasprit Bumrah bowling" in r.answer
    assert "batted against Jasprit Bumrah's bowling" in r.answer and r.validation.grounding_score == 1.0


def test_single_stat_leads(svc):
    r = svc.ask("Who scored more runs in 2016, Kohli or de Villiers?")
    assert r.answer.startswith("On runs, Virat Kohli is ahead in IPL 2016") and "973" in r.answer


def test_surname_ending_in_s(svc):
    assert svc.parser.parse("de Villiers strike rate in 2016").players == ["AB de Villiers"]


@pytest.mark.parametrize("q,expect", [
    ("what's the nickname of Kohli?", "Virat Kohli is known as King Kohli and Chiku"),
    ("Who is Thala?", "Thala is a nickname of MS Dhoni"),
    ("What is MS Dhoni known as?", "Captain Cool"),
])
def test_nicknames(svc, q, expect):
    r = svc.ask(q)
    assert expect in r.answer and r.validation.grounding_score == 1.0
    assert r.evidence[0].metadata["kind"] == "nicknames"


def test_player_without_a_listed_nickname_is_not_invented(svc):
    r = svc.ask("What is Shikhar Dhawan's nickname?")
    assert "Gabbar" in r.answer
    r = svc.ask("What is Ishan Kishan's nickname?")
    assert r.abstained


def test_who_is_a_real_name_is_not_a_nickname_question(svc):
    assert svc.parser.parse("Who is Virat Kohli?").operation != "nickname"
