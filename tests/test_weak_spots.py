"""Fixes for known weak spots: relative season ranges, elliptical follow-ups, two-player questions, names."""
import pytest

from aegisiq.agents.decompose import Decomposer
from aegisiq.data.names import display


@pytest.mark.parametrize("q,span", [
    ("How many runs did Kohli score over the last three seasons?", (2024, 2026)),
    ("Bumrah wickets in the past two seasons", (2025, 2026)),
    ("Most runs in the last five IPL seasons", (2022, 2026)),
    ("Kohli runs last season", (2026, 2026)),
])
def test_relative_seasons(svc, q, span):
    e = svc.parser.parse(q)
    assert (e.start_season, e.end_season) == span


@pytest.mark.parametrize("q,parts", [
    ("How many wickets did Bumrah take in 2020? What about 2021?",
     ["How many wickets did Bumrah take in 2020?", "How many wickets did Bumrah take in IPL 2021?"]),
    ("Kohli runs in 2016, and what about de Villiers?", ["Kohli runs in 2016", "what about de Villiers in IPL 2016"]),
])
def test_elliptical_follow_ups(svc, q, parts):
    assert Decomposer(svc.parser).split(q)[0] == parts[0]


def test_follow_up_answers(svc):
    r = svc.ask("Kohli runs in 2016, and what about de Villiers?")
    assert "973" in r.answer and "AB de Villiers scored 687 runs in IPL 2016" in r.answer
    r = svc.ask("Where did CSK finish in 2010 and MI?")
    assert "Chennai Super Kings finished 3rd" in r.answer and "Mumbai Indians finished 1st" in r.answer


@pytest.mark.parametrize("q", ["Compare Kohli runs in 2015 and 2016", "How many runs did Kohli score between 2016 and 2018?",
                               "How did CSK and MI do in 2010?", "CSK and MI head to head", "Kohli and Rohit"])
def test_not_split(svc, q):
    assert Decomposer(svc.parser).split(q) == [q]


def test_batter_against_bowler_is_the_matchup_not_career_runs(svc):
    r = svc.ask("How many runs has Kohli scored against Bumrah?")
    assert "159 runs off 108 balls" in r.answer and "9336" not in r.answer


def test_two_players_never_answer_about_only_one(svc):
    r = svc.ask("Kohli and Rohit runs in 2016")
    assert "973" in r.answer and "489" in r.answer


def test_full_names_for_initials():
    assert display("BCJ Cutting") == "Ben Cutting" and display("MS Bisla") == "Manvinder Bisla"
    assert display("P Simran Singh") == "Prabhsimran Singh" and display("MS Dhoni") == "MS Dhoni"
