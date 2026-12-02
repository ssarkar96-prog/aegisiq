import pytest

from aegisiq.schemas import Intent


@pytest.fixture(scope="module")
def p(svc):
    return svc.parser


@pytest.mark.parametrize("q,player", [
    ("Virat Kohli runs in 2016", "V Kohli"), ("Thala strike rate", "MS Dhoni"), ("Hitman sixes", "RG Sharma"),
    ("What did SKY score in 2023?", "SA Yadav"), ("Bumrah wickets", "JJ Bumrah"), ("V Kohli average", "V Kohli"),
    ("how many runs did kholi score in 2016", "V Kohli"),
    ("What was kholi's strike rate in 2016?", "V Kohli"), ("Kholi's runs in 2016", "V Kohli"),
    ("What was Bumrah's economy in 2020?", "JJ Bumrah"),
])
def test_player_resolution(p, q, player):
    assert p.parse(q).players == [player]


def test_ambiguous_surname_is_flagged(p):
    e = p.parse("How many wickets did Sharma take in 2015?")
    assert e.players and e.assumptions


def test_ordinary_words_are_not_players(p):
    assert p.parse("Who topped the points table in IPL 2016?").players == []
    assert p.parse("CSK vs MI head to head").players == []


def test_teams_and_venues(p):
    e = p.parse("CSK vs MI at Wankhede")
    assert e.teams == ["Chennai Super Kings", "Mumbai Indians"] and e.venues == ["Wankhede Stadium, Mumbai"]
    assert p.parse("Delhi Daredevils wins in 2012").teams == ["Delhi Capitals"]


@pytest.mark.parametrize("q,periods", [
    ("Kohli runs from 2016 to 2018", [[2016, 2018]]), ("Bumrah wickets since 2023", [[2023, 2026]]),
    ("Rajasthan wins last season", [[2026, 2026]]), ("Compare Kohli's runs in 2015 and 2016", [[2015, 2015], [2016, 2016]]),
])
def test_seasons(p, q, periods):
    assert p.parse(q).periods == periods


@pytest.mark.parametrize("q,op", [
    ("Who scored the most runs in IPL 2016?", "rank"), ("Who won IPL 2019?", "champion"),
    ("CSK vs MI head to head", "head_to_head"), ("Compare Kohli's runs in 2015 and 2016", "change"),
    ("Where did RCB finish in 2016?", "team_record"), ("Kohli strike rate in 2016", "stat"),
])
def test_operations(p, q, op):
    assert p.parse(q).operation == op


@pytest.mark.parametrize("q,intent", [
    ("Why did Mumbai Indians do so badly in 2022?", Intent.HYBRID), ("What went right for KKR in 2024?", Intent.HYBRID),
    ("Kohli struggled in 2022. What changed?", Intent.HYBRID), ("What happened in the 2019 final?", Intent.DOCUMENT),
    ("How many runs did Virat Kohli score in 2016?", Intent.DATA), ("Tell me about Lasith Malinga", Intent.DOCUMENT),
])
def test_intent(p, q, intent):
    assert p.classify(q, p.parse(q)) == intent


@pytest.mark.parametrize("q", ["Who is the captain of CSK?", "Which team will win IPL 2027?",
                               "How many runs did Don Bradman score?", "What is Virat Kohli's salary?"])
def test_out_of_scope_is_detected(p, q):
    assert p.parse(q).unknown_terms


@pytest.mark.parametrize("q,metric,with_team", [
    ("Which team did Rohit Sharma play for in 2009?", "played_for", True),
    ("Who did Yuvraj Singh play for in 2014?", "played_for", True),
    ("How many runs did Hitman score in 2009 and what team did he play for", "runs", True),
    ("How many matches did Kohli play in 2016?", "matches", False),
])
def test_played_for_parsing(p, q, metric, with_team):
    e = p.parse(q)
    assert (e.metric, e.with_team) == (metric, with_team) and p.classify(q, e) == Intent.DATA
