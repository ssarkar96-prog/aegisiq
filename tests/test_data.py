import pytest

from aegisiq.data.ipl_loader import parse_match, team, venue


def test_load_counts(db):
    assert db.scalar("SELECT COUNT(*) FROM matches") >= 1200
    assert db.scalar("SELECT COUNT(*) FROM deliveries") > 250_000
    assert db.seasons()[0] == 2008 and len(db.seasons()) >= 18


def test_super_overs_excluded(db):
    assert db.scalar("SELECT MAX(innings) FROM deliveries") == 2


@pytest.mark.parametrize("season,champion,runner_up", [
    (2008, "Rajasthan Royals", "Chennai Super Kings"),
    (2016, "Sunrisers Hyderabad", "Royal Challengers Bengaluru"),
    (2019, "Mumbai Indians", "Chennai Super Kings"),
    (2022, "Gujarat Titans", "Rajasthan Royals"),
    (2025, "Royal Challengers Bengaluru", "Punjab Kings"),
])
def test_champions_match_history(db, season, champion, runner_up):
    r = db.query("SELECT champion, runner_up FROM champions WHERE season=?", (season,))[0]
    assert (r["champion"], r["runner_up"]) == (champion, runner_up)


def test_known_records(db):
    assert db.scalar("SELECT SUM(runs) FROM batting WHERE batter='V Kohli' AND season=2016") == 973
    assert db.scalar("SELECT MAX(runs) FROM batting") == 175  # Gayle 2013
    assert db.scalar("SELECT MAX(runs) FROM team_innings WHERE season=2024") == 287  # SRH v RCB


def test_standings(db):
    mi = db.query("SELECT * FROM standings WHERE season=2022 AND team='Mumbai Indians'")[0]
    assert (mi["won"], mi["position"]) == (4, 10)
    assert db.scalar("SELECT team FROM standings WHERE season=2016 AND position=1") == "Gujarat Lions"


def test_names_are_normalised():
    assert team("Delhi Daredevils") == "Delhi Capitals"
    assert team("Kings XI Punjab") == "Punjab Kings"
    assert venue("M Chinnaswamy Stadium, Bangalore", "Bangalore") == venue("M Chinnaswamy Stadium, Bengaluru", "x")


def test_parse_match_minimal():
    text = ("version,1.9.0\ninfo,team,A\ninfo,team,B\ninfo,date,2020/01/01\ninfo,match_id,1\n"
            "ball,1,0.1,A,x,y,z,4,0,,,,,,\"\",\"\",0.1,,,,\nball,3,0.1,A,x,y,z,6,0,,,,,,\"\",\"\",0.1,,,,\n")
    info, balls, _ = parse_match(text)
    assert info["teams"] == ["A", "B"] and len(balls) == 1 and balls[0]["runs_bat"] == 4


@pytest.mark.parametrize("sql", ["DELETE FROM matches", "DROP TABLE batting", "SELECT 1; DROP TABLE matches",
                                 "PRAGMA table_info(matches)"])
def test_safe_select_blocks_writes(db, sql):
    with pytest.raises(ValueError):
        db.safe_select(sql)
