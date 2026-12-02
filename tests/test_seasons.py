"""Season pages: computed from the database, checked against well-known results."""
from aegisiq.analytics.seasons import season_detail, season_index


def test_index_lists_every_season_newest_first(svc):
    idx = season_index(svc.db)
    assert [s["season"] for s in idx] == sorted(svc.db.seasons(), reverse=True)
    assert all(not s["in_progress"] and s["champion"] for s in idx)


def test_2016_season(svc):
    d = season_detail(svc.db, 2016)
    assert (d["champion"], d["runner_up"]) == ("Sunrisers Hyderabad", "Royal Challengers Bengaluru")
    awards = {a["key"]: a for a in d["awards"]}
    assert awards["orange_cap"]["player"] == "Virat Kohli" and awards["orange_cap"]["value"] == "973 runs"
    assert awards["purple_cap"]["player"] == "Bhuvneshwar Kumar"
    assert awards["highest_score"]["value"] == "129 off 52 balls"
    assert "Player of the Tournament" in d["honours_note"]  # says it isn't in the data
    assert [m["label"] for m in d["matches"] if m["stage"] == "playoff"] == ["Qualifier 1", "Eliminator",
                                                                            "Qualifier 2", "Final"]
    assert d["matches"][0]["score1"] and d["matches"][0]["question"].startswith("What happened in the")


def test_old_playoff_format(svc):
    labels = [m["label"] for m in season_detail(svc.db, 2010)["matches"] if m["stage"] == "playoff"]
    assert labels == ["Semi-final 1", "Semi-final 2", "Third-place play-off", "Final"]


def test_unknown_season(svc):
    assert season_detail(svc.db, 1999) is None
