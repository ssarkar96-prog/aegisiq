"""Season pages: everything about one IPL season, straight from the database.

Used by ``/api/seasons`` and ``/api/seasons/{season}`` and the ``/seasons`` pages. Every number is
computed from the ball-by-ball data; awards that aren't in the data (the official Player of the
Tournament, Emerging Player...) are not shown.
"""
from __future__ import annotations

from collections import defaultdict

from aegisiq.data.database import Database
from aegisiq.data.ipl_docs import result_sentence
from aegisiq.data.names import display as dn

MIN_BALLS_SR = 150   # strike-rate award: batters who faced at least this many balls
MIN_BALLS_ECON = 180  # economy award: bowlers who bowled at least 30 overs


def _overs(balls: int) -> str:
    return f"{balls // 6}" + (f".{balls % 6}" if balls % 6 else "")


def _playoff_labels(n: int, season: int) -> list[str]:
    if season <= 2010:
        return {3: ["Semi-final 1", "Semi-final 2", "Final"],
                4: ["Semi-final 1", "Semi-final 2", "Third-place play-off", "Final"]}.get(n, ["Playoff"] * n)
    return ["Qualifier 1", "Eliminator", "Qualifier 2", "Final"][:n] if n <= 4 else ["Playoff"] * n


def season_index(db: Database) -> list[dict]:
    champs = {r["season"]: r for r in db.query("SELECT * FROM champions")}
    out = []
    for r in db.query("SELECT season, COUNT(*) matches, MIN(date) first, MAX(date) last FROM matches "
                      "GROUP BY season ORDER BY season DESC"):
        c = champs.get(r["season"])
        out.append({"season": r["season"], "matches": r["matches"], "first_date": r["first"], "last_date": r["last"],
                    "champion": c["champion"] if c else None, "runner_up": c["runner_up"] if c else None,
                    "in_progress": c is None})
    return out


def season_detail(db: Database, season: int) -> dict | None:
    matches = db.query("SELECT * FROM matches WHERE season=? ORDER BY date, match_id", (season,))
    if not matches:
        return None
    champ = db.query("SELECT * FROM champions WHERE season=?", (season,))
    champ = champ[0] if champ else None

    def team_of(player: str) -> str | None:
        r = db.query("SELECT team, COUNT(*) n FROM appearances WHERE player=? AND season=? GROUP BY team "
                     "ORDER BY n DESC LIMIT 1", (player, season))
        return r[0]["team"] if r else None

    # ---- scores and labels for every match
    inns = defaultdict(dict)
    for r in db.query("SELECT match_id, innings, team, runs, wickets, balls FROM team_innings WHERE season=?", (season,)):
        inns[r["match_id"]][r["team"]] = f"{r['runs']}/{r['wickets']} ({_overs(r['balls'])} ov)"
    playoffs = [m for m in matches if m["stage"] != "league"]
    labels = dict(zip((m["match_id"] for m in playoffs), _playoff_labels(len(playoffs), season)))
    rows = []
    for m in matches:
        label = labels.get(m["match_id"]) or (f"Match {m['match_number']}" if m["match_number"] else "League match")
        rows.append({
            "match_id": m["match_id"], "date": m["date"], "stage": "league" if m["stage"] == "league" else "playoff",
            "label": label, "team1": m["team1"], "team2": m["team2"],
            "score1": inns[m["match_id"]].get(m["team1"]), "score2": inns[m["match_id"]].get(m["team2"]),
            "winner": m["winner"], "result": result_sentence(m), "venue": m["venue"],
            "player_of_match": dn(m["player_of_match"]) if m["player_of_match"] else None,
            "question": f"What happened in the {m['team1']} v {m['team2']} match on {m['date']}?",
        })

    final = None
    if champ:
        fm = next(r for r in rows if r["match_id"] == champ["final_match_id"])
        final = {**fm, "champion": champ["champion"], "runner_up": champ["runner_up"]}

    # ---- awards (computed, with the qualification shown)
    def one(sql: str, params=()):
        r = db.query(sql, params)
        return r[0] if r else None

    orange = db.query("SELECT batter, SUM(runs) runs, COUNT(*) inns, SUM(balls) balls FROM batting WHERE season=? "
                      "GROUP BY batter ORDER BY runs DESC, balls LIMIT 5", (season,))
    purple = db.query("SELECT bowler, SUM(wickets) wkts, SUM(runs) runs, SUM(balls) balls FROM bowling WHERE season=? "
                      "GROUP BY bowler ORDER BY wkts DESC, runs * 1.0 / balls LIMIT 5", (season,))
    sixes = one("SELECT batter, SUM(sixes) n FROM batting WHERE season=? GROUP BY batter ORDER BY n DESC LIMIT 1", (season,))
    hs = one("SELECT batter, runs, balls, team, opponent, match_id FROM batting WHERE season=? ORDER BY runs DESC, balls "
             "LIMIT 1", (season,))
    bb = one("SELECT bowler, wickets, runs, opponent, match_id FROM bowling WHERE season=? ORDER BY wickets DESC, runs "
             "LIMIT 1", (season,))
    sr = one("SELECT batter, SUM(runs) runs, SUM(balls) balls, 100.0 * SUM(runs) / SUM(balls) sr FROM batting "
             "WHERE season=? GROUP BY batter HAVING SUM(balls) >= ? ORDER BY sr DESC LIMIT 1", (season, MIN_BALLS_SR))
    econ = one("SELECT bowler, SUM(runs) runs, SUM(balls) balls, 6.0 * SUM(runs) / SUM(balls) econ FROM bowling "
               "WHERE season=? GROUP BY bowler HAVING SUM(balls) >= ? ORDER BY econ LIMIT 1", (season, MIN_BALLS_ECON))
    pom = db.query("SELECT player_of_match p, COUNT(*) n FROM matches WHERE season=? AND player_of_match IS NOT NULL "
                   "GROUP BY p ORDER BY n DESC", (season,))
    top_pom = [r for r in pom if pom and r["n"] == pom[0]["n"]]
    hi_total = one("SELECT team, opponent, runs, wickets, balls FROM team_innings WHERE season=? ORDER BY runs DESC LIMIT 1",
                   (season,))

    awards = []
    if orange:
        o = orange[0]
        awards.append({"key": "orange_cap", "title": "Orange Cap", "note": "most runs",
                       "player": dn(o["batter"]), "team": team_of(o["batter"]), "value": f"{o['runs']} runs",
                       "detail": f"{o['inns']} innings, strike rate {100 * o['runs'] / o['balls']:.1f}"})
    if purple:
        p = purple[0]
        awards.append({"key": "purple_cap", "title": "Purple Cap", "note": "most wickets",
                       "player": dn(p["bowler"]), "team": team_of(p["bowler"]), "value": f"{p['wkts']} wickets",
                       "detail": f"economy {6 * p['runs'] / p['balls']:.2f}"})
    if top_pom:
        awards.append({"key": "most_pom", "title": "Most Player of the Match awards", "note": "match awards won",
                       "player": " and ".join(dn(r["p"]) for r in top_pom),
                       "team": team_of(top_pom[0]["p"]) if len(top_pom) == 1 else None,
                       "value": f"{top_pom[0]['n']} award{'s' if top_pom[0]['n'] != 1 else ''}",
                       "detail": ""})
    if sixes:
        awards.append({"key": "most_sixes", "title": "Most sixes", "note": "", "player": dn(sixes["batter"]),
                       "team": team_of(sixes["batter"]), "value": f"{sixes['n']} sixes", "detail": ""})
    if hs:
        awards.append({"key": "highest_score", "title": "Highest score", "note": "", "player": dn(hs["batter"]),
                       "team": hs["team"], "value": f"{hs['runs']} off {hs['balls']} balls",
                       "detail": f"against {hs['opponent']}"})
    if bb:
        awards.append({"key": "best_bowling", "title": "Best bowling", "note": "", "player": dn(bb["bowler"]),
                       "team": team_of(bb["bowler"]), "value": f"{bb['wickets']}/{bb['runs']}",
                       "detail": f"against {bb['opponent']}"})
    if sr:
        awards.append({"key": "best_strike_rate", "title": "Best strike rate", "note": f"at least {MIN_BALLS_SR} balls",
                       "player": dn(sr["batter"]), "team": team_of(sr["batter"]), "value": f"{sr['sr']:.1f}",
                       "detail": f"{sr['runs']} runs off {sr['balls']} balls"})
    if econ:
        awards.append({"key": "best_economy", "title": "Best economy", "note": f"at least {MIN_BALLS_ECON // 6} overs",
                       "player": dn(econ["bowler"]), "team": team_of(econ["bowler"]), "value": f"{econ['econ']:.2f}",
                       "detail": f"{_overs(econ['balls'])} overs"})

    table = db.query("SELECT position, team, played, won, lost, no_result, points, nrr FROM standings WHERE season=? "
                     "ORDER BY position", (season,))
    playoff_teams = {t for m in playoffs for t in (m["team1"], m["team2"])}
    for t in table:
        t["qualified"] = t["team"] in playoff_teams

    return {
        "season": season, "in_progress": champ is None, "matches_played": len(matches),
        "teams": len(table), "first_date": matches[0]["date"], "last_date": matches[-1]["date"],
        "champion": champ["champion"] if champ else None, "runner_up": champ["runner_up"] if champ else None,
        "final": final, "awards": awards,
        "honours_note": ("Awards are worked out from the match data. The official Player of the Tournament and "
                         "other awards decided by the organisers aren't in the data, so they aren't shown."),
        "leaders": {"runs": [{"player": dn(r["batter"]), "value": r["runs"]} for r in orange],
                    "wickets": [{"player": dn(r["bowler"]), "value": r["wkts"]} for r in purple]},
        "highest_total": ({"team": hi_total["team"], "opponent": hi_total["opponent"],
                           "score": f"{hi_total['runs']}/{hi_total['wickets']}"} if hi_total else None),
        "table": table, "matches": rows,
        "source": "Computed from Cricsheet ball-by-ball data",
    }
