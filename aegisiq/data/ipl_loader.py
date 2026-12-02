"""Load Cricsheet IPL data (original CSV format, one file per match, zipped) into SQLite.

Super overs (innings 3+) are excluded from statistics; a super-over winner is recorded as the
match winner. Team names are folded into the current franchise name (see ``catalog.TEAM_RENAMES``),
venues into canonical names (``catalog.VENUE_CANON``).
"""

from __future__ import annotations

import csv
import io
import logging
import zipfile
from collections import defaultdict
from pathlib import Path

from aegisiq.data.catalog import TEAM_RENAMES, VENUE_CANON
from aegisiq.data.database import Database

log = logging.getLogger(__name__)
NOT_BOWLER_WICKETS = {"run out", "retired hurt", "retired out", "obstructing the field", ""}
NOT_TEAM_WICKETS = {"retired hurt", ""}


def team(name: str) -> str:
    return TEAM_RENAMES.get(name, name)


def venue(name: str, city: str | None) -> str:
    base = name.split(",")[0].strip()
    if base in VENUE_CANON:
        return VENUE_CANON[base]
    if "," in name:
        return name
    return f"{name}, {city}" if city else name


def phase(over: int) -> str:
    return "powerplay" if over < 6 else ("death" if over >= 15 else "middle")


def _int(x: str | None) -> int:
    try:
        return int(x) if x not in (None, "") else 0
    except ValueError:
        return 0


def parse_match(text: str) -> tuple[dict, list[dict], list[tuple[str, str]]]:
    info: dict = {"teams": [], "dates": []}
    players: list[tuple[str, str]] = []
    balls: list[dict] = []
    for row in csv.reader(io.StringIO(text)):
        if not row:
            continue
        if row[0] == "info":
            key = row[1]
            if key == "team":
                info["teams"].append(row[2])
            elif key == "date":
                info["dates"].append(row[2].replace("/", "-"))
            elif key == "player":
                players.append((row[2], row[3]))
            elif key in ("target_overs", "target_runs"):
                info[key] = row[3] if len(row) > 3 else row[2]
            elif len(row) > 2 and key not in info:
                info[key] = row[2]
        elif row[0] == "ball":
            innings = _int(row[1])
            if innings > 2:  # super over
                continue
            over = int(float(row[2]))
            balls.append({
                "innings": innings, "over": over, "ball": row[2], "batting_team": row[3], "batter": row[4],
                "non_striker": row[5], "bowler": row[6], "runs_bat": _int(row[7]), "extras": _int(row[8]),
                "wides": _int(row[9]), "noballs": _int(row[10]), "byes": _int(row[11]), "legbyes": _int(row[12]),
                "wicket_kind": (row[14] or "").strip('"'), "player_out": (row[15] or "").strip('"'),
            })
    return info, balls, players


def load(zip_path: Path, db: Database) -> dict:
    db.create_schema()
    matches, deliveries, appearances = [], [], []
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv") and n.split("/")[-1].split(".")[0].isdigit()]
        for name in names:
            info, balls, players = parse_match(zf.read(name).decode("utf-8"))
            if info.get("event") and "Premier League" not in info["event"]:
                continue
            mid = int(info["match_id"]) if info.get("match_id") else int(name.split("/")[-1].split(".")[0])
            date = sorted(info["dates"])[0]
            season = int(date[:4])
            t1, t2 = (team(t) for t in info["teams"][:2])
            v = venue(info.get("venue", ""), info.get("city"))
            winner = team(info["winner"]) if info.get("winner") else None
            outcome = info.get("outcome")
            super_over = 0
            if outcome == "tie":
                super_over = 1
                if info.get("eliminator"):
                    winner = team(info["eliminator"])
            result = "no result" if outcome == "no result" else ("tie" if outcome == "tie" else "win")
            matches.append({
                "match_id": mid, "season": season, "date": date, "venue": v, "city": info.get("city"),
                "team1": t1, "team2": t2, "toss_winner": team(info.get("toss_winner", "")),
                "toss_decision": info.get("toss_decision"), "winner": winner, "result": result,
                "win_by_runs": _int(info.get("winner_runs")), "win_by_wickets": _int(info.get("winner_wickets")),
                "method": info.get("method"), "super_over": super_over,
                "player_of_match": info.get("player_of_match"), "stage": "league" if info.get("match_number") else "playoff",
                "match_number": _int(info.get("match_number")) or None,
            })
            for tm, p in players:
                appearances.append((mid, season, team(tm), p))
            for b in balls:
                bt = team(b["batting_team"])
                deliveries.append({
                    **b, "match_id": mid, "season": season, "phase": phase(b["over"]), "batting_team": bt,
                    "bowling_team": t2 if bt == t1 else t1,
                    "runs_total": b["runs_bat"] + b["extras"], "venue": v,
                })

    # finals = last playoff match of each season
    by_season: dict[int, list[dict]] = defaultdict(list)
    for m in matches:
        by_season[m["season"]].append(m)
    champions = []
    for season, ms in by_season.items():
        playoffs = [m for m in ms if m["stage"] == "playoff"]
        # a season is only decided once its whole playoff round is in the data (semis + final up to
        # 2010, Qualifier 1 / Eliminator / Qualifier 2 / Final since 2011); otherwise it's in progress
        if len(playoffs) >= (3 if season <= 2010 else 4):
            final = max(playoffs, key=lambda m: (m["date"], m["match_id"]))
            final["stage"] = "final"
            if final["winner"]:
                runner = final["team2"] if final["winner"] == final["team1"] else final["team1"]
                champions.append((season, final["winner"], runner, final["match_id"]))

    with db.connect() as c:
        cols = list(matches[0])
        c.executemany(f"INSERT OR REPLACE INTO matches ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                      [tuple(m[k] for k in cols) for m in matches])
        dcols = ["match_id", "season", "innings", "over", "ball", "phase", "batting_team", "bowling_team", "batter",
                 "non_striker", "bowler", "runs_bat", "extras", "wides", "noballs", "byes", "legbyes", "runs_total",
                 "wicket_kind", "player_out", "venue"]
        c.executemany(f"INSERT INTO deliveries ({','.join(dcols)}) VALUES ({','.join('?' * len(dcols))})",
                      [tuple(d[k] for k in dcols) for d in deliveries])
        c.executemany("INSERT INTO appearances VALUES (?,?,?,?)", appearances)
        c.executemany("INSERT OR REPLACE INTO champions VALUES (?,?,?,?)", champions)
        c.commit()
    _derive(db, deliveries, matches)
    return {"matches": len(matches), "deliveries": len(deliveries), "seasons": len(by_season)}


def _derive(db: Database, deliveries: list[dict], matches: list[dict]) -> None:
    mi = {m["match_id"]: m for m in matches}
    bat: dict[tuple, dict] = {}
    order: dict[tuple, list[str]] = defaultdict(list)
    bowl: dict[tuple, dict] = {}
    inn: dict[tuple, dict] = {}
    for d in deliveries:
        key = (d["match_id"], d["innings"])
        m = mi[d["match_id"]]
        for p in (d["batter"], d["non_striker"]):
            if p not in order[key]:
                order[key].append(p)
        b = bat.setdefault(key + (d["batter"],), {"runs": 0, "balls": 0, "fours": 0, "sixes": 0, "out": 0,
                                                    "team": d["batting_team"], "opp": d["bowling_team"]})
        b["runs"] += d["runs_bat"]
        if not d["wides"]:
            b["balls"] += 1
        b["fours"] += d["runs_bat"] == 4
        b["sixes"] += d["runs_bat"] == 6
        if d["player_out"] and d["wicket_kind"] not in NOT_TEAM_WICKETS:
            ob = bat.setdefault(key + (d["player_out"],), {"runs": 0, "balls": 0, "fours": 0, "sixes": 0, "out": 0,
                                                             "team": d["batting_team"], "opp": d["bowling_team"]})
            ob["out"] = 1
            if d["player_out"] not in order[key]:
                order[key].append(d["player_out"])
        w = bowl.setdefault(key + (d["bowler"],), {"balls": 0, "runs": 0, "wickets": 0, "dots": 0,
                                                     "team": d["bowling_team"], "opp": d["batting_team"]})
        legal = not d["wides"] and not d["noballs"]
        conceded = d["runs_bat"] + d["wides"] + d["noballs"]
        w["balls"] += legal
        w["runs"] += conceded
        w["dots"] += legal and conceded == 0 and not d["byes"] and not d["legbyes"]
        w["wickets"] += bool(d["player_out"]) and d["wicket_kind"] not in NOT_BOWLER_WICKETS
        t = inn.setdefault(key, {"team": d["batting_team"], "opp": d["bowling_team"], "runs": 0, "wickets": 0,
                                 "balls": 0, "pp_runs": 0, "pp_wickets": 0, "mid_runs": 0, "mid_wickets": 0,
                                 "death_runs": 0, "death_wickets": 0, "death_balls": 0})
        wk = bool(d["player_out"]) and d["wicket_kind"] not in NOT_TEAM_WICKETS
        t["runs"] += d["runs_total"]
        t["wickets"] += wk
        t["balls"] += legal
        ph = {"powerplay": "pp", "middle": "mid", "death": "death"}[d["phase"]]
        t[f"{ph}_runs"] += d["runs_total"]
        t[f"{ph}_wickets"] += wk
        if ph == "death":
            t["death_balls"] += legal

    with db.connect() as c:
        c.executemany("INSERT INTO batting VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", [
            (mid, mi[mid]["season"], i, v["team"], v["opp"], mi[mid]["venue"], p,
             order[(mid, i)].index(p) + 1 if p in order[(mid, i)] else 11,
             v["runs"], v["balls"], v["fours"], v["sixes"], v["out"])
            for (mid, i, p), v in bat.items()])
        c.executemany("INSERT INTO bowling VALUES (?,?,?,?,?,?,?,?,?,?,?)", [
            (mid, mi[mid]["season"], i, v["team"], v["opp"], mi[mid]["venue"], p, v["balls"], v["runs"], v["wickets"],
             v["dots"]) for (mid, i, p), v in bowl.items()])
        c.executemany("INSERT INTO team_innings VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [
            (mid, mi[mid]["season"], i, v["team"], v["opp"], mi[mid]["venue"], v["runs"], v["wickets"], v["balls"],
             v["pp_runs"], v["pp_wickets"], v["mid_runs"], v["mid_wickets"], v["death_runs"], v["death_wickets"],
             v["death_balls"], int(mi[mid]["winner"] == v["team"]))
            for (mid, i), v in inn.items()])
        c.commit()
    _standings(db)


def _standings(db: Database) -> None:
    """League tables: 2 points per win (super-over winners included), 1 per no result; NRR with
    all-out innings counted as the full quota of overs."""
    rows = db.query("""SELECT m.season, m.match_id, m.team1, m.team2, m.winner, m.result, ti.team, ti.runs, ti.wickets,
                              ti.balls, ti.innings
                       FROM matches m LEFT JOIN team_innings ti ON ti.match_id = m.match_id
                       WHERE m.stage = 'league'""")
    table: dict[tuple, dict] = {}
    seen: set[tuple] = set()
    for r in rows:
        for tm in (r["team1"], r["team2"]):
            s = table.setdefault((r["season"], tm), {"played": 0, "won": 0, "lost": 0, "nr": 0, "points": 0,
                                                     "rf": 0, "bf": 0, "ra": 0, "ba": 0})
            if (r["match_id"], tm) in seen:
                continue
            seen.add((r["match_id"], tm))
            s["played"] += 1
            if r["result"] == "no result" or not r["winner"]:
                s["nr"] += 1
                s["points"] += 1
            elif r["winner"] == tm:
                s["won"] += 1
                s["points"] += 2
            else:
                s["lost"] += 1
        if r["team"] is None or r["result"] == "no result":
            continue
        balls = 120 if r["wickets"] >= 10 else r["balls"]
        opp = r["team2"] if r["team"] == r["team1"] else r["team1"]
        table[(r["season"], r["team"])]["rf"] += r["runs"]
        table[(r["season"], r["team"])]["bf"] += balls
        table[(r["season"], opp)]["ra"] += r["runs"]
        table[(r["season"], opp)]["ba"] += balls
    out = []
    for season in sorted({k[0] for k in table}):
        teams = []
        for (s, tm), v in table.items():
            if s != season:
                continue
            nrr = (v["rf"] / (v["bf"] / 6) if v["bf"] else 0) - (v["ra"] / (v["ba"] / 6) if v["ba"] else 0)
            teams.append((tm, v, round(nrr, 3)))
        teams.sort(key=lambda x: (-x[1]["points"], -x[2]))
        for pos, (tm, v, nrr) in enumerate(teams, 1):
            out.append((season, tm, v["played"], v["won"], v["lost"], v["nr"], v["points"], nrr, pos))
    with db.connect() as c:
        c.executemany("INSERT INTO standings VALUES (?,?,?,?,?,?,?,?,?)", out)
        c.commit()
