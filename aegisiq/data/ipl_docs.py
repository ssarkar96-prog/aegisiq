"""Generate factual IPL documents from the database for retrieval (RAG).

Every sentence is computed from Cricsheet data, so documents can be cited as evidence:
  * match reports        one per match (result, toss, scorecard highlights, phase splits)
  * season reviews       champion, final, table, Orange/Purple Cap, records
  * team-season reviews  finish, record, top performers, batting/bowling profile
  * player profiles      career numbers for regular players
  * about                coverage and definitions
"""

from __future__ import annotations

from collections import defaultdict

from aegisiq.data.catalog import DATA_SOURCE, TEAM_SHORT
from aegisiq.data.database import Database
from aegisiq.data.names import display as dn
from aegisiq.schemas import Document


def overs(balls: int) -> str:
    return f"{balls // 6}.{balls % 6}" if balls % 6 else f"{balls // 6}"


def score(runs: int, wkts: int) -> str:
    return f"{runs} all out" if wkts >= 10 else f"{runs}/{wkts}"


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _stage_label(m: dict) -> str:
    if m["stage"] == "final":
        return "Final"
    if m["stage"] == "playoff":
        return "Playoff"
    return f"Match {m['match_number']}" if m["match_number"] else "League match"


def result_sentence(m: dict) -> str:
    if m["result"] == "no result" or not m["winner"]:
        return f"The match between {m['team1']} and {m['team2']} ended with no result."
    loser = m["team2"] if m["winner"] == m["team1"] else m["team1"]
    if m["result"] == "tie":
        return f"{m['team1']} and {m['team2']} tied, and {m['winner']} won the Super Over."
    r, w = m["win_by_runs"], m["win_by_wickets"]
    margin = (f"by {r} run{'s' if r != 1 else ''}" if r else
              f"by {w} wicket{'s' if w != 1 else ''}" if w else "")
    dl = " (DLS method)" if m["method"] else ""
    return f"{m['winner']} beat {loser} {margin}{dl}.".replace("  ", " ")


def match_reports(db: Database) -> list[Document]:
    matches = db.query("SELECT * FROM matches ORDER BY date, match_id")
    inns = defaultdict(list)
    for r in db.query("SELECT * FROM team_innings ORDER BY match_id, innings"):
        inns[r["match_id"]].append(r)
    bats = defaultdict(list)
    for r in db.query("SELECT * FROM batting ORDER BY match_id, innings, runs DESC, balls"):
        bats[(r["match_id"], r["innings"])].append(r)
    bowls = defaultdict(list)
    for r in db.query("SELECT * FROM bowling ORDER BY match_id, innings, wickets DESC, runs"):
        bowls[(r["match_id"], r["innings"])].append(r)

    docs = []
    for m in matches:
        label = _stage_label(m)
        title = f"IPL {m['season']} {label}: {m['team1']} v {m['team2']}"
        paras = [f"{result_sentence(m)} The game was played at {m['venue']} on {m['date']} (IPL {m['season']}, "
                 f"{label.lower() if label != 'Final' else 'the final'})."]
        if m["toss_winner"]:
            paras[0] += f" {m['toss_winner']} won the toss and chose to {m['toss_decision']}."
        featured = set()
        for ti in inns[m["match_id"]]:
            key = (m["match_id"], ti["innings"])
            top = [b for b in bats[key] if b["runs"] > 0][:3]
            best = [b for b in bowls[key] if b["wickets"] > 0][:2]
            verb = "batted first and made" if ti["innings"] == 1 else "replied with"
            line = f"{ti['team']} {verb} {score(ti['runs'], ti['wickets'])} in {overs(ti['balls'])} overs."
            if top:
                line += " Top scorers: " + ", ".join(f"{dn(b['batter'])} {b['runs']} ({b['balls']} balls)" for b in top) + "."
                featured.update(dn(b["batter"]) for b in top)
            if best:
                line += (f" Best bowling for {ti['opponent']}: "
                         + ", ".join(f"{dn(b['bowler'])} {b['wickets']}/{b['runs']}" for b in best) + ".")
                featured.update(dn(b["bowler"]) for b in best)
            line += (f" Powerplay: {ti['pp_runs']}/{ti['pp_wickets']}. Death overs (16-20): "
                     f"{ti['death_runs']}/{ti['death_wickets']}.")
            paras.append(line)
        if m["player_of_match"]:
            paras.append(f"Player of the match: {dn(m['player_of_match'])}.")
            featured.add(dn(m["player_of_match"]))
        docs.append(Document(doc_id=f"M{m['match_id']}", title=title, doc_type="match_report", date=m["date"],
                             season=m["season"], teams=[m["team1"], m["team2"]], players=sorted(featured),
                             venue=m["venue"], text="\n\n".join(paras)))
    return docs


def _top_batters(db, where: str, params, n=3):
    return db.query(f"""SELECT batter, SUM(runs) runs, COUNT(*) inns, SUM(out) outs, SUM(balls) balls, SUM(sixes) sixes
                        FROM batting WHERE {where} GROUP BY batter ORDER BY runs DESC LIMIT {n}""", params)


def _top_bowlers(db, where: str, params, n=3):
    return db.query(f"""SELECT bowler, SUM(wickets) wickets, SUM(runs) runs, SUM(balls) balls
                        FROM bowling WHERE {where} GROUP BY bowler ORDER BY wickets DESC, runs ASC LIMIT {n}""", params)


def season_reviews(db: Database) -> list[Document]:
    docs = []
    champs = {r["season"]: r for r in db.query("SELECT * FROM champions")}
    for season in db.seasons():
        table = db.query("SELECT * FROM standings WHERE season=? ORDER BY position", (season,))
        n_matches = db.scalar("SELECT COUNT(*) FROM matches WHERE season=?", (season,))
        paras = []
        c = champs.get(season)
        if c:
            final = db.query("SELECT * FROM matches WHERE match_id=?", (c["final_match_id"],))[0]
            paras.append(f"{c['champion']} won IPL {season}, beating {c['runner_up']} in the final at {final['venue']} "
                         f"on {final['date']}. {result_sentence(final)} Player of the final: "
                         f"{dn(final['player_of_match'])}.")
        if c:
            paras.append(f"IPL {season} had {len(table)} teams and {n_matches} matches. League stage winner: "
                         f"{table[0]['team']} ({table[0]['won']} wins, {table[0]['points']} points). Playoff places went to "
                         + ", ".join(t["team"] for t in table[:4]) + f". {table[-1]['team']} finished last with "
                         f"{table[-1]['won']} wins from {table[-1]['played']} matches.")
        else:
            paras.append(f"IPL {season} is still in progress in this data: {n_matches} matches played so far, up to "
                         f"{db.scalar('SELECT MAX(date) FROM matches WHERE season=?', (season,))}. "
                         f"{table[0]['team']} lead the table ({table[0]['won']} wins, {table[0]['points']} points) and "
                         f"{table[-1]['team']} are bottom with {table[-1]['won']} wins from {table[-1]['played']} matches.")
        ob = _top_batters(db, "season=?", (season,), 3)
        pb = _top_bowlers(db, "season=?", (season,), 3)
        paras.append(f"Orange Cap (most runs): {dn(ob[0]['batter'])} with {ob[0]['runs']} runs in {ob[0]['inns']} innings. "
                     f"Next: " + ", ".join(f"{dn(b['batter'])} {b['runs']}" for b in ob[1:]) + ".")
        paras.append(f"Purple Cap (most wickets): {dn(pb[0]['bowler'])} with {pb[0]['wickets']} wickets. "
                     f"Next: " + ", ".join(f"{dn(b['bowler'])} {b['wickets']}" for b in pb[1:]) + ".")
        six = db.query("SELECT batter, SUM(sixes) s FROM batting WHERE season=? GROUP BY batter ORDER BY s DESC LIMIT 1",
                       (season,))[0]
        hs = db.query("SELECT batter, runs, balls, team, opponent FROM batting WHERE season=? ORDER BY runs DESC, balls "
                      "LIMIT 1", (season,))[0]
        bb = db.query("SELECT bowler, wickets, runs, team, opponent FROM bowling WHERE season=? ORDER BY wickets DESC, "
                      "runs LIMIT 1", (season,))[0]
        tt = db.query("SELECT team, runs, wickets, opponent FROM team_innings WHERE season=? ORDER BY runs DESC LIMIT 1",
                      (season,))[0]
        paras.append(f"Most sixes: {dn(six['batter'])} ({six['s']}). Highest individual score: {dn(hs['batter'])} "
                     f"{hs['runs']} off {hs['balls']} balls for {hs['team']} against {hs['opponent']}. Best bowling "
                     f"figures: {dn(bb['bowler'])} {bb['wickets']}/{bb['runs']} for {bb['team']} against {bb['opponent']}. "
                     f"Highest team total: {tt['team']} {score(tt['runs'], tt['wickets'])} against {tt['opponent']}.")
        players = [dn(ob[0]["batter"]), dn(pb[0]["bowler"])]
        docs.append(Document(doc_id=f"S{season}", title=f"IPL {season} season review", doc_type="season_review",
                             date=f"{season}-12-31", season=season, teams=[t["team"] for t in table[:4]],
                             players=players, text="\n\n".join(paras)))
    return docs


def team_season_reviews(db: Database) -> list[Document]:
    docs = []
    champs = {r["season"]: r for r in db.query("SELECT * FROM champions")}
    playoff_teams = defaultdict(set)
    for r in db.query("SELECT season, team1, team2 FROM matches WHERE stage IN ('playoff','final')"):
        playoff_teams[r["season"]].update({r["team1"], r["team2"]})
    for st in db.query("SELECT s.*, (SELECT COUNT(*) FROM standings x WHERE x.season=s.season) n FROM standings s "
                       "ORDER BY season, position"):
        season, tm = st["season"], st["team"]
        c = champs.get(season)
        if c and c["champion"] == tm:
            fate = f"went on to win the title, beating {c['runner_up']} in the final"
        elif c and c["runner_up"] == tm:
            fate = f"reached the final but lost to {c['champion']}"
        elif not c:
            fate = ("have reached the playoffs; the season is still in progress" if tm in playoff_teams[season]
                    else "the season is still in progress")
        elif tm in playoff_teams[season]:
            fate = "reached the playoffs but did not make the final"
        else:
            fate = "did not qualify for the playoffs"
        verb = "finished" if c else "are"
        paras = [f"{tm} {verb} {ordinal(st['position'])} of {st['n']} in the IPL {season} league stage with "
                 f"{st['won']} wins and {st['lost']} losses from {st['played']} matches ({st['points']} points, "
                 f"net run rate {st['nrr']:+.3f}), and {fate}."]
        bat = _top_batters(db, "season=? AND team=?", (season, tm), 3)
        bowl = _top_bowlers(db, "season=? AND team=?", (season, tm), 3)
        paras.append("Top run-scorers: " + ", ".join(
            f"{dn(b['batter'])} {b['runs']} runs" for b in bat) + ". Top wicket-takers: " + ", ".join(
            f"{dn(b['bowler'])} {b['wickets']} wickets" for b in bowl) + ".")
        prof = db.query("""SELECT SUM(runs) r, SUM(balls) b, SUM(pp_runs) ppr, SUM(pp_wickets) ppw, COUNT(*) n
                           FROM team_innings WHERE season=? AND team=?""", (season, tm))[0]
        conc = db.query("""SELECT SUM(runs) r, SUM(balls) b, SUM(death_runs) dr, SUM(death_balls) db
                           FROM team_innings WHERE season=? AND opponent=?""", (season, tm))[0]
        if prof["b"] and conc["b"]:
            paras.append(f"Batting: {prof['r'] / prof['b'] * 6:.2f} runs per over, losing {prof['ppw'] / prof['n']:.1f} "
                         f"wickets per powerplay on average. Bowling: conceded {conc['r'] / conc['b'] * 6:.2f} runs per "
                         f"over overall and {conc['dr'] / conc['db'] * 6 if conc['db'] else 0:.2f} in the death overs.")
        big = db.query("""SELECT * FROM matches WHERE season=? AND winner IS NOT NULL AND winner<>? AND (team1=? OR team2=?)
                          ORDER BY win_by_runs DESC, win_by_wickets DESC LIMIT 1""", (season, tm, tm, tm))
        if big:
            paras.append(f"Heaviest defeat: {result_sentence(big[0])}")
        docs.append(Document(doc_id=f"T{season}-{TEAM_SHORT.get(tm, tm[:3]).upper()}", title=f"{tm} in IPL {season}",
                             doc_type="team_season", date=f"{season}-12-31", season=season, teams=[tm],
                             players=[dn(b["batter"]) for b in bat[:1]] + [dn(b["bowler"]) for b in bowl[:1]],
                             text="\n\n".join(paras)))
    return docs


def player_profiles(db: Database, min_matches: int = 40) -> list[Document]:
    docs = []
    for p in db.query("SELECT player, COUNT(*) n, MIN(season) s0, MAX(season) s1 FROM appearances GROUP BY player "
                      "HAVING n >= ? ORDER BY n DESC", (min_matches,)):
        name, key = dn(p["player"]), p["player"]
        teams = db.query("SELECT team, MIN(season) a, MAX(season) b FROM appearances WHERE player=? GROUP BY team "
                         "ORDER BY a", (key,))
        paras = [f"{name} played {p['n']} IPL matches between {p['s0']} and {p['s1']}, for "
                 + ", ".join(f"{t['team']} ({t['a']}" + (f"-{t['b']})" if t["b"] != t["a"] else ")") for t in teams) + "."]
        b = db.query("""SELECT SUM(runs) r, COUNT(*) i, SUM(out) o, SUM(balls) bl, MAX(runs) hs, SUM(sixes) s,
                               SUM(CASE WHEN runs>=50 AND runs<100 THEN 1 ELSE 0 END) f,
                               SUM(CASE WHEN runs>=100 THEN 1 ELSE 0 END) h
                        FROM batting WHERE batter=?""", (key,))[0]
        if b["r"] and b["r"] >= 200:
            avg = f"{b['r'] / b['o']:.2f}" if b["o"] else "not out every innings"
            paras.append(f"Batting: {b['r']} runs in {b['i']} innings at an average of {avg} and a strike rate of "
                         f"{b['r'] / b['bl'] * 100:.1f}, with {b['h']} hundreds, {b['f']} fifties, {b['s']} sixes and a "
                         f"highest score of {b['hs']}.")
            best = db.query("SELECT season, SUM(runs) r FROM batting WHERE batter=? GROUP BY season ORDER BY r DESC LIMIT 1",
                            (key,))[0]
            paras.append(f"Best batting season: {best['season']} with {best['r']} runs.")
        w = db.query("SELECT SUM(wickets) w, SUM(runs) r, SUM(balls) bl FROM bowling WHERE bowler=?", (key,))[0]
        if w["w"] and w["w"] >= 15:
            bf = db.query("SELECT wickets, runs FROM bowling WHERE bowler=? ORDER BY wickets DESC, runs LIMIT 1", (key,))[0]
            paras.append(f"Bowling: {w['w']} wickets at an economy rate of {w['r'] / w['bl'] * 6:.2f} and an average of "
                         f"{w['r'] / w['w']:.2f}; best figures {bf['wickets']}/{bf['runs']}.")
            best = db.query("SELECT season, SUM(wickets) w FROM bowling WHERE bowler=? GROUP BY season ORDER BY w DESC "
                            "LIMIT 1", (key,))[0]
            paras.append(f"Best bowling season: {best['season']} with {best['w']} wickets.")
        pom = db.scalar("SELECT COUNT(*) FROM matches WHERE player_of_match=?", (key,))
        paras.append(f"Player of the match awards: {pom}.")
        docs.append(Document(doc_id=f"P-{key.replace(' ', '_')}", title=f"Player profile: {name}", doc_type="player_profile",
                             date=f"{p['s1']}-12-31", season=None, teams=[t["team"] for t in teams], players=[name],
                             text="\n\n".join(paras)))
    return docs


def about_doc(db: Database) -> Document:
    seasons = db.seasons()
    n = db.scalar("SELECT COUNT(*) FROM matches")
    return Document(doc_id="ABOUT", title="About this IPL data", doc_type="about", date=f"{seasons[-1]}-12-31", text=(
        f"This knowledge base covers {n} Indian Premier League matches from {seasons[0]} to {seasons[-1]}, built from "
        f"ball-by-ball data published by {DATA_SOURCE}.\n\n"
        "Definitions: the powerplay is overs 1-6, the middle overs are 7-15 and the death overs are 16-20. Strike rate "
        "is runs per 100 balls faced. Economy rate is runs conceded per over. Batting average is runs per dismissal. "
        "Super overs are excluded from player statistics.\n\n"
        "Team names are shown under the franchise's current name: Delhi Daredevils became Delhi Capitals, Kings XI "
        "Punjab became Punjab Kings, and Royal Challengers Bangalore became Royal Challengers Bengaluru. League tables "
        "and net run rates are computed from the match data and may differ slightly from official tables. The data has "
        "scorecards only: no injuries, auctions, captaincy or off-field news."))


def build_documents(db: Database) -> list[Document]:
    return [about_doc(db)] + season_reviews(db) + team_season_reviews(db) + player_profiles(db) + match_reports(db)
