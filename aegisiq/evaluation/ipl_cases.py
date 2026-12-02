"""Standard IPL evaluation cases with gold answers computed directly from the database.

Gold values use simple, independent SQL (not the analytics engine), so the suite checks the
engine instead of grading it against itself.
"""

from __future__ import annotations

import random

from aegisiq.data.database import Database
from aegisiq.data.ipl_docs import ordinal
from aegisiq.data.names import display as dn
from aegisiq.schemas import Document, EvalCase

SEED = 7


def build_eval_cases(db: Database, docs: list[Document]) -> list[EvalCase]:
    rng = random.Random(SEED)
    cases: list[EvalCase] = []
    ids = {d.doc_id for d in docs}

    def add(kind, q, **kw):
        prefix = {"retrieval": "R", "data": "D", "investigation": "I"}[kind]
        cases.append(EvalCase(case_id=f"{prefix}{sum(c.kind == kind for c in cases) + 1:03d}", kind=kind,
                              question=q, **kw))

    champs = db.query("SELECT * FROM champions ORDER BY season")
    finals = {c["season"]: db.query("SELECT * FROM matches WHERE match_id=?", (c["final_match_id"],))[0] for c in champs}

    # ------------------------------------------------------------------ retrieval (document questions)
    for c in champs:
        f = finals[c["season"]]
        add("retrieval", f"What happened in the IPL {c['season']} final?", gold_doc_ids=[f"M{f['match_id']}"],
            gold_keywords=[c["champion"]])
        add("retrieval", f"Who was player of the match in the IPL {c['season']} final?",
            gold_doc_ids=[f"M{f['match_id']}", f"S{c['season']}"], gold_keywords=[dn(f["player_of_match"])])
    team_docs = [d for d in docs if d.doc_type == "team_season"]
    for d in rng.sample(team_docs, 25):
        pos = db.scalar("SELECT position FROM standings WHERE season=? AND team=?", (d.season, d.teams[0]))
        add("retrieval", f"Tell me about the {d.teams[0]} IPL {d.season} season", gold_doc_ids=[d.doc_id],
            gold_keywords=[ordinal(pos)])
    profiles = [d for d in docs if d.doc_type == "player_profile"]
    for d in rng.sample(profiles, 20):
        n = d.text.split(" played ")[1].split(" ")[0]
        add("retrieval", f"Tell me about {d.players[0]}'s IPL career", gold_doc_ids=[d.doc_id], gold_keywords=[n])
    reports = [d for d in docs if d.doc_type == "match_report" and d.doc_id in ids]
    for d in rng.sample(reports, 25):
        add("retrieval", f"What happened in the {d.teams[0]} v {d.teams[1]} match on {d.date}?",
            gold_doc_ids=[d.doc_id], gold_keywords=[d.teams[0] if d.teams[0] in d.text.split(".")[0] else d.teams[1]])

    # ------------------------------------------------------------------ data (gold from plain SQL)
    seasons = db.seasons()
    for s in rng.sample(seasons, 10):
        r = db.query("SELECT batter, SUM(runs) r FROM batting WHERE season=? GROUP BY batter ORDER BY r DESC LIMIT 8",
                     (s,))
        p = rng.choice(r)
        add("data", f"How many runs did {dn(p['batter'])} score in IPL {s}?", gold_value=p["r"])
    for s in rng.sample(seasons, 8):
        r = db.query("SELECT bowler, SUM(wickets) w FROM bowling WHERE season=? GROUP BY bowler ORDER BY w DESC LIMIT 8",
                     (s,))
        p = rng.choice(r)
        add("data", f"How many wickets did {dn(p['bowler'])} take in IPL {s}?", gold_value=p["w"])
    for s in rng.sample(seasons, 8):
        t = rng.choice(db.query("SELECT team FROM standings WHERE season=?", (s,)))["team"]
        w = db.scalar("SELECT COUNT(*) FROM matches WHERE season=? AND winner=?", (s, t))
        add("data", f"How many matches did {t} win in IPL {s}?", gold_value=w)
    for c in rng.sample(champs, 6):
        add("data", f"Who won IPL {c['season']}?", gold_label=c["champion"])
    for s in rng.sample(seasons, 4):
        top = db.query("SELECT batter FROM batting WHERE season=? GROUP BY batter ORDER BY SUM(runs) DESC LIMIT 1", (s,))
        add("data", f"Who scored the most runs in IPL {s}?", gold_label=dn(top[0]["batter"]))
    for s in rng.sample(seasons, 4):
        top = db.query("SELECT bowler FROM bowling WHERE season=? GROUP BY bowler ORDER BY SUM(wickets) DESC, "
                       "SUM(runs) LIMIT 1", (s,))
        add("data", f"Who took the most wickets in IPL {s}?", gold_label=dn(top[0]["bowler"]))
    for name in ["Virat Kohli", "Rohit Sharma", "MS Dhoni", "Chris Gayle"]:
        from aegisiq.data.names import to_key

        add("data", f"How many sixes has {name} hit in the IPL?",
            gold_value=db.scalar("SELECT SUM(sixes) FROM batting WHERE batter=?", (to_key(name),)))
    for a, b in [("Chennai Super Kings", "Mumbai Indians"), ("Kolkata Knight Riders", "Mumbai Indians"),
                 ("Royal Challengers Bengaluru", "Chennai Super Kings")]:
        w = db.scalar("SELECT COUNT(*) FROM matches WHERE winner=? AND ((team1=? AND team2=?) OR (team1=? AND team2=?))",
                      (a, a, b, b, a))
        add("data", f"How many times have {a} beaten {b}?", gold_value=w)

    # ------------------------------------------------------------------ investigations (real flagged seasons)
    from aegisiq.analytics.anomaly import AnomalyDetector

    flagged = AnomalyDetector(db).detect()
    for a in [x for x in flagged if x.kind.subject_type == "team"]:
        q = (f"Why did {a.subject} struggle in IPL {a.season}?" if a.kind.is_decline
             else f"What went right for {a.subject} in IPL {a.season}?")
        add("investigation", q, anomaly_key={"anomaly_id": a.anomaly_id})
    for a in [x for x in flagged if x.kind.subject_type == "player" and x.severity == "high"][:6]:
        q = (f"Why did {a.subject} have a poor IPL {a.season}?" if a.kind.is_decline
             else f"Why was {a.subject} so good in IPL {a.season}?")
        add("investigation", q, anomaly_key={"anomaly_id": a.anomaly_id})
    return cases
