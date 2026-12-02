"""IPL analytics engine.

Answers stats questions from SQLite and returns, for each answer, an evidence text containing
every number the answer states (so the claim validator can check it).

Operations: player/team stat (or season/career summary), leaderboard (players or teams, with
minimum-qualification rules for rate stats), change between seasons, head-to-head, champions,
team season record.
"""

from __future__ import annotations

import re

from dataclasses import dataclass, field

from aegisiq.data.database import Database
from aegisiq.data.names import display as dn
from aegisiq.schemas import QueryEntities

NOT_BOWLER = "('run out','retired hurt','retired out','obstructing the field','')"
BATTING = {"runs", "balls", "strike_rate", "average", "fours", "sixes", "fifties", "hundreds", "highest_score"}
BOWLING = {"wickets", "economy", "bowling_average", "dots", "best_bowling"}
LABEL = {"runs": "runs", "balls": "balls faced", "strike_rate": "strike rate", "average": "batting average",
         "fours": "fours", "sixes": "sixes", "fifties": "fifties", "hundreds": "hundreds",
         "highest_score": "highest score", "wickets": "wickets", "economy": "economy rate",
         "bowling_average": "bowling average", "dots": "dot balls", "best_bowling": "best bowling figures",
         "matches": "matches", "wins": "wins", "losses": "losses", "win_pct": "win percentage", "points": "points",
         "position": "league position", "team_total": "team total", "player_of_match": "player of the match awards"}


@dataclass
class Analysis:
    statement: str  # answer sentences (". "-separated, no citations)
    evidence_text: str  # SQL result restated in full
    value: float | str | None = None
    rows: list[dict] = field(default_factory=list)
    source: str | None = None  # evidence title when the answer doesn't come from the stats database


def fmt(metric: str, v) -> str:
    if v is None:
        return "n/a"
    if metric in ("strike_rate", "win_pct"):
        return f"{v:.1f}" + ("%" if metric == "win_pct" else "")
    if metric in ("average", "economy", "bowling_average"):
        return f"{v:.2f}"
    return f"{int(v)}" if isinstance(v, (int, float)) and float(v).is_integer() else str(v)


class AnalyticsEngine:
    def __init__(self, db: Database):
        self.db = db
        self.all_seasons = db.seasons() or [2008, 2026]

    # ------------------------------------------------------------------ helpers
    def _span(self, e: QueryEntities, period: list[int] | tuple[int, int] | None = None) -> tuple[int, int]:
        if period:
            return int(period[0]), int(period[1])
        if e.start_season:
            return e.start_season, e.end_season or e.start_season
        return self.all_seasons[0], self.all_seasons[-1]

    def _when(self, s: int, t: int) -> str:
        if (s, t) == (self.all_seasons[0], self.all_seasons[-1]):
            return f"across all IPL seasons ({s}-{t})"
        return f"in IPL {s}" if s == t else f"from IPL {s} to {t}"

    @staticmethod
    def _team_role(e: QueryEntities, question_has_against: bool = False) -> tuple[list[str], list[str]]:
        """For player questions: teams are the player's team, or the opponent after 'against/vs'."""
        if e.players and e.teams:
            return ([], e.teams) if question_has_against else (e.teams, [])
        return e.teams, []

    def _where(self, e: QueryEntities, alias: str, span: tuple[int, int], team_col: str | None = "team",
               opp_col: str | None = "opponent", teams=None, opps=None) -> tuple[str, list]:
        cl, ps = [f"{alias}.season BETWEEN ? AND ?"], [span[0], span[1]]
        if e.venues:
            cl.append(f"{alias}.venue IN ({','.join('?' * len(e.venues))})")
            ps += e.venues
        if teams and team_col:
            cl.append(f"{alias}.{team_col} IN ({','.join('?' * len(teams))})")
            ps += teams
        if opps and opp_col:
            cl.append(f"{alias}.{opp_col} IN ({','.join('?' * len(opps))})")
            ps += opps
        if e.stage:
            stages = ("final",) if e.stage == "final" else ("playoff", "final")
            cl.append(f"{alias}.match_id IN (SELECT match_id FROM matches WHERE stage IN ({','.join('?' * len(stages))}))")
            ps += list(stages)
        return " AND ".join(cl), ps

    def _scope(self, e: QueryEntities, span, teams=None, opps=None) -> str:
        parts = [self._when(*span)]
        if teams:
            parts.append("for " + " / ".join(teams))
        if opps:
            parts.append("against " + " / ".join(opps))
        if e.venues:
            parts.append("at " + " / ".join(e.venues))
        if e.phase:
            parts.append({"powerplay": "in the powerplay", "death": "in the death overs",
                          "middle": "in the middle overs"}[e.phase])
        if e.stage:
            parts.append("in finals" if e.stage == "final" else "in playoff matches")
        return " ".join(parts)

    # ------------------------------------------------------------------ entry point
    def run(self, e: QueryEntities, question: str = "") -> Analysis:
        against = bool(__import__("re").search(r"\b(against|vs\.?|versus)\b", question, __import__("re").I))
        op = e.operation
        if op == "nickname":
            return self.nickname(e, question)
        if op == "compare_players":
            return self.compare_players(e, question)
        if op == "champion":
            return self.champion(e)
        if op == "head_to_head":
            return self.head_to_head(e)
        if op == "rank":
            return self.rank(e, against)
        if op == "change":
            return self.change(e, against)
        if op == "team_record" or (e.teams and not e.players):
            return self.team_stat(e, against)
        if e.players:
            a = self.player_stat(e, against)
            if e.with_team and e.metric != "played_for" and a.evidence_text:
                t = self.played_for(e)  # "...and what team did he play for?" answers both parts
                if t.evidence_text:
                    a = Analysis(f"{a.statement}. {t.statement}",
                                 f"{a.evidence_text} {t.evidence_text.removeprefix('SQL result — ')}", a.value, a.rows)
            return a
        return Analysis("I could not tell which player or team the question is about", "", None)

    # ------------------------------------------------------------------ player stats
    def _batting(self, key: str, e: QueryEntities, span, teams, opps) -> dict:
        if e.phase:
            w, ps = self._where(e, "d", span, "batting_team", "bowling_team", teams, opps)
            r = self.db.query(f"""SELECT SUM(runs_bat) runs, SUM(CASE WHEN wides=0 THEN 1 ELSE 0 END) balls,
                    SUM(CASE WHEN runs_bat=4 THEN 1 ELSE 0 END) fours, SUM(CASE WHEN runs_bat=6 THEN 1 ELSE 0 END) sixes,
                    SUM(CASE WHEN player_out=? AND wicket_kind<>'retired hurt' THEN 1 ELSE 0 END) outs,
                    COUNT(DISTINCT match_id) inns FROM deliveries d WHERE batter=? AND {w}""", [key, key] + ps)[0]
        else:
            w, ps = self._where(e, "b", span, "team", "opponent", teams, opps)
            r = self.db.query(f"""SELECT SUM(runs) runs, SUM(balls) balls, SUM(fours) fours, SUM(sixes) sixes,
                    SUM(out) outs, COUNT(*) inns, MAX(runs) hs,
                    SUM(CASE WHEN runs>=50 AND runs<100 THEN 1 ELSE 0 END) fifties,
                    SUM(CASE WHEN runs>=100 THEN 1 ELSE 0 END) hundreds FROM batting b WHERE batter=? AND {w}""",
                              [key] + ps)[0]
        r = {k: (v or 0) for k, v in r.items()}
        r["strike_rate"] = 100 * r["runs"] / r["balls"] if r["balls"] else None
        r["average"] = r["runs"] / r["outs"] if r["outs"] else None
        return r

    def _bowling(self, key: str, e: QueryEntities, span, teams, opps) -> dict:
        if e.phase:
            w, ps = self._where(e, "d", span, "bowling_team", "batting_team", teams, opps)
            r = self.db.query(f"""SELECT SUM(runs_bat+wides+noballs) runs,
                    SUM(CASE WHEN wides=0 AND noballs=0 THEN 1 ELSE 0 END) balls,
                    SUM(CASE WHEN player_out<>'' AND wicket_kind NOT IN {NOT_BOWLER} THEN 1 ELSE 0 END) wickets,
                    SUM(CASE WHEN wides=0 AND noballs=0 AND runs_total=0 THEN 1 ELSE 0 END) dots,
                    COUNT(DISTINCT match_id) inns FROM deliveries d WHERE bowler=? AND {w}""", [key] + ps)[0]
        else:
            w, ps = self._where(e, "b", span, "team", "opponent", teams, opps)
            r = self.db.query(f"""SELECT SUM(runs) runs, SUM(balls) balls, SUM(wickets) wickets, SUM(dots) dots,
                    COUNT(*) inns FROM bowling b WHERE bowler=? AND {w}""", [key] + ps)[0]
        r = {k: (v or 0) for k, v in r.items()}
        r["economy"] = 6 * r["runs"] / r["balls"] if r["balls"] else None
        r["bowling_average"] = r["runs"] / r["wickets"] if r["wickets"] else None
        r["overs"] = f"{r['balls'] // 6}.{r['balls'] % 6}" if r["balls"] % 6 else f"{r['balls'] // 6}"
        return r

    def _matches(self, key: str, e: QueryEntities, span, teams) -> int:
        cl, ps = ["a.player=?", "a.season BETWEEN ? AND ?"], [key, span[0], span[1]]
        if teams:
            cl.append(f"a.team IN ({','.join('?' * len(teams))})")
            ps += teams
        if e.venues:
            cl.append(f"m.venue IN ({','.join('?' * len(e.venues))})")
            ps += e.venues
        return int(self.db.scalar(f"SELECT COUNT(*) FROM appearances a JOIN matches m USING(match_id) WHERE {' AND '.join(cl)}",
                                  ps) or 0)

    # ------------------------------------------------------------------ nicknames
    def nickname(self, e: QueryEntities, question: str = "") -> Analysis:
        from aegisiq.data.catalog import NICKNAME_SOURCE, NICKNAMES_OF

        key = e.players[0]
        name = dn(key)
        nicks = NICKNAMES_OF.get(key, [])
        if not nicks:
            return Analysis(f"AegisIQ's nickname list has no nickname for {name}", "")
        asked = next((n for n in nicks if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", question, re.I)), None)
        listed = nicks[0] if len(nicks) == 1 else ", ".join(nicks[:-1]) + " and " + nicks[-1]
        if asked:  # "Who is Thala?"
            others = [n for n in nicks if n != asked]
            stmt = f"{asked} is a nickname of {name}" + (
                f". {name} is also known as " + (others[0] if len(others) == 1 else
                                                 ", ".join(others[:-1]) + " and " + others[-1]) if others else "")
        else:
            stmt = f"{name} is known as {listed}"
        facts = f"{name} is known as {listed}"
        return Analysis(stmt, f"{NICKNAME_SOURCE} — {facts}." + (f" {asked} is a nickname of {name}." if asked else ""),
                        nicks[0], source="Nickname list")

    # ------------------------------------------------------------------ player vs player
    def compare_players(self, e: QueryEntities, question: str = "") -> Analysis:
        """Side by side, with the stats that fit each player; no verdict on who is 'better'."""
        keys = e.players[:3]
        names = [dn(k) for k in keys]
        span = self._span(e)
        scope = self._scope(e, span)
        bat = {k: self._batting(k, e, span, [], []) for k in keys}
        bowl = {k: self._bowling(k, e, span, [], []) for k in keys}
        played = {k: self._matches(k, e, span, []) for k in keys}
        if not any(played.values()):
            return Analysis(f"None of {', '.join(names)} played {scope}", "")
        q = question.lower()
        want_bat = bool(re.search(r"\bbat(ter|sman|smen|ting)?\b|\b(runs|average|strike rate|sixes|fours|hundreds|centuries|fifties)\b", q))
        want_bowl = bool(re.search(r"\bbowl(er|ing)?\b|\b(wickets|economy)\b", q))
        # each player's main role: whichever they've done more of
        role = {k: "bat" if bat[k]["balls"] >= bowl[k]["balls"] else "bowl" for k in keys}
        if want_bat != want_bowl:
            role = {k: "bat" if want_bat else "bowl" for k in keys}

        def line(label: str, ks: list[str], val, fmt_=lambda v: f"{v}") -> str:
            return f"{label}: " + ", ".join(f"{dn(k)} {fmt_(val(k)) if val(k) is not None else 'n/a'}" for k in ks)

        def bat_lines(ks):
            return [line("Runs", ks, lambda k: bat[k]["runs"]),
                    line("Batting average", ks, lambda k: bat[k]["average"], lambda v: f"{v:.2f}"),
                    line("Strike rate", ks, lambda k: bat[k]["strike_rate"], lambda v: f"{v:.1f}"),
                    line("Hundreds and fifties", ks, lambda k: f"{bat[k]['hundreds']} and {bat[k]['fifties']}"),
                    line("Sixes", ks, lambda k: bat[k]["sixes"])]

        def bowl_lines(ks):
            return [line("Wickets", ks, lambda k: bowl[k]["wickets"]),
                    line("Economy rate", ks, lambda k: bowl[k]["economy"], lambda v: f"{v:.2f}"),
                    line("Bowling average", ks, lambda k: bowl[k]["bowling_average"], lambda v: f"{v:.2f}")]

        joined = ", ".join(names[:-1]) + " and " + names[-1]
        sents = [f"Here is how {joined} compare {scope}", line("Matches", keys, lambda k: played[k])]
        allrounders = want_bat == want_bowl and all(bat[k]["balls"] >= 200 and bowl[k]["balls"] >= 200 for k in keys)
        if allrounders:  # both bat and bowl: compare both
            sents += bat_lines(keys) + bowl_lines(keys)
        elif len(set(role.values())) == 1:  # same role: side by side
            sents += bat_lines(keys) if role[keys[0]] == "bat" else bowl_lines(keys)
        else:  # a batter and a bowler: each in their own role
            for k in keys:
                if role[k] == "bat" and bat[k]["inns"]:
                    sents.append(f"{dn(k)} batting: {bat[k]['runs']} runs at an average of "
                                 + (f"{bat[k]['average']:.2f}" if bat[k]["average"] else "n/a")
                                 + f" and a strike rate of {bat[k]['strike_rate']:.1f}")
                elif role[k] == "bowl" and bowl[k]["balls"]:
                    sents.append(f"{dn(k)} bowling: {bowl[k]['wickets']} wickets at an economy rate of "
                                 f"{bowl[k]['economy']:.2f}" + (f" and an average of {bowl[k]['bowling_average']:.2f}"
                                                                 if bowl[k]["bowling_average"] else ""))
        lead = None
        # a single stat asked about ("who scored more runs...") leads the answer
        stat_map = {"runs": (bat, "runs", True), "average": (bat, "average", True),
                    "strike_rate": (bat, "strike_rate", True), "sixes": (bat, "sixes", True),
                    "hundreds": (bat, "hundreds", True), "fifties": (bat, "fifties", True),
                    "wickets": (bowl, "wickets", True), "economy": (bowl, "economy", False),
                    "bowling_average": (bowl, "bowling_average", False)}
        if e.metric in stat_map:
            src, col, high = stat_map[e.metric]
            vals = {k: src[k][col] for k in keys if src[k][col] is not None}
            if len(vals) >= 2:
                best = (max if high else min)(vals, key=vals.get)
                label = e.metric.replace("_", " ")
                if list(vals.values()).count(vals[best]) == 1:
                    lead = f"On {label}, {dn(best)} is ahead {scope}"
        # batter v bowler match-up, both ways, when they have actually faced each other
        matchup_q = bool(re.search(r"\b(against|off|dismiss\w*|out|faced?|facing|bowl(?:ed|ing|s)? (?:to|at))\b", q))
        if matchup_q:  # "How many runs has Kohli scored against Bumrah?": the match-up is the answer
            sents, lead = [], None
        found_matchup = False
        for a in keys:
            for b in keys:
                if a == b:
                    continue
                r = self.db.query("""SELECT SUM(runs_bat) runs, SUM(CASE WHEN wides=0 THEN 1 ELSE 0 END) balls,
                        SUM(CASE WHEN player_out=? AND wicket_kind NOT IN ('run out','retired hurt','retired out',
                        'obstructing the field') THEN 1 ELSE 0 END) outs FROM deliveries
                        WHERE batter=? AND bowler=? AND season BETWEEN ? AND ?""", (a, a, b, span[0], span[1]))[0]
                if (r["balls"] or 0) >= (1 if matchup_q else 12):
                    found_matchup = True
                    sents.append(f"When {dn(a)} batted against {dn(b)}'s bowling {scope}, {dn(a)} scored {r['runs']} "
                                 f"runs off {r['balls']} balls " + (f"without being dismissed by {dn(b)}" if not r["outs"] else
                                 f"and was dismissed by {dn(b)} " + {1: "once", 2: "twice"}.get(r["outs"], f"{r['outs']} times")))
        if matchup_q and not found_matchup:
            sents.append(f"{' and '.join(names)} have not faced each other as batter and bowler {scope}")
        note = ("Who is better depends on what you value, such as volume of runs, consistency or scoring speed: "
                "the scorecards give the numbers, not a verdict")
        if re.search(r"\b(better|greater|best)\b", q):
            sents.append(note)
        if lead:
            sents.insert(0, lead)
        stmt = ". ".join(sents)
        return Analysis(stmt, f"SQL result — {stmt}.", names[0], [{"player": k, "bat": bat[k], "bowl": bowl[k]} for k in keys])

    def played_for(self, e: QueryEntities) -> Analysis:
        """Which team(s) a player turned out for in the period, with the seasons and matches for each."""
        key = e.players[0]
        name = dn(key)
        span = self._span(e)
        scope = self._when(*span)
        rows = self.db.query("""SELECT team, MIN(season) first, MAX(season) last, COUNT(DISTINCT season) seasons,
                                       GROUP_CONCAT(DISTINCT season) years, COUNT(*) matches FROM appearances WHERE player=? AND season BETWEEN ? AND ?
                                GROUP BY team ORDER BY MIN(season), MAX(season)""", (key, span[0], span[1]))
        if not rows:
            return Analysis(f"{name} did not play {scope}", f"SQL result — {name}: 0 matches {scope}.", 0)

        def one(r):
            ys = sorted(int(y) for y in str(r["years"]).split(","))
            runs, start = [], ys[0]  # consecutive seasons collapse into ranges: 2008-2010, 2018
            for a, b in zip(ys, ys[1:] + [None]):
                if b != a + 1:
                    runs.append(str(start) if start == a else f"{start}-{a}")
                    start = b
            yrs = ", ".join(runs)
            return (f"{r['team']} ({r['matches']} matches)" if span[0] == span[1] else
                    f"{r['team']} ({yrs}, {r['matches']} matches)")

        teams = [one(r) for r in rows]
        joined = teams[0] if len(teams) == 1 else ", ".join(teams[:-1]) + " and " + teams[-1]
        stmt = f"{name} played for {joined} {scope}"
        return Analysis(stmt, f"SQL result — {stmt}.", rows[0]["team"] if len(rows) == 1 else len(rows), rows)

    def player_stat(self, e: QueryEntities, against: bool) -> Analysis:
        key = e.players[0]
        if e.metric == "played_for":
            return self.played_for(e)
        name = dn(key)
        span = self._span(e)
        teams, opps = self._team_role(e, against)
        scope = self._scope(e, span, teams, opps)
        m = e.metric
        if m == "player_of_match":
            n = int(self.db.scalar("SELECT COUNT(*) FROM matches WHERE player_of_match=? AND season BETWEEN ? AND ?",
                                   (key, span[0], span[1])) or 0)
            text = f"SQL result — {name} won {n} player of the match awards {scope}."
            return Analysis(f"{name} won {n} player of the match awards {scope}", text, n)
        if m == "matches":
            n = self._matches(key, e, span, teams)
            text = f"SQL result — {name} played {n} matches {scope}."
            return Analysis(f"{name} played {n} matches {scope}", text, n)
        if m == "highest_score":
            w, ps = self._where(e, "b", span, "team", "opponent", teams, opps)
            r = self.db.query(f"SELECT runs, balls, opponent, season FROM batting b WHERE batter=? AND {w} "
                              "ORDER BY runs DESC, balls LIMIT 1", [key] + ps)
            if not r:
                return self._no_data(name, scope)
            r = r[0]
            text = (f"SQL result — {name}'s highest score {scope} was {r['runs']} off {r['balls']} balls against "
                    f"{r['opponent']} in IPL {r['season']}.")
            return Analysis(f"{name}'s highest score {scope} was {r['runs']} off {r['balls']} balls against "
                            f"{r['opponent']} in IPL {r['season']}", text, r["runs"])
        if m == "best_bowling":
            w, ps = self._where(e, "b", span, "team", "opponent", teams, opps)
            r = self.db.query(f"SELECT wickets, runs, opponent, season FROM bowling b WHERE bowler=? AND {w} "
                              "ORDER BY wickets DESC, runs LIMIT 1", [key] + ps)
            if not r or not r[0]["wickets"]:
                return self._no_data(name, scope)
            r = r[0]
            text = (f"SQL result — {name}'s best bowling figures {scope} were {r['wickets']}/{r['runs']} against "
                    f"{r['opponent']} in IPL {r['season']}.")
            return Analysis(f"{name}'s best bowling figures {scope} were {r['wickets']}/{r['runs']} against "
                            f"{r['opponent']} in IPL {r['season']}", text, r["wickets"])
        bat = self._batting(key, e, span, teams, opps)
        bowl = self._bowling(key, e, span, teams, opps)
        if m is None:  # summary
            played = self._matches(key, e, span, teams)
            if not played:
                return Analysis(f"{name} did not play {scope}", f"SQL result — {name}: 0 matches {scope}.", 0)
            parts = [f"{name} played {played} matches {scope}"]
            if not bat["inns"]:
                parts.append(f"{name} did not bat {scope}")
            if bat["inns"]:
                parts.append(f"{name} scored {bat['runs']} runs in {bat['inns']} innings {scope}"
                             + (f" at an average of {bat['average']:.2f}" if bat["average"] else "")
                             + (f" and a strike rate of {bat['strike_rate']:.1f}" if bat["strike_rate"] else ""))
            if bowl["balls"] >= 12:
                parts.append(f"{name} took {bowl['wickets']} wickets in {bowl['overs']} overs at an economy rate of "
                             f"{bowl['economy']:.2f}")
            stmt = ". ".join(parts)
            return Analysis(stmt, "SQL result — " + stmt + ".", None)
        if m in BATTING:
            v = bat.get(m)
            if not bat["inns"]:
                return self._no_data(name, scope)
            extra = (f" ({bat['runs']} runs off {bat['balls']} balls)" if m == "strike_rate" else
                     f" ({bat['runs']} runs, {bat['outs']} dismissals)" if m == "average" else
                     f" in {bat['inns']} innings" if m in ("runs", "sixes", "fours", "fifties", "hundreds") else "")
            if v is None:
                return Analysis(f"{name} was not dismissed {scope}, so there is no batting average",
                                f"SQL result — {name}: {bat['runs']} runs, 0 dismissals {scope}.", None)
            stmt = f"{name}'s {LABEL[m]} {scope} was {fmt(m, v)}{extra}" if m in ("strike_rate", "average") else \
                f"{name} hit {fmt(m, v)} {LABEL[m]} {scope}{extra}" if m in ("sixes", "fours") else \
                f"{name} scored {fmt(m, v)} {LABEL[m]} {scope}{extra}"
            return Analysis(stmt, f"SQL result — {stmt}.", v)
        if m in BOWLING or m in ("wins", "losses"):
            m = m if m in BOWLING else "wickets"
            if not bowl["balls"]:
                return self._no_data(name, scope, "bowled")
            v = bowl.get(m)
            extra = (f" ({bowl['runs']} runs in {bowl['overs']} overs)" if m == "economy" else
                     f" ({bowl['runs']} runs, {bowl['wickets']} wickets)" if m == "bowling_average" else
                     f" in {bowl['overs']} overs" if m in ("wickets", "dots") else "")
            if v is None:
                return Analysis(f"{name} took no wickets {scope}", f"SQL result — {name}: 0 wickets {scope}.", 0)
            stmt = (f"{name} took {fmt(m, v)} wickets {scope}{extra}" if m == "wickets" else
                    f"{name} bowled {fmt(m, v)} dot balls {scope}{extra}" if m == "dots" else
                    f"{name}'s {LABEL[m]} {scope} was {fmt(m, v)}{extra}")
            return Analysis(stmt, f"SQL result — {stmt}.", v)
        # team-only metric asked about a player: fall back to summary
        return self.player_stat(e.model_copy(update={"metric": None}), against)

    def _no_data(self, name: str, scope: str, verb: str = "batted") -> Analysis:
        return Analysis(f"There is no record of {name} having {verb} {scope}",
                        f"SQL result — no record of {name} having {verb} {scope}.", None)

    # ------------------------------------------------------------------ team stats
    def _team_counts(self, tm: str, e: QueryEntities, span, opps=None) -> dict:
        cl, ps = ["(team1=? OR team2=?)", "season BETWEEN ? AND ?"], [tm, tm, span[0], span[1]]
        if opps:
            q = ",".join("?" * len(opps))
            cl.append(f"(team1 IN ({q}) OR team2 IN ({q}))")
            ps += opps + opps
        if e.venues:
            cl.append(f"venue IN ({','.join('?' * len(e.venues))})")
            ps += e.venues
        if e.stage:
            cl.append("stage IN ('final')" if e.stage == "final" else "stage IN ('playoff','final')")
        r = self.db.query(f"""SELECT COUNT(*) played, SUM(CASE WHEN winner=? THEN 1 ELSE 0 END) won,
                SUM(CASE WHEN winner IS NOT NULL AND winner<>? THEN 1 ELSE 0 END) lost,
                SUM(CASE WHEN winner IS NULL THEN 1 ELSE 0 END) nr FROM matches WHERE {' AND '.join(cl)}""",
                          [tm, tm] + ps)[0]
        r = {k: (v or 0) for k, v in r.items()}
        r["win_pct"] = 100 * r["won"] / (r["won"] + r["lost"]) if (r["won"] + r["lost"]) else None
        return r

    def team_stat(self, e: QueryEntities, against: bool) -> Analysis:
        tm = e.teams[0]
        opps = e.teams[1:] if len(e.teams) > 1 else []
        span = self._span(e)
        scope = self._scope(e, span, None, opps)
        m = e.metric
        if m in ("position", "points") or (m is None and span[0] == span[1]):
            season = span[0]
            st = self.db.query("SELECT s.*, (SELECT COUNT(*) FROM standings x WHERE x.season=s.season) n "
                               "FROM standings s WHERE season=? AND team=?", (season, tm))
            if not st:
                return Analysis(f"{tm} did not play in IPL {season}", f"SQL result — no {tm} matches in IPL {season}.")
            st = st[0]
            ch = self.db.query("SELECT * FROM champions WHERE season=?", (season,))
            fate = ("won the title" if ch and ch[0]["champion"] == tm else
                    "lost in the final" if ch and ch[0]["runner_up"] == tm else
                    "reached the playoffs" if self.db.scalar(
                        "SELECT COUNT(*) FROM matches WHERE season=? AND stage<>'league' AND (team1=? OR team2=?)",
                        (season, tm, tm)) else "did not reach the playoffs")
            if not ch:
                fate = ("have reached the playoffs (the season is still in progress)" if fate == "reached the playoffs"
                        else "the season is still in progress")
            from aegisiq.data.ipl_docs import ordinal

            stmt = (f"{tm} {'finished' if ch else 'are'} {ordinal(st['position'])} of {st['n']} in the IPL {season} league table with {st['won']} wins "
                    f"and {st['lost']} losses ({st['points']} points, net run rate {st['nrr']:+.3f}), and {fate}")
            return Analysis(stmt, f"SQL result — {stmt}.", st["position"])
        if m in ("runs", "sixes", "fours", "wickets", "team_total"):
            w, ps = self._where(e, "t", span, "team", "opponent", [tm], opps)
            if m == "team_total":
                r = self.db.query(f"SELECT runs, wickets, opponent, season FROM team_innings t WHERE {w} "
                                  "ORDER BY runs DESC LIMIT 1", ps)
                if not r:
                    return Analysis(f"No innings found for {tm} {scope}", f"SQL result — no innings for {tm} {scope}.")
                r = r[0]
                stmt = (f"{tm}'s highest total {scope} was {r['runs']}/{r['wickets']} against {r['opponent']} in "
                        f"IPL {r['season']}")
                return Analysis(stmt, f"SQL result — {stmt}.", r["runs"])
            if m == "wickets":
                w, ps = self._where(e, "b", span, "team", "opponent", [tm], opps)
                v = self.db.scalar(f"SELECT SUM(wickets) FROM bowling b WHERE {w}", ps) or 0
                stmt = f"{tm} bowlers took {v} wickets {scope}"
            else:
                col = {"runs": "runs", "sixes": "sixes", "fours": "fours"}[m]
                w, ps = self._where(e, "b", span, "team", "opponent", [tm], opps)
                v = self.db.scalar(f"SELECT SUM({col}) FROM batting b WHERE {w}", ps) or 0
                stmt = f"{tm} batters {'scored' if m == 'runs' else 'hit'} {v} {LABEL[m]} {scope}"
            return Analysis(stmt, f"SQL result — {stmt}.", v)
        c = self._team_counts(tm, e, span, opps)
        if not c["played"]:
            return Analysis(f"{tm} played no matches {scope}", f"SQL result — 0 matches for {tm} {scope}.", 0)
        pct = f"{c['win_pct']:.1f}%" if c["win_pct"] is not None else "n/a"
        record = (f"{tm} played {c['played']} matches {scope}, winning {c['won']} and losing {c['lost']}"
                  + (f" ({c['nr']} no result)" if c["nr"] else "") + f", a win percentage of {pct}")
        if m is None and span == (self.all_seasons[0], self.all_seasons[-1]) and not opps and not e.venues:
            titles = [r["season"] for r in self.db.query("SELECT season FROM champions WHERE champion=? ORDER BY season", (tm,))]
            record += (f". {tm} won the IPL title {len(titles)} times" + (f" ({', '.join(map(str, titles))})" if titles else ""))
        value = {"wins": c["won"], "losses": c["lost"], "matches": c["played"], "win_pct": c["win_pct"]}.get(m, c["won"])
        return Analysis(record, f"SQL result — {record}.", value)

    # ------------------------------------------------------------------ leaderboards
    def rank(self, e: QueryEntities, against: bool) -> Analysis:
        span = self._span(e)
        m = e.metric or "runs"
        teams, opps = (e.teams, []) if not against else ([], e.teams)
        scope = self._scope(e, span, teams, opps)
        n_seasons = span[1] - span[0] + 1
        desc = e.order == "desc"
        lim = max(1, min(e.limit, 10))
        if e.rank_by == "team" or m in ("wins", "losses", "win_pct", "team_total", "points", "position"):
            return self._rank_teams(e, m, span, scope, lim)
        qual_balls = 60 * min(n_seasons, 5) if m == "strike_rate" else 120 * min(n_seasons, 5)
        if m == "highest_score":
            w, ps = self._where(e, "b", span, "team", "opponent", teams, opps)
            rows = self.db.query(f"SELECT batter name, runs value, balls, opponent, season FROM batting b WHERE {w} "
                                 f"ORDER BY runs DESC, balls LIMIT {lim}", ps)
            parts = [f"{dn(r['name'])} {r['value']} off {r['balls']} balls v {r['opponent']} ({r['season']})" for r in rows]
            top = rows[0]
            stmt = (f"The highest individual score {scope} was {top['value']} off {top['balls']} balls by "
                    f"{dn(top['name'])} against {top['opponent']} in IPL {top['season']}. Top scores: " + "; ".join(parts))
            return Analysis(stmt, f"SQL result — top individual scores {scope}: " + "; ".join(parts) + ".",
                            dn(top["name"]), rows)
        if m == "best_bowling":
            w, ps = self._where(e, "b", span, "team", "opponent", teams, opps)
            rows = self.db.query(f"SELECT bowler name, wickets, runs, opponent, season FROM bowling b WHERE {w} "
                                 f"ORDER BY wickets DESC, runs LIMIT {lim}", ps)
            parts = [f"{dn(r['name'])} {r['wickets']}/{r['runs']} v {r['opponent']} ({r['season']})" for r in rows]
            top = rows[0]
            stmt = (f"The best bowling figures {scope} were {top['wickets']}/{top['runs']} by {dn(top['name'])} against "
                    f"{top['opponent']} in IPL {top['season']}. Best figures: " + "; ".join(parts))
            return Analysis(stmt, f"SQL result — best bowling figures {scope}: " + "; ".join(parts) + ".",
                            dn(top["name"]), rows)
        if m == "player_of_match":
            rows = self.db.query("SELECT player_of_match name, COUNT(*) value FROM matches WHERE season BETWEEN ? AND ? "
                                 f"AND player_of_match IS NOT NULL GROUP BY player_of_match ORDER BY value DESC LIMIT {lim}",
                                 (span[0], span[1]))
        elif m == "matches":
            rows = self.db.query("SELECT player name, COUNT(*) value FROM appearances WHERE season BETWEEN ? AND ? "
                                 f"GROUP BY player ORDER BY value DESC LIMIT {lim}", (span[0], span[1]))
        elif m in BOWLING:
            agg = {"wickets": "SUM(wickets)", "dots": "SUM(dots)", "economy": "6.0*SUM(runs)/SUM(balls)",
                   "bowling_average": "1.0*SUM(runs)/NULLIF(SUM(wickets),0)"}[m]
            having = (f"HAVING SUM(balls) >= {qual_balls}" if m == "economy" else
                      f"HAVING SUM(wickets) >= {8 * min(n_seasons, 5)}" if m == "bowling_average" else "")
            if e.phase:
                w, ps = self._where(e, "d", span, "bowling_team", "batting_team", teams, opps)
                agg = {"wickets": f"SUM(CASE WHEN player_out<>'' AND wicket_kind NOT IN {NOT_BOWLER} THEN 1 ELSE 0 END)",
                       "dots": "SUM(CASE WHEN wides=0 AND noballs=0 AND runs_total=0 THEN 1 ELSE 0 END)",
                       "economy": "6.0*SUM(runs_bat+wides+noballs)/SUM(CASE WHEN wides=0 AND noballs=0 THEN 1 ELSE 0 END)",
                       "bowling_average": "1.0*SUM(runs_bat+wides+noballs)/NULLIF(SUM(CASE WHEN player_out<>'' AND "
                                          f"wicket_kind NOT IN {NOT_BOWLER} THEN 1 ELSE 0 END),0)"}[m]
                having = (f"HAVING SUM(CASE WHEN wides=0 AND noballs=0 THEN 1 ELSE 0 END) >= {qual_balls // 2}"
                          if m == "economy" else having.replace("SUM(wickets)", "COUNT(*)"))
                sql = f"SELECT bowler name, {agg} value FROM deliveries d WHERE {w} GROUP BY bowler {having}"
            else:
                w, ps = self._where(e, "b", span, "team", "opponent", teams, opps)
                sql = f"SELECT bowler name, {agg} value FROM bowling b WHERE {w} GROUP BY bowler {having}"
            rows = self.db.query(f"{sql} ORDER BY value {'DESC' if desc else 'ASC'} LIMIT {lim}", ps)
        else:
            agg = {"runs": "SUM(runs)", "balls": "SUM(balls)", "fours": "SUM(fours)", "sixes": "SUM(sixes)",
                   "fifties": "SUM(CASE WHEN runs>=50 AND runs<100 THEN 1 ELSE 0 END)",
                   "hundreds": "SUM(CASE WHEN runs>=100 THEN 1 ELSE 0 END)",
                   "strike_rate": "100.0*SUM(runs)/SUM(balls)", "average": "1.0*SUM(runs)/NULLIF(SUM(out),0)"}[m]
            having = (f"HAVING SUM(balls) >= {qual_balls}" if m == "strike_rate" else
                      f"HAVING COUNT(*) >= {8 * min(n_seasons, 5)}" if m == "average" else "")
            if e.phase:
                w, ps = self._where(e, "d", span, "batting_team", "bowling_team", teams, opps)
                agg = {"runs": "SUM(runs_bat)", "sixes": "SUM(CASE WHEN runs_bat=6 THEN 1 ELSE 0 END)",
                       "fours": "SUM(CASE WHEN runs_bat=4 THEN 1 ELSE 0 END)",
                       "strike_rate": "100.0*SUM(runs_bat)/SUM(CASE WHEN wides=0 THEN 1 ELSE 0 END)"}.get(m, "SUM(runs_bat)")
                having = (f"HAVING SUM(CASE WHEN wides=0 THEN 1 ELSE 0 END) >= {qual_balls // 2}" if m == "strike_rate" else "")
                sql = f"SELECT batter name, {agg} value FROM deliveries d WHERE {w} GROUP BY batter {having}"
            else:
                w, ps = self._where(e, "b", span, "team", "opponent", teams, opps)
                sql = f"SELECT batter name, {agg} value FROM batting b WHERE {w} GROUP BY batter {having}"
            rows = self.db.query(f"{sql} ORDER BY value {'DESC' if desc else 'ASC'} LIMIT {lim}", ps)
        if not rows:
            return Analysis(f"No qualifying players {scope}", f"SQL result — no qualifying players {scope}.")
        word = ("lowest" if not desc else "most") if m not in ("strike_rate", "average", "economy", "bowling_average") \
            else ("best" if (m in ("economy", "bowling_average")) == (not desc) else ("highest" if desc else "lowest"))
        parts = [f"{dn(r['name'])} {fmt(m, r['value'])}" for r in rows]
        qual = (f" (minimum {qual_balls} balls)" if m in ("strike_rate", "economy") else
                f" (minimum {8 * min(n_seasons, 5)} {'innings' if m == 'average' else 'wickets'})"
                if m in ("average", "bowling_average") else "")
        top = rows[0]
        tied = [dn(r["name"]) for r in rows[1:] if r["value"] == top["value"]]
        lead = dn(top["name"]) + (f" (tied with {', '.join(tied)})" if tied else "")
        stmt = (f"{lead} had the {word} {LABEL[m]} {scope} with {fmt(m, top['value'])}{qual}. "
                f"Top {len(rows)}: " + "; ".join(parts))
        return Analysis(stmt, f"SQL result — {LABEL[m]} leaderboard {scope}{qual}, top {len(rows)}: " + "; ".join(parts) + ".",
                        dn(top["name"]), rows)

    def _rank_teams(self, e: QueryEntities, m: str, span, scope: str, lim: int) -> Analysis:
        desc = e.order == "desc"
        if m == "team_total":
            w, ps = self._where(e, "t", span, None, None)
            rows = self.db.query(f"SELECT team name, runs value, wickets, opponent, season FROM team_innings t WHERE {w} "
                                 f"ORDER BY runs {'DESC' if desc else 'ASC'} LIMIT {lim}", ps)
            parts = [f"{r['name']} {r['value']}/{r['wickets']} v {r['opponent']} ({r['season']})" for r in rows]
            top = rows[0]
            word = "highest" if desc else "lowest"
            stmt = (f"The {word} team total {scope} was {top['value']}/{top['wickets']} by {top['name']} against "
                    f"{top['opponent']} in IPL {top['season']}. Top {len(rows)}: " + "; ".join(parts))
            return Analysis(stmt, f"SQL result — {word} team totals {scope}, top {len(rows)}: " + "; ".join(parts) + ".",
                            top["name"], rows)
        if m in ("points", "position"):
            season = span[1]
            rows = self.db.query("SELECT team name, points value, won, position FROM standings WHERE season=? "
                                 f"ORDER BY position {'ASC' if desc else 'DESC'} LIMIT ?", (season, lim))
            if not rows:
                return Analysis(f"There is no league table for IPL {season} in the data", "")
            parts = [f"{r['name']} {r['value']} points (position {r['position']})" for r in rows]
            done = season in self.db.completed_seasons()
            verb = ("topped" if desc else "finished bottom of") if done else ("lead" if desc else "are bottom of")
            stmt = f"{rows[0]['name']} {verb} the IPL {season} league table. Table: " + "; ".join(parts)
            return Analysis(stmt, f"SQL result — IPL {season} league table: " + "; ".join(parts) + ".", rows[0]["name"], rows)
        teams = [t for t in self.db.teams()]
        stats = []
        for tm in teams:
            c = self._team_counts(tm, e, span)
            if c["played"] >= (10 if m == "win_pct" and span[0] != span[1] else 1):
                stats.append({"name": tm, "value": {"wins": c["won"], "losses": c["lost"], "matches": c["played"],
                                                    "win_pct": c["win_pct"]}.get(m, c["won"]), **c})
        stats = [s for s in stats if s["value"] is not None]
        stats.sort(key=lambda s: s["value"], reverse=desc)
        rows = stats[:lim]
        parts = [f"{r['name']} {fmt(m, r['value'])}" for r in rows]
        top = rows[0]
        tied = [r["name"] for r in rows[1:] if r["value"] == top["value"]]
        word = "most" if desc else "fewest"
        if m == "win_pct":
            word = "highest" if desc else "lowest"
        lead = top["name"] + (f" (tied with {', '.join(tied)})" if tied else "")
        stmt = (f"{lead} had the {word} {LABEL[m]} {scope} with {fmt(m, top['value'])} "
                f"({top['won']} won, {top['lost']} lost). Top {len(rows)}: " + "; ".join(parts))
        return Analysis(stmt, f"SQL result — team {LABEL[m]} {scope}, top {len(rows)}: " + "; ".join(parts)
                        + f". {top['name']}: {top['won']} won, {top['lost']} lost.", top["name"], rows)

    # ------------------------------------------------------------------ comparisons
    def change(self, e: QueryEntities, against: bool) -> Analysis:
        p_old, p_new = e.periods[0], e.periods[-1]
        e_old = e.model_copy(update={"start_season": p_old[0], "end_season": p_old[1], "operation": "stat"})
        e_new = e.model_copy(update={"start_season": p_new[0], "end_season": p_new[1], "operation": "stat"})
        m = e.metric or ("runs" if e.players else "wins")
        e_old.metric = e_new.metric = m
        a_old = self.player_stat(e_old, against) if e.players else self.team_stat(e_old, against)
        a_new = self.player_stat(e_new, against) if e.players else self.team_stat(e_new, against)
        if not isinstance(a_old.value, (int, float)) or not isinstance(a_new.value, (int, float)):
            return Analysis(f"{a_old.statement}. {a_new.statement}", f"{a_old.evidence_text} {a_new.evidence_text}")
        diff = a_new.value - a_old.value
        who = dn(e.players[0]) if e.players else e.teams[0]
        direction = "up" if diff > 0 else "down" if diff < 0 else "unchanged"
        stmt = (f"{a_old.statement}. {a_new.statement}. That is {fmt(m, abs(diff))} {direction} "
                f"from {self._when(*p_old)[3:]} to {self._when(*p_new)[3:]}")
        return Analysis(stmt, f"{a_old.evidence_text} {a_new.evidence_text} Difference for {who}: "
                              f"{fmt(m, abs(diff))} {direction}.", diff)

    # ------------------------------------------------------------------ head-to-head / champions
    def head_to_head(self, e: QueryEntities) -> Analysis:
        a, b = e.teams[0], e.teams[1]
        span = self._span(e)
        c = self._team_counts(a, e, span, [b])
        scope = self._scope(e, span)
        stmt = (f"{a} and {b} have played {c['played']} matches {scope}: {a} won {c['won']}, {b} won {c['lost']}"
                + (f", and {c['nr']} ended with no result" if c["nr"] else ""))
        return Analysis(stmt, f"SQL result — head-to-head {scope}: {a} {c['won']} wins, {b} {c['lost']} wins, "
                              f"{c['nr']} no result, {c['played']} matches.", c["won"])

    def champion(self, e: QueryEntities) -> Analysis:
        if e.start_season:
            rows = self.db.query("SELECT * FROM champions WHERE season BETWEEN ? AND ? ORDER BY season",
                                 (e.start_season, e.end_season or e.start_season))
            if not rows and e.start_season in self.all_seasons:
                n = self.db.scalar("SELECT COUNT(*) FROM matches WHERE season=?", (e.start_season,))
                lead = self.db.query("SELECT team, points FROM standings WHERE season=? ORDER BY position LIMIT 1",
                                     (e.start_season,))
                stmt = (f"IPL {e.start_season} has not finished yet in this data: {n} matches played so far"
                        + (f", with {lead[0]['team']} top of the table on {lead[0]['points']} points" if lead else ""))
                return Analysis(stmt, f"SQL result — {stmt}.")
            if not rows:
                return Analysis(f"There is no completed IPL final in the data for {e.start_season} (the data covers "
                                f"{self.all_seasons[0]}-{self.all_seasons[-1]})", "")
            parts = [f"IPL {r['season']}: {r['champion']} beat {r['runner_up']} in the final" for r in rows]
            return Analysis(". ".join(parts), "SQL result — " + "; ".join(parts) + ".", rows[0]["champion"], rows)
        if e.teams:
            tm = e.teams[0]
            won = [r["season"] for r in self.db.query("SELECT season FROM champions WHERE champion=? ORDER BY season", (tm,))]
            lost = [r["season"] for r in self.db.query("SELECT season FROM champions WHERE runner_up=? ORDER BY season", (tm,))]
            stmt = (f"{tm} have won the IPL {len(won)} times" + (f" ({', '.join(map(str, won))})" if won else "")
                    + f" and lost {len(lost)} finals" + (f" ({', '.join(map(str, lost))})" if lost else ""))
            return Analysis(stmt, f"SQL result — {stmt}.", len(won))
        rows = self.db.query("SELECT champion name, COUNT(*) value, GROUP_CONCAT(season, ', ') seasons FROM champions "
                             "GROUP BY champion ORDER BY value DESC, MIN(season)")
        parts = [f"{r['name']} {r['value']} ({r['seasons']})" for r in rows]
        leaders = [r["name"] for r in rows if r["value"] == rows[0]["value"]]
        stmt = (f"{' and '.join(leaders)} {'share the record for' if len(leaders) > 1 else 'have won'} the most IPL "
                f"titles, with {rows[0]['value']} each. Titles: " if len(leaders) > 1 else
                f"{leaders[0]} have won the most IPL titles ({rows[0]['value']}). Titles: ") + "; ".join(parts)
        return Analysis(stmt, "SQL result — IPL titles by team: " + "; ".join(parts) + ".", rows[0]["name"], rows)
