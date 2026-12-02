"""Season anomaly detection for IPL teams and players.

Each team / player season is compared with the same team's / player's *own* previous seasons
(up to three, at least two) so that "unusual" means unusual for them:

  team         win percentage            slump ≤ −25 pts (and ≤ 45%), surge ≥ +25 pts (and ≥ 60%)
  batter       batting average and       slump: average −40% (≥10 runs) without a faster relative SR,
               *relative* strike rate    or relative SR −15 without a higher average; surge: mirror
  bowler       *relative* economy        slump: +15% vs own baseline; surge: −15%

"Relative" means against that season's league-wide rate (scoring rose sharply from 2023 with the
impact-player rule, so raw strike rates and economies aren't comparable across eras).

Minimum samples keep noise out: batters need 150 balls in the season and in each baseline season,
bowlers 180 legal balls. ``profile()`` computes the same comparison on demand for any team/player
season, so "why" questions can be investigated even when nothing was flagged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from aegisiq.data.database import Database
from aegisiq.data.names import display as dn
from aegisiq.schemas import Anomaly, AnomalyKind


@dataclass
class DetectorConfig:
    baseline_seasons: int = 3
    min_baseline: int = 2
    team_change: float = 25.0
    batter_min_balls: int = 200
    bowler_min_balls: int = 180
    avg_drop: float = 0.40
    avg_abs: float = 10.0
    rel_sr_change: float = 15.0  # index points (100 = league average)
    rel_econ_change: float = 0.15  # ±15% relative to league economy


def _slug(*parts) -> str:
    return "-".join(re.sub(r"[^a-z0-9]+", "-", str(p).lower()).strip("-") for p in parts if p not in (None, ""))


def _severity(score: float) -> str:
    return "high" if score >= 1.6 else "medium" if score >= 1.25 else "low"


def _span(seasons: list[int]) -> str:
    return f"{seasons[0]}" if len(seasons) == 1 else f"{seasons[0]}-{seasons[-1]}" if seasons == list(
        range(seasons[0], seasons[-1] + 1)) else ", ".join(map(str, seasons))


class AnomalyDetector:
    def __init__(self, db: Database, cfg: DetectorConfig | None = None):
        self.db = db
        self.cfg = cfg or DetectorConfig()
        self._cache: list[Anomaly] | None = None
        self.league_sr = {r["season"]: 100 * r["r"] / r["b"] for r in db.query(
            "SELECT season, SUM(runs) r, SUM(balls) b FROM batting GROUP BY season")}
        self.league_econ = {r["season"]: 6 * r["r"] / r["b"] for r in db.query(
            "SELECT season, SUM(runs) r, SUM(balls) b FROM bowling GROUP BY season")}

    # ------------------------------------------------------------------ per-season series
    def team_series(self, team: str) -> dict[int, dict]:
        rows = self.db.query("""SELECT season, SUM(CASE WHEN winner=? THEN 1 ELSE 0 END) won,
                                       SUM(CASE WHEN winner IS NOT NULL AND winner<>? THEN 1 ELSE 0 END) lost
                                FROM matches WHERE team1=? OR team2=? GROUP BY season""", (team, team, team, team))
        return {r["season"]: {**r, "win_pct": 100 * r["won"] / (r["won"] + r["lost"])} for r in rows
                if r["won"] + r["lost"] >= 6}

    def batter_series(self, player: str) -> dict[int, dict]:
        rows = self.db.query("""SELECT season, SUM(runs) runs, SUM(balls) balls, SUM(out) outs, COUNT(*) inns
                                FROM batting WHERE batter=? GROUP BY season""", (player,))
        out = {}
        for r in rows:
            if r["balls"] >= self.cfg.batter_min_balls and r["outs"]:
                sr = 100 * r["runs"] / r["balls"]
                out[r["season"]] = {**r, "average": r["runs"] / r["outs"], "strike_rate": sr,
                                    "rel_sr": 100 * sr / self.league_sr[r["season"]]}
        return out

    def bowler_series(self, player: str) -> dict[int, dict]:
        rows = self.db.query("""SELECT season, SUM(runs) runs, SUM(balls) balls, SUM(wickets) wickets
                                FROM bowling WHERE bowler=? GROUP BY season""", (player,))
        return {r["season"]: {**r, "economy": 6 * r["runs"] / r["balls"],
                              "rel_econ": 6 * r["runs"] / r["balls"] / self.league_econ[r["season"]]} for r in rows
                if r["balls"] >= self.cfg.bowler_min_balls}

    def _baseline(self, series: dict[int, dict], season: int) -> list[int]:
        prev = sorted(s for s in series if s < season)[-self.cfg.baseline_seasons:]
        return prev if len(prev) >= self.cfg.min_baseline else []

    def main_team(self, player: str, season: int) -> str | None:
        r = self.db.query("SELECT team, COUNT(*) n FROM appearances WHERE player=? AND season=? GROUP BY team "
                          "ORDER BY n DESC LIMIT 1", (player, season))
        return r[0]["team"] if r else None

    # ------------------------------------------------------------------ comparisons
    def _team(self, team: str, season: int, series: dict, force: bool = False) -> Anomaly | None:
        base = self._baseline(series, season)
        if season not in series or not base:
            return None
        cur = series[season]["win_pct"]
        ref = sum(series[s]["win_pct"] for s in base) / len(base)
        change = cur - ref
        slump = change <= -self.cfg.team_change and cur <= 45
        surge = change >= self.cfg.team_change and cur >= 60
        if not (slump or surge or force):
            return None
        kind = AnomalyKind.TEAM_SLUMP if change < 0 else AnomalyKind.TEAM_SURGE
        w, l = series[season]["won"], series[season]["lost"]
        headline = (f"{team} won {cur:.1f}% of their matches in IPL {season} ({w} won, {l} lost), "
                    f"{'down' if change < 0 else 'up'} from {ref:.1f}% in {_span(base)}")
        return Anomaly(anomaly_id=_slug("team", team, season, "slump" if change < 0 else "surge"), kind=kind,
                       subject=team, subject_key=team, team=team, season=season, metric="win_pct", baseline=round(ref, 1),
                       observed=round(cur, 1), change=round(change, 1), baseline_seasons=base,
                       severity=_severity(abs(change) / self.cfg.team_change), headline=headline)

    def _batter(self, player: str, season: int, series: dict, force: bool = False) -> Anomaly | None:
        base = self._baseline(series, season)
        if season not in series or not base:
            return None
        c = series[season]
        runs = sum(series[s]["runs"] for s in base)
        avg = runs / sum(series[s]["outs"] for s in base)
        sr = 100 * runs / sum(series[s]["balls"] for s in base)
        rel = sum(series[s]["rel_sr"] * series[s]["balls"] for s in base) / sum(series[s]["balls"] for s in base)
        d_avg, d_rel = c["average"] - avg, c["rel_sr"] - rel
        avg_gate = max(self.cfg.avg_abs, self.cfg.avg_drop * avg)
        slump = (d_avg <= -avg_gate and d_rel < 10) or (d_rel <= -self.cfg.rel_sr_change and d_avg <= 0)
        surge = (d_avg >= avg_gate and d_rel > -10) or (d_rel >= self.cfg.rel_sr_change and d_avg >= 0)
        if slump and surge:
            slump = surge = False
        if not (slump or surge or force):
            return None
        down = slump or (force and not surge and (d_avg < 0 or d_rel < 0))
        score = max(abs(d_avg) / avg_gate, abs(d_rel) / self.cfg.rel_sr_change)
        name = dn(player)
        headline = (f"{name} averaged {c['average']:.1f} at a strike rate of {c['strike_rate']:.1f} in IPL {season} "
                    f"({c['runs']} runs), against {avg:.1f} and {sr:.1f} in {_span(base)}")
        return Anomaly(anomaly_id=_slug("bat", player, season, "slump" if down else "surge"),
                       kind=AnomalyKind.BATTING_SLUMP if down else AnomalyKind.BATTING_SURGE, subject=name,
                       subject_key=player, team=self.main_team(player, season), season=season, metric="average",
                       baseline=round(avg, 2), observed=round(c["average"], 2), change=round(d_avg, 2),
                       baseline_seasons=base, severity=_severity(score), headline=headline)

    def _bowler(self, player: str, season: int, series: dict, force: bool = False) -> Anomaly | None:
        base = self._baseline(series, season)
        if season not in series or not base:
            return None
        c = series[season]
        balls = sum(series[s]["balls"] for s in base)
        econ = 6 * sum(series[s]["runs"] for s in base) / balls
        rel = sum(series[s]["rel_econ"] * series[s]["balls"] for s in base) / balls
        d_rel = c["rel_econ"] / rel - 1
        slump, surge = d_rel >= self.cfg.rel_econ_change, d_rel <= -self.cfg.rel_econ_change
        if not (slump or surge or force):
            return None
        down = slump or (force and d_rel > 0)
        name = dn(player)
        headline = (f"{name} conceded {c['economy']:.2f} runs per over in IPL {season} ({c['wickets']} wickets), "
                    f"against {econ:.2f} in {_span(base)}")
        return Anomaly(anomaly_id=_slug("bowl", player, season, "slump" if down else "surge"),
                       kind=AnomalyKind.BOWLING_SLUMP if down else AnomalyKind.BOWLING_SURGE, subject=name,
                       subject_key=player, team=self.main_team(player, season), season=season, metric="economy",
                       baseline=round(econ, 2), observed=round(c["economy"], 2), change=round(c["economy"] - econ, 2),
                       baseline_seasons=base, severity=_severity(abs(d_rel) / self.cfg.rel_econ_change),
                       headline=headline)

    # ------------------------------------------------------------------ public
    def detect(self, refresh: bool = False) -> list[Anomaly]:
        if self._cache is not None and not refresh:
            return self._cache
        found: list[Anomaly] = []
        done = self.db.completed_seasons()  # a half-played season isn't compared until it's over
        for team in self.db.teams():
            s = self.team_series(team)
            found += [a for season in s if season in done and (a := self._team(team, season, s))]
        regulars = [r["batter"] for r in self.db.query(
            "SELECT batter FROM batting GROUP BY batter HAVING SUM(balls) >= ?", (self.cfg.batter_min_balls * 3,))]
        for p in regulars:
            s = self.batter_series(p)
            found += [a for season in s if season in done and (a := self._batter(p, season, s))]
        bowlers = [r["bowler"] for r in self.db.query(
            "SELECT bowler FROM bowling GROUP BY bowler HAVING SUM(balls) >= ?", (self.cfg.bowler_min_balls * 3,))]
        for p in bowlers:
            s = self.bowler_series(p)
            found += [a for season in s if season in done and (a := self._bowler(p, season, s))]
        rank = {"high": 0, "medium": 1, "low": 2}
        found.sort(key=lambda a: (a.kind.subject_type != "team", rank[a.severity], -a.season))
        self._cache = found
        return found

    def get(self, anomaly_id: str) -> Anomaly | None:
        hit = next((a for a in self.detect() if a.anomaly_id == anomaly_id), None)
        if hit:
            return hit
        m = re.match(r"^(team|bat|bowl)-(.+)-(\d{4})-(slump|surge)$", anomaly_id)  # on-demand ids
        return None if not m else None

    def match(self, players: list[str], teams: list[str], season: int | None) -> Anomaly | None:
        """A flagged anomaly for the subject/season in a 'why' question, if any."""
        for a in self.detect():
            if season and a.season != season:
                continue
            if players and a.subject_key in players:
                return a
            if teams and not players and a.kind.subject_type == "team" and a.subject in teams:
                return a
        return None

    def profile(self, players: list[str], teams: list[str], season: int, prefer: str | None = None) -> Anomaly | None:
        """On-demand comparison of a season with the subject's previous seasons (flagged or not)."""
        if players:
            p = players[0]
            bat = self._batter(p, season, self.batter_series(p), force=True)
            bowl = self._bowler(p, season, self.bowler_series(p), force=True)
            if prefer == "bowling" and bowl:
                return bowl
            if bat and bowl:  # the bigger relative move
                return bat if abs(bat.change) / max(bat.baseline, 1) >= abs(bowl.change) / max(bowl.baseline, 1) else bowl
            return bat or bowl
        if teams:
            return self._team(teams[0], season, self.team_series(teams[0]), force=True)
        return None
