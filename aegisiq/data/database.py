"""SQLite access layer for IPL data.

Tables (built by ``aegisiq.data.ipl_loader``):
  matches       one row per match (teams, venue, toss, result, stage, player of the match)
  deliveries    one row per ball (super overs excluded)
  appearances   who played in each match
  batting       one row per batter per innings (runs, balls, 4s, 6s, out, position)
  bowling       one row per bowler per innings (legal balls, runs conceded, wickets, dots)
  team_innings  one row per team innings (totals, powerplay/middle/death splits)
  standings     league table per season (computed: points, net run rate, position)
  champions     final winner / runner-up per season

Query helpers use bound parameters; ``safe_select`` runs ad-hoc read-only SQL behind an authorizer.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    match_id INTEGER PRIMARY KEY, season INTEGER, date TEXT, venue TEXT, city TEXT,
    team1 TEXT, team2 TEXT, toss_winner TEXT, toss_decision TEXT,
    winner TEXT, result TEXT,              -- win | tie | no result
    win_by_runs INTEGER, win_by_wickets INTEGER, method TEXT, super_over INTEGER,
    player_of_match TEXT, stage TEXT,      -- league | playoff | final
    match_number INTEGER
);
CREATE TABLE IF NOT EXISTS deliveries (
    match_id INTEGER, season INTEGER, innings INTEGER, over INTEGER, ball TEXT, phase TEXT,
    batting_team TEXT, bowling_team TEXT, batter TEXT, non_striker TEXT, bowler TEXT,
    runs_bat INTEGER, extras INTEGER, wides INTEGER, noballs INTEGER, byes INTEGER, legbyes INTEGER,
    runs_total INTEGER, wicket_kind TEXT, player_out TEXT, venue TEXT
);
CREATE TABLE IF NOT EXISTS appearances (match_id INTEGER, season INTEGER, team TEXT, player TEXT);
CREATE TABLE IF NOT EXISTS batting (
    match_id INTEGER, season INTEGER, innings INTEGER, team TEXT, opponent TEXT, venue TEXT, batter TEXT,
    position INTEGER, runs INTEGER, balls INTEGER, fours INTEGER, sixes INTEGER, out INTEGER
);
CREATE TABLE IF NOT EXISTS bowling (
    match_id INTEGER, season INTEGER, innings INTEGER, team TEXT, opponent TEXT, venue TEXT, bowler TEXT,
    balls INTEGER, runs INTEGER, wickets INTEGER, dots INTEGER
);
CREATE TABLE IF NOT EXISTS team_innings (
    match_id INTEGER, season INTEGER, innings INTEGER, team TEXT, opponent TEXT, venue TEXT,
    runs INTEGER, wickets INTEGER, balls INTEGER,
    pp_runs INTEGER, pp_wickets INTEGER, mid_runs INTEGER, mid_wickets INTEGER,
    death_runs INTEGER, death_wickets INTEGER, death_balls INTEGER, won INTEGER
);
CREATE TABLE IF NOT EXISTS standings (
    season INTEGER, team TEXT, played INTEGER, won INTEGER, lost INTEGER, no_result INTEGER,
    points INTEGER, nrr REAL, position INTEGER
);
CREATE TABLE IF NOT EXISTS champions (season INTEGER PRIMARY KEY, champion TEXT, runner_up TEXT, final_match_id INTEGER);
CREATE INDEX IF NOT EXISTS ix_del_match ON deliveries(match_id, innings);
CREATE INDEX IF NOT EXISTS ix_del_bowler ON deliveries(bowler, season);
CREATE INDEX IF NOT EXISTS ix_del_batter ON deliveries(batter, season);
CREATE INDEX IF NOT EXISTS ix_bat_player ON batting(batter, season);
CREATE INDEX IF NOT EXISTS ix_bowl_player ON bowling(bowler, season);
CREATE INDEX IF NOT EXISTS ix_ti_team ON team_innings(team, season);
CREATE INDEX IF NOT EXISTS ix_app_player ON appearances(player, season);
"""

_READ_ONLY_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def create_schema(self) -> None:
        with self.connect() as c:
            c.executescript(SCHEMA)
            c.commit()

    def query(self, sql: str, params: tuple | list = ()) -> list[dict]:
        with self.connect() as c:
            return [dict(r) for r in c.execute(sql, params).fetchall()]

    def scalar(self, sql: str, params: tuple | list = ()):
        rows = self.query(sql, params)
        return next(iter(rows[0].values())) if rows else None

    # ------------------------------------------------------------------ catalog lookups
    def players(self) -> list[str]:
        rows = self.query("SELECT player, COUNT(*) n FROM appearances GROUP BY player ORDER BY n DESC")
        return [r["player"] for r in rows]

    def player_activity(self) -> dict[str, int]:
        return {r["player"]: r["n"] for r in self.query("SELECT player, COUNT(*) n FROM appearances GROUP BY player")}

    def teams(self) -> list[str]:
        return [r["t"] for r in self.query("SELECT DISTINCT team1 t FROM matches UNION SELECT DISTINCT team2 FROM matches")]

    def venues(self) -> list[str]:
        return [r["venue"] for r in self.query("SELECT DISTINCT venue FROM matches ORDER BY venue")]

    def seasons(self) -> list[int]:
        return [r["season"] for r in self.query("SELECT DISTINCT season FROM matches ORDER BY season")]

    def completed_seasons(self) -> set[int]:
        """Seasons whose final is in the data. A season still being played isn't complete."""
        return {r["season"] for r in self.query("SELECT season FROM champions")}

    def latest_season(self) -> int:
        return int(self.scalar("SELECT MAX(season) FROM matches") or 2026)

    # ------------------------------------------------------------------ ad-hoc SQL
    def safe_select(self, sql: str, max_rows: int = 200) -> list[dict]:
        """Execute ad-hoc SQL with a read-only authorizer (writes/DDL/pragma are denied)."""
        if ";" in sql.strip().rstrip(";"):
            raise ValueError("Only a single statement is allowed")

        def authorizer(action, *_):
            return sqlite3.SQLITE_OK if action in _READ_ONLY_ACTIONS else sqlite3.SQLITE_DENY

        conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        conn.set_authorizer(authorizer)
        try:
            cur = conn.execute(sql)
            return [dict(r) for r in cur.fetchmany(max_rows)]
        except sqlite3.DatabaseError as exc:
            raise ValueError(f"Query rejected: {exc}") from exc
        finally:
            conn.close()
