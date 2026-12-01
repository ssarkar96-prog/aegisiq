"""SQLite access layer for structured business data.

All query helpers use whitelisted identifiers + bound parameters. ``safe_select``
lets agents/MCP clients run ad-hoc read-only SQL guarded by a SQLite authorizer.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS revenue (
    month    TEXT NOT NULL,          -- YYYY-MM
    region   TEXT NOT NULL,
    product  TEXT NOT NULL,
    revenue  REAL NOT NULL,          -- USD
    units    INTEGER NOT NULL,
    cogs     REAL NOT NULL,
    PRIMARY KEY (month, region, product)
);
CREATE TABLE IF NOT EXISTS expenses (
    month      TEXT NOT NULL,
    region     TEXT NOT NULL,
    department TEXT NOT NULL,
    amount     REAL NOT NULL,        -- USD
    PRIMARY KEY (month, region, department)
);
CREATE INDEX IF NOT EXISTS ix_rev_region ON revenue(region, product, month);
CREATE INDEX IF NOT EXISTS ix_exp_region ON expenses(region, department, month);
"""

# metric -> (table, SQL expression, subject column)
METRICS: dict[str, tuple[str, str, str]] = {
    "revenue": ("revenue", "SUM(revenue)", "product"),
    "units": ("revenue", "SUM(units)", "product"),
    "gross_margin": ("revenue", "SUM(revenue - cogs)", "product"),
    "expenses": ("expenses", "SUM(amount)", "department"),
}
GROUPABLE = {"month", "region", "product", "department"}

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

    # ------------------------------------------------------------------ writes (seed only)
    def create_schema(self) -> None:
        with self.connect() as c:
            c.executescript(SCHEMA)
            c.commit()

    def insert_revenue(self, rows: Iterable[tuple]) -> None:
        with self.connect() as c:
            c.executemany("INSERT OR REPLACE INTO revenue VALUES (?,?,?,?,?,?)", rows)
            c.commit()

    def insert_expenses(self, rows: Iterable[tuple]) -> None:
        with self.connect() as c:
            c.executemany("INSERT OR REPLACE INTO expenses VALUES (?,?,?,?)", rows)
            c.commit()

    # ------------------------------------------------------------------ reads
    @staticmethod
    def _filters(
        table: str,
        regions: list[str] | None,
        subjects: list[str] | None,
        start: str | None,
        end: str | None,
    ) -> tuple[str, list]:
        subject_col = "product" if table == "revenue" else "department"
        clauses, params = [], []
        if regions:
            clauses.append(f"region IN ({','.join('?' * len(regions))})")
            params += regions
        if subjects:
            clauses.append(f"{subject_col} IN ({','.join('?' * len(subjects))})")
            params += subjects
        if start:
            clauses.append("month >= ?")
            params.append(start)
        if end:
            clauses.append("month <= ?")
            params.append(end)
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", params

    def aggregate(
        self,
        metric: str,
        regions: list[str] | None = None,
        subjects: list[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        group_by: list[str] | None = None,
    ) -> list[dict]:
        if metric not in METRICS:
            raise ValueError(f"Unknown metric {metric!r}; choose from {sorted(METRICS)}")
        table, expr, _ = METRICS[metric]
        group_by = group_by or []
        bad = [g for g in group_by if g not in GROUPABLE]
        if bad or (table == "revenue" and "department" in group_by) or (
            table == "expenses" and "product" in group_by
        ):
            raise ValueError(f"Invalid group_by {group_by} for metric {metric}")
        where, params = self._filters(table, regions, subjects, start, end)
        cols = ", ".join(group_by)
        select = f"{cols + ', ' if cols else ''}{expr} AS value"
        sql = f"SELECT {select} FROM {table}{where}"
        if group_by:
            sql += f" GROUP BY {cols} ORDER BY {cols}"
        with self.connect() as c:
            return [dict(r) for r in c.execute(sql, params).fetchall()]

    def total(self, metric: str, **kw) -> float:
        rows = self.aggregate(metric, **kw)
        return float(rows[0]["value"] or 0.0) if rows else 0.0

    def monthly_series(self, metric: str, **kw) -> list[tuple[str, float]]:
        rows = self.aggregate(metric, group_by=["month"], **kw)
        return [(r["month"], float(r["value"])) for r in rows]

    def distinct(self, table: str, column: str) -> list[str]:
        if table not in {"revenue", "expenses"} or column not in GROUPABLE:
            raise ValueError("invalid identifier")
        with self.connect() as c:
            return [r[0] for r in c.execute(f"SELECT DISTINCT {column} FROM {table} ORDER BY 1")]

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
