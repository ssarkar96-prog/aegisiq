import json

import pytest

from aegisiq.data.catalog import REGIONS
from aegisiq.data.database import Database


def test_seed_produces_required_scale(settings):
    docs = list(settings.docs_dir.glob("*.md"))
    cases = json.loads(settings.eval_path.read_text())
    assert len(docs) >= 200
    assert len(cases) >= 100
    assert {c["kind"] for c in cases} == {"retrieval", "data", "investigation"}


def test_seed_is_deterministic(settings, tmp_path):
    from aegisiq.config import Settings
    from aegisiq.data.seed import seed

    other = Settings(data_dir=tmp_path)
    seed(other)
    assert other.eval_path.read_text() == settings.eval_path.read_text()


def test_aggregates_are_consistent(settings):
    db = Database(settings.db_path)
    total = db.total("revenue", start="2025-01", end="2025-12")
    by_region = db.aggregate("revenue", start="2025-01", end="2025-12", group_by=["region"])
    assert {r["region"] for r in by_region} == set(REGIONS)
    assert sum(r["value"] for r in by_region) == pytest.approx(total)


def test_invalid_metric_and_grouping_rejected(settings):
    db = Database(settings.db_path)
    with pytest.raises(ValueError):
        db.total("profit")
    with pytest.raises(ValueError):
        db.aggregate("revenue", group_by=["department"])


@pytest.mark.parametrize("sql", [
    "DELETE FROM revenue",
    "DROP TABLE expenses",
    "INSERT INTO revenue VALUES ('2030-01','X','Y',1,1,1)",
    "SELECT 1; DROP TABLE revenue",
    "PRAGMA table_info(revenue)",
])
def test_safe_select_blocks_writes(settings, sql):
    with pytest.raises(ValueError):
        Database(settings.db_path).safe_select(sql)


def test_safe_select_allows_reads(settings):
    rows = Database(settings.db_path).safe_select("SELECT region, SUM(revenue) AS r FROM revenue GROUP BY region")
    assert len(rows) == 4
