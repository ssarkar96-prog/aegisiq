import random

from aegisiq.analytics.anomaly import AnomalyDetector, DetectorConfig
from aegisiq.data.database import Database
from aegisiq.data.catalog import MONTHS


def _db(tmp_path, product_factor=lambda m, p: 1.0, season=True):
    db = Database(tmp_path / "t.db")
    db.create_schema()
    rng = random.Random(1)
    rows, exp = [], []
    for t, m in enumerate(MONTHS):
        s = 1.06 if (season and m.endswith("-12")) else 1.0
        for p in ["A", "B", "C", "D"]:
            v = 1000 * (1.01 ** t) * s * rng.gauss(1, 0.02) * product_factor(m, p)
            rows.append((m, "R1", p, v, 1, v * 0.3))
        for d in ["X", "Y"]:
            exp.append((m, "R1", d, 500 * rng.gauss(1, 0.02)))
    db.insert_revenue(rows)
    db.insert_expenses(exp)
    return db


def test_clean_seasonal_data_has_no_anomalies(tmp_path):
    assert AnomalyDetector(_db(tmp_path)).detect() == []


def test_spread_decline_is_caught_at_region_level(tmp_path):
    # every product down 11%: below the 15% series threshold, but a real region-wide decline
    db = _db(tmp_path, lambda m, p: 0.89 if m >= "2025-07" else 1.0)
    found = AnomalyDetector(db).detect()
    assert [a.level for a in found] == ["region"]
    assert found[0].kind.value == "revenue_decline" and found[0].start_month == "2025-07"


def test_surges_are_detected(tmp_path):
    db = _db(tmp_path, lambda m, p: 1.6 if (p == "B" and m == "2025-05") else 1.0)
    kinds = {(a.kind.value, a.subject) for a in AnomalyDetector(db).detect()}
    assert ("revenue_surge", "B") in kinds


def test_seasonality_recovers_the_december_month(svc):
    emea = svc.detector.get("rev-emea-cloud-suite-2025-07")
    assert emea.end_month == "2025-12" and emea.seasonally_adjusted
    no_season = AnomalyDetector(svc.db, DetectorConfig(seasonal=False)).detect()
    assert next(a for a in no_season if a.anomaly_id == "rev-emea-cloud-suite-2025-07").end_month == "2025-11"


def test_no_false_positives_on_seed(svc):
    assert len(svc.detector.detect()) == 5
