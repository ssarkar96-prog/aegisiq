from aegisiq.analytics.anomaly import DetectorConfig, detect_in_series
from aegisiq.schemas import AnomalyKind

PLANTED = {
    ("revenue_decline", "EMEA", "Cloud Suite", "2025-07"),
    ("expense_spike", "APAC", "Marketing", "2025-03"),
    ("expense_spike", "North America", "Operations", "2025-09"),
    ("revenue_decline", "LATAM", "FieldOps Mobile", "2025-10"),
    ("expense_spike", "North America", "IT", "2024-11"),
}


def _months(n):
    return [f"{2024 + i // 12}-{i % 12 + 1:02d}" for i in range(n)]


def test_detects_exactly_the_planted_anomalies(svc):
    found = {(a.kind.value, a.region, a.subject, a.start_month) for a in svc.detector.detect()}
    assert found == PLANTED


def test_flat_noisy_series_has_no_anomalies():
    vals = [100, 102, 98, 101, 99, 103, 97, 100, 102, 98, 101, 99]
    series = list(zip(_months(12), vals))
    assert detect_in_series(series, AnomalyKind.REVENUE_DECLINE, DetectorConfig()) == []
    assert detect_in_series(series, AnomalyKind.EXPENSE_SPIKE, DetectorConfig()) == []


def test_sustained_decline_is_one_merged_anomaly():
    vals = [100, 101, 99, 100, 102, 98, 100, 70, 69, 71, 70, 72]
    groups = detect_in_series(list(zip(_months(12), vals)), AnomalyKind.REVENUE_DECLINE, DetectorConfig())
    assert len(groups) == 1 and len(groups[0]) == 5  # baseline is not contaminated by the shifted level


def test_anomaly_lookup_and_matching(svc):
    a = svc.detector.match(["EMEA"], ["Cloud Suite"], "2025-07", "2025-09", AnomalyKind.REVENUE_DECLINE)
    assert a is not None and svc.detector.get(a.anomaly_id) == a
    assert svc.detector.match(["EMEA"], ["DataVault"], "2025-07", "2025-09") is None
