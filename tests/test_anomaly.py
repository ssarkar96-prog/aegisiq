def test_known_seasons_are_flagged(svc):
    ids = {a.anomaly_id for a in svc.detector.detect()}
    assert "team-mumbai-indians-2022-slump" in ids
    assert "team-kolkata-knight-riders-2024-surge" in ids
    assert "bat-shubman-gill-2023-surge" in ids


def test_volume_is_reasonable(svc):
    found = svc.detector.detect()
    assert 50 <= len(found) <= 200
    assert sum(a.kind.subject_type == "team" for a in found) >= 5


def test_strike_rates_are_judged_against_their_era(svc):
    # 2024-26 scoring inflation must not flag most regular batters as "surging"
    recent = [a for a in svc.detector.detect() if a.season >= 2024 and a.kind.value == "batting_surge"]
    assert len(recent) < 25


def test_on_demand_profile(svc):
    a = svc.detector.profile(["V Kohli"], [], 2022)
    assert a.kind.value == "batting_slump" and a.baseline_seasons == [2019, 2020, 2021]
    assert svc.detector.profile([], ["Gujarat Titans"], 2022) is None  # first season: nothing to compare with
