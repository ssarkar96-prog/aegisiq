def test_team_slump_is_explained(svc):
    r = svc.investigate("team-mumbai-indians-2022-slump")
    supported = {h.label for h in r.hypotheses if h.status == "supported"}
    assert "Top-order output" in supported
    assert any(l.startswith("Key batter") for l in supported)  # Quinton de Kock left
    assert r.validation.grounding_score == 1.0 and r.key_matches and r.confidence == "high"


def test_player_surge_is_explained(svc):
    r = svc.investigate("bat-shubman-gill-2023-surge")
    assert any(h.status == "supported" for h in r.hypotheses)
    assert "highest scores in IPL 2023" in r.narrative and r.validation.grounding_score == 1.0


def test_why_question_runs_on_demand_investigation(svc):
    r = svc.ask("Why did Kohli struggle in 2022?")
    assert r.investigation and r.investigation.anomaly.subject == "Virat Kohli"
    assert "lowest scores" in r.answer
