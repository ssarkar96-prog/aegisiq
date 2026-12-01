from aegisiq.evaluation.hard_eval import evaluate_hard


def test_hard_suite_test_split_regression_gate(svc):
    m = evaluate_hard(svc, "test")["metrics"]
    assert m["overall"] >= 0.85, m
    assert m["ood"] == 1.0 and m["data"] == 1.0, m
    assert m["false_abstention_rate"] <= 0.15, m


def test_blind_suite_runs(svc):
    rep = evaluate_hard(svc, "blind")
    assert rep["cases"] >= 50 and rep["metrics"]["overall"] >= 0.7, rep["metrics"]
