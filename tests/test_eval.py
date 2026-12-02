from aegisiq.evaluation.hard_eval import evaluate_hard
from aegisiq.evaluation.run_eval import evaluate, load_cases


def test_standard_quality_gate(svc, settings):
    report = evaluate(svc, load_cases(settings.eval_path))
    assert report["passed"], {k: g for k, g in report["gate"].items() if not g["passed"]}
    assert report["metrics"]["overall.cases"] >= 150


def test_hard_suite_regression_gate(svc):
    m = evaluate_hard(svc, "test")["metrics"]
    assert m["overall"] >= 0.9 and m["ood"] == 1.0 and m["false_abstention_rate"] <= 0.1, m


def test_blind_suite_runs(svc):
    rep = evaluate_hard(svc, "blind")
    assert rep["cases"] >= 35 and rep["metrics"]["overall"] >= 0.75, rep["metrics"]
